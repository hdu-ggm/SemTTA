"""Integration tests using real BasicTS datasets, scaler, STID and checkpoint loading.

Run in the BasicTS environment:
    python -m unittest experiments.st_ttc.test_core experiments.st_ttc.test_runner -v
"""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from easytorch.config import init_cfg
from easytorch.device import set_device_type
from basicts.data import SampleTimeSeriesForecastingDataset
from basicts.metrics import masked_mae, masked_mape, masked_rmse
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from baselines.STID.arch.stid_arch import STID
from experiments.evaluate_st_ttc import evaluate, prepare_config
from experiments.st_ttc.runner import STTTCRunner


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        self.previous_dir = Path.cwd()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        os.chdir(self.root)
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        set_device_type('cpu')
        folder = self.root / 'datasets' / 'tiny'
        folder.mkdir(parents=True)
        time = np.arange(120, dtype=np.float32)
        data = np.empty((120, 3, 3), dtype=np.float32)
        data[..., 0] = 10 + time[:, None] / 10 + np.arange(3)[None, :]
        data[::13, :, 0] = 0
        data[..., 1] = (time[:, None] % 24) / 24
        data[..., 2] = ((time[:, None] // 24) % 7) / 7
        data.tofile(folder / 'data.dat')
        (folder / 'desc.json').write_text(json.dumps({'shape': list(data.shape)}))
        parameters = dict(num_nodes=3, node_dim=4, input_len=6, input_dim=3,
                          embed_dim=8, output_len=4, num_layer=1, temp_dim_tid=4,
                          temp_dim_diw=4, time_of_day_size=24, day_of_week_size=7,
                          if_T_i_D=True, if_D_i_W=True, if_node=True)
        self.cfg = init_cfg({
            'RUNNER': SimpleTimeSeriesForecastingRunner, 'GPU_NUM': 0,
            'MODEL': {'NAME': 'STID', 'ARCH': STID, 'PARAM': parameters,
                      'FORWARD_FEATURES': [0, 1, 2], 'TARGET_FEATURES': [0]},
            'DATASET': {'NAME': 'tiny', 'TYPE': SampleTimeSeriesForecastingDataset,
                        'PARAM': {'dataset_name': 'tiny', 'train_val_test_ratio': [.5, .25, .25],
                                  'input_len': 6, 'output_len': 4}},
            'SCALER': {'TYPE': ZScoreScaler, 'PARAM': {'dataset_name': 'tiny',
                       'train_ratio': .5, 'norm_each_channel': False, 'rescale': True}},
            'TRAIN': {'LOSS': masked_mae, 'NUM_EPOCHS': 1,
                      'CKPT_SAVE_DIR': str(self.root / 'training')},
            'TEST': {'DATA': {'BATCH_SIZE': 5, 'SHUFFLE': True, 'DROP_LAST': True}},
            'METRICS': {'FUNCS': {'MAE': masked_mae, 'MAPE': masked_mape, 'RMSE': masked_rmse},
                        'TARGET': 'MAE', 'NULL_VAL': 0.0},
            'EVAL': {'HORIZONS': [1, 4], 'USE_GPU': False},
        }, save=False)
        torch.manual_seed(7)
        model = STID(**parameters)
        self.weights = {k: v.clone() for k, v in model.state_dict().items()}
        self.checkpoint = self.root / 'STID.pt'
        torch.save({'epoch': 1, 'model_state_dict': self.weights,
                    'optim_state_dict': {}, 'best_metrics': {}}, self.checkpoint)

    def tearDown(self):
        os.chdir(self.previous_dir)
        torch.set_num_threads(self.threads)
        self.temp.cleanup()

    def runner(self, mode='ttc', batch=5, stride=1):
        cfg = prepare_config(self.cfg, mode, batch, groups=2, learning_rate=.001)
        cfg['DATASET']['PARAM']['sample_stride'] = stride
        runner = STTTCRunner(cfg)
        folder = self.root / f'{mode}_{batch}_{stride}'
        folder.mkdir()
        runner.ckpt_save_dir = str(folder)
        runner.load_model(str(self.checkpoint))
        runner.init_test(cfg)
        runner.model.eval()
        return runner

    def test_offline_matches_basicts_and_preserves_temporal_features(self):
        runner = self.runner('none')
        data = next(iter(runner.test_data_loader))
        original = {k: v.clone() for k, v in data.items()}
        with torch.no_grad():
            normalized = runner.normalized_forward(data)
            result = runner.postprocessing(normalized)
            reference = SimpleTimeSeriesForecastingRunner.forward(
                runner, {k: v.clone() for k, v in data.items()}, train=False)
        torch.testing.assert_close(result['prediction'], reference['prediction'])
        torch.testing.assert_close(result['target'], reference['target'])
        for name in data:
            torch.testing.assert_close(data[name], original[name])

    def test_frozen_backbone_and_batch_invariance(self):
        results = []
        for batch in (1, 5):
            runner = self.runner(batch=batch)
            with torch.no_grad():
                result = runner.test()
            results.append(result['prediction'])
            self.assertEqual(runner.ttc_updates, runner.ttc_samples - 4)
            self.assertEqual(runner.ttc_pending, 4)
            for name, value in runner.model.state_dict().items():
                torch.testing.assert_close(value, self.weights[name], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in runner.model.parameters()))
        torch.testing.assert_close(results[0], results[1], rtol=2e-5, atol=2e-5)

    def test_nonunit_stride_and_restarting_resets_adapter(self):
        runner = self.runner(stride=2)
        with torch.no_grad():
            first = runner.test()['prediction']
        self.assertEqual(runner.ttc_updates, runner.ttc_samples - 2)
        with torch.no_grad():
            second = runner.test()['prediction']
        torch.testing.assert_close(first, second)

    def test_entrypoint_saves_separate_metrics_and_leaves_checkpoint_unchanged(self):
        before = self.checkpoint.read_bytes()
        records = evaluate(self.cfg, self.checkpoint, self.root / 'comparison',
                           groups=2, learning_rate=.001)
        self.assertEqual([r['mode'] for r in records], ['none', 'ttc'])
        self.assertEqual(records[0]['ttc_updates'], 0)
        self.assertGreater(records[1]['ttc_updates'], 0)
        for mode in ['none', 'ttc']:
            folder = self.root / 'comparison' / mode
            self.assertTrue((folder / 'test_metrics.json').is_file())
            self.assertTrue((folder / 'test_results.npz').is_file())
            self.assertTrue((folder / 'evaluation_info.json').is_file())
        self.assertTrue((self.root / 'comparison/ttc/ttc_corrector.pt').is_file())
        self.assertEqual(before, self.checkpoint.read_bytes())
        self.assertTrue(self.cfg['TEST']['DATA']['SHUFFLE'])
        with self.assertRaises(FileExistsError):
            evaluate(self.cfg, self.checkpoint, self.root / 'comparison', groups=2)


if __name__ == '__main__':
    unittest.main()

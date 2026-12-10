"""BasicTS evaluation runner; the frozen backbone and dataset remain unchanged."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SequentialSampler
from tqdm import tqdm

from basicts.runners import SimpleTimeSeriesForecastingRunner
from .core import DelayedOnlineAdapter, SpectralCorrection


class STTTCRunner(SimpleTimeSeriesForecastingRunner):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.ttc_options = dict(cfg['TEST']['ST_TTC'])
        self.ttc_updates = 0
        self.ttc_samples = 0
        self.corrector = None

    @torch.no_grad()
    def normalized_forward(self, data):
        # BasicTS scalers modify tensors in place. Clone to protect loader data.
        data = self.preprocessing({k: v.clone() for k, v in data.items()})
        history = self.to_running_device(data['inputs'])
        target = self.to_running_device(data['target'])
        history_for_model = self.select_input_features(history)
        future_for_model = self.select_input_features(target).clone()
        # Only known covariates may reach the decoder. Never pass future traffic.
        features = self.forward_features or list(range(target.shape[-1]))
        for column, feature in enumerate(features):
            if feature in self.target_features:
                future_for_model[..., column] = 0
        result = self.model(history_data=history_for_model, future_data=future_for_model,
                            batch_seen=None, epoch=None, train=False)
        prediction = result['prediction'] if isinstance(result, dict) else result
        target = self.select_target_features(target)
        if prediction.shape != target.shape:
            raise ValueError(f'Prediction {tuple(prediction.shape)} != target {tuple(target.shape)}')
        return {'prediction': prediction, 'target': target,
                'inputs': self.select_target_features(history)}

    def online_loss(self, prediction, target):
        # SDC operates in normalized space, but loss/missing-value masking use
        # the same scale and node subset as the original BasicTS runner.
        if self.scaler is not None and self.scaler.rescale:
            prediction = self.scaler.inverse_transform(prediction)
            target = self.scaler.inverse_transform(target)
        if self.target_time_series is not None:
            prediction = prediction[:, :, self.target_time_series, :]
            target = target[:, :, self.target_time_series, :]
        return self.metric_forward(self.loss, {'prediction': prediction, 'target': target})

    def test(self, train_epoch=None, save_metrics=False, save_results=False):
        loader = self.test_data_loader
        if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last:
            raise ValueError('ST-TTC requires sequential testing with DROP_LAST=False')
        # These are BasicTS datasets with explicit, chronological sliding windows.
        from basicts.data import TimeSeriesForecastingDataset, SampleTimeSeriesForecastingDataset
        if type(loader.dataset) not in (TimeSeriesForecastingDataset, SampleTimeSeriesForecastingDataset):
            raise TypeError('ST-TTC supports BasicTS TimeSeriesForecastingDataset or '
                            'SampleTimeSeriesForecastingDataset; custom datasets need verified time origins')
        stride = getattr(loader.dataset, 'sample_stride', 1)
        enabled = self.ttc_options['ENABLED']
        outputs = {'prediction': [], 'target': [], 'inputs': []}
        adapter = None
        self.corrector = None
        self.ttc_updates = self.ttc_samples = 0
        states = [p.requires_grad for p in self.model.parameters()]
        self.model.eval()
        self.model.requires_grad_(False)
        try:
            for data in tqdm(loader, desc='ST-TTC' if enabled else 'Offline'):
                normalized = self.normalized_forward(data)
                base = normalized['prediction']
                if enabled:
                    if adapter is None:
                        self.corrector = SpectralCorrection(
                            horizon=base.shape[1], num_nodes=base.shape[2],
                            num_channels=base.shape[3], groups=self.ttc_options['GROUPS'],
                        ).to(device=base.device, dtype=base.dtype)
                        adapter = DelayedOnlineAdapter(
                            self.corrector, self.online_loss,
                            learning_rate=self.ttc_options['LEARNING_RATE'], sample_stride=stride)
                    # Backbone inference is batched; correction and label release
                    # remain chronological and independent of batch boundaries.
                    normalized['prediction'] = torch.cat([
                        adapter.step(base[i:i+1], normalized['target'][i:i+1])
                        for i in range(base.shape[0])
                    ], dim=0)
                with torch.no_grad():
                    result = super().postprocessing(normalized)
                    loss = self.metric_forward(self.loss, result)
                    self.update_epoch_meter('test/loss', loss.item())
                for name in outputs:
                    tensor = result[name].detach()
                    outputs[name].append(tensor if self.if_evaluate_on_gpu else tensor.cpu())
                self.ttc_samples += base.shape[0]
            if not self.ttc_samples:
                raise ValueError('Test dataset contains no forecast windows')
            self.ttc_updates = adapter.updates if adapter is not None else 0
            self.ttc_pending = adapter.pending_count if adapter is not None else 0
            returns_all = {name: torch.cat(chunks, dim=0) for name, chunks in outputs.items()}
            with torch.no_grad():
                metrics = self.compute_evaluation_metrics(returns_all)
            folder = Path(self.ckpt_save_dir)
            if save_results:
                np.savez(folder / 'test_results.npz',
                         **{k: v.cpu().numpy() for k, v in returns_all.items()})
            if save_metrics:
                (folder / 'test_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
            if self.corrector is not None:
                torch.save({'corrector_state_dict': self.corrector.state_dict(),
                            'options': self.ttc_options, 'samples': self.ttc_samples,
                            'updates': self.ttc_updates, 'pending': self.ttc_pending},
                           folder / 'ttc_corrector.pt')
            self.logger.info('ST-TTC: %s samples, %s updates, %s immature windows left unused',
                             self.ttc_samples, self.ttc_updates, self.ttc_pending)
            return returns_all
        finally:
            for parameter, requires_grad in zip(self.model.parameters(), states):
                parameter.requires_grad_(requires_grad)

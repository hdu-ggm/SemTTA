"""Export frozen STID train/valid/test predictions for residual-bank evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def global_starts(dataset, stride):
    total = dataset.description['shape'][0]
    valid = int(total*dataset.train_val_test_ratio[1])
    test = int(total*dataset.train_val_test_ratio[2])
    train = total-valid-test
    offset = {'train': 0, 'valid': train, 'test': train+valid}[dataset.mode]
    if dataset.overlap and dataset.mode != 'train':
        offset -= dataset.input_len-1
    return offset+np.arange(len(dataset), dtype=np.int64)*stride


def export_predictions(cfg, checkpoint, output_dir, base_datetime, dataset=None,
                       device='cuda:0', batch_size=64, config_path=None, expected_source_dataset=None):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    params = dict(cfg['DATASET']['PARAM'])
    source_dataset = params['dataset_name']
    assert expected_source_dataset is None or source_dataset == expected_source_dataset, (
        f'Expected source config for {expected_source_dataset}, got {source_dataset}; '
        'use the config that trained the checkpoint, not the target-stage config.')
    if dataset is not None:
        params['dataset_name'] = dataset
    target_dataset = params['dataset_name']
    input_len, horizon = params['input_len'], params['output_len']
    assert input_len == 12 and horizon == 12
    assert cfg['MODEL']['ARCH'].__name__ == 'STID'
    assert cfg['MODEL']['TARGET_FEATURES'] == [0]
    assert cfg['SCALER']['PARAM']['dataset_name'] == source_dataset
    assert batch_size > 0
    checkpoint, output = Path(checkpoint).resolve(), Path(output_dir).resolve()
    checkpoint_info = fingerprint(checkpoint)
    data_directory = Path('datasets')/target_dataset
    description = json.loads((data_directory/'desc.json').read_text())
    assert description['shape'][1] == cfg['MODEL']['PARAM']['num_nodes']
    scaler = cfg['SCALER']['TYPE'](**cfg['SCALER']['PARAM'])
    model = cfg['MODEL']['ARCH'](**cfg['MODEL']['PARAM']).to(device)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    del saved
    model.eval().requires_grad_(False)
    before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    output.mkdir(parents=True, exist_ok=False)
    null_val = cfg['METRICS']['NULL_VAL']
    manifest = dict(format_version='stid-residual-predictions-v1', complete=False,
        architecture='STID', parameters_frozen=True, dropout_enabled=False,
        checkpoint=checkpoint_info, config=fingerprint(config_path) if config_path else None,
        source_dataset=source_dataset, target_dataset=target_dataset,
        dataset_data=fingerprint(data_directory/'data.dat'),
        dataset_description=fingerprint(data_directory/'desc.json'),
        shape=description['shape'], input_len=input_len, output_len=horizon,
        base_datetime=str(base_datetime), frequency_minutes=description['frequency (minutes)'],
        null_val=None if np.isnan(null_val) else float(null_val),
        forward_features=list(cfg['MODEL']['FORWARD_FEATURES']), target_feature=0,
        model_parameters=dict(cfg['MODEL']['PARAM']),
        normalization=dict(dataset=cfg['SCALER']['PARAM']['dataset_name'],
            mean=scaler.mean.tolist(), std=scaler.std.tolist(),
            source_data=fingerprint(Path('datasets')/source_dataset/'data.dat')),
        prediction_units='original traffic-flow units', clamped=False,
        train_residuals_in_sample=source_dataset == target_dataset, splits={})
    write_json(output/'manifest.json', manifest)
    for split in ['train', 'valid', 'test']:
        windows = cfg['DATASET']['TYPE'](mode=split, **params)
        starts = global_starts(windows, params.get('sample_stride', 1))
        assert len(starts) and starts[0] >= 0 and starts[-1]+input_len+horizon <= description['shape'][0]
        loader = DataLoader(windows, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
        chunks = []
        with torch.inference_mode():
            for batch in tqdm(loader, desc=f'Frozen STID {split}'):
                history = scaler.transform(batch['inputs'].to(device).clone())
                history = history[..., cfg['MODEL']['FORWARD_FEATURES']]
                prediction = model(history_data=history, future_data=None, batch_seen=None, epoch=None, train=False)
                prediction = scaler.inverse_transform(prediction)[..., 0].cpu().numpy()
                assert prediction.shape[1:] == (horizon, description['shape'][1])
                assert np.isfinite(prediction).all()
                chunks.append(prediction)
        predictions = np.concatenate(chunks)
        assert len(predictions) == len(starts)
        path = output/f'{split}.npz'
        np.savez_compressed(path, prediction=predictions, start_index=starts,
                            node_ids=np.arange(description['shape'][1], dtype=np.int64))
        manifest['splits'][split] = dict(file=fingerprint(path), origins=len(starts),
            sensor_windows=len(starts)*description['shape'][1], overlap=windows.overlap,
            sample_stride=params.get('sample_stride', 1))
        del windows, loader, chunks, predictions
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value.detach().cpu(), before[name], rtol=0, atol=0)
    assert fingerprint(checkpoint) == checkpoint_info
    manifest['complete'] = True
    write_json(output/'manifest.json', manifest)
    print(f'Saved frozen STID predictions: {output}', flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--cfg', default='baselines/STID/SD.py')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset', help='Optional target dataset; normalization stays tied to the source config.')
    parser.add_argument('--expected_source_dataset', help='Require this source dataset in the training config without changing it.')
    parser.add_argument('--base_datetime', required=True, help='Timestamp of raw row 0; use the same calendar as the LLM experiment.')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=64)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    from easytorch.config import init_cfg
    import torch
    torch.set_num_threads(4)
    cfg = init_cfg(args.cfg, save=False)
    return export_predictions(cfg, args.checkpoint, args.output_dir, args.base_datetime,
        dataset=args.dataset, device=args.device, batch_size=args.batch_size, config_path=args.cfg,
        expected_source_dataset=args.expected_source_dataset)


if __name__ == '__main__':
    main()

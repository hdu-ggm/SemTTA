r"""Evaluate a BasicTS checkpoint offline and/or with ST-TTC.

Example from the repository root:
    python experiments/evaluate_st_ttc.py -c baselines/STID/SD.py \
        -ckpt checkpoints/.../STID_best_val_MAE.pt --gpus 0 --mode both

Use the original training config and datasets/<name>/{data.dat,desc.json}.
--help works without importing the training dependencies.
"""
import argparse
import copy
import csv
from datetime import datetime
import gc
import json
import logging
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-c', '-cfg', '--config', required=True)
    parser.add_argument('-ckpt', '--checkpoint', required=True)
    parser.add_argument('--mode', choices=('none', 'ttc', 'both'), default='both')
    parser.add_argument('-g', '--gpus', default='0')
    parser.add_argument('-d', '--device-type', '--device_type', choices=('cpu', 'gpu'))
    parser.add_argument('-b', '--batch-size', '--batch_size', type=int)
    parser.add_argument('--groups', type=int, default=4, help='Contiguous frequency groups')
    parser.add_argument('--ttc-lr', type=float, default=1e-4)
    parser.add_argument('-o', '--output-dir', help='New or empty output directory')
    parser.add_argument('--no-save-results', action='store_true')
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.groups < 1 or not math.isfinite(args.ttc_lr) or args.ttc_lr <= 0:
        parser.error('--groups and --ttc-lr must be positive and finite')
    return args


def prepare_config(base_cfg, mode, batch_size=None, groups=4, learning_rate=1e-4):
    if mode not in ('none', 'ttc'):
        raise ValueError(f'Invalid mode: {mode}')
    cfg = copy.deepcopy(base_cfg)
    data = cfg['TEST']['DATA']
    if batch_size is not None:
        data['BATCH_SIZE'] = batch_size
    if data['BATCH_SIZE'] < 1:
        raise ValueError('TEST.DATA.BATCH_SIZE must be positive')
    data['SHUFFLE'] = False
    data['DROP_LAST'] = False
    # One process and a sequential sampler preserve stream order.
    data['NUM_WORKERS'] = 0
    horizon = cfg['DATASET']['PARAM']['output_len']
    if not isinstance(groups, int) or not 1 <= groups <= horizon // 2 + 1:
        raise ValueError(f'groups must be in [1, {horizon // 2 + 1}] for horizon={horizon}')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be positive and finite')
    stride = cfg['DATASET']['PARAM'].get('sample_stride', 1)
    if not isinstance(stride, int) or stride < 1:
        raise ValueError('sample_stride must be a positive integer')
    if not cfg['MODEL'].get('TARGET_FEATURES'):
        raise ValueError('MODEL.TARGET_FEATURES must explicitly identify forecast channels')
    cfg['TEST']['ST_TTC'] = {'ENABLED': mode == 'ttc', 'GROUPS': groups,
                             'LEARNING_RATE': learning_rate}
    cfg['TRAIN']['COMPILE_MODEL'] = False
    return cfg


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
                         + '\n', encoding='utf-8')


def run_mode(base_cfg, checkpoint, mode_dir, mode, batch_size=None,
             groups=4, learning_rate=1e-4, save_results=True):
    import torch
    from basicts.runners import SimpleTimeSeriesForecastingRunner
    from experiments.st_ttc.runner import STTTCRunner

    if base_cfg['RUNNER'] is not SimpleTimeSeriesForecastingRunner:
        raise TypeError('Use a config with SimpleTimeSeriesForecastingRunner (e.g. STID). '
                        'Custom runners require their own forward/data adapter.')
    cfg = prepare_config(base_cfg, mode, batch_size, groups, learning_rate)
    cfg['RUNNER'] = STTTCRunner
    mode_dir = Path(mode_dir).resolve()
    mode_dir.mkdir(parents=True, exist_ok=False)
    # Direct BasicTS initialization into the new experiment folder as well.
    cfg['TRAIN']['CKPT_SAVE_DIR'] = str(mode_dir)
    cfg['MD5'] = ''
    runner = None
    try:
        runner = STTTCRunner(cfg)
        runner.ckpt_save_dir = str(mode_dir)
        runner.init_logger(logger_name=f'st-ttc-{mode}-{mode_dir.parent.name}',
                           log_file_name='evaluation_log')
        if runner.need_setup_graph:
            runner.setup_graph(cfg=cfg, train=False)
            runner.need_setup_graph = False
        # Standard BasicTS checkpoint loading, strict model compatibility.
        runner.load_model(ckpt_path=str(checkpoint), strict=True)
        device = next(runner.model.parameters()).device
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        runner.test_pipeline(cfg=cfg, save_metrics=True, save_results=save_results)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        record = {
            'mode': mode, 'checkpoint': str(checkpoint), 'output_dir': str(mode_dir),
            'dataset': cfg['DATASET']['NAME'], 'model': cfg['MODEL']['NAME'],
            'model_parameters': dict(cfg['MODEL']['PARAM']),
            'batch_size': cfg['TEST']['DATA']['BATCH_SIZE'],
            'sample_stride': cfg['DATASET']['PARAM'].get('sample_stride', 1),
            'delay_time_steps': cfg['DATASET']['PARAM']['output_len'],
            'ttc': dict(cfg['TEST']['ST_TTC']), 'ttc_updates': runner.ttc_updates,
            'samples': runner.ttc_samples, 'pending_windows': runner.ttc_pending,
            'online_parameters': (sum(p.numel() for p in runner.corrector.parameters())
                                  if runner.corrector is not None else 0),
            'test_seconds': time.perf_counter() - start,
            'metrics': json.loads((mode_dir / 'test_metrics.json').read_text(encoding='utf-8')),
        }
        write_json(mode_dir / 'evaluation_info.json', record)
        return record
    finally:
        if runner is not None:
            # EasyTorch loggers outlive the runner; release only this run's files.
            for handler in list(runner.logger.handlers):
                if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).is_relative_to(mode_dir):
                    runner.logger.removeHandler(handler)
                    handler.close()
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate(base_cfg, checkpoint, output_dir, mode='both', batch_size=None,
             groups=4, learning_rate=1e-4, save_results=True):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    if mode not in ('none', 'ttc', 'both'):
        raise ValueError(f'Invalid mode: {mode}')
    prepare_config(base_cfg, 'ttc', batch_size, groups, learning_rate)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output_dir}')
    records = []
    for selected in (('none', 'ttc') if mode == 'both' else (mode,)):
        record = run_mode(base_cfg, checkpoint, output_dir / selected, selected,
                          batch_size, groups, learning_rate, save_results)
        records.append(record)
        # Retain completed modes even if a later evaluation fails.
        write_json(output_dir / 'summary.json', {'evaluations': records})
        rows = [{**{k: r[k] for k in ('mode', 'samples', 'ttc_updates', 'test_seconds')},
                 **r['metrics']['overall']} for r in records]
        with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'{selected}: {record["metrics"]["overall"]}; updates={record["ttc_updates"]}', flush=True)
    print(f'Results: {output_dir / "summary.csv"}')
    return records


def main(argv=None):
    args = parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    from easytorch.config import init_cfg
    from easytorch.device import set_device_type
    from easytorch.utils import set_visible_devices
    config_path = args.config
    while config_path.startswith(('./', '.\\')):
        config_path = config_path[2:]
    cfg = init_cfg(config_path, save=False)
    device_type = args.device_type or ('cpu' if args.gpus == '' else 'gpu')
    set_device_type(device_type)
    if device_type == 'gpu':
        if not args.gpus or ',' in args.gpus:
            raise ValueError('Select exactly one GPU for sequential online evaluation')
        set_visible_devices(args.gpus)
    cfg['GPU_NUM'] = 0 if device_type == 'cpu' else 1
    output_dir = args.output_dir or (
        checkpoint.parent / 'st_ttc' / datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    evaluate(cfg, checkpoint, output_dir, args.mode, args.batch_size,
             args.groups, args.ttc_lr, not args.no_save_results)


if __name__ == '__main__':
    main()

r"""Evaluate one offline SemTTA or STID checkpoint under four adaptation modes.

Example (paths are relative to the repository root):
    python experiments/evaluate_tta.py -c baselines/SemTTA/SD.py \
        -ckpt checkpoints/.../SemDSTN_best_val_MAE.pt --gpus 0

CPU: --gpus '' or --device-type cpu. --help needs no training dependencies.
"""
import argparse
import copy
import csv
from datetime import datetime
import gc
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
MODES = ('none', 'temporal','spatial','joint')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-c', '--cfg', '-cfg', '--config', dest='config', required=True,
                        help='Dataset config, e.g. baselines/SemTTA/SD.py or baselines/STID/SD_TTT.py')
    parser.add_argument('-ckpt', '--checkpoint', required=True,
                        help='Exact offline checkpoint; no automatic checkpoint fallback')
    parser.add_argument('-g', '--gpus', default='0', help='Visible GPU IDs; empty string selects CPU')
    parser.add_argument('-d', '--device-type', '--device_type', choices=('cpu', 'gpu'),
                        help='Default: CPU when --gpus is empty, otherwise GPU')
    parser.add_argument('-b', '--batch-size', '--batch_size', type=int,
                        help='Same batch size for all modes; defaults to the dataset config')
    parser.add_argument('-o', '--output-dir',
                        help='New or empty output folder; default is a timestamped folder beside the checkpoint')
    parser.add_argument('--no-save-results', action='store_true',
                        help='Save metrics/logs only, omitting large prediction/target arrays')
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error('--batch-size must be positive')
    return args


def prepare_config(base_cfg, mode, batch_size=None):
    """Copy the full config, changing only the online evaluation controls."""
    if mode not in MODES:
        raise ValueError(f'Unknown evaluation mode: {mode}')
    cfg = copy.deepcopy(base_cfg)
    test = cfg['TEST']
    ttt = test.setdefault('TTT', {})
    ttt['ENABLED'] = mode != 'none'
    ttt['MODE'] = mode if mode != 'none' else 'joint'
    data = test['DATA']
    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        data['BATCH_SIZE'] = batch_size
    if data['BATCH_SIZE'] <= 0:
        raise ValueError('TEST.DATA.BATCH_SIZE must be positive')
    data['SHUFFLE'] = False
    data['DROP_LAST'] = False
    return cfg


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
                          + '\n', encoding='utf-8')


def resolve_runner(base_cfg):
    """Select the embedding adapter for a supported forecasting architecture."""
    model = base_cfg.get('MODEL', {})
    name = getattr(model.get('ARCH'), '__name__', model.get('NAME'))
    supported = {
        'SemTTA': ('baselines.SemTTA.runner', 'SemDSTNTTTRunner'),
        'STID': ('baselines.STID.runner', 'STIDTTTRunner'),
    }
    if name not in supported:
        raise ValueError(f'Four-mode TTA evaluation supports SemTTA and STID; got {name!r}.')
    module, runner_name = supported[name]
    return getattr(import_module(module), runner_name)


def run_mode(base_cfg, checkpoint, mode_dir, mode, batch_size=None,
             save_results=True, runner_class=None):
    """Construct a fresh runner and load the explicit checkpoint for this mode."""
    import torch
    if runner_class is None:
        runner_class = resolve_runner(base_cfg)

    cfg = prepare_config(base_cfg, mode, batch_size)
    # Select the TTT runner even if the original config used the ordinary one.
    cfg['RUNNER'] = runner_class
    mode_dir = Path(mode_dir).resolve()
    mode_dir.mkdir(parents=True, exist_ok=False)
    runner = None
    try:
        runner = runner_class(cfg)
        # Runner initialization resolves the original training checkpoint folder.
        # Redirect ALL evaluation logs and saved outputs before evaluating.
        runner.ckpt_save_dir = str(mode_dir)
        runner.init_logger(logger_name=f'tta-evaluation-{mode}-{mode_dir.parent.name}',
                           log_file_name='evaluation_log')
        runner.logger.info('Evaluation mode: %s; checkpoint: %s', mode, checkpoint)
        if runner.need_setup_graph:
            runner.setup_graph(cfg=cfg, train=False)
        runner.load_model(ckpt_path=str(checkpoint), strict=True)

        names = runner_class.ttt_parameter_names(mode) if mode != 'none' else ()
        model = runner.model.module if isinstance(
            runner.model, torch.nn.parallel.DistributedDataParallel) else runner.model
        online_parameters = sum(getattr(model, name).numel() for name in names)
        device = next(runner.model.parameters()).device
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        runner.test_pipeline(cfg=cfg, save_metrics=True, save_results=save_results)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        metrics = json.loads((mode_dir / 'test_metrics.json').read_text(encoding='utf-8'))
        record = {
            'mode': mode,
            'checkpoint': str(checkpoint),
            'output_dir': str(mode_dir),
            'batch_size': cfg['TEST']['DATA']['BATCH_SIZE'],
            'ttt': dict(cfg['TEST']['TTT']),
            'online_parameters': online_parameters,
            'ttt_updates': int(getattr(runner, 'ttt_updates', 0)) if mode != 'none' else 0,
            # Wall time includes loader initialization, metrics and result saving.
            'test_seconds': seconds,
            'metrics': metrics,
        }
        write_json(mode_dir / 'evaluation_info.json', record)
        return record
    finally:
        # Keep GPU allocations and data loaders from accumulating across modes.
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def write_summary(output_dir, records):
    """Use actual overall metrics, never the unweighted batch-average test loss."""
    output_dir = Path(output_dir)
    write_json(output_dir / 'summary.json', {'evaluations': records})
    rows = []
    for record in records:
        row = {key: record[key] for key in
               ('mode', 'batch_size', 'online_parameters', 'ttt_updates', 'test_seconds')}
        for scope, metrics in record['metrics'].items():
            for metric, value in metrics.items():
                key = metric if scope == 'overall' else f'{scope}/{metric}'
                row[key] = value
        rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output_dir / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_modes(base_cfg, checkpoint, output_dir, batch_size=None,
                   save_results=True, runner_class=None):
    """Run all modes independently and retain partial results if a later run fails."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    # Validate controls and architecture before creating output folders.
    prepare_config(base_cfg, 'none', batch_size)
    if runner_class is None:
        runner_class = resolve_runner(base_cfg)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f'Output folder is not empty; choose a new folder: {output_dir}')
    records = []
    for mode in MODES:
        print(f'\nEvaluating {mode}: {checkpoint}', flush=True)
        record = run_mode(base_cfg, checkpoint, output_dir / mode, mode,
                          batch_size, save_results, runner_class)
        records.append(record)
        write_summary(output_dir, records)
        overall = record['metrics'].get('overall', {})
        print(f'{mode}: {overall}; updates={record["ttt_updates"]}; '
              f'time={record["test_seconds"]:.2f}s', flush=True)
    print(f'\nComparison saved to: {output_dir / "summary.csv"}', flush=True)
    return records


def main(argv=None):
    args = parse_args(argv)
    # Match the standard experiments/train.py relative-path convention.
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    from easytorch.config import init_cfg
    from easytorch.device import set_device_type
    from easytorch.utils import set_visible_devices

    cfg_path = args.config
    while cfg_path.startswith(('./', '.\\')):
        cfg_path = cfg_path[2:]
    cfg = init_cfg(cfg_path, save=False)
    device_type = args.device_type or ('cpu' if args.gpus == '' else 'gpu')
    set_device_type(device_type)
    if device_type == 'gpu':
        set_visible_devices(args.gpus)
    cfg['GPU_NUM'] = 0 if device_type == 'cpu' else 1
    output_dir = args.output_dir or (
        checkpoint.parent / 'tta_comparison' / datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    evaluate_modes(cfg, checkpoint, output_dir, args.batch_size, not args.no_save_results)


if __name__ == '__main__':
    main()

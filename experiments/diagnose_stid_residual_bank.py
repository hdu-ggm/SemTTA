"""Compare fixed and causally expanding residual banks on saved STID predictions."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.STID import residual_bank as bank
from experiments.export_stid_residual_predictions import fingerprint, write_json


def load_split(directory, split, manifest):
    path = directory/f'{split}.npz'
    assert fingerprint(path) == manifest['splits'][split]['file']
    with np.load(path, allow_pickle=False) as saved:
        prediction, starts, nodes = saved['prediction'], saved['start_index'], saved['node_ids']
    assert prediction.shape == (len(starts), manifest['output_len'], len(nodes))
    assert len(starts) == manifest['splits'][split]['origins']
    assert len(np.unique(starts)) == len(starts) and np.all(np.diff(starts) > 0)
    assert np.array_equal(nodes, np.arange(manifest['shape'][1]))
    assert np.isfinite(prediction).all()
    frame = pd.DataFrame(dict(sample_id=np.repeat([f'{split}_{s}' for s in starts], len(nodes)),
        start_index=np.repeat(starts, len(nodes)), node_id=np.tile(nodes, len(starts))))
    return frame, prediction.transpose(0, 2, 1).reshape(-1, manifest['output_len']).astype(np.float64)


def read_features(raw, frame, dataset):
    histories = raw[frame.start_index.to_numpy()[:, None]+np.arange(dataset['input_len']),
                    frame.node_id.to_numpy()[:, None], 0]
    return bank.extract_features(histories, frame.start_index.to_numpy()+dataset['input_len'],
        dataset['base_datetime'], dataset['frequency_minutes'], dataset['null_val'])


def read_targets(raw, frame, dataset, observed_through=None):
    origins = frame.start_index.to_numpy()+dataset['input_len']
    if observed_through is not None:
        assert np.all(origins+dataset['output_len']-1 <= observed_through)
    return raw[origins[:, None]+np.arange(dataset['output_len']),
               frame.node_id.to_numpy()[:, None], 0].astype(np.float64)


def metrics(prediction, truth, mask):
    error = prediction[mask]-truth[mask]
    absolute = np.abs(error)
    percentage = np.abs(truth[mask]) > 1e-5
    return dict(MAE=float(absolute.mean()), RMSE=float(np.sqrt(np.mean(error**2))),
        MAPE=float(np.mean(absolute[percentage]/np.abs(truth[mask][percentage]))*100), count=int(mask.sum()))


def run_diagnostic(predictions, output_dir, *, metric_functions, k=16,
                   prediction_distance_weight=0.0, save_predictions=False, progress=True):
    assert k > 0 and np.isfinite(prediction_distance_weight) and prediction_distance_weight >= 0
    directory, output = Path(predictions).resolve(), Path(output_dir).resolve()
    manifest = json.loads((directory/'manifest.json').read_text())
    assert manifest['complete'] and manifest['parameters_frozen'] and not manifest['dropout_enabled']
    assert manifest['architecture'] == 'STID' and manifest['input_len'] == manifest['output_len'] == 12
    data_file = Path(manifest['dataset_data']['path'])
    assert fingerprint(data_file) == manifest['dataset_data']
    assert fingerprint(manifest['dataset_description']['path']) == manifest['dataset_description']
    raw = np.memmap(data_file, dtype='float32', mode='r', shape=tuple(manifest['shape']))
    dataset = {key: manifest[key] for key in ['input_len', 'output_len', 'base_datetime', 'frequency_minutes', 'null_val']}
    frame, first = load_split(directory, 'test', manifest)
    origins = frame.start_index.to_numpy()+dataset['input_len']
    t0 = int(origins.min())-1
    feature_parts, first_parts, target_parts, node_parts, origin_parts = [], [], [], [], []
    sources = {}
    for split in ['train', 'valid']:
        part_frame, part_first = load_split(directory, split, manifest)
        part_origins = part_frame.start_index.to_numpy()+dataset['input_len']
        mature = part_origins+dataset['output_len']-1 <= t0
        part_frame = part_frame.loc[mature]
        feature_parts.append(read_features(raw, part_frame, dataset))
        first_parts.append(part_first[mature])
        target_parts.append(read_targets(raw, part_frame, dataset, t0))
        node_parts.append(part_frame.node_id.to_numpy())
        origin_parts.append(part_origins[mature])
        sources[split] = dict(candidate_windows=len(mature), mature_windows=int(mature.sum()),
            purged_immature_windows=int((~mature).sum()), file=manifest['splits'][split]['file'])
    initial = bank.build_bank(np.concatenate(node_parts), np.concatenate(origin_parts),
        np.concatenate(feature_parts), np.concatenate(first_parts), np.concatenate(target_parts), dataset['null_val'])
    del feature_parts, first_parts, target_parts
    assert pd.MultiIndex.from_arrays([initial.node_ids, initial.forecast_indices]).is_unique
    assert len(initial.node_ids) and (initial.forecast_indices+dataset['output_len']-1).max() <= t0
    output.mkdir(parents=True, exist_ok=False)
    print(f'Initial bank: {len(initial.node_ids)} usable sensor windows; test: {len(frame)}', flush=True)
    result = bank.replay(initial, frame.node_id.to_numpy(), origins, first,
        lambda rows: read_features(raw, frame.iloc[rows], dataset),
        lambda rows, as_of: read_targets(raw, frame.iloc[rows], dataset, as_of), dataset,
        k=k, null_val=dataset['null_val'], progress=progress, prediction_distance_weight=prediction_distance_weight)

    # No complete test targets or masks are read until all replay predictions are frozen.
    truth = read_targets(raw, frame, dataset)
    raw._mmap.close()
    mask = bank.valid_prediction_mask(first, truth, dataset['null_val'])
    counts, valid = mask.sum(1), mask.any(1)
    assert counts.sum() > 0
    methods = dict(round1=first, **result['predictions'])
    per_sample = frame.copy()
    per_sample['forecast_start_index'], per_sample['valid_steps'] = origins, counts
    base = pd.Timestamp(dataset['base_datetime'])
    per_sample['forecast_time'] = (base+pd.to_timedelta(origins*dataset['frequency_minutes'], unit='min')).astype(str)
    overall, horizons = {}, {}
    import torch
    for name, prediction in methods.items():
        assert np.isfinite(prediction).all()
        np.testing.assert_array_equal(mask, bank.valid_prediction_mask(prediction, truth, dataset['null_val']))
        overall[name] = metrics(prediction, truth, mask)
        error = np.where(mask, np.abs(prediction-truth), 0).sum(1)
        per_sample[name+'_mae'] = np.divide(error, counts, out=np.full(len(counts), np.nan), where=valid)
        horizons[name] = [metrics(prediction[:, h], truth[:, h], mask[:, h]) for h in range(dataset['output_len'])]
        for metric_name, function in metric_functions.items():
            official = float(function(torch.from_numpy(prediction).float(), torch.from_numpy(truth).float(),
                null_val=np.nan if dataset['null_val'] is None else dataset['null_val']))
            if metric_name == 'MAPE':
                official *= 100
            np.testing.assert_allclose(overall[name][metric_name], official, rtol=1e-6, atol=1e-6)
    retrieval, coverage = {}, {}
    for name, neighbor_count in result['neighbors'].items():
        per_sample[name+'_neighbors'] = neighbor_count
        per_sample[name+'_prediction_scale'] = result['prediction_scales'][name]
        retrieval[name] = dict(coverage_valid_windows=float((neighbor_count[valid] > 0).mean()),
            valid_values_without_history=int(((neighbor_count == 0)[:, None] & mask).sum()),
            empty_horizon_corrections=int(result['empty_steps'][name].sum()))
    for name, routes in result['routes'].items():
        coverage[name] = {}
        for route, label in enumerate(bank.LOOKUP_ROUTES):
            values = ((routes == route) & mask).sum(1)
            per_sample[name+'_'+label+'_valid_values'] = values
            coverage[name][label] = dict(count=int(values.sum()), percent=100*float(values.sum())/counts.sum())
    timeline = result['timeline']
    for column, time_column in [('forecast_start_index', 'forecast_time'),
            ('observed_through_index', 'observed_through'), ('latest_bank_target_index', 'latest_bank_target_time')]:
        timeline[time_column] = (base+pd.to_timedelta(timeline[column]*dataset['frequency_minutes'], unit='min')).astype(str)
    assert (timeline.latest_bank_target_index <= timeline.observed_through_index).all()
    fixed = {'online_retrieval': 'fixed_retrieval', 'online_simple_bias': 'fixed_simple_bias'}
    table = pd.DataFrame([dict(method=name, **values,
        mae_gain_vs_round1=overall['round1']['MAE']-values['MAE'],
        mae_gain_vs_fixed=overall[fixed[name]]['MAE']-values['MAE'] if name in fixed else None)
        for name, values in overall.items()])
    summary = dict(format_version='stid-delayed-label-residual-bank-v1', architecture='STID',
        source_dataset=manifest['source_dataset'], target_dataset=manifest['target_dataset'],
        protocol='train+valid initial bank; full test prequential replay with whole-window delayed labels',
        training_performed=False, model_inference_performed=False, test_labels_used_online=True,
        label_feedback_policy='At first target T, admit only earlier origins tau <= T-L; last observation is T-1',
        residual_policy='arrived target - ORIGINAL uncalibrated cached STID prediction',
        postprocessing='raw-unit prediction + correction; no additional clamp', MAPE_unit='percent',
        k=k, retrieval_features=bank.FEATURES, prediction_distance_weight=prediction_distance_weight,
        retrieval_distance='six-feature z-score Euclidean + lambda * aligned first-prediction MAE / per-sensor population std',
        prediction_scale_policy='fixed: initial bank; online: admitted mature windows only; zero std: original distance',
        normalization=dict(policy='frozen initial usable-bank global feature z-score',
            mean=initial.mean.tolist(), scale=initial.scale.tolist()),
        initial_bank=dict(usable_windows=len(initial.node_ids), valid_residual_values=int(initial.masks.sum()),
            latest_target_index=int((initial.forecast_indices+dataset['output_len']-1).max()), sources=sources,
            train_residuals_in_sample=manifest['train_residuals_in_sample']),
        final_bank=dict(usable_windows=int(timeline.online_bank_windows.iloc[-1]),
            admitted_test_windows=int(timeline.cumulative_admitted_windows.iloc[-1]),
            pending_test_windows=result['pending_windows']),
        cohort=dict(evaluation_samples=len(frame), valid_samples=int(valid.sum()), skipped_no_valid_steps=int((~valid).sum()),
            valid_values=int(counts.sum()), forecast_origins=len(timeline),
            first_forecast_time=per_sample.forecast_time.iloc[0], last_forecast_time=per_sample.forecast_time.iloc[-1]),
        methods=overall, horizons=horizons, retrieval=retrieval, lookup_coverage_valid_values=coverage,
        acceptance=dict(all_bank_labels_arrived_before_prediction=True, same_valid_masks=True,
            official_metrics_match=True, complete_test_truth_read_after_replay=True,
            same_snapshot_for_all_sensors_at_origin=True, feature_scaler_frozen=True),
        provenance=dict(prediction_manifest=fingerprint(directory/'manifest.json'),
            checkpoint=manifest['checkpoint'], data=manifest['dataset_data'],
            predictor_normalization=manifest['normalization'], implementation=fingerprint(__file__),
            residual_core=fingerprint(Path(bank.__file__))))
    per_sample.to_csv(output/'per_sample.csv', index=False, float_format='%.12g')
    timeline.to_csv(output/'bank_timeline.csv', index=False)
    table.to_csv(output/'comparison.csv', index=False, float_format='%.12g')
    if save_predictions:
        np.savez_compressed(output/'calibrated_predictions.npz',
            sample_id=frame.sample_id.to_numpy(dtype=str), start_index=frame.start_index.to_numpy(),
            node_id=frame.node_id.to_numpy(), forecast_start_index=origins, target=truth, valid_mask=mask, **methods)
    write_json(output/'summary.json', summary)
    print(table.to_string(index=False), flush=True)
    print(f'Saved {output}', flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--k', type=int, default=16)
    parser.add_argument('--prediction_distance_weight', type=float, default=0.0)
    parser.add_argument('--save_predictions', action='store_true')
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    from basicts.metrics import masked_mae, masked_mape, masked_rmse
    return run_diagnostic(**vars(args), metric_functions=dict(MAE=masked_mae, RMSE=masked_rmse, MAPE=masked_mape))


if __name__ == '__main__':
    main()

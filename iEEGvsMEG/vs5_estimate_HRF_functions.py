"""Summarize saved HRF lag fits for plotting in vs5_HRF_evaluation.ipynb.

No HRF refitting or plotting is performed. Output is a compressed NumPy archive
containing trajectories, ROI-averaged voxelwise RMSE, provenance, and epoch audit.

Example (from the project root):
    python iEEGvsMEG/vs5_vs5_estimate_HRF_functions.py \
        --subjects 0001 0002 --output /path/to/lag_summary.npz
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_FOLDERS = {-1.0: 'lag_minus_1s', 0.0: 'lag_0s', 1.0: 'lag_plus_1s'}

def lag_epoch_statistics(values, times, onsets, offsets):
    """Mean aligned trajectory and mean square over individual complete epochs."""
    samples = np.asarray(onsets, dtype=float)[:, None] + offsets
    retained = (samples[:, 0] >= times[0]) & (samples[:, -1] <= times[-1])
    samples = samples[retained]
    if not len(samples):
        raise ValueError('No complete epochs: shorten LAG_EPOCH_SECONDS or check event timing.')
    right = np.searchsorted(times, samples, side='right').clip(1, len(times)-1)
    left = right - 1
    fraction = (samples-times[left]) / (times[right]-times[left])
    epochs = values[left]*(1-fraction[..., None]) + values[right]*fraction[..., None]
    return epochs.mean(axis=0), np.mean(epochs**2, axis=(0, 1)), retained


def analyze_lags(lag_root, subjects, lag_folders=None,
                 epoch_seconds=None, feature_chunk=64, cache_overrides=None, min_signal_rms=1e-8):
    """Read saved fits and return aligned curves, ROI RMSE, and provenance.

    All selected participants/lags use common atlas-labeled voxels and original
    onsets. Trajectories and heatmap summaries are computed for every bilateral ROI.
    RMSE and residual/denoised RMS ratios are computed per voxel over epochs/time,
    then averaged within each ROI. Normalization uses a fixed first-lag denominator.
    Voxels with denoised RMS <= min_signal_rms are excluded only from NRMSE;
    their counts are saved. An ROI with no valid voxels has NRMSE NaN.
    Memory-intensive epoch arrays are restricted to feature_chunk voxels.
    """
    if not np.isfinite(min_signal_rms) or min_signal_rms < 0:
        raise ValueError('min_signal_rms must be finite and nonnegative.')
    HRF_LAG_ROOT = Path(lag_root).expanduser().resolve()
    LAG_SUBJECTS = [str(subject) for subject in subjects]
    HRF_LAG_FOLDERS = DEFAULT_FOLDERS if lag_folders is None else lag_folders
    LAG_CACHE_OVERRIDES = {} if cache_overrides is None else cache_overrides
    LAG_EPOCH_SECONDS = np.arange(-2.8, 21.0, 1.4) if epoch_seconds is None else epoch_seconds
    LAG_FEATURE_CHUNK = feature_chunk
    lag_values = list(HRF_LAG_FOLDERS)
    if len(lag_values) != 3 or not np.isfinite(lag_values).all():
        raise ValueError('Select exactly three distinct finite lags.')
    if not LAG_SUBJECTS or len(set(LAG_SUBJECTS)) != len(LAG_SUBJECTS):
        raise ValueError('Select a nonempty cohort with unique string subject IDs.')
    if LAG_FEATURE_CHUNK < 1:
        raise ValueError('LAG_FEATURE_CHUNK must be positive.')
    lag_offsets = np.asarray(LAG_EPOCH_SECONDS, dtype=float)
    if lag_offsets.ndim != 1 or len(lag_offsets) < 2 or not np.isfinite(lag_offsets).all() or not (np.diff(lag_offsets) > 0).all():
        raise ValueError('LAG_EPOCH_SECONDS must be finite and strictly increasing.')
    lag_caches, lag_metadata = {}, {}
    lag_common_voxels = None
    lag_grid = None
    for lag in lag_values:
        for subject_id in LAG_SUBJECTS:
            key = (lag, subject_id)
            if key in LAG_CACHE_OVERRIDES:
                candidates = [Path(LAG_CACHE_OVERRIDES[key])]
            else:
                subject_root = HRF_LAG_ROOT / HRF_LAG_FOLDERS[lag] / subject_id
                candidates = sorted(path.parent for path in subject_root.glob('*/diagnostics.json')
                                    if not path.parent.name.startswith('.'))
            if len(candidates) != 1:
                raise ValueError(f'{key}: expected one saved revision, found {len(candidates)}. '
                                 'Check HRF_LAG_ROOT/cohort or set LAG_CACHE_OVERRIDES.')
            cache = candidates[0]
            diagnostic = json.loads((cache / 'diagnostics.json').read_text())
            if str(diagnostic['fmri_subject']) != subject_id or not np.isclose(diagnostic['onset_shift_seconds'], lag):
                raise ValueError(f'Participant or lag mismatch: {cache}')
            for filename in ('clean.npy', 'reconstructed_signal.npy', 'frame_times.npy', 'events.csv', 'features.csv', 'spatial.npz', 'config_snapshot.json'):
                if not (cache / filename).is_file():
                    raise FileNotFoundError(cache / filename)
            with np.load(cache / 'spatial.npz') as spatial:
                grid = (tuple(spatial['shape']), spatial['affine'].copy())
            if lag_grid is None:
                lag_grid = grid
            elif grid[0] != lag_grid[0] or not np.allclose(grid[1], lag_grid[1]):
                raise ValueError('Lag fits do not use the same spatial grid.')
            metadata = pd.read_csv(cache / 'features.csv')
            if metadata.voxel_index.duplicated().any():
                raise ValueError(f'Duplicate voxel IDs: {cache}')
            labeled = metadata.bilateral_roi.notna() & ~metadata.bilateral_roi.fillna('').str.lower().isin(
                {'background', 'unknown', 'unlabeled', 'unlabelled', ''})
            regional = set(metadata.loc[labeled, 'voxel_index'].astype(int))
            lag_common_voxels = regional if lag_common_voxels is None else lag_common_voxels & regional
            lag_caches[key], lag_metadata[key] = cache, metadata
    if not lag_common_voxels:
        raise ValueError('No common atlas-labeled voxels across the selected participants and lags.')
    lag_voxel_ids = np.array(sorted(lag_common_voxels))
    # Match atlas identities across every saved fit before regional aggregation.
    lag_voxel_labels = lag_metadata[lag_values[0], LAG_SUBJECTS[0]].set_index('voxel_index').loc[lag_voxel_ids, 'bilateral_roi'].to_numpy()
    for metadata in lag_metadata.values():
        if not np.array_equal(metadata.set_index('voxel_index').loc[lag_voxel_ids, 'bilateral_roi'].to_numpy(), lag_voxel_labels):
            raise ValueError('Atlas labels differ across saved fits.')
    lag_roi_names = sorted(set(lag_voxel_labels))
    lag_roi_indices = {name: np.flatnonzero(lag_voxel_labels == name) for name in lag_roi_names}
    lag_roi_counts = pd.Series({name: len(indices) for name, indices in lag_roi_indices.items()}, name='n_common_voxels')
    lag_conditions = ('old', 'new')
    lag_curves = np.zeros((3, len(LAG_SUBJECTS), 2, len(lag_roi_names), len(lag_offsets)))
    lag_measured_curves = np.zeros((len(LAG_SUBJECTS), 2, len(lag_roi_names), len(lag_offsets)))
    lag_roi_rmse = np.zeros((3, len(LAG_SUBJECTS), 2, len(lag_roi_names)))
    lag_roi_nrmse_sum = np.zeros_like(lag_roi_rmse)
    lag_nrmse_valid_counts = np.zeros((len(LAG_SUBJECTS), 2, len(lag_roi_names)), dtype=int)
    lag_audit_rows = []

    for si, subject_id in enumerate(LAG_SUBJECTS):
        print(f'Summarizing participant {si+1}/{len(LAG_SUBJECTS)}: {subject_id}', flush=True)
        reference_times = reference_events = reference_clean = reference_rows = reference_options = None
        for li, lag in enumerate(lag_values):
            cache = lag_caches[lag, subject_id]
            metadata = lag_metadata[lag, subject_id]
            rows = pd.Index(metadata.voxel_index).get_indexer(lag_voxel_ids)
            times = np.load(cache / 'frame_times.npy')
            events = pd.read_csv(cache / 'events.csv').sort_values('trial_index').reset_index(drop=True)
            event_identity = events[['trial_index', 'condition', 'original_onset']]
            if events.trial_index.duplicated().any() or not set(events.condition) <= set(lag_conditions):
                raise ValueError(f'Invalid trial identities or conditions: {cache}')
            if not np.allclose(events.onset, events.original_onset + lag):
                raise ValueError(f'Original/shifted onsets disagree: {cache}')
            clean = np.load(cache / 'clean.npy', mmap_mode='r')
            fitted = np.load(cache / 'reconstructed_signal.npy', mmap_mode='r')
            if clean.shape != fitted.shape or clean.shape != (len(times), len(metadata)):
                raise ValueError(f'Signal dimensions disagree: {cache}')
            if len(times) < 2 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
                raise ValueError(f'Invalid acquisition times: {cache}')
            options = json.loads((cache / 'config_snapshot.json').read_text())['parameters']
            options = {k: v for k, v in options.items() if k not in ('cache_dir', 'pairing_dir')}
            if li == 0:
                reference_times, reference_events = times, event_identity
                reference_clean, reference_rows, reference_options = clean, rows, options
            elif not np.array_equal(times, reference_times) or not event_identity.equals(reference_events) or options != reference_options:
                raise ValueError(f'Timing, event identities, or estimation settings differ across lags for {subject_id}.')
            for first in range(0, len(rows), LAG_FEATURE_CHUNK):
                last = min(first + LAG_FEATURE_CHUNK, len(rows))
                measured = np.asarray(clean[:, rows[first:last]], dtype=float)
                predicted = np.asarray(fitted[:, rows[first:last]], dtype=float)
                baseline = np.asarray(reference_clean[:, reference_rows[first:last]], dtype=float)
                if not np.isfinite(measured).all() or not np.isfinite(predicted).all():
                    raise ValueError(f'Nonfinite regional signal: {cache}')
                if not np.allclose(measured, baseline, rtol=1e-5, atol=1e-6):
                    raise ValueError(f'Denoised BOLD differs across lags for {subject_id}.')
                for ci, condition in enumerate(lag_conditions):
                    onsets = events.loc[events.condition.eq(condition), 'original_onset'].to_numpy()
                    residual_mean, residual_ms, retained = lag_epoch_statistics(measured-predicted, times, onsets, lag_offsets)
                    predicted_mean, _, _ = lag_epoch_statistics(predicted, times, onsets, lag_offsets)
                    if li == 0:
                        measured_mean, _, _ = lag_epoch_statistics(measured, times, onsets, lag_offsets)
                    # Always normalize with the FIRST lag's denoised signal.
                    # Epoch-level mean squares preserve variance lost in trial averaging.
                    _, measured_ms, _ = lag_epoch_statistics(baseline, times, onsets, lag_offsets)
                    signal_rms = np.sqrt(measured_ms)
                    valid = signal_rms > min_signal_rms
                    voxel_nrmse = np.divide(np.sqrt(residual_ms), signal_rms,
                                             out=np.zeros_like(signal_rms), where=valid)
                    # Average voxelwise RMSE, rather than taking RMSE of the ROI mean.
                    voxel_rmse = np.sqrt(residual_ms)
                    for ri, name in enumerate(lag_roi_names):
                        mask = lag_voxel_labels[first:last] == name
                        count = len(lag_roi_indices[name])
                        lag_roi_rmse[li, si, ci, ri] += voxel_rmse[mask].sum()/count
                        valid_roi = mask & valid
                        lag_roi_nrmse_sum[li, si, ci, ri] += voxel_nrmse[valid_roi].sum()
                        if li == 0:
                            lag_nrmse_valid_counts[si, ci, ri] += int(valid_roi.sum())
                        lag_curves[li, si, ci, ri] += predicted_mean[:, mask].sum(axis=1)/count
                        if li == 0:
                            lag_measured_curves[si, ci, ri] += measured_mean[:, mask].sum(axis=1)/count
                    if first == 0:
                        lag_audit_rows.append(dict(lag_seconds=lag, fmri_subject=subject_id, condition=condition,
                                                   n_events=len(onsets), n_complete_epochs=int(retained.sum()),
                                                   n_boundary_excluded=int((~retained).sum()), n_voxels=len(rows)))
    lag_roi_nrmse = np.divide(lag_roi_nrmse_sum, lag_nrmse_valid_counts[None, ...],
                               out=np.full_like(lag_roi_nrmse_sum, np.nan),
                               where=lag_nrmse_valid_counts[None, ...] > 0)
    lag_nrmse_excluded_counts = lag_roi_counts.to_numpy()[None, None, :] - lag_nrmse_valid_counts
    normalization_audit = pd.DataFrame([
        dict(fmri_subject=subject, condition=condition, bilateral_roi=roi,
             n_valid_voxels=int(lag_nrmse_valid_counts[si, ci, ri]),
             n_excluded_voxels=int(lag_nrmse_excluded_counts[si, ci, ri]))
        for si, subject in enumerate(LAG_SUBJECTS)
        for ci, condition in enumerate(lag_conditions)
        for ri, roi in enumerate(lag_roi_names)])
    print(normalization_audit.to_string(index=False))
    lag_residual_curves = lag_measured_curves[None, ...] - lag_curves
    lag_epoch_audit = pd.DataFrame(lag_audit_rows)
    print(f'{len(LAG_SUBJECTS)} participants; trajectories saved for every bilateral ROI')
    print(f'Heatmaps: {len(lag_roi_names)} bilateral ROIs; {len(lag_voxel_ids)} common labeled voxels')
    print(lag_roi_counts.to_string())
    print(lag_epoch_audit.to_string(index=False))

    result = {
        'lag_values': np.asarray(lag_values),
        'lag_offsets': np.asarray(lag_offsets),
        'lag_voxel_ids': np.asarray(lag_voxel_ids),
        'lag_roi_names': np.asarray(lag_roi_names),
        'lag_conditions': np.asarray(lag_conditions),
        'lag_curves': np.asarray(lag_curves),
        'lag_measured_curves': np.asarray(lag_measured_curves),
        'lag_roi_rmse': np.asarray(lag_roi_rmse),
        'lag_residual_curves': np.asarray(lag_residual_curves),
        'lag_subjects': np.asarray(LAG_SUBJECTS, dtype=str),
        'lag_root': np.asarray(str(HRF_LAG_ROOT)),
        'lag_folder_names': np.asarray(list(HRF_LAG_FOLDERS.values()), dtype=str),
        'lag_roi_counts': np.asarray([len(lag_roi_indices[name]) for name in lag_roi_names]),
        'epoch_audit_json': np.asarray(lag_epoch_audit.to_json(orient='records')),
        'source_caches_json': np.asarray(json.dumps([
            dict(lag_seconds=lag, fmri_subject=subject, cache=str(cache.resolve()))
            for (lag, subject), cache in lag_caches.items()])),
        'cache_overrides_json': np.asarray(json.dumps([
            dict(lag_seconds=lag, fmri_subject=subject, cache=str(Path(cache).expanduser().resolve()))
            for (lag, subject), cache in LAG_CACHE_OVERRIDES.items()])),
        'lag_roi_nrmse': lag_roi_nrmse,
        'lag_nrmse_valid_counts': lag_nrmse_valid_counts,
        'lag_nrmse_excluded_counts': lag_nrmse_excluded_counts,
        'min_signal_rms': np.asarray(min_signal_rms),
        'normalization_audit_json': np.asarray(normalization_audit.to_json(orient='records')),
        'schema_version': np.asarray(3),
    }
    return result


def save_lag_summary(result, destination):
    """Publish one complete archive atomically; do not expose partial results."""
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.npz', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **result)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lag-root', type=Path, default=ROOT / 'out/vs5_estimate_HRF')
    parser.add_argument('--subjects', nargs='+', help='Explicit fMRI IDs, preserving leading zeros.')
    parser.add_argument('--group', choices=('match', 'order', 'random_001'), default='random_001',
                        help='PCA cohort used when --subjects is omitted (default: random_001).')
    parser.add_argument('--pca-root', type=Path, default=ROOT / 'out/vs5_fMRI_pca')
    parser.add_argument('--lags', nargs=3, type=float, default=list(DEFAULT_FOLDERS))
    parser.add_argument('--folders', nargs=3, default=list(DEFAULT_FOLDERS.values()),
                        help='Three folder names, in the same order as --lags.')
    parser.add_argument('--epoch-start', type=float, default=-2.8)
    parser.add_argument('--epoch-stop', type=float, default=21.0, help='Exclusive endpoint.')
    parser.add_argument('--epoch-step', type=float, default=1.4)
    parser.add_argument('--min-signal-rms', type=float, default=1e-8,
                        help='Exclude voxels with denoised epoch RMS <= this value in signal units (default: 1e-8).')
    parser.add_argument('--feature-chunk', type=int, default=64)
    parser.add_argument('--cache-overrides', type=Path,
                        help='JSON list of {lag_seconds, fmri_subject, cache} records.')
    parser.add_argument('--output', type=Path, required=True, help='Destination .npz archive.')
    args = parser.parse_args(argv)
    if len(set(args.lags)) != 3 or len(set(args.folders)) != 3:
        parser.error('Select three distinct lags and folders.')
    if not np.isfinite([args.epoch_start, args.epoch_stop, args.epoch_step]).all() or args.epoch_step <= 0 or args.epoch_stop <= args.epoch_start:
        parser.error('Epoch bounds must be finite, with start < stop and step > 0.')
    subjects = args.subjects
    if subjects is None:
        subjects = pd.read_csv(args.pca_root / 'concatenate' / args.group / 'subjects.csv',
                               dtype={'fmri_subject': str}).fmri_subject.tolist()
    overrides = {}
    if args.cache_overrides:
        records = json.loads(args.cache_overrides.read_text())
        overrides = {(float(r['lag_seconds']), str(r['fmri_subject'])): Path(r['cache']) for r in records}
        if len(overrides) != len(records):
            parser.error('Duplicate participant/lag cache overrides.')
    result = analyze_lags(args.lag_root, subjects, dict(zip(args.lags, args.folders)),
                          np.arange(args.epoch_start, args.epoch_stop, args.epoch_step),
                          args.feature_chunk, overrides, args.min_signal_rms)
    print(f'Saved lag summary: {save_lag_summary(result, args.output)}', flush=True)


if __name__ == '__main__':
    main()

"""Descriptive HRF residual checks and matched measured-versus-fitted group PCA.

All outputs are numerical; plotting belongs exclusively to the notebook.
Residual epochs are in-sample diagnostics, not independent validation or tests.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from vs5_0_utils_config import read_config, file_record
from vs5_0_utils_fmri import load_subject_index, feature_rows
from vs5_fMRI_pca import GroupMatrix, fit_group_pca


def event_average(values, times, onsets, lags):
    samples = np.asarray(onsets)[:, None] + lags
    complete = (samples[:, 0] >= times[0]) & (samples[:, -1] <= times[-1])
    samples = samples[complete]
    if not len(samples):
        return np.full((len(lags), values.shape[1]), np.nan), complete
    right = np.searchsorted(times, samples, side='right').clip(1, len(times)-1)
    left = right-1
    fraction = (samples-times[left])/(times[right]-times[left])
    epochs = values[left]*(1-fraction[..., None]) + values[right]*fraction[..., None]
    return epochs.mean(axis=0), complete


def run_ctrl(cfg, pca_folder, destination):
    p = cfg['parameters']
    pca_cfg = read_config(p['pca_config'])
    subjects = load_subject_index(pca_folder)
    features = pd.read_csv(Path(pca_folder) / 'features.csv')
    with np.load(Path(pca_folder) / 'spatial.npz') as spatial:
        grid = spatial['shape'], spatial['affine']
    matrix = fit_group_pca(subjects, features, grid, pca_cfg['parameters'], destination / 'signal_pca', 'clean')
    task_matrix = GroupMatrix(subjects, features, pca_cfg['parameters'], 'task')
    task_weights = np.load(Path(pca_folder) / 'weights.npy')
    signal_weights = np.load(destination / 'signal_pca/weights.npy')
    task_in_signal = task_matrix.matmat(signal_weights)
    signal_in_task = matrix.matmat(task_weights)
    comparisons = []
    for k in range(1, min(task_weights.shape[1], signal_weights.shape[1])+1):
        cross = task_weights[:, :k].T @ signal_weights[:, :k]
        comparisons.append(dict(k=k, spatial_subspace_overlap=float(np.clip(np.sum(cross**2)/k, 0, 1)),
                                task_variance_fraction_captured_by_signal_basis=float(np.sum(task_in_signal[:, :k]**2)/task_matrix.total_scatter),
                                signal_variance_fraction_captured_by_task_basis=float(np.sum(signal_in_task[:, :k]**2)/matrix.total_scatter)))
    pd.DataFrame(comparisons).to_csv(destination / 'pca_comparison.csv', index=False)
    start, stop, step = p['event_start_seconds'], p['event_stop_seconds'], p['lag_step_seconds']
    lags = start + np.arange(int(np.ceil((stop-start)/step-1e-8)))*step
    excluded = {'background', 'unknown', 'unlabeled', 'unlabelled', ''}
    regions = sorted(r for r in features.bilateral_roi.dropna().unique() if r.lower() not in excluded)
    if not regions:
        raise ValueError('No atlas-labeled common voxels for residual summaries.')
    region_indices = [np.flatnonzero(features.bilateral_roi.eq(r).to_numpy()) for r in regions]
    shape = (len(subjects), 2, len(lags), len(regions))
    measured = np.full(shape, np.nan)
    predicted = np.full(shape, np.nan)
    residual = np.full(shape, np.nan)
    counts, summaries, epoch_audit = [], [], []
    roi_beta_rows = []
    for s, row in enumerate(subjects.itertuples(index=False)):
        cache = Path(row.cache)
        rows = feature_rows(cache, features)
        times = np.load(cache / 'frame_times.npy')
        design = np.load(cache / 'design.npy')
        beta = np.load(cache / 'betas.npy', mmap_mode='r')
        clean = np.load(cache / 'clean.npy', mmap_mode='r')
        events = pd.read_csv(cache / 'events.csv')
        condition_beta = np.load(cache / 'condition_betas.npy', mmap_mode='r')
        clean_roi = np.zeros((len(times), len(regions)))
        beta_roi = np.zeros((len(events), len(regions)))
        for r, indices in enumerate(region_indices):
            native_rows = rows[indices]
            # ROI means remain bounded even for large anatomical regions.
            for first in range(0, len(native_rows), pca_cfg['parameters']['feature_chunk']):
                selected = native_rows[first:first+pca_cfg['parameters']['feature_chunk']]
                clean_roi[:, r] += np.asarray(clean[:, selected], dtype=float).sum(axis=1)/len(native_rows)
                beta_roi[:, r] += np.asarray(beta[:, selected], dtype=float).sum(axis=1)/len(native_rows)
            for c, condition in enumerate(('old', 'new')):
                roi_beta_rows.append(dict(fmri_subject=row.fmri_subject, condition=condition, bilateral_roi=regions[r],
                                          mean_beta=float(condition_beta[c, native_rows].mean(dtype=np.float64)),
                                          n_voxels=len(native_rows), n_trials=int(events.condition.eq(condition).sum())))
        predicted_roi = design @ beta_roi
        residual_roi = clean_roi-predicted_roi
        sse = total = 0.
        for first in range(0, len(rows), pca_cfg['parameters']['feature_chunk']):
            selected = rows[first:first+pca_cfg['parameters']['feature_chunk']]
            x = np.asarray(clean[:, selected], dtype=float)
            fitted = design @ np.asarray(beta[:, selected], dtype=float)
            sse += float(np.sum((x-fitted)**2))
            total += float(np.sum(x*x))
        summaries.append(dict(fmri_subject=row.fmri_subject, n_common_voxels=len(rows),
                              residual_rmse=np.sqrt(sse/(len(times)*len(rows))),
                              common_mask_in_sample_r2=1-sse/total if total else np.nan))
        for c, condition in enumerate(('old', 'new')):
            condition_events = events.loc[events.condition.eq(condition)]
            onsets = condition_events.onset.to_numpy()
            measured[s, c], retained = event_average(clean_roi, times, onsets, lags)
            predicted[s, c], _ = event_average(predicted_roi, times, onsets, lags)
            residual[s, c], _ = event_average(residual_roi, times, onsets, lags)
            counts.append(dict(fmri_subject=row.fmri_subject, condition=condition, n_events=len(onsets),
                               n_complete_epochs=int(retained.sum()), n_boundary_excluded=int((~retained).sum())))
            for event, keep in zip(condition_events.itertuples(index=False), retained):
                epoch_audit.append(dict(fmri_subject=row.fmri_subject, trial_index=event.trial_index,
                                        condition=condition, onset=event.onset, retained=bool(keep)))
    np.savez_compressed(destination / 'event_aligned.npz', measured=measured, predicted=predicted, residual=residual,
                        fmri_subjects=subjects.fmri_subject.to_numpy(dtype=str), conditions=['old', 'new'],
                        lags=lags, bilateral_rois=np.asarray(regions))
    pd.DataFrame(counts).to_csv(destination / 'epoch_counts.csv', index=False)
    pd.DataFrame(epoch_audit).to_csv(destination / 'epoch_audit.csv', index=False)
    pd.DataFrame(summaries).to_csv(destination / 'residual_summary.csv', index=False)
    pd.DataFrame(roi_beta_rows).to_csv(destination / 'condition_roi_betas.csv', index=False)
    subjects.to_csv(destination / 'subjects.csv', index=False)
    interpretation = dict(validation='in-sample descriptive event-aligned residuals; not cross-validation',
                          event_average='all complete epochs; boundary exclusions apply to diagnostic epochs only',
                          predicted='complete fitted task signal, including overlapping neighboring events',
                          control='same nuisance projection, participant centering, weighting, scans and common voxels; no task regression',
                          caveats=['ROI spatial means can cancel opposing residual effects.',
                                   'A flat average residual is not proof of correct HRF shape.',
                                   'Overlapping residual epochs are dependent; no significance tests are performed.',
                                   'PCA signs and component ranks are not matched across representations.'])
    (destination / 'interpretation.json').write_text(json.dumps(interpretation, indent=2))
    return [file_record(Path(pca_folder) / 'manifest.json', True)] + [
        file_record(Path(row.cache) / 'manifest.json', True) for row in subjects.itertuples(index=False)]


if __name__ == '__main__':
    from vs5_0_run_fmri import main
    main(expected_analysis='vs5_fMRI_ctrl')

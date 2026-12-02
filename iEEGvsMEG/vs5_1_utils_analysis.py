"""Coverage construction, explicit HRF transform, PCA and all-pair activity tables."""
from pathlib import Path
import json

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import gamma

from vs1_utils_coverage_matching import Dataset, normalize_dataset, fit_block_pca, cross_correlations


def atlas_metadata(metadata, atlas):
    """Label MNI-mm positions using a local atlas or the project's default AAL atlas."""
    metadata = metadata.copy().reset_index(drop=True)
    if atlas.get('maps'):
        image = nib.load(atlas['maps'])
        labels = pd.read_csv(atlas['labels'], dtype={'label': str})
        if not {'index', 'label'} <= set(labels) or labels['index'].duplicated().any():
            raise ValueError('Atlas labels CSV must contain unique index and label columns.')
        mapping = dict(zip(labels['index'].astype(int), labels.label))
        atlas_name = atlas.get('name', 'custom')
    else:
        from nilearn.datasets import fetch_atlas_aal
        aal = fetch_atlas_aal(version='SPM12')
        image = nib.load(aal.maps)
        mapping = dict(zip(map(int, aal.indices), aal.labels))
        atlas_name = 'AAL-SPM12'
    positions = metadata[['x', 'y', 'z']].to_numpy(float)
    if not np.isfinite(positions).all():
        raise ValueError('Nonfinite spatial coordinates.')
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(image.affine), positions)).astype(int)
    inside = ((ijk >= 0) & (ijk < np.array(image.shape))).all(axis=1)
    indices = np.zeros(len(metadata), int)
    values = image.get_fdata()
    indices[inside] = values[tuple(ijk[inside].T)].astype(int)
    metadata['atlas_index'] = indices
    metadata['atlas_region'] = [mapping.get(i, 'Background') for i in indices]
    metadata['atlas_name'] = atlas_name
    metadata['coordinate_space'] = 'MNI_mm'
    metadata['feature_index'] = np.arange(len(metadata))
    return metadata


def construct_fmri(records, correspondence, electrodes, kinds, seed=2026, conditions=False):
    """Adapt the five MEG coverage constructions to valid MNI fMRI voxels.

    Full average uses the intersection mask; full concatenation keeps each
    participant's mask. Coverage averages sample nearest valid voxel separately
    in every selected participant. Controls preserve repeated draws. With
    conditions=True, retain OLD/NEW on the leading axis with identical mappings.
    """
    from vs5_0_utils_config import SETUPS
    if not kinds or not set(kinds) <= set(SETUPS):
        raise ValueError('Unknown fMRI configuration.')
    selected = correspondence.fmri_subject.tolist()
    if set(records) != set(selected):
        raise ValueError('fMRI participants must exactly match selected MEG participants.')
    profiles = {s: records[s]['condition_profiles' if conditions else 'profiles'] for s in selected}
    if conditions and any(list(records[s]['condition_labels']) != ['old', 'new'] for s in selected):
        raise ValueError('Expected OLD, NEW condition order for every fMRI participant.')
    owners = electrodes.subject.astype(str).to_numpy()
    xyz = electrodes[['x', 'y', 'z']].to_numpy(float)
    mapping = dict(zip(correspondence.ieeg_subject, correspondence.fmri_subject))
    if set(owners) != set(mapping):
        raise ValueError('Electrode owners differ from pairing cohort.')
    times = records[selected[0]]['times']
    if any(not np.array_equal(r['times'], times) for r in records.values()):
        raise ValueError('Selected fMRI response lag grids differ; no silent resampling.')
    if any(not np.array_equal(r['shape'], records[selected[0]]['shape']) or
           not np.allclose(r['affine'], records[selected[0]]['affine']) for r in records.values()):
        raise ValueError('Selected fMRI profiles must share one MNI grid.')
    metadata, nearest, control, audit = {}, {}, {}, []
    rng = np.random.default_rng(seed)
    for subject in selected:
        r = records[subject]
        meta = pd.DataFrame(r['coordinates'], columns=['x', 'y', 'z'])
        meta['fmri_subject'] = subject
        meta['voxel_index'] = r['voxel_index']
        metadata[subject] = meta
        distance, indices = cKDTree(r['coordinates']).query(xyz)
        nearest[subject] = indices
        control[subject] = rng.integers(0, len(meta), len(electrodes))
        for row, (index, dist) in enumerate(zip(indices, distance)):
            audit.append(dict(electrode_index=row, ieeg_subject=owners[row], fmri_subject=subject,
                              voxel_index=int(r['voxel_index'][index]), voxel_row=int(index),
                              distance_mm=float(dist),
                              random_voxel_row=int(control[subject][row]),
                              random_voxel_index=int(r['voxel_index'][control[subject][row]])))
    result = {}
    if 'full_concatenated' in kinds:
        result['full_concatenated'] = ([profiles[s] for s in selected],
                                      pd.concat([metadata[s] for s in selected], ignore_index=True))
    if 'full_average' in kinds:
        common = records[selected[0]]['voxel_index']
        for subject in selected[1:]:
            common = np.intersect1d(common, records[subject]['voxel_index'])
        if not len(common):
            raise ValueError('Selected participants have no common brain-mask voxels.')
        mean = np.zeros(profiles[selected[0]].shape[:-2] + (len(common), len(times)), dtype=float)
        for subject in selected:
            rows = pd.Index(records[subject]['voxel_index']).get_indexer(common)
            if (rows < 0).any():
                raise ValueError('Invalid common voxel correspondence.')
            mean += profiles[subject][..., rows, :] / len(selected)
        rows = pd.Index(records[selected[0]]['voxel_index']).get_indexer(common)
        meta = metadata[selected[0]].iloc[rows].copy().reset_index(drop=True)
        meta['fmri_subject'] = 'participant_average'
        result['full_average'] = ([mean], meta)
    if 'coverage_average' in kinds:
        mean = sum(profiles[s][..., nearest[s], :] / len(selected) for s in selected)
        coords = sum(records[s]['coordinates'][nearest[s]] / len(selected) for s in selected)
        meta = pd.DataFrame(coords, columns=['x', 'y', 'z'])
        meta['fmri_subject'] = 'participant_average'
        meta['ieeg_subject'] = owners
        meta['electrode_index'] = np.arange(len(owners))
        result['coverage_average'] = ([mean], meta)
    for kind in ('paired_coverage', 'random_control'):
        if kind not in kinds:
            continue
        values = np.empty(profiles[selected[0]].shape[:-2] + (len(owners), len(times)))
        frames = []
        lookup = nearest if kind == 'paired_coverage' else control
        for subject in dict.fromkeys(owners):
            rows = np.flatnonzero(owners == subject)
            fmri = mapping[subject]
            indices = lookup[fmri][rows]
            values[..., rows, :] = profiles[fmri][..., indices, :]
            meta = metadata[fmri].iloc[indices].copy()
            meta['electrode_index'] = rows
            meta['ieeg_subject'] = subject
            frames.append(meta)
        meta = pd.concat(frames).sort_values('electrode_index').reset_index(drop=True)
        result[kind] = ([values], meta)
    return result, pd.DataFrame(audit), times


def as_dataset(name, arrays, metadata, scaling):
    dataset = Dataset(name, [np.asarray(a)[None, :, :] for a in arrays], metadata,
                      np.arange(len(metadata)), condition_mode='average')
    return normalize_dataset(dataset, scaling)


def hrf_transform(values, times, output_times, params):
    """Convolve an onset-locked mean feature sequence, then sample at BOLD lags.

    No trial power is inferred from an averaged ERP. Outside the observed epoch
    the electrophysiological feature is zero. This is an explicit truncated-
    epoch evoked-response proxy, not a simultaneous BOLD coupling estimate.
    """
    values, times, output_times = np.asarray(values), np.asarray(times), np.asarray(output_times)
    if values.ndim != 2 or values.shape[1] != len(times) or len(times) < 2:
        raise ValueError('HRF requires features × native times.')
    dt = float(np.median(np.diff(times)))
    if dt <= 0 or not np.allclose(np.diff(times), dt, atol=1e-6, rtol=1e-4):
        raise ValueError('HRF requires uniformly sampled native times.')
    if not np.isfinite(values).all() or not np.isfinite(output_times).all():
        raise ValueError('HRF input is nonfinite.')
    representation = params['representation']
    if representation not in ('signed_evoked', 'absolute_evoked', 'squared_evoked'):
        raise ValueError('Unknown evoked-feature representation; no power envelope is silently inferred.')
    selected = times >= 0
    if selected.sum() < 2:
        raise ValueError('HRF needs at least two post-onset samples.')
    epoch = values[:, selected].astype(float, copy=True)
    if representation == 'absolute_evoked':
        epoch = np.abs(epoch)
    elif representation == 'squared_evoked':
        epoch = epoch ** 2
    kernel_times = np.arange(0, params['duration_seconds'] + dt / 2, dt)
    if params['model'] == 'gamma':
        delay, dispersion = params['delay_seconds'], params['dispersion_seconds']
        if delay <= 0 or dispersion <= 0:
            raise ValueError('Gamma HRF delay and dispersion must be positive.')
        kernel = gamma.pdf(kernel_times, a=(delay / dispersion) ** 2, scale=dispersion ** 2 / delay)
    elif params['model'] == 'spm':
        kernel = gamma.pdf(kernel_times, 6) - gamma.pdf(kernel_times, 16) / 6
    else:
        raise ValueError('Choose gamma or spm HRF.')
    area = np.sum(kernel) * dt
    if not np.isfinite(area) or area <= 0:
        raise ValueError('Invalid HRF normalization.')
    kernel /= area
    end_times = times[selected][0] + np.arange(epoch.shape[1] + len(kernel) - 1) * dt
    if output_times.min() < 0 or output_times.max() > end_times[-1]:
        raise ValueError('Requested BOLD lags outside the convolution support.')
    out = np.empty((len(epoch), len(output_times)), dtype=float)
    for row, signal in enumerate(epoch):
        convolved = np.convolve(signal, kernel) * dt
        out[row] = np.interp(output_times, end_times, convolved, left=0, right=0)
    return out


def save_pca(folder, name, arrays, metadata, times, params, condition_arrays=None):
    """Fit the float64 condition mean and project OLD/NEW in its shared basis.

    Check stored means against a bound based on input precision and condition
    magnitudes, rather than a fixed absolute tolerance on a cancelling mean.
    Real discrepancies still fail, before any PCA is fitted or output written.
    """
    folder = Path(folder)
    if condition_arrays is not None:
        if len(condition_arrays) != len(arrays):
            raise ValueError(f'{name}: condition blocks must match PCA feature blocks.')
        canonical_means = []
        for block_index, (mean, conditions) in enumerate(zip(arrays, condition_arrays)):
            mean, conditions = np.asarray(mean), np.asarray(conditions)
            if conditions.shape != (2, *mean.shape) or not np.isfinite(conditions).all() or not np.isfinite(mean).all():
                raise ValueError(f'{name}, block {block_index}: expected finite OLD/NEW × features × times profiles.')
            eps = max(np.finfo(a.dtype).eps if np.issubdtype(a.dtype, np.floating) else 0.
                      for a in (mean, conditions))
            eps = max(eps, np.finfo(np.float64).eps)
            canonical = np.empty(mean.shape, dtype=np.float64)
            for start in range(0, len(mean), params['feature_chunk']):
                stop = min(start + params['feature_chunk'], len(mean))
                block = conditions[:, start:stop, :].astype(np.float64)
                expected = block.mean(axis=0)
                stored = mean[start:stop].astype(np.float64)
                scale = np.abs(block).mean(axis=0) + np.abs(expected) + np.abs(stored)
                tolerance = 8 * eps * np.maximum(scale, np.finfo(np.float64).tiny)
                difference = np.abs(stored - expected)
                if np.any(difference > tolerance):
                    raise ValueError(f'{name}, block {block_index}: stored input differs from the equal-weight '
                                     f'OLD/NEW mean beyond rounding error (max difference={difference.max():.6g}). '
                                     'Recompute fMRI construction; check condition order and correspondence if this persists.')
                canonical[start:stop] = expected
            canonical_means.append(canonical)
        arrays = canonical_means
    dataset = as_dataset(name, arrays, metadata, params['block_scaling'])
    fit = fit_block_pca(dataset, n_components=params['n_components'],
                        feature_chunk=params['feature_chunk'], max_gram_gib=params['max_gram_gib'])
    condition_output = {}
    if condition_arrays is not None:
        scores = np.zeros((2, len(times), fit.weights.shape[1]), dtype=np.float64)
        offset = 0
        for mean, conditions in zip(arrays, condition_arrays):
            conditions = np.asarray(conditions)
            for start in range(0, len(mean), params['feature_chunk']):
                stop = min(start + params['feature_chunk'], len(mean))
                # Both conditions use exactly the fitted mean and fitted scalar.
                centered = np.asarray(conditions[:, start:stop, :], dtype=np.float64).copy()
                centered -= mean[start:stop].mean(axis=1, dtype=np.float64)[None, :, None]
                scores += (centered.transpose(0, 2, 1) @ fit.weights[offset + start:offset + stop]) * fit.dataset_scale
            offset += len(mean)
        projection_error = np.abs(scores.mean(axis=0) - fit.scores)
        projection_scale = np.maximum(np.max(np.abs(scores), axis=(0, 1)), np.max(np.abs(fit.scores), axis=0))
        # Small retained singular values amplify the Gram eigensolver's error.
        # Combine a summation bound with a relative sqrt(eps) numerical floor.
        relative_tolerance = max(64 * np.finfo(np.float64).eps * max(1, offset),
                                 np.sqrt(np.finfo(np.float64).eps))
        projection_tolerance = relative_tolerance * np.maximum(projection_scale, np.finfo(np.float64).tiny)
        if np.any(projection_error > projection_tolerance[None, :]):
            raise ValueError(f'{name}: mean condition projection does not reproduce fitted PCA scores '
                             f'(max error={projection_error.max():.6g}).')
        condition_output = dict(condition_scores=scores, condition_labels=np.array(['old', 'new']))
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f'{name}.npz', scores=fit.scores, weights=fit.weights, times=times,
                        **condition_output,
                        explained_variance=fit.explained_variance,
                        explained_variance_ratio=fit.explained_variance_ratio,
                        effective_dimensionality=fit.effective_dimensionality,
                        pre_block_total_variance=fit.pre_block_total_variance,
                        dataset_scale=fit.dataset_scale,
                        n_features=fit.n_features, n_observations=fit.n_observations)
    metadata.to_csv(folder / f'{name}_features.csv', index=False)
    return fit


def write_activity(folder, reference_name, arrays, metadata, reference_times,
                   target_arrays, target_metadata, target_times, params):
    """Every reference × target pair, streamed to compressed blocks.

    IDs in each block join to normalized feature CSVs containing coordinates and
    atlas identity. No distance cutoff, nearest-neighbor approximation, shell
    averaging, or significance filtering is applied to the saved pairs.
    """
    if not np.array_equal(reference_times, target_times):
        raise ValueError('Activity correlations require an explicitly aligned BOLD-lag grid.')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reference = np.concatenate(arrays, axis=0)
    metadata.to_csv(folder / 'reference_features.csv', index=False)
    target_metadata.to_csv(folder / 'target_features.csv', index=False)
    offsets = np.cumsum([0, *[len(a) for a in target_arrays]])
    rows = []
    rchunk, tchunk = params['reference_chunk'], params['target_chunk']
    xyz = metadata[['x', 'y', 'z']].to_numpy(float)
    target_xyz = target_metadata[['x', 'y', 'z']].to_numpy(float)
    n_pairs = len(reference) * len(target_metadata)
    print(f'{reference_name}: {n_pairs:,} pairs; correlations + distances alone '
          f'require {n_pairs * 8 / 2**30:.2f} GiB before compression.', flush=True)
    for block, target in enumerate(target_arrays):
        for start in range(0, len(reference), rchunk):
            stop = min(start + rchunk, len(reference))
            for local in range(0, len(target), tchunk):
                local_stop = min(local + tchunk, len(target))
                first, last = offsets[block] + local, offsets[block] + local_stop
                correlation = cross_correlations(reference[start:stop].T, target[local:local_stop].T)
                distances = cdist(xyz[start:stop], target_xyz[first:last])
                filename = f'pairs_{start:07d}_{first:09d}.npz'
                np.savez_compressed(folder / filename, reference_index=np.arange(start, stop),
                                    target_index=np.arange(first, last), correlation=correlation.astype(np.float32),
                                    distance_mm=distances.astype(np.float32))
                rows.append(dict(file=filename, n_pairs=correlation.size, n_finite=int(np.isfinite(correlation).sum())))
    pd.DataFrame(rows).to_csv(folder / 'blocks.csv', index=False)
    np.savez_compressed(folder / 'reference_profiles.npz', profiles=reference, times=reference_times)
    (folder / 'interpretation.json').write_text(json.dumps(dict(reference=reference_name,
         metric='signed Pearson r of HRF-convolved evoked profiles and mean-condition FIR BOLD profiles',
         independent_observations=False, significance_tests=False,
         warning='Descriptive shape similarity; not simultaneous neurovascular coupling. See HRF configuration.'), indent=2))

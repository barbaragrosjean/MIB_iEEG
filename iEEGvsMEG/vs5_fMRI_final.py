"""Measured, nuisance-adjusted fMRI PCA and individual-trial correlations.

From the project root (cluster):
    python -u iEEGvsMEG/vs5_fMRI_final.py
    python -u iEEGvsMEG/vs5_fMRI_final.py --existing-only --groups match order

All 22 demographic pairings are required by default. Existing unshifted clean.npy
estimates are reused; missing estimates are produced by the existing estimator.
Only clean.npy enters PCA (no task reconstruction or subtraction). By default,
the smallest leading set explaining at least 95% of total variance is retained
(--variance-threshold 1 retains all numerically supported modes).
The observation Gram matrix is dense;
feature projection and correlation output are chunked. Each group has a
self-contained output folder containing numerical results and correspondence tables.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse
import json
import tempfile

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk

from vs0_utils_pairing import PAIRING_IDS, pairing_paths
from vs5_0_utils_config import (ROOT, file_record, fingerprint, read_config,
                               subject_correspondence, verify_manifest, write_manifest)
from vs5_0_run_fmri import archive_result, lock


@contextmanager
def group_staging(output, group):
    """Keep failed staging files without masking the original exception.

    Open memory maps retained by exception tracebacks can prevent deletion on
    network filesystems. Failed directories are diagnostic artifacts, not resume
    checkpoints. Successful callers move result/ into the final group folder.
    """
    folder = Path(tempfile.mkdtemp(prefix=f'.{group}_', dir=output))
    try:
        yield folder
    except BaseException:
        print(f'{group}: incomplete files retained in {folder}; '
              'these are not resumable checkpoints.', flush=True)
        raise
    else:
        try:
            folder.rmdir()
        except OSError as error:
            print(f'Could not remove empty staging directory {folder}: {error}', flush=True)


def resolve_estimate(cfg, subject, shared_root, override=None, existing_only=False):
    """Reuse a complete, parameter-matched unshifted estimate, or compute it."""
    expected = {k: v for k, v in cfg['parameters'].items() if k not in ('pairing_dir', 'cache_dir')}
    paths = [Path(override)] if override else sorted((shared_root / subject).glob('*/config_snapshot.json'))
    matches = []
    for path in paths:
        cache = path if override else path.parent
        snapshot = json.loads((cache / 'config_snapshot.json').read_text())
        options = {k: v for k, v in snapshot['parameters'].items() if k not in ('pairing_dir', 'cache_dir')}
        diagnostic = json.loads((cache / 'diagnostics.json').read_text())
        if (options == expected and str(diagnostic.get('fmri_subject')) == subject
                and 'onset_shift_seconds' not in diagnostic):
            verify_manifest(cache, allow_code_changes=True)
            if not (cache / 'clean.npy').is_file():
                raise FileNotFoundError(cache / 'clean.npy')
            matches.append(cache.resolve())
    if len(matches) > 1:
        raise ValueError(f'{subject}: multiple compatible estimates; select one with --cache-overrides.')
    if matches:
        print(f'Reusing denoised measured BOLD: {subject}', flush=True)
        return matches[0]
    if override or existing_only:
        raise FileNotFoundError(f'{subject}: no compatible unshifted estimate under {shared_root}.')
    from copy import deepcopy
    from vs5_fMRI_BOLD_estimation import prepare_subject
    current = deepcopy(cfg)
    current['parameters']['cache_dir'] = str(shared_root)
    print(f'Computing missing shared estimate: {subject}; only clean.npy will enter PCA.', flush=True)
    return prepare_subject(current, subject).resolve()


def recording_blocks(subjects, features, weighting):
    from vs5_0_utils_fmri import feature_rows
    blocks, offset = [], 0
    for row in subjects.itertuples(index=False):
        cache = Path(row.cache)
        data = np.load(cache / 'clean.npy', mmap_mode='r')
        times = np.load(cache / 'frame_times.npy')
        metadata = pd.read_csv(cache / 'features.csv')
        if metadata.voxel_index.duplicated().any():
            raise ValueError(f'Duplicate voxel identities: {cache}')
        if data.ndim != 2 or data.shape != (len(times), len(metadata)) or len(times) < 3:
            raise ValueError(f'Invalid recording dimensions: {cache}')
        differences = np.diff(times)
        tr = float(np.median(differences))
        if not np.isfinite(times).all() or tr <= 0 or not np.allclose(differences, tr, rtol=1e-5, atol=1e-6):
            raise ValueError(f'Nonuniform acquisition times: {cache}')
        if blocks and not np.isclose(tr, blocks[0]['tr'], rtol=1e-5, atol=1e-6):
            raise ValueError('Trial correlations require the same TR across participants; no interpolation is used.')
        weight = 1 / np.sqrt(len(times)-1) if weighting == 'equal_participant' else 1.
        blocks.append(dict(subject=row.fmri_subject, cache=cache, data=data, times=times,
                           rows=feature_rows(cache, features), start=offset, stop=offset+len(times),
                           weight=weight, tr=tr))
        offset += len(times)
    return blocks


def retained_component_count(eigenvalues, total_scatter, variance_threshold):
    """Select leading supported eigenvalues against total, not retained, variance.

    Eigenvalues must be positive and sorted in descending order. A threshold of
    one explicitly requests every supported mode, excluding numerical zeros.
    """
    if variance_threshold == 1:
        return len(eigenvalues)
    cumulative = np.cumsum(eigenvalues, dtype=np.float64) / total_scatter
    count = int(np.searchsorted(cumulative, variance_threshold, side='left')) + 1
    if count > len(eigenvalues):
        raise ValueError('Supported PCA modes do not reach the requested variance threshold.')
    return count


def fit_all_pca(subjects, destination, settings):
    """Exact observation-Gram PCA with cumulative variance selection.

    X stacks each participant's temporally centered recording, weighted by
    1/sqrt(T_s-1) by default. X X.T = U diag(lambda) U.T; spatial weights are
    X.T U / sqrt(lambda). Reported scores are unweighted centered projections.
    Gram eigenvalues <= eps * max(X.shape) * largest_eigenvalue are numerical
    zeros. This explicit covariance-precision threshold is saved in pca.npz.
    """
    from vs5_0_utils_fmri import common_features
    features, grid = common_features(subjects)
    blocks = recording_blocks(subjects, features, settings['subject_weighting'])
    n, v = blocks[-1]['stop'], len(features)
    # Allowance for Gram, eigenvectors, selection copy and workspace;
    # this is a guard, not a guarantee of total process peak memory.
    estimated_gb = 4 * n*n*8 / 2**30
    if estimated_gb > settings['max_gram_gb']:
        raise MemoryError(f'Full-rank PCA needs approximately {estimated_gb:.2f} GiB for its dense '
                          'Gram/eigendecomposition. Increase --max-gram-gb with sufficient cluster RAM.')
    print(f'PCA: {n} scans x {v} common voxels; estimated Gram workspace {estimated_gb:.2f} GiB.', flush=True)
    means = np.lib.format.open_memmap(destination / 'subject_feature_means.npy', mode='w+',
                                    dtype='float64', shape=(len(blocks), v))

    def centered_chunk(first, last, save_means=False):
        x = np.empty((n, last-first), dtype=np.float64)
        for si, block in enumerate(blocks):
            raw = np.asarray(block['data'][:, block['rows'][first:last]], dtype=np.float64)
            if not np.isfinite(raw).all():
                raise ValueError(f'Nonfinite measured BOLD: {block["cache"]}')
            mean = raw.mean(axis=0)
            if save_means:
                means[si, first:last] = mean
            x[block['start']:block['stop']] = (raw-mean)*block['weight']
        return x

    # Fortran layout allows BLAS/LAPACK to overwrite the input without a
    # full-sized layout conversion. Only the lower triangle is used below.
    gram = np.zeros((n, n), dtype=np.float64, order='F')
    for first in range(0, v, settings['feature_chunk']):
        last = min(first+settings['feature_chunk'], v)
        x = centered_chunk(first, last, save_means=True)
        gram = dsyrk(1., np.asfortranarray(x), beta=1., c=gram,
                     lower=1, overwrite_c=1)
    del x
    total_scatter = float(np.trace(gram))
    if not np.isfinite(total_scatter) or total_scatter <= 0:
        raise ValueError('No finite measured-signal variance for PCA.')
    print('Diagonalizing Gram matrix with lower-workspace LAPACK evr driver.', flush=True)
    eigenvalues, vectors = eigh(gram, lower=True, overwrite_a=True,
                               check_finite=False, driver='evr')
    del gram
    threshold = np.finfo(float).eps * max(n, v) * eigenvalues[-1]
    supported = np.flatnonzero(eigenvalues > threshold)[::-1]
    # Participant temporal centering imposes at least one null direction per recording.
    supported = supported[:min(v, n-len(blocks))]
    if not len(supported):
        raise ValueError('No numerically supported PCA components.')
    eigenvalues = eigenvalues[supported]
    n_supported = len(supported)
    k = retained_component_count(eigenvalues, total_scatter, settings['variance_threshold'])
    eigenvalues = eigenvalues[:k]
    supported = supported[:k]
    vectors = vectors[:, supported]
    singular = np.sqrt(eigenvalues)
    retained_variance_ratio = float(eigenvalues.sum() / total_scatter)
    print(f'Retaining {k}/{n_supported} supported components; '
          f'explained variance {retained_variance_ratio:.6%} '
          f'(target {settings["variance_threshold"]:.6%}).', flush=True)
    weights = np.lib.format.open_memmap(destination / 'weights.npy', mode='w+',
                                       dtype='float32', shape=(v, k))
    maximum, signs = np.full(k, -1.), np.ones(k)
    for first in range(0, v, settings['feature_chunk']):
        last = min(first+settings['feature_chunk'], v)
        x = centered_chunk(first, last)
        for c0 in range(0, k, settings['component_chunk']):
            c1 = min(c0+settings['component_chunk'], k)
            w = x.T @ vectors[:, c0:c1] / singular[c0:c1]
            weights[first:last, c0:c1] = w
            indices = np.argmax(np.abs(w), axis=0)
            values = w[indices, np.arange(c1-c0)]
            change = np.abs(values) > maximum[c0:c1]
            maximum[c0:c1] = np.maximum(maximum[c0:c1], np.abs(values))
            signs[c0:c1] = np.where(change, np.where(values < 0, -1., 1.), signs[c0:c1])
    for first in range(0, v, settings['feature_chunk']):
        weights[first:first+settings['feature_chunk']] *= signs
    scores = np.lib.format.open_memmap(destination / 'scores.npy', mode='w+', dtype='float32', shape=(n, k))
    for block in blocks:
        for c0 in range(0, k, settings['component_chunk']):
            c1 = min(c0+settings['component_chunk'], k)
            scores[block['start']:block['stop'], c0:c1] = (vectors[block['start']:block['stop'], c0:c1]
                * singular[c0:c1] * signs[c0:c1] / block['weight'])
    weights.flush(); scores.flush(); means.flush()
    denominator = len(blocks) if settings['subject_weighting'] == 'equal_participant' else sum(b['stop']-b['start']-1 for b in blocks)
    np.savez(destination / 'pca.npz', singular_values=singular, explained_variance=eigenvalues/denominator,
             explained_variance_ratio=eigenvalues/total_scatter, total_scatter=total_scatter,
             numerical_eigenvalue_threshold=threshold, n_components=k, n_observations=n, n_features=v,
             n_supported_components=n_supported, variance_threshold=settings['variance_threshold'],
             retained_variance_ratio=retained_variance_ratio)
    features.to_csv(destination / 'features.csv', index=False)
    np.savez(destination / 'spatial.npz', shape=grid[0], affine=grid[1])
    pd.DataFrame([{key: b[key] for key in ('subject', 'cache', 'start', 'stop', 'tr', 'weight')}
                  for b in blocks]).rename(columns={'subject': 'fmri_subject'}).to_csv(destination / 'recordings.csv', index=False)
    return blocks, scores


def trial_epochs(blocks, destination, stop_seconds):
    """Keep individual nearest-volume epochs; ties use the earlier scan."""
    tr = blocks[0]['tr']
    offsets = np.arange(int(np.ceil(stop_seconds/tr-1e-8)), dtype=int)
    if len(offsets) < 3:
        raise ValueError('The epoch window needs at least three acquired samples for trial correlations.')
    trial_tables, audits, indices = [], [], []
    for block in blocks:
        times = block['times']
        events = pd.read_csv(block['cache'] / 'events.csv').copy()
        if not {'trial_index', 'onset', 'condition'} <= set(events) or events.trial_index.duplicated().any():
            raise ValueError(f'Missing/duplicate trial metadata: {block["cache"]}')
        if 'original_onset' in events:
            raise ValueError('Shifted HRF fits cannot supply original task-onset epochs.')
        events['condition'] = events.condition.astype(str).str.lower()
        onsets = events.onset.to_numpy(dtype=float)
        if not np.isfinite(onsets).all() or not set(events.condition) <= {'old', 'new'}:
            raise ValueError(f'Invalid events: {block["cache"]}')
        right = np.searchsorted(times, onsets).clip(1, len(times)-1)
        left = right-1
        nearest = np.where(np.abs(times[left]-onsets) <= np.abs(times[right]-onsets), left, right)
        local = nearest[:, None] + offsets
        complete = ((onsets >= times[0]) & (onsets <= times[-1]) & (local[:, -1] < len(times)))
        events['fmri_subject'] = block['subject']
        events['nearest_scan_index'] = nearest
        events['alignment_error_seconds'] = times[nearest]-onsets
        events['retained'] = complete
        events['boundary_excluded'] = ~complete
        audits.append(events)
        trial_tables.append(events.loc[complete].copy())
        indices.append(local[complete] + block['start'])
    trials = pd.concat(trial_tables, ignore_index=True)
    if len(trials) < 2:
        raise ValueError('Fewer than two complete trial epochs.')
    trials.insert(0, 'matrix_trial_index', np.arange(len(trials)))
    trials.to_csv(destination / 'trials.csv', index=False)
    pd.concat(audits, ignore_index=True).to_csv(destination / 'epoch_audit.csv', index=False)
    scan_indices = np.concatenate(indices)
    np.save(destination / 'epoch_scan_indices.npy', scan_indices)
    np.save(destination / 'epoch_relative_seconds.npy', offsets*tr)
    return trials, scan_indices


def save_trial_correlations(scores, indices, destination, component_chunk=8, trial_chunk=256):
    """Write Pearson r chunks shaped (component, trial, trial), without p-values.

    Each trial is centered over its acquired epoch samples and unit normalized.
    Constant/numerically constant epochs produce NaN rows/columns, including the
    diagonal. Correlations include within- and between-participant trial pairs.
    """
    folder = destination / 'correlations'
    folder.mkdir()
    nt, ns = indices.shape
    k = scores.shape[1]
    chunks = []
    valid_counts = np.zeros((k, nt), dtype=bool)
    for c0 in range(0, k, component_chunk):
        c1 = min(c0+component_chunk, k)
        epochs = np.asarray(scores[:, c0:c1][indices], dtype=np.float64).transpose(2, 0, 1)
        original_scale = np.max(np.abs(epochs), axis=2)
        epochs -= epochs.mean(axis=2, keepdims=True)
        norms = np.linalg.norm(epochs, axis=2)
        valid = norms > np.finfo(float).eps * ns * original_scale
        valid &= np.isfinite(norms) & (norms > 0)
        valid_counts[c0:c1] = valid
        normalized = np.divide(epochs, norms[..., None], out=np.zeros_like(epochs), where=valid[..., None])
        filename = f'correlations/components_{c0:06d}_{c1:06d}.npy'
        result = np.lib.format.open_memmap(destination / filename, mode='w+', dtype='float32', shape=(c1-c0, nt, nt))
        for first in range(0, nt, trial_chunk):
            last = min(first+trial_chunk, nt)
            for second in range(first, nt, trial_chunk):
                stop = min(second+trial_chunk, nt)
                r = normalized[:, first:last] @ normalized[:, second:stop].transpose(0, 2, 1)
                r = np.clip(r, -1., 1.)
                good = valid[:, first:last, None] & valid[:, None, second:stop]
                r[~good] = np.nan
                result[:, first:last, second:stop] = r
                if second != first:
                    result[:, second:stop, first:last] = r.transpose(0, 2, 1)
        result.flush()
        del result
        chunks.append(dict(path=filename, component_start=c0, component_stop=c1, shape=[c1-c0, nt, nt]))
        print(f'Saved trial correlations for PCs {c0+1}–{c1}/{k}.', flush=True)
    np.save(destination / 'valid_trial_components.npy', valid_counts)
    (destination / 'correlations.json').write_text(json.dumps(dict(shape=[k, nt, nt], dtype='float32',
        axes=['component', 'trial', 'trial'], component_indexing='zero-based, stop exclusive',
        trials='trials.csv', constant_epochs='NaN correlations', chunks=chunks), indent=2)+'\n')
    return chunks


def run_group(group, correspondence, pairing_path, estimates, args, settings):
    subjects = correspondence.copy()
    subjects['cache'] = subjects.fmri_subject.map(lambda s: str(estimates[s]))
    # fMRI identity/order and cache revisions determine numerical results, not iEEG pairing.
    source_inputs = [file_record(estimates[s] / 'manifest.json', True) for s in subjects.fmri_subject]
    source_inputs += [file_record(Path(__file__), True)]
    for name in ('vs5_0_utils_fmri.py', 'vs5_0_utils_config.py', 'vs0_utils_pairing.py'):
        source_inputs.append(file_record(ROOT / name, True))
    signature = fingerprint(dict(subjects=subjects.fmri_subject.tolist(), inputs=source_inputs, settings=settings))
    group_folder = args.output / group
    pairing_input = file_record(pairing_path, True)
    with lock(args.output / '_locks' / f'{group}.lock'):
        if group_folder.exists() and not args.recompute:
            old = verify_manifest(group_folder)
            if (old['signature'] != signature or old['inputs'][0] != pairing_input
                    or old.get('output_layout') != 'self_contained_group'):
                raise ValueError(f'{group}: changed inputs/settings or output layout; use --recompute.')
            print(f'{group}: reusing completed group results in {group_folder}.', flush=True)
            return
        with group_staging(args.output, group) as temp:
            staging = Path(temp) / 'result'
            staging.mkdir()
            print(f'{group}: computing results for {group_folder}.', flush=True)
            blocks, scores = fit_all_pca(subjects, staging, settings)
            trials, indices = trial_epochs(blocks, staging, settings['epoch_stop_seconds'])
            estimate_gb = scores.shape[1]*len(trials)**2*4/2**30
            print(f'Correlation output: approximately {estimate_gb:.2f} GiB, saved in chunks.', flush=True)
            save_trial_correlations(scores, indices, staging, settings['component_chunk'], settings['trial_chunk'])
            (staging / 'interpretation.json').write_text(json.dumps(dict(
                representation='nuisance-adjusted measured BOLD; clean.npy; no task subtraction',
                centering='separate temporal mean per participant and voxel; no voxel standardization',
                weighting=settings['subject_weighting'],
                component_selection=('all numerically supported observation-Gram eigenmodes'
                    if settings['variance_threshold'] == 1 else
                    'smallest leading set of supported observation-Gram eigenmodes reaching the requested fraction of total variance'),
                epoch_window='[0, 10) s by default, sampled as integer scan offsets; no interpolation',
                alignment='nearest acquired volume; ties earlier; boundary-incomplete epochs excluded',
                conditions='OLD and NEW pooled as individual trials, with labels retained',
                correlation='Pearson r across aligned acquired samples, not across voxels',
                caveat='Descriptive correlations; overlapping epochs and repeated participant trials are dependent.',
                settings=settings), indent=2)+'\n')
            subjects.to_csv(staging / 'subjects.csv', index=False)
            for name in ('trials.csv', 'epoch_audit.csv'):
                table = pd.read_csv(staging / name, dtype={'fmri_subject': str})
                table = table.merge(correspondence, on='fmri_subject', how='left', validate='many_to_one', sort=False)
                table.to_csv(staging / name, index=False)
            (staging / 'results.json').write_text(json.dumps(dict(group=group,
                numerical_folder='.', weights='weights.npy',
                scores='scores.npy', correlation_index='correlations.json',
                note='All numerical results and correspondence tables are stored in this group folder.'), indent=2)+'\n')
            write_manifest(staging, dict(signature=signature, analysis='vs5_fMRI_final',
                inputs=[pairing_input, *source_inputs], settings=settings,
                output_layout='self_contained_group'))
            del scores, blocks
            if group_folder.exists():
                archive_result(group_folder)
            staging.rename(group_folder)
            print(f'{group}: saved completed results to {group_folder}.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / 'out/vs5_fMRI_BOLD_estimation/config.json')
    parser.add_argument('--pairing-dir', type=Path, help='Default: pairing_dir in the estimation configuration.')
    parser.add_argument('--shared-root', type=Path, help='Default: estimation cache_dir (shared/subjects).')
    parser.add_argument('--output', type=Path, default=ROOT / 'out/vs5_fMRI_final')
    parser.add_argument('--groups', nargs='+', choices=PAIRING_IDS, default=list(PAIRING_IDS))
    parser.add_argument('--subject-weighting', choices=('equal_participant', 'equal_observation'), default='equal_participant')
    parser.add_argument('--feature-chunk', type=int, default=512)
    parser.add_argument('--component-chunk', type=int, default=8)
    parser.add_argument('--trial-chunk', type=int, default=256)
    parser.add_argument('--epoch-stop-seconds', type=float, default=10.)
    parser.add_argument('--max-gram-gb', type=float, default=16.)
    parser.add_argument('--variance-threshold', type=float, default=0.95,
                        help='Fraction of total PCA variance to retain, in (0, 1]; default: 0.95. '
                             'Use 1 for all numerically supported modes. Does not reduce Gram/eigensolver cost.')
    parser.add_argument('--cache-overrides', type=Path, help='JSON object mapping fMRI subject IDs to signature folders.')
    parser.add_argument('--existing-only', action='store_true', help='Fail if any shared denoised estimate is missing.')
    parser.add_argument('--dry-run', action='store_true', help='Validate pairing files and print cohorts; do not read/fit BOLD.')
    parser.add_argument('--recompute', action='store_true', help='Archive and replace existing final results; estimates are reused.')
    args = parser.parse_args(argv)
    if not np.isfinite(args.variance_threshold) or not 0 < args.variance_threshold <= 1:
        parser.error('--variance-threshold must be finite and in (0, 1].')
    for name in ('feature_chunk', 'component_chunk', 'trial_chunk'):
        if getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive.')
    if (not np.isfinite([args.epoch_stop_seconds, args.max_gram_gb]).all()
            or args.epoch_stop_seconds <= 0 or args.max_gram_gb <= 0):
        parser.error('Epoch stop and memory allowance must be finite and positive.')
    if len(set(args.groups)) != len(args.groups):
        parser.error('Duplicate groups.')
    cfg = read_config(args.config)
    if cfg['analysis'] != 'vs5_fMRI_BOLD_estimation':
        parser.error('--config must select the BOLD estimation configuration.')
    pairing_dir = (args.pairing_dir or Path(cfg['parameters']['pairing_dir'])).resolve()
    shared_root = (args.shared_root or Path(cfg['parameters']['cache_dir'])).resolve()
    # Accept either .../shared or .../shared/subjects as --shared-root.
    if (shared_root / 'subjects').is_dir():
        shared_root = shared_root / 'subjects'
    groups = {}
    for group in args.groups:
        path = pairing_paths(pairing_dir, group)[0]
        if not path.is_file():
            raise FileNotFoundError(f'Missing requested pairing: {path}; no groups are silently skipped.')
        correspondence = subject_correspondence(pd.read_csv(path, dtype=str), cfg['parameters']['fmri'].get('subject_map_csv'))
        groups[group] = (correspondence, path)
        print(f'{group}: {", ".join(correspondence.fmri_subject)}', flush=True)
    if args.dry_run:
        return
    overrides = {} if args.cache_overrides is None else json.loads(args.cache_overrides.read_text())
    all_subjects = sorted({s for correspondence, _ in groups.values() for s in correspondence.fmri_subject})
    estimates = {s: resolve_estimate(cfg, s, shared_root, overrides.get(s), args.existing_only) for s in all_subjects}
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {name: getattr(args, name) for name in ('subject_weighting', 'feature_chunk', 'component_chunk',
                'trial_chunk', 'epoch_stop_seconds', 'max_gram_gb', 'variance_threshold')}
    for group, (correspondence, path) in groups.items():
        run_group(group, correspondence, path, estimates, args, settings)


if __name__ == '__main__':
    main()

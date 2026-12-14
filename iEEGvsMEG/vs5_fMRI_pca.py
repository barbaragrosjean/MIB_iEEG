"""Spatial PCA using either concatenated recordings or condition-average epochs.

Explicit --mode average/concatenate reads existing estimation caches only and
writes to <config folder>/<mode>/<pairing>, preserving legacy results.
Average uses nuisance-adjusted BOLD epochs over [0, 7) seconds; concatenate
retains the original task-reconstructed, participant-centered spatial PCA.
Without --mode, the original configuration-driven entry point is retained.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.sparse.linalg import LinearOperator, svds

from vs5_0_utils_config import file_record
from vs5_0_utils_fmri import load_subject_index, common_features, feature_rows


class GroupMatrix(LinearOperator):
    """Centered, weighted group matrix without a full group-array allocation."""

    def __init__(self, subjects, features, parameters, representation):
        if representation not in ('task', 'clean'):
            raise ValueError('Representation must be task or clean.')
        self.subjects = subjects
        self.features = features
        self.parameters = parameters
        self.representation = representation
        self.blocks = []
        offset = 0
        for row in subjects.itertuples(index=False):
            cache = Path(row.cache)
            design = np.load(cache / 'design.npy')
            n = len(design)
            if n < 2:
                raise ValueError('A recording needs at least two observations.')
            times = np.load(cache / 'frame_times.npy')
            weight = 1/np.sqrt(n-1) if parameters['subject_weighting'] == 'equal_participant' else 1.
            diagnostic = json.loads((cache / 'diagnostics.json').read_text())
            self.blocks.append(dict(subject=row.fmri_subject, cache=cache, design=design,
                                    data=np.load(cache / ('betas.npy' if representation == 'task' else 'clean.npy'), mmap_mode='r'),
                                    rows=feature_rows(cache, features), start=offset, stop=offset+n,
                                    weight=weight, times=times, diagnostics=diagnostic))
            offset += n
        super().__init__(dtype=np.dtype('float64'), shape=(offset, len(features)))
        self.rank_upper_bound = min(self.shape[1], sum(
            b['diagnostics']['task_rank'] if representation == 'task' else
            b['stop']-b['start']-b['diagnostics']['nuisance_rank'] for b in self.blocks))
        self.means = np.zeros((len(self.blocks), len(features)))
        self.total_scatter = 0.
        if representation == 'task':
            for block in self.blocks:
                block['design_mean'] = block['design'].mean(axis=0)
                centered = block['design']-block['design_mean']
                block['design_gram'] = centered.T @ centered
        for start, stop in self.chunks():
            for i, block in enumerate(self.blocks):
                if representation == 'task':
                    beta = np.asarray(block['data'][:, block['rows'][start:stop]], dtype=float)
                    mean = block['design_mean'] @ beta
                    scatter = float(np.sum(beta*(block['design_gram'] @ beta)))
                else:
                    x = self.values(block, start, stop)
                    mean = x.mean(axis=0)
                    scatter = float(np.sum((x-mean)**2))
                self.means[i, start:stop] = mean
                self.total_scatter += scatter*block['weight']**2
        if self.total_scatter <= 0 or not np.isfinite(self.total_scatter):
            raise ValueError(f'No finite variance for {representation} PCA.')

    def chunks(self):
        for start in range(0, self.shape[1], self.parameters['feature_chunk']):
            yield start, min(start+self.parameters['feature_chunk'], self.shape[1])

    def values(self, block, start, stop):
        x = np.asarray(block['data'][:, block['rows'][start:stop]], dtype=float)
        return block['design'] @ x if self.representation == 'task' else x

    def centered(self, i, start, stop):
        return self.values(self.blocks[i], start, stop)-self.means[i, start:stop]

    def _matmat(self, vectors):
        vectors = np.asarray(vectors)
        result = np.zeros((self.shape[0], vectors.shape[1]))
        if self.representation == 'task':
            # Associate (D B) V as D (B V): never rebuild a full task recording
            # during the iterative SVD, and work on the smaller trial axis.
            for i, block in enumerate(self.blocks):
                projected_beta = np.zeros((block['data'].shape[0], vectors.shape[1]))
                mean = np.zeros(vectors.shape[1])
                for start, stop in self.chunks():
                    beta = np.asarray(block['data'][:, block['rows'][start:stop]], dtype=float)
                    projected_beta += beta @ vectors[start:stop]
                    mean += self.means[i, start:stop] @ vectors[start:stop]
                result[block['start']:block['stop']] = block['weight']*(block['design'] @ projected_beta-mean)
            return result
        for start, stop in self.chunks():
            for i, block in enumerate(self.blocks):
                result[block['start']:block['stop']] += block['weight']*(self.centered(i, start, stop) @ vectors[start:stop])
        return result

    def _rmatmat(self, vectors):
        vectors = np.asarray(vectors)
        result = np.zeros((self.shape[1], vectors.shape[1]))
        if self.representation == 'task':
            for i, block in enumerate(self.blocks):
                u = vectors[block['start']:block['stop']]
                projected = block['design'].T @ u
                summed = u.sum(axis=0)
                for start, stop in self.chunks():
                    beta = np.asarray(block['data'][:, block['rows'][start:stop]], dtype=float)
                    result[start:stop] += block['weight']*(beta.T @ projected-self.means[i, start:stop, None]*summed)
            return result
        for start, stop in self.chunks():
            for i, block in enumerate(self.blocks):
                result[start:stop] += block['weight']*(self.centered(i, start, stop).T @ vectors[block['start']:block['stop']])
        return result

    def _matvec(self, vector):
        return self._matmat(np.asarray(vector).reshape(-1, 1)).ravel()

    def _rmatvec(self, vector):
        return self._rmatmat(np.asarray(vector).reshape(-1, 1)).ravel()


def fit_group_pca(subjects, features, grid, parameters, destination, representation='task'):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    matrix = GroupMatrix(subjects, features, parameters, representation)
    minimum = min(matrix.shape)
    if minimum < 2:
        raise ValueError('PCA needs at least two observations and features.')
    requested = min(parameters['n_components'], minimum, matrix.rank_upper_bound)
    print(f'Group PCA ({representation}): {matrix.shape[0]} scans × {matrix.shape[1]} common voxels', flush=True)
    if requested == minimum:
        # This branch is used only for a very small feature or observation axis.
        if matrix.shape[0]*matrix.shape[1]*8 > 2**30:
            raise MemoryError('Request fewer PCA components to avoid a full dense decomposition.')
        dense = matrix.matmat(np.eye(matrix.shape[1])) if matrix.shape[1] <= matrix.shape[0] else matrix.rmatmat(np.eye(matrix.shape[0])).T
        _, singular, vt = np.linalg.svd(dense, full_matrices=False)
    else:
        _, singular, vt = svds(matrix, k=requested, which='LM', random_state=parameters['seed'])
        order = np.argsort(singular)[::-1]
        singular, vt = singular[order], vt[order]
    supported = singular > singular[0]*np.finfo(float).eps*max(matrix.shape)
    singular, weights = singular[supported], vt[supported].T
    if not len(singular):
        raise ValueError('No supported PCA components.')
    signs = np.where(weights[np.argmax(np.abs(weights), axis=0), np.arange(weights.shape[1])] < 0, -1., 1.)
    weights *= signs
    k = weights.shape[1]
    scores = matrix.matmat(weights)
    offsets = -matrix.means @ weights
    for block in matrix.blocks:
        scores[block['start']:block['stop']] /= block['weight']
    np.save(destination / 'weights.npy', weights.astype(np.float32))
    np.save(destination / 'scores.npy', scores.astype(np.float32))
    np.save(destination / 'subject_feature_means.npy', matrix.means)
    features.to_csv(destination / 'features.csv', index=False)
    np.savez(destination / 'spatial.npz', shape=grid[0], affine=grid[1])
    denominator = len(matrix.blocks) if parameters['subject_weighting'] == 'equal_participant' else sum(b['stop']-b['start']-1 for b in matrix.blocks)
    rank_bound = matrix.rank_upper_bound
    np.savez_compressed(destination / 'pca.npz', singular_values=singular,
                        explained_variance=singular**2/denominator,
                        explained_variance_ratio=singular**2/matrix.total_scatter,
                        total_variance=matrix.total_scatter/denominator,
                        total_scatter=matrix.total_scatter, rank_upper_bound=rank_bound,
                        n_observations=matrix.shape[0], n_features=matrix.shape[1],
                        subject_score_offsets=offsets)
    recordings, observations = [], []
    elapsed = 0.
    for block in matrix.blocks:
        n = block['stop']-block['start']
        tr = float(block['diagnostics']['source_audit']['tr'])
        recordings.append(dict(fmri_subject=block['subject'], cache=str(block['cache']), start=block['start'],
                               stop=block['stop'], n_scans=n, tr=tr, weight=block['weight']))
        observations.append(pd.DataFrame(dict(fmri_subject=block['subject'], scan_index=np.arange(n),
                                              time_seconds=block['times'],
                                              concatenated_seconds=elapsed+np.arange(n)*tr)))
        elapsed += n*tr
    pd.DataFrame(recordings).to_csv(destination / 'recordings.csv', index=False)
    pd.concat(observations, ignore_index=True).to_csv(destination / 'observations.csv', index=False)
    if representation == 'task':
        condition_scores = np.zeros((2, matrix.shape[0], k))
        mean_maps = np.lib.format.open_memmap(destination / 'condition_beta_maps.npy', mode='w+', dtype=np.float32,
                                             shape=(len(matrix.blocks), 2, len(features)))
        trials = []
        for i, block in enumerate(matrix.blocks):
            events = pd.read_csv(block['cache'] / 'events.csv')
            beta = block['data']
            trial_scores = np.zeros((len(beta), k))
            means = np.load(block['cache'] / 'condition_betas.npy', mmap_mode='r')
            for start, stop in matrix.chunks():
                trial_scores += np.asarray(beta[:, block['rows'][start:stop]], dtype=float) @ weights[start:stop]
                mean_maps[i, :, start:stop] = means[:, block['rows'][start:stop]]
            for c, condition in enumerate(('old', 'new')):
                selected = events.condition.eq(condition).to_numpy()
                condition_scores[c, block['start']:block['stop']] = block['design'][:, selected] @ trial_scores[selected]
            events.insert(0, 'fmri_subject', block['subject'])
            for component in range(k):
                events[f'PC{component+1}'] = trial_scores[:, component]
            trials.append(events)
        mean_maps.flush()
        np.save(destination / 'condition_scores.npy', condition_scores.astype(np.float32))
        pd.concat(trials, ignore_index=True).to_csv(destination / 'trial_component_amplitudes.csv', index=False)
        # Contributions add to centered scores after the separately stored offset.
        reproduced = condition_scores.sum(axis=0)
        for i, block in enumerate(matrix.blocks):
            reproduced[block['start']:block['stop']] += offsets[i]
        if not np.allclose(reproduced, scores, atol=max(1e-7, float(np.max(np.abs(scores)))*1e-6), rtol=1e-6):
            raise ValueError('Condition contributions do not reproduce the full task scores.')
    interpretation = dict(representation=representation, subject_weighting=parameters['subject_weighting'],
                          centering='separate temporal mean per participant and voxel; saved scores are unweighted',
                          spatial_axis='intersection of valid MNI voxels; no participant averaging or voxel z-scoring',
                          n_components=k, requested_components=parameters['n_components'],
                          rank_upper_bound=rank_bound, exact_full_rank_computed=requested == minimum,
                          condition_scores='additive uncentered contributions; add subject_score_offsets once to their sum',
                          caveat='Descriptive in-sample spatial modes; orthogonality does not establish independent or universally shared networks.')
    (destination / 'interpretation.json').write_text(json.dumps(interpretation, indent=2))
    return matrix


def run_pca(cfg, estimation_folder, destination):
    subjects = load_subject_index(estimation_folder)
    features, grid = common_features(subjects)
    fit_group_pca(subjects, features, grid, cfg['parameters'], destination, 'task')
    fit_group_pca(subjects, features, grid, cfg['parameters'], Path(destination) / 'signal_pca', 'clean')
    subjects.to_csv(destination / 'subjects.csv', index=False)
    return [file_record(Path(estimation_folder) / 'manifest.json', True)] + [
        file_record(Path(row.cache) / 'manifest.json', True) for row in subjects.itertuples(index=False)]


def fit_average_pca(subjects, features, grid, parameters, destination, step_seconds=None, representation='clean'):
    """PCA of equally weighted subject means of condition-locked BOLD.

    Epochs cover [0, 7) seconds; interpolate at native (slowest subject) spacing
    unless explicitly overridden. Incomplete epochs are excluded and reported.
    No baseline subtraction or condition-specific centering is applied.
    """
    if representation not in ('clean', 'task'):
        raise ValueError("Average representation must be clean or task.")
    destination = Path(destination)
    blocks = []
    for row in subjects.itertuples(index=False):
        cache = Path(row.cache)
        times = np.load(cache / 'frame_times.npy')
        if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f'{row.fmri_subject}: invalid acquisition times.')
        blocks.append(dict(subject=row.fmri_subject, times=times,
                           data=np.load(cache / ('clean.npy' if representation == 'clean' else 'betas.npy'), mmap_mode='r'),
                           design=np.load(cache / 'design.npy') if representation == 'task' else None,
                           events=pd.read_csv(cache / 'events.csv'),
                           rows=feature_rows(cache, features)))
    step = max(float(np.median(np.diff(b['times']))) for b in blocks) if step_seconds is None else step_seconds
    if not np.isfinite(step) or step <= 0 or step >= 7:
        raise ValueError('Epoch step must be positive and less than 7 seconds.')
    lags = np.arange(0., 7., step)
    counts = []
    for b in blocks:
        if (b['data'] if representation == 'clean' else b['design']).shape[0] != len(b['times']):
            raise ValueError('Signal and acquisition times differ in length.')
        b['queries'] = []
        for condition in ('old', 'new'):
            onsets = b['events'].loc[b['events'].condition.eq(condition), 'onset'].to_numpy(float)
            if not np.isfinite(onsets).all():
                raise ValueError('Nonfinite event onset.')
            # Require the entire nominal window, not only its last sampled lag.
            valid = (onsets >= b['times'][0]) & (onsets + 7 <= b['times'][-1])
            counts.append(dict(fmri_subject=b['subject'], condition=condition,
                               n_total=len(onsets), n_used=int(valid.sum()),
                               n_excluded_boundary=int((~valid).sum())))
            if not valid.any():
                raise ValueError(f"{b['subject']}/{condition}: no complete 7-second epochs.")
            query = onsets[valid, None] + lags
            right = np.searchsorted(b['times'], query, side='right').clip(1, len(b['times'])-1)
            left = right-1
            fraction = (query-b['times'][left])/(b['times'][right]-b['times'][left])
            b['queries'].append((left, right, fraction))
    average = np.zeros((2*len(lags), len(features)))
    for start in range(0, len(features), parameters['feature_chunk']):
        stop = min(start+parameters['feature_chunk'], len(features))
        for b in blocks:
            y = np.asarray(b['data'][:, b['rows'][start:stop]], dtype=float)
            if representation == 'task':
                y = b['design'] @ y
            if not np.isfinite(y).all():
                raise ValueError('Nonfinite nuisance-adjusted signal.')
            for c, (left, right, fraction) in enumerate(b['queries']):
                epochs = y[left]*(1-fraction[..., None]) + y[right]*fraction[..., None]
                average[c*len(lags):(c+1)*len(lags), start:stop] += epochs.mean(axis=0)/len(blocks)
    mean = average.mean(axis=0)
    centered = average-mean
    u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular[0] <= 0:
        raise ValueError('No variance in condition-average epochs.')
    rank = int(np.sum(singular > singular[0]*np.finfo(float).eps*max(centered.shape)))
    k = min(parameters['n_components'], rank)
    weights = vt[:k].T
    signs = np.where(weights[np.argmax(np.abs(weights), axis=0), np.arange(k)] < 0, -1., 1.)
    weights = weights*signs
    scores = centered @ weights
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / 'average_signal.npy', average.astype(np.float32))
    np.save(destination / 'feature_mean.npy', mean)
    np.save(destination / 'weights.npy', weights.astype(np.float32))
    np.save(destination / 'scores.npy', scores.astype(np.float32))
    np.save(destination / 'condition_scores.npy', scores.reshape(2, len(lags), k).astype(np.float32))
    features.to_csv(destination / 'features.csv', index=False)
    subjects.to_csv(destination / 'subjects.csv', index=False)
    pd.DataFrame(counts).to_csv(destination / 'epoch_counts.csv', index=False)
    pd.DataFrame(dict(condition=np.repeat(['old', 'new'], len(lags)),
                      relative_time_seconds=np.tile(lags, 2))).to_csv(destination / 'observations.csv', index=False)
    np.savez(destination / 'spatial.npz', shape=grid[0], affine=grid[1])
    total = float(np.sum(singular**2))
    np.savez_compressed(destination / 'pca.npz', singular_values=singular[:k],
                        explained_variance=singular[:k]**2/(len(centered)-1),
                        explained_variance_ratio=singular[:k]**2/total,
                        total_variance=total/(len(centered)-1),
                        n_observations=len(centered), n_features=len(features), rank_upper_bound=rank)
    interpretation = dict(mode='average', representation=('nuisance-adjusted BOLD (clean.npy)' if representation == 'clean'
                                          else 'task-reconstructed BOLD (design.npy @ betas.npy)'),
                          epoch_start_seconds=0, epoch_stop_seconds=7, endpoint='exclusive',
                          step_seconds=float(step), conditions=['old', 'new'],
                          averaging='trials within condition within participant, then equal participant average',
                          centering='one mean per voxel across stacked condition/time rows',
                          interpolation='linear; incomplete 7-second epochs excluded',
                          n_components=k, requested_components=parameters['n_components'],
                          caveat='Condition-locked averages retain overlapping responses from neighboring events; no baseline subtraction.')
    (destination / 'interpretation.json').write_text(json.dumps(interpretation, indent=2))


def load_existing_estimates(folder):
    """Validate saved estimates, allowing recorded upstream code revisions.

    Explicit PCA modes consume historical estimates, rather than asserting that
    today's estimation code would reproduce them. Raw inputs and output sizes
    retain the cache manifest's validation rules. Original manifests are intact.
    """
    import warnings
    subjects = pd.read_csv(Path(folder) / 'subjects.csv', dtype={'fmri_subject': str})
    upstream = {Path(__file__).with_name(name).resolve() for name in (
        'vs5_fMRI_BOLD_estimation.py', 'vs5_0_utils_fmri.py',
        'vs5_0_utils_config.py', 'vs5_estimate_HRF.py')}
    revisions = []
    for row in subjects.itertuples(index=False):
        cache = Path(row.cache)
        manifest = json.loads((cache / 'manifest.json').read_text())
        if manifest.get('status') != 'complete':
            raise ValueError(f'Incomplete estimation cache: {cache}')
        for record in manifest.get('inputs', []):
            path = Path(record['path'])
            current = file_record(path, 'sha256' in record)
            keys = ('path', 'size', 'sha256') if 'sha256' in record else ('path', 'size', 'mtime_ns')
            if all(current.get(key) == record.get(key) for key in keys):
                continue
            if path.resolve() not in upstream or 'sha256' not in record:
                raise ValueError(f'Estimation data input changed: {path}')
            revisions.append(dict(fmri_subject=row.fmri_subject, cache=str(cache),
                                  recorded=record, current=current))
        for record in manifest['outputs']:
            path = cache / record['path']
            if not path.is_file() or path.stat().st_size != record['size']:
                raise ValueError(f'Missing/incomplete estimation output: {path}')
    if revisions:
        names = sorted({Path(r['recorded']['path']).name for r in revisions})
        warnings.warn('Reusing existing estimates made with different upstream code: '
                      + ', '.join(names) + '. No estimation refit is performed.', stacklevel=2)
    return subjects, revisions


def main():
    """Explicit modes consume existing estimates only; legacy invocation is retained."""
    import argparse
    import sys
    if '--mode' not in sys.argv:
        from vs5_0_run_fmri import main as legacy_main
        return legacy_main(expected_analysis='vs5_fMRI_pca')
    from vs5_0_utils_config import read_config, select_pairings, write_manifest
    from vs5_0_run_fmri import lock, archive_result
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=('average', 'concatenate'), required=True)
    parser.add_argument('--pairing', nargs='+')
    parser.add_argument('--epoch-step-seconds', type=float)
    parser.add_argument('--recompute', action='store_true',
                        help='Refit both PCAs from existing estimates; archive previous PCA outputs.')
    args = parser.parse_args()
    cfg = read_config(args.config)
    if cfg['analysis'] != 'vs5_fMRI_pca':
        parser.error('A vs5_fMRI_pca configuration is required.')
    if args.epoch_step_seconds is not None and args.mode != 'average':
        parser.error('--epoch-step-seconds applies only to average mode.')
    estimation = Path(cfg['parameters']['estimation_config']).parent
    root = args.config.resolve().parent / args.mode
    root.mkdir(parents=True, exist_ok=True)
    for pairing in select_pairings(cfg, args.pairing):
        source = estimation / pairing
        destination = root / pairing
        with lock(root / f'.{pairing}.lock'):
            if destination.exists() and not args.recompute:
                raise FileExistsError(f'{destination} already exists; use --recompute to archive it and refit both PCAs.')
            # Load caches directly: never invoke the estimation or HRF pipeline.
            subjects, revisions = load_existing_estimates(source)
            features, grid = common_features(subjects)
            with tempfile.TemporaryDirectory(prefix=f'.{pairing}_', dir=root) as temp:
                staging = Path(temp) / 'result'
                if args.mode == 'average':
                    fit_average_pca(subjects, features, grid, cfg['parameters'], staging, args.epoch_step_seconds)
                    fit_average_pca(subjects, features, grid, cfg['parameters'], staging / 'task',
                                    args.epoch_step_seconds, representation='task')
                else:
                    fit_group_pca(subjects, features, grid, cfg['parameters'], staging, 'task')
                    fit_group_pca(subjects, features, grid, cfg['parameters'], staging / 'signal_pca', 'clean')
                    subjects.to_csv(staging / 'subjects.csv', index=False)
                (staging / 'config_snapshot.json').write_text(json.dumps(cfg, indent=2))
                (staging / 'estimation_code_revisions.json').write_text(json.dumps(revisions, indent=2))
                inputs = [file_record(source / 'manifest.json', True), file_record(Path(__file__), True)]
                inputs += [file_record(Path(row.cache) / 'manifest.json', True) for row in subjects.itertuples(index=False)]
                write_manifest(staging, dict(analysis='vs5_fMRI_pca', mode=args.mode, pairing=pairing,
                                             configuration=cfg, inputs=inputs))
                if destination.exists():
                    archive_result(destination)
                staging.rename(destination)
            print(destination, flush=True)


if __name__ == '__main__':
    main()

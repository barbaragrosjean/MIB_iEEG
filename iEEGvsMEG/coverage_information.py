"""Direct MEG construction comparisons; no construction is ground truth."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import eigh

MEG_KINDS = ('full_concatenated', 'full_average', 'coverage_average', 'paired_coverage')
COMPARISONS = (
    ('averaging', 'full_concatenated', 'full_average', 'Participant averaging'),
    ('coverage', 'full_average', 'coverage_average', 'Coverage restriction in averaged data'),
    ('paired_coverage', 'full_concatenated', 'paired_coverage', 'Coverage + participant contributions'),
)


def _dimensions(values):
    values = list(values)
    if not values or any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1 for k in values):
        raise ValueError('dimensions must be positive integers.')
    return sorted(set(map(int, values)))


def temporal_spectrum(dataset, max_gram_gib=2.):
    """Exact temporal PCA and participation ratio from the full Gram spectrum."""
    n = dataset.n_observations
    if n < 2 or 6*n*n*8/2**30 > max_gram_gib:
        raise ValueError('Too few observations or Gram memory budget exceeded.')
    gram = np.zeros((n, n))
    for block in dataset.blocks():
        if len(block) != n:
            raise ValueError('Inconsistent observation axes.')
        for start in range(0, block.shape[1], 1024):
            x = np.array(block[:, start:start+1024], dtype=float, copy=True)
            if not np.isfinite(x).all():
                raise ValueError('Signals must be finite.')
            x -= x.mean(0)
            gram += x@x.T
    values, vectors = eigh(gram, check_finite=False)
    values, vectors = np.maximum(values[::-1], 0), vectors[:, ::-1]
    if values.sum() <= 0:
        raise ValueError('Dataset has zero temporal variance.')
    rank = int(np.sum(values > values[0]*np.finfo(float).eps*max(n, dataset.n_features)))
    return dict(basis=vectors[:, :rank], eigenvalues=values/(n-1), rank=rank,
                effective_dimensionality=float(values.sum()**2/np.sum(values**2)))


def reference_fraction(reference, modified, k):
    """Variance of target reference PCs captured by the modified temporal basis.

    'Reference' identifies the denominator for this direction, not ground truth.
    """
    if k > min(reference['rank'], modified['rank']):
        return np.nan
    cross = modified['basis'][:, :k].T@reference['basis'][:, :k]
    v = reference['eigenvalues'][:k]
    return float(np.clip(np.sum(cross**2*v[None, :])/v.sum(), 0, 1))


def compare_meg_information(datasets, dimensions=(1, 2, 3, 5, 10), max_gram_gib=2.):
    """Symmetric overlap and both directed variance fractions at each common k.

    A_variance_captured_by_B targets A's first k scores, using B's first k
    temporal PCs. All metrics are in sample, and unavailable ranks remain NaN.
    Spectra are normalized separately; dimensionality uses the full spectrum.
    """
    dimensions = _dimensions(dimensions)
    selected = {name: datasets[name] for name in MEG_KINDS}
    anchor = selected[MEG_KINDS[0]]
    context = anchor.source_data or {}
    for ds in selected.values():
        if ds.n_observations != anchor.n_observations or ds.condition_mode != anchor.condition_mode:
            raise ValueError('Observation axes and condition mode must match.')
        if ds.source_data and context:
            if not np.array_equal(ds.source_data['times'], context['times']):
                raise ValueError('Time axes must match.')
            if ds.source_data.get('load_config', {}).get('conditions') != context.get('load_config', {}).get('conditions'):
                raise ValueError('Condition order must match.')
    fits = {name: temporal_spectrum(ds, max_gram_gib) for name, ds in selected.items()}
    rows, spectra, summary = [], [], []
    for name, fit in fits.items():
        ratios = fit['eigenvalues']/fit['eigenvalues'].sum()
        cumulative = np.cumsum(ratios)
        summary.append(dict(dataset=name, n_features=selected[name].n_features,
                            rank=fit['rank'], effective_dimensionality=fit['effective_dimensionality']))
        spectra.extend(dict(dataset=name, component=i+1, variance_ratio=float(r),
                            cumulative_variance=float(cumulative[i])) for i, r in enumerate(ratios))
    for manipulation, a_name, b_name, title in COMPARISONS:
        a, b = fits[a_name], fits[b_name]
        for k in dimensions:
            valid = k <= min(a['rank'], b['rank'])
            overlap = float(np.clip(np.sum((a['basis'][:, :k].T@b['basis'][:, :k])**2)/k, 0, 1)) if valid else np.nan
            rows.append(dict(manipulation=manipulation, dataset_A=a_name, dataset_B=b_name,
                             k=k, temporal_overlap=overlap,
                             A_variance_captured_by_B=reference_fraction(a, b, k),
                             B_variance_captured_by_A=reference_fraction(b, a, k),
                             status='ok' if valid else 'insufficient_rank'))
    config = dict(schema_version=2, dimensions=dimensions, comparisons=[list(c) for c in COMPARISONS],
                  condition_mode=anchor.condition_mode, scope='descriptive in-sample comparisons; no ground truth',
                  preprocessing=context.get('load_config', {}), meg_subjects=context.get('meg_subjects', []),
                  pairing=getattr(selected['paired_coverage'], 'pairing', None))
    return dict(config=config, metrics=pd.DataFrame(rows), spectra=pd.DataFrame(spectra), summary=pd.DataFrame(summary))


def _trial_halves(arrays, rng):
    halves, audit = [[], []], []
    for c, array in enumerate(arrays):
        if array.ndim != 3 or len(array) < 2:
            raise ValueError('At least two individual trials per participant/condition required.')
        for half, indices in enumerate(np.array_split(rng.permutation(len(array)), 2)):
            mean = np.zeros(array.shape[1:], dtype=float)
            for index in indices:
                mean += array[index]
                audit.append(dict(condition_index=c, half=half, trial_index=int(index)))
            halves[half].append(mean/len(indices))
    return [np.stack(h) for h in halves], audit


def split_half_reliability(reference, cache_dir, *, pairing, dimensions=(1, 2, 3, 5, 10),
                           repeats=20, seed=2026, max_gram_gib=2.):
    """Independent trial-half fits; fixed cohort/coverage/assignment across halves.

    The iEEG reference supplies coverage metadata only. MEG source reconstruction
    is the upstream transform already present in the cache. Each half estimates
    its own preprocessing parameters. Repeated splits are not independent samples.
    """
    from coverage_matching_utils import construct_five_datasets, _preprocess
    dimensions = _dimensions(dimensions)
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError('repeats must be a positive integer.')
    context = reference.source_data
    if context is None or pairing is None:
        raise ValueError('Supply loaded reference metadata and a fixed pairing.')
    root = Path(cache_dir)
    manifest = json.loads((root/'manifest.json').read_text())
    times, conditions = np.asarray(context['times']), list(context['load_config']['conditions'])
    if manifest['config']['conditions'] != conditions or np.shape(manifest['times']) != times.shape or not np.allclose(manifest['times'], times, atol=1e-7, rtol=0):
        raise ValueError('Cache time/condition axes differ from coverage data.')
    records = {r['subject']: r for r in manifest['records'] if r['modality'] == 'meg'}
    subjects = context['meg_subjects']
    arrays = []
    for subject, positions in zip(subjects, context['meg_positions']):
        record = records[subject]
        if np.shape(record['positions']) != positions.shape or not np.allclose(record['positions'], positions):
            raise ValueError(f'{subject}: cache source order/positions differ.')
        data = [np.load(root/f, mmap_mode='r', allow_pickle=False) for f in record['files']]
        if len(data) != len(conditions) or any(a.ndim != 3 or a.shape[1:] != (len(positions), len(times)) for a in data):
            raise ValueError(f'{subject}: invalid trial cache dimensions.')
        arrays.append(data)
    metrics, audit, rng = [], [], np.random.default_rng(seed)
    scaling = context['load_config']['meg_scaling']
    for repeat in range(repeats):
        means = [[], []]
        for subject, data in zip(subjects, arrays):
            parts, split = _trial_halves(data, rng)
            audit.extend(dict(repeat=repeat, subject=subject, condition=conditions[r['condition_index']],
                              half=r['half'], trial_index=r['trial_index']) for r in split)
            for half in (0, 1):
                means[half].append(_preprocess(parts[half], scaling))
        fits = []
        for half in (0, 1):
            datasets, _, _ = construct_five_datasets(means[half], context['meg_positions'], subjects,
                context['electrode_positions'], context['electrode_subjects'], pairing=pairing,
                seed=seed, condition_mode=reference.condition_mode, kinds=MEG_KINDS)
            fits.append({name: temporal_spectrum(ds, max_gram_gib) for name, ds in datasets.items()})
        for name in MEG_KINDS:
            a, b = fits[0][name], fits[1][name]
            for k in dimensions:
                valid = k <= min(a['rank'], b['rank'])
                value = float(np.clip(np.sum((a['basis'][:, :k].T@b['basis'][:, :k])**2)/k, 0, 1)) if valid else np.nan
                metrics.append(dict(dataset=name, repeat=repeat, k=k, overlap=value,
                                    status='ok' if valid else 'insufficient_rank'))
        print(f'MEG split-half reliability: {repeat+1}/{repeats}', flush=True)
    return dict(config=dict(dimensions=dimensions, repeats=int(repeats), seed=seed, pairing=dict(pairing),
                            subjects=list(subjects), conditions=conditions, meg_scaling=scaling,
                            condition_mode=reference.condition_mode, cache_dir=str(root.resolve()),
                            scope='trial reliability conditional on upstream source reconstruction'),
                reliability=pd.DataFrame(metrics), split_audit=pd.DataFrame(audit))


def save_information(result, output_dir):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError('Choose an empty output directory to avoid mixing results.')
    tables = [key for key, value in result.items() if isinstance(value, pd.DataFrame)]
    for key in tables:
        result[key].to_csv(root/f'{key}.csv', index=False)
    (root/'config.json').write_text(json.dumps(result['config'], indent=2))
    (root/'COMPLETE.json').write_text(json.dumps(tables))


def load_information(output_dir):
    root = Path(output_dir)
    return dict(config=json.loads((root/'config.json').read_text()),
                **{key: pd.read_csv(root/f'{key}.csv') for key in json.loads((root/'COMPLETE.json').read_text())})


def plot_meg_information(result):
    """One column per manipulation: direct geometry, spectra and dimensionality."""
    import matplotlib.pyplot as plt
    if result['config'].get('schema_version') != 2:
        raise ValueError('Recompute direct manipulation comparisons into a new output folder.')
    fig, axes = plt.subplots(3, 3, figsize=(17, 12), layout='constrained')
    for col, (manipulation, a, b, title) in enumerate(COMPARISONS):
        frame = result['metrics'].query('manipulation == @manipulation')
        ax = axes[0, col]
        for key, label, style in [('temporal_overlap', 'Symmetric temporal overlap', 'o-'),
            ('A_variance_captured_by_B', 'A variance captured by B', 's--'),
            ('B_variance_captured_by_A', 'B variance captured by A', '^:')]:
            ax.plot(frame.k, frame[key], style, label=label)
        ax.set(title=f'{title}\nA: {a}\nB: {b}', xlabel='Number of PCs (k)', ylabel='Fraction', ylim=(0, 1.02))
        ax.legend(fontsize=8); ax.grid(alpha=.2)
        for name, label in [(a, 'A'), (b, 'B')]:
            spectrum = result['spectra'].query('dataset == @name')
            spectrum = spectrum[spectrum.component <= max(result['config']['dimensions'])]
            axes[1, col].plot(spectrum.component, spectrum.cumulative_variance, 'o-', label=f'{label}: {name}')
        axes[1, col].set(xlabel='Number of PCs', ylabel='Cumulative explained variance', ylim=(0, 1.02))
        axes[1, col].legend(fontsize=8); axes[1, col].grid(alpha=.2)
        vals = result['summary'].set_index('dataset').loc[[a, b], 'effective_dimensionality']
        axes[2, col].bar(['A', 'B'], vals, color=['tab:blue', 'tab:orange'])
        axes[2, col].set(ylabel='Participation ratio', title='Effective dimensionality · full spectrum',
                         ylim=(0, result['summary'].effective_dimensionality.max()*1.15))
        for j, value in enumerate(vals):
            axes[2, col].text(j, value, f'{value:.2f}', ha='center', va='bottom')
    fig.suptitle('MEG construction comparisons · descriptive, in sample · no ground-truth construction')
    return fig


def plot_split_half_reliability(result):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 4), layout='constrained')
    for ax, (_, a, b, title) in zip(axes, COMPARISONS):
        for name in (a, b):
            frame = result['reliability'].query('dataset == @name')
            stats = frame.groupby('k').overlap.agg(['median', 'min', 'max'])
            ax.plot(stats.index, stats['median'], 'o-', label=name)
            ax.fill_between(stats.index, stats['min'], stats['max'], alpha=.15)
        ax.set(title=title, xlabel='Number of PCs (k)', ylabel='Split-half temporal overlap', ylim=(0, 1.02))
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle('Trial split-half reliability · median and range, not confidence intervals')
    return fig

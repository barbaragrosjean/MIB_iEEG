"""Run one vs5 fMRI analysis/configuration over explicitly selected pairings."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import json
import shutil
import tempfile

from vs5_0_utils_config import (ROOT, read_config, select_pairings, pairing_files,
    subject_correspondence, fingerprint, file_record, verify_manifest, write_manifest,
    check_fmri_inputs, require_fmri_inputs)


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def plan(config_path, override=None):
    path = Path(config_path).resolve()
    cfg = read_config(path)
    return [dict(analysis=cfg['analysis'], pairing=pairing,
                 configurations=cfg['parameters']['configurations'],
                 condition_mode=cfg['parameters']['condition_mode'],
                 output=str(path.parent / pairing),
                 dependencies=[] if cfg['analysis'] in ('vs5_fMRI_construct', 'vs5_fMRI_joint', 'vs5_fMRI_models')
                     else [cfg['parameters']['construction_config']],
                 status='not_implemented' if cfg['analysis'] == 'vs5_fMRI_joint' else 'planned')
            for pairing in select_pairings(cfg, override)]


def code_inputs():
    names = ['vs0_utils_pairing.py', 'vs0_utils_load_and_config.py', 'vs1_utils_coverage_matching.py']
    return [file_record(path, content=True) for path in
            sorted(set(ROOT.glob('vs5_*.py')) | {ROOT / name for name in names})]


def save_dataset(folder, name, arrays, metadata, times, condition_arrays=None):
    """Serialize OLD/NEW once; their equal-weight mean is the authoritative input.

    Averaging and float32 conversion do not commute near cancellation. Deriving
    stored means from the stored conditions avoids two inconsistent encodings.
    """
    import numpy as np
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    extra = {}
    if condition_arrays is not None:
        if len(condition_arrays) != len(arrays):
            raise ValueError(f'{name}: condition blocks must match mean blocks.')
        saved_conditions, saved_means = [], []
        for block_index, (mean, conditions) in enumerate(zip(arrays, condition_arrays)):
            mean = np.asarray(mean)
            conditions = np.asarray(conditions, dtype=np.float32)
            if conditions.shape != (2, *mean.shape) or not np.isfinite(conditions).all():
                raise ValueError(f'{name}, block {block_index}: expected finite OLD/NEW × features × times.')
            saved_conditions.append(conditions)
            saved_means.append(conditions.mean(axis=0, dtype=np.float64).astype(np.float32))
        arrays = saved_means
        extra = dict(condition_labels=np.array(['old', 'new']),
                     **{f'condition_block_{i}': block for i, block in enumerate(saved_conditions)})
    np.savez_compressed(folder / f'{name}.npz', times=times, **extra,
                        **{f'block_{i}': np.asarray(a, dtype=np.float32) for i, a in enumerate(arrays)})
    metadata.to_csv(folder / f'{name}_features.csv', index=False)


def load_dataset(folder, name):
    import numpy as np
    import pandas as pd
    folder = Path(folder)
    with np.load(folder / f'{name}.npz') as archive:
        names = sorted((key for key in archive.files if key.startswith('block_')), key=lambda k: int(k[6:]))
        arrays, times = [archive[key] for key in names], archive['times']
    metadata = pd.read_csv(folder / f'{name}_features.csv',
                           dtype={key: str for key in ('subject', 'ieeg_subject', 'meg_subject', 'fmri_subject')})
    return arrays, metadata, times


def load_condition_arrays(folder, name):
    import numpy as np
    with np.load(Path(folder) / f'{name}.npz') as archive:
        if 'condition_labels' not in archive or list(archive['condition_labels']) != ['old', 'new']:
            raise ValueError(f'{name}: OLD/NEW profiles are missing; rerun construction with --recompute.')
        count = sum(key.startswith('block_') for key in archive.files)
        return [archive[f'condition_block_{i}'] for i in range(count)]


def construct(cfg, pairing, folder, recompute):
    import numpy as np
    import pandas as pd
    from vs0_utils_pairing import pairing_context
    from vs0_utils_load_and_config import load_project_data
    from vs1_utils_coverage_matching import construct_five_datasets
    from vs5_0_utils_fmri import prepare_subject
    from vs5_1_utils_analysis import atlas_metadata, construct_fmri
    p = cfg['parameters']
    if tuple(p['data']['conditions']) != (1, 2):
        raise ValueError('OLD/NEW projections require electrophysiological conditions in order (1, 2).')
    # Validate the WHOLE cohort before the first expensive fMRI preparation.
    require_fmri_inputs(cfg, pairing)
    inputs = []
    dem_file, elect_file = pairing_files(cfg, pairing)
    inputs += [file_record(path, content=True) for path in (dem_file, elect_file)]
    if p['fmri'].get('subject_map_csv'):
        inputs.append(file_record(p['fmri']['subject_map_csv'], content=True))
    for key in ('maps', 'labels'):
        if p['atlas'].get(key):
            inputs.append(file_record(p['atlas'][key], content=True))
    with pairing_context(p['pairing_dir'], pairing) as pairs:
        correspondence = subject_correspondence(pairs, p['fmri'].get('subject_map_csv'))
        correspondence.to_csv(folder / 'participants.csv', index=False)
        # Prepare every selected fMRI participant; an absent/invalid recording is
        # an error, rather than silently changing the participant pairing.
        records, audits = {}, {}
        with lock(Path(p['fmri']['cache_dir']) / '.prepare.lock'):
            for subject in correspondence.fmri_subject:
                print(f'Preparing fMRI {subject}', flush=True)
                record, info, cache_file = prepare_subject(p['fmri']['root'], subject,
                    p['fmri']['reference'], p['fmri']['fir'], p['fmri']['cache_dir'], recompute)
                records[subject], audits[subject] = record, info['audit']
                inputs += info['inputs'] + [file_record(cache_file), file_record(cache_file.parent / 'manifest.json', True)]
        options = dict(p['data'])
        options.update(meg_subjects=correspondence.meg_subject.tolist(),
                       ieeg_subjects=correspondence.ieeg_subject.tolist())
        if options.get('meg_tmin') is None and options.get('meg_times_file') is None:
            first = Path(options['ieeg_dir']) / f"{correspondence.ieeg_subject.iloc[0]}_info.json"
            options['meg_tmin'] = float(json.loads(first.read_text())['time_epoch'][0])
        data = load_project_data(**options)
        for subject in correspondence.ieeg_subject:
            inputs += [file_record(Path(options['ieeg_dir']) / f'{subject}{suffix}')
                       for suffix in ('_epochs.p', '_info.json')]
            if not options.get('metadata_csv'):
                inputs += [file_record(Path(options['ieeg_dir']) / f'{subject}_coords.csv'),
                           file_record(Path(options['project_path']) / 'misc/electrodes' / f'{subject}_electrodes.csv')]
        if options.get('metadata_csv'):
            inputs.append(file_record(options['metadata_csv'], True))
        if options.get('meg_times_file'):
            inputs.append(file_record(options['meg_times_file']))
        for subject in correspondence.meg_subject:
            raw = Path(options['meg_dir']) / f'{subject}_norm0_abs_0.mat'
            inputs += [file_record(raw)] if raw.exists() else [
                file_record(Path(options['meg_dir']) / f'{subject}{suffix}') for suffix in ('_source.p', '_pos.csv')]
        electrodes = atlas_metadata(data['electrode_metadata'], p['atlas'])
        fmri_datasets, fmri_mapping, lag_times = construct_fmri(records, correspondence, electrodes,
                                                             p['configurations'], p['seed'])
        fmri_conditions, _, _ = construct_fmri(records, correspondence, electrodes,
                                              p['configurations'], p['seed'], conditions=True)
        meg_datasets, meg_mapping, _ = construct_five_datasets(data['meg'], data['meg_positions'],
            data['meg_subjects'], data['electrode_positions'], data['electrode_subjects'],
            seed=p['seed'], condition_mode=cfg['parameters']['condition_mode'], kinds=p['configurations'])
        fmri_mapping.to_csv(folder / 'fmri_voxel_mapping.csv', index=False)
        meg_mapping.to_csv(folder / 'meg_source_mapping.csv', index=False)
        save_dataset(folder, 'ieeg', [data['ieeg'].mean(axis=0)], electrodes, data['times'],
                     condition_arrays=[data['ieeg']])
        for kind in p['configurations']:
            arrays, metadata = fmri_datasets[kind]
            metadata = atlas_metadata(metadata, p['atlas'])
            save_dataset(folder, f'fmri_{kind}', arrays, metadata, lag_times,
                         condition_arrays=fmri_conditions[kind][0])
            ds = meg_datasets[kind]
            save_dataset(folder, f'meg_{kind}', [a.mean(axis=0) for a in ds.arrays],
                         atlas_metadata(ds.metadata, p['atlas']), data['times'],
                         condition_arrays=ds.arrays)
        # Store subject-level voxel metadata independently of the selected setup.
        for subject, record in records.items():
            meta = pd.DataFrame(record['coordinates'], columns=['x', 'y', 'z'])
            meta['fmri_subject'], meta['voxel_index'] = subject, record['voxel_index']
            atlas_metadata(meta, p['atlas']).to_csv(folder / f'voxels_{subject}.csv', index=False)
        data['trial_counts'].to_csv(folder / 'trial_counts.csv', index=False)
        (folder / 'fmri_preparation_audit.json').write_text(json.dumps(audits, indent=2))
    # Atlas downloads are resolved at runtime; include the actual atlas image in provenance.
    if not p['atlas'].get('maps'):
        from nilearn.datasets import fetch_atlas_aal
        atlas = fetch_atlas_aal(version='SPM12')
        inputs.append(file_record(atlas.maps))
    unique = {record['path']: record for record in inputs}
    return list(unique.values()), 'complete'


def analyze(cfg, pairing, folder, parent):
    import numpy as np
    from vs5_1_utils_analysis import hrf_transform, save_pca, write_activity
    p, analysis = cfg['parameters'], cfg['analysis']
    parent_cfg = read_config(p['construction_config'])
    if not set(p['configurations']) <= set(parent_cfg['parameters']['configurations']):
        raise ValueError('Requested configurations were not constructed.')
    if p['pairing_dir'] != parent_cfg['parameters']['pairing_dir']:
        raise ValueError('Analysis and construction must use the same pairing directory.')
    _, _, bold_times = load_dataset(parent, f"fmri_{p['configurations'][0]}")
    if analysis == 'vs5_fMRI_pca':
        variants = [('ieeg', 'ieeg')]
        variants += [(f'{modality}_{kind}', modality) for kind in p['configurations'] for modality in ('fmri', 'meg')]
        rows = []
        for name, modality in variants:
            arrays, metadata, times = load_dataset(parent, name)
            conditions = load_condition_arrays(parent, name)
            fit = save_pca(folder / 'native', name, arrays, metadata, times, p,
                           condition_arrays=conditions)
            rows.append(dict(dataset=name, variant='native', modality=modality, n_components=fit.scores.shape[1]))
            if modality != 'fmri':
                import numpy as np
                convolved_conditions = [np.stack([hrf_transform(c, times, bold_times, p['hrf'])
                                                  for c in block]) for block in conditions]
                convolved = [block.mean(axis=0) for block in convolved_conditions]
                fit = save_pca(folder / 'hrf', name, convolved, metadata, bold_times, p,
                               condition_arrays=convolved_conditions)
                rows.append(dict(dataset=name, variant='hrf', modality=modality, n_components=fit.scores.shape[1]))
        import pandas as pd
        pd.DataFrame(rows).to_csv(folder / 'pca_index.csv', index=False)
        (folder / 'comparison_status.json').write_text(json.dumps(dict(status='deferred',
            reason='Native and HRF PCA components are displayed separately; no cross-modality correlations or subspace tests requested yet.'), indent=2))
    elif analysis == 'vs5_fMRI_activity':
        for kind in p['configurations']:
            targets, target_meta, target_times = load_dataset(parent, f'fmri_{kind}')
            for modality in p['reference_modalities']:
                name = 'ieeg' if modality == 'ieeg' else f'meg_{kind}'
                arrays, meta, times = load_dataset(parent, name)
                convolved = [hrf_transform(array, times, target_times, p['hrf']) for array in arrays]
                write_activity(folder / kind / f'{modality}_fmri', name, convolved, meta,
                               target_times, targets, target_meta, target_times, p)
    return [file_record(parent / 'manifest.json', True), file_record(p['construction_config'], True)], 'complete'


def run(config_path, pairing, recompute=False):
    path = Path(config_path).resolve()
    cfg, parent = read_config(path), None
    if pairing not in select_pairings(cfg, [pairing]):
        raise ValueError('Invalid pairing.')
    destination = path.parent / pairing
    if cfg['analysis'] not in ('vs5_fMRI_construct', 'vs5_fMRI_joint', 'vs5_fMRI_models'):
        parent = run(cfg['parameters']['construction_config'], pairing, recompute=recompute)
        verify_manifest(parent)
    computational = {key: value for key, value in cfg.items() if key not in ('command', 'pairings')}
    provenance = dict(configuration=computational, pairing=pairing, code=code_inputs())
    if parent:
        provenance['parent'] = file_record(parent / 'manifest.json', True)
    signature = fingerprint(provenance)
    with lock(path.parent / f'.{pairing}.lock'):
        if destination.exists() and not recompute:
            verify_manifest(destination, signature)
            return destination
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.{pairing}_', dir=path.parent) as temporary:
            staging = Path(temporary) / 'result'
            staging.mkdir()
            if cfg['analysis'] == 'vs5_fMRI_joint':
                (staging / 'joint_model.json').write_text(json.dumps(dict(status='not_implemented',
                    reason='Reserved for discussion before selecting a three-modality model.'), indent=2))
                inputs, status = [], 'not_implemented'
            elif cfg['analysis'] == 'vs5_fMRI_construct':
                inputs, status = construct(cfg, pairing, staging, recompute)
            elif cfg['analysis'] == 'vs5_fMRI_models':
                from vs5_2_utils_models import run_models
                inputs, status = run_models(cfg, pairing, staging, recompute)
            else:
                inputs, status = analyze(cfg, pairing, staging, parent)
            (staging / 'config_snapshot.json').write_text(json.dumps(cfg, indent=2))
            write_manifest(staging, dict(analysis=cfg['analysis'], pairing=pairing, signature=signature,
                provenance=provenance, inputs=inputs,
                note='Random pairings reuse participants and are not independent cohort samples.'), status)
            if destination.exists():
                archive = path.parent / 'archive'
                archive.mkdir(exist_ok=True)
                suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                destination.rename(archive / f'{pairing}_{suffix}')
            staging.rename(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--pairing', nargs='+')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check-inputs', action='store_true',
                        help='Report selected MEG–fMRI identities and missing files without running analyses.')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args(argv)
    jobs = plan(args.config, args.pairing)
    if args.check_inputs:
        cfg = read_config(args.config)
        if cfg['analysis'] == 'vs5_fMRI_joint':
            parser.error('The joint-model placeholder has no recording inputs to check.')
        failed = False
        for job in jobs:
            _, report, root, available = check_fmri_inputs(cfg, job['pairing'])
            print(f"Pairing: {job['pairing']}\nfMRI root: {root}\nRoot exists: {root.is_dir()}")
            print(report.to_string(index=False))
            print('Numbered participant folders present:', ', '.join(available) or 'none')
            failed |= not bool(report.available.all())
        if failed:
            parser.exit(2, 'Missing fMRI inputs; no analyses were run and the cohort was not changed.\n')
        return
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return
    for job in jobs:
        print(f"Running {job['analysis']} / {job['pairing']}", flush=True)
        print(run(args.config, job['pairing'], args.recompute), flush=True)


if __name__ == '__main__':
    main()

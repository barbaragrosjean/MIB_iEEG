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
                 condition_modes=cfg['parameters'].get('condition_modes', []),
                 output=str(path.parent / pairing),
                 dependencies=[] if cfg['analysis'] in ('vs5_fMRI_prep','vs5_fMRI_joint') else
                     [cfg['parameters']['preparation_config' if cfg['analysis']=='vs5_fMRI_construct' else 'construction_config']],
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


def run(config_path, pairing, recompute=False, session=None):
    from vs5_fMRI_pipeline import prepare, construct, pca
    path=Path(config_path).resolve();cfg=read_config(path);p=cfg['parameters']
    select_pairings(cfg,[pairing]);session=set() if session is None else session
    parent=None
    if cfg['analysis'] in ('vs5_fMRI_construct','vs5_fMRI_pca'):
        key='preparation_config' if cfg['analysis']=='vs5_fMRI_construct' else 'construction_config'
        parent_cfg=read_config(p[key])
        expected='vs5_fMRI_prep' if cfg['analysis']=='vs5_fMRI_construct' else 'vs5_fMRI_construct'
        if parent_cfg['analysis']!=expected:raise ValueError(f'{key} must select {expected}.')
        if p['pairing_dir']!=parent_cfg['parameters']['pairing_dir']:raise ValueError('Stages must use the same pairing directory.')
        parent=run(p[key],pairing,recompute,session);verify_manifest(parent)
    destination=path.parent/pairing
    computational={k:v for k,v in cfg.items() if k not in ('command','pairings')}
    provenance=dict(configuration=computational,pairing=pairing,code=code_inputs())
    if parent:provenance['parent']=file_record(parent/'manifest.json',True)
    signature=fingerprint(provenance)
    with lock(path.parent/f'.{pairing}.lock'):
        if destination.exists() and not recompute:
            verify_manifest(destination,signature);return destination
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.{pairing}_',dir=path.parent) as temp:
            staging=Path(temp)/'result';staging.mkdir()
            if cfg['analysis']=='vs5_fMRI_prep':inputs,status=prepare(cfg,pairing,staging,recompute)
            elif cfg['analysis']=='vs5_fMRI_construct':inputs,status=construct(cfg,pairing,staging,parent,recompute)
            elif cfg['analysis']=='vs5_fMRI_pca':inputs,status=pca(cfg,pairing,staging,parent,recompute,session)
            else:
                (staging/'joint_model.json').write_text(json.dumps(dict(status='not_implemented')))
                inputs,status=[],'not_implemented'
            (staging/'config_snapshot.json').write_text(json.dumps(cfg,indent=2))
            unique={r['path']:r for r in inputs}
            write_manifest(staging,dict(analysis=cfg['analysis'],pairing=pairing,signature=signature,
                provenance=provenance,inputs=list(unique.values()),note='Ordinal trial alignment does not establish stimulus matching.'),status)
            if destination.exists():
                archive=path.parent/'archive';archive.mkdir(exist_ok=True)
                destination.rename(archive/f'{pairing}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}')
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
    session=set()
    for job in jobs:
        print(f"Running {job['analysis']} / {job['pairing']}", flush=True)
        print(run(args.config, job['pairing'], args.recompute, session), flush=True)


if __name__ == '__main__':
    main()

"""Configuration-driven estimation → group PCA → controls for three cohorts."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import json
import tempfile

from vs5_0_utils_config import (ROOT, ANALYSES, DEPENDENCIES, read_config,
    select_pairings, file_record, fingerprint, write_manifest, verify_manifest)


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


def archive_result(path):
    path = Path(path)
    archive = path.parent / 'archive'
    archive.mkdir(exist_ok=True)
    path.rename(archive / f'{path.name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}')


def dependency(cfg):
    analysis = cfg['analysis']
    if analysis == ANALYSES[0]:
        return None
    key = 'estimation_config' if analysis == ANALYSES[1] else 'pca_config'
    path = Path(cfg['parameters'][key])
    parent = read_config(path)
    if parent['analysis'] != DEPENDENCIES[analysis][0]:
        raise ValueError(f'{key} must select {DEPENDENCIES[analysis][0]}.')
    return path


def plan(config_path, override=None):
    path = Path(config_path).resolve()
    cfg = read_config(path)
    parent = dependency(cfg)
    return [dict(analysis=cfg['analysis'], pairing=pairing, output=str(path.parent / pairing),
                 dependencies=[] if parent is None else [str(parent)])
            for pairing in select_pairings(cfg, override)]


def code_inputs(analysis):
    names = ['vs5_0_run_fmri.py', 'vs5_0_utils_config.py', 'vs5_0_utils_fmri.py',
             f'{analysis}.py', 'vs0_utils_pairing.py']
    if analysis == ANALYSES[2]:
        names.append('vs5_fMRI_pca.py')
    return [file_record(ROOT / name, True) for name in sorted(set(names))]


def run(config_path, pairing, recompute=False, session=None, _dependency=False):
    path = Path(config_path).resolve()
    cfg = read_config(path)
    select_pairings(cfg, [pairing])
    session = set() if session is None else session
    parent_config = dependency(cfg)
    parent = run(parent_config, pairing, recompute, session, True) if parent_config else None
    inputs = code_inputs(cfg['analysis'])
    if parent is not None:
        inputs.append(file_record(parent / 'manifest.json', True))
    destination = path.parent / pairing
    computational = {key: value for key, value in cfg.items() if key not in ('pairings', 'command')}
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock(path.parent / f'.{pairing}.lock'):
        with tempfile.TemporaryDirectory(prefix=f'.{pairing}_', dir=path.parent) as temp:
            staging = Path(temp) / 'result'
            staging.mkdir()
            if cfg['analysis'] == ANALYSES[0]:
                from vs5_fMRI_BOLD_estimation import run_estimation
                # Downstream --recompute never forces expensive participant refits.
                inputs += run_estimation(cfg, pairing, staging, recompute and not _dependency, session)
            signature = fingerprint(dict(configuration=computational, pairing=pairing, inputs=inputs))
            if destination.exists() and not (recompute and not _dependency):
                try:
                    verify_manifest(destination, signature)
                    return destination
                except (ValueError, FileNotFoundError):
                    if not recompute:
                        raise
            if cfg['analysis'] == ANALYSES[1]:
                from vs5_fMRI_pca import run_pca
                extra = run_pca(cfg, parent, staging)
                inputs += extra
            elif cfg['analysis'] == ANALYSES[2]:
                from vs5_fMRI_ctrl import run_ctrl
                extra = run_ctrl(cfg, parent, staging)
                inputs += extra
            (staging / 'config_snapshot.json').write_text(json.dumps(cfg, indent=2))
            unique = {record['path']: record for record in inputs}
            # Signature inputs are the code/cohort manifests above; extra records
            # make shared participant dependencies explicit for later validation.
            write_manifest(staging, dict(signature=signature, analysis=cfg['analysis'], pairing=pairing,
                                         inputs=list(unique.values()), configuration=computational))
            if destination.exists():
                archive_result(destination)
            staging.rename(destination)
    return destination


def main(argv=None, expected_analysis=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--pairing', nargs='+')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    if expected_analysis and cfg['analysis'] != expected_analysis:
        parser.error(f'This entry point requires analysis={expected_analysis}.')
    jobs = plan(args.config, args.pairing)
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return
    if args.check_inputs:
        from vs5_0_utils_config import check_fmri_inputs
        failed = False
        for job in jobs:
            _, report = check_fmri_inputs(cfg, job['pairing'])
            print(job['pairing'])
            print(report.to_string(index=False))
            failed |= not bool(report.available.all())
        if failed:
            parser.exit(2, 'Missing inputs; no participant was skipped or replaced.\n')
        return
    session = set()
    for job in jobs:
        print(f"Running {job['analysis']} / {job['pairing']}", flush=True)
        print(run(args.config, job['pairing'], args.recompute, session), flush=True)


if __name__ == '__main__':
    main()

"""Configuration and provenance for the fMRI extension (independent native time axes)."""
from pathlib import Path
import hashlib
import json
import re

from vs0_utils_pairing import PAIRING_IDS, pairing_paths

ROOT = Path(__file__).resolve().parent
ANALYSES = ('vs5_fMRI_construct', 'vs5_fMRI_activity', 'vs5_fMRI_pca', 'vs5_fMRI_joint', 'vs5_fMRI_models')
SETUPS = ('full_average', 'full_concatenated', 'coverage_average', 'paired_coverage', 'random_control')


def read_config(path):
    path = Path(path).resolve()
    def expand(value):
        if isinstance(value, str):
            return value.replace('{ROOT}', str(ROOT)).replace('{OUT}', str(path.parent.parent))
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        return value
    cfg = expand(json.loads(path.read_text()))
    path_keys = {'construction_config', 'pairing_dir', 'root', 'reference', 'cache_dir',
                 'subject_map_csv', 'meg_dir', 'ieeg_dir', 'project_path', 'metadata_csv',
                 'meg_times_file', 'average_cache_dir', 'maps', 'labels'}
    def resolve_paths(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in path_keys and isinstance(item, str):
                    candidate = Path(item).expanduser()
                    value[key] = str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())
                else:
                    resolve_paths(item)
        elif isinstance(value, list):
            for item in value:
                resolve_paths(item)
    resolve_paths(cfg)
    if cfg.get('schema_version') != 1 or cfg.get('analysis') not in ANALYSES:
        raise ValueError('Unknown vs5 analysis or configuration schema.')
    p = cfg['parameters']
    if cfg['analysis'] == 'vs5_fMRI_models':
        if p.get('condition_mode') not in ('average', 'concatenate'):
            raise ValueError('Select condition_mode average or concatenate.')
        if p.get('configurations') != ['full_concatenated']:
            raise ValueError('Trial-window models currently concatenate participants along features.')
        if not p.get('models') or not set(p['models']) <= {'signal', 'hrf_trial', 'hrf_pitch'} or len(set(p['models'])) != len(p['models']):
            raise ValueError('Select unique signal, hrf_trial, hrf_pitch models.')
        prep = p['preparation']
        import math
        for value in (prep['window_seconds'], prep['hrf']['dt_seconds'], prep['hrf']['duration_seconds'], prep['hrf']['delay_seconds'], prep['hrf']['dispersion_seconds'], p['max_gram_gib']):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Window, HRF parameters and memory budget must be positive finite values.')
        if not math.isfinite(prep['ridge_alpha']) or prep['ridge_alpha'] < 0:
            raise ValueError('ridge_alpha must be finite and nonnegative.')
        offsets = prep['pitch_offsets_seconds']
        if not offsets or any(not math.isfinite(v) or v < 0 for v in offsets) or any(b <= a for a,b in zip(offsets, offsets[1:])):
            raise ValueError('Pitch offsets must be finite, nonnegative and strictly increasing.')
        if prep['trial_event_model'] not in ('duration', 'impulse') or prep['hrf']['model'] not in ('gamma', 'spm'):
            raise ValueError('Invalid event model or HRF shape.')
        if p['lag_step_seconds'] is not None and (not math.isfinite(p['lag_step_seconds']) or p['lag_step_seconds'] <= 0):
            raise ValueError('lag_step_seconds must be positive or null (native TR).')
        for key in ('registration_chunk_frames',):
            if not isinstance(prep[key], int) or prep[key] < 1:
                raise ValueError(f'{key} must be a positive integer.')
    elif p.get('condition_mode') != 'average':
        raise ValueError('vs5 always uses the equal-weight mean of old and new conditions.')
    if not p.get('configurations') or not set(p['configurations']) <= set(SETUPS):
        raise ValueError(f'Configurations must be selected from {SETUPS}.')
    if len(set(p['configurations'])) != len(p['configurations']):
        raise ValueError('Duplicate configurations.')
    for key in ('n_components', 'feature_chunk', 'reference_chunk', 'target_chunk', 'preview_voxels'):
        if key in p and (isinstance(p[key], bool) or not isinstance(p[key], int) or p[key] < 1):
            raise ValueError(f'{key} must be a positive integer.')
    if cfg['analysis'] == 'vs5_fMRI_activity':
        modalities = p.get('reference_modalities', [])
        if not modalities or not set(modalities) <= {'ieeg', 'meg'} or len(set(modalities)) != len(modalities):
            raise ValueError('Select unique activity reference modalities: ieeg and/or meg.')
    return cfg


def select_pairings(cfg, override=None):
    selected = cfg.get('pairings', 'match') if override is None else override
    if selected == 'all' or selected == ['all']:
        return list(PAIRING_IDS)
    selected = [selected] if isinstance(selected, str) else list(selected)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(PAIRING_IDS):
        raise ValueError('Select match, order, random_001 through random_020, or all.')
    return selected


def subject_correspondence(pairs, mapping_csv=None):
    """Resolve fMRI IDs explicitly or by unambiguous numeric MEG identity."""
    import pandas as pd
    mapping = {}
    if mapping_csv:
        table = pd.read_csv(mapping_csv, dtype=str)
        if not {'meg_subject', 'fmri_subject'} <= set(table) or table.meg_subject.duplicated().any():
            raise ValueError('Subject map requires unique meg_subject and fmri_subject columns.')
        if table[['meg_subject', 'fmri_subject']].isna().any().any():
            raise ValueError('Incomplete MEG–fMRI subject map.')
        mapping = dict(zip(table.meg_subject, table.fmri_subject))
    rows = []
    for _, row in pairs.iterrows():
        meg = str(row.meg_subject)
        if mapping_csv:
            if meg not in mapping:
                raise ValueError(f'No fMRI mapping for {meg}.')
            fmri = mapping[meg]
        elif 'meg_fmri_subject' in pairs.columns:
            if pd.isna(row.meg_fmri_subject):
                raise ValueError(f'{meg}: incomplete fMRI identity in saved pairing.')
            fmri = str(row.meg_fmri_subject)
        else:
            match = re.fullmatch(r'(?:SUBJ[_ -]?)?(\d+)', meg, flags=re.I)
            if match is None:
                raise ValueError(f'{meg}: supply subject_map_csv; identity will not be guessed.')
            fmri = f'{int(match[1]):04d}'
        if Path(fmri).name != fmri or fmri in ('.', '..'):
            raise ValueError('fMRI IDs must be folder names, not paths.')
        rows.append(dict(ieeg_subject=str(row.ieeg_subject), meg_subject=meg, fmri_subject=fmri))
    result = pd.DataFrame(rows)
    if result.fmri_subject.duplicated().any():
        raise ValueError('Selected MEG participants do not map one-to-one to fMRI participants.')
    return result


def file_record(path, content=False):
    path = Path(path).resolve()
    stat = path.stat()
    record = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if content:
        record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_manifest(folder, expected=None):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest.get('status') not in ('complete', 'prepared_alignment_pending', 'not_implemented'):
        raise ValueError(f'Incomplete result: {folder}')
    if expected is not None and manifest['signature'] != expected:
        raise ValueError(f'Stale result: {folder}; use --recompute.')
    for record in manifest.get('inputs', []):
        current = file_record(record['path'], content='sha256' in record)
        if current != record:
            raise ValueError(f"Input changed: {record['path']}; use --recompute.")
    for record in manifest.get('outputs', []):
        path = folder / record['path']
        if not path.exists() or path.stat().st_size != record['size']:
            raise ValueError(f'Missing/incomplete result: {path}')
    return manifest


def write_manifest(folder, payload, status='complete'):
    folder = Path(folder)
    records = [dict(path=str(p.relative_to(folder)), size=p.stat().st_size)
               for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'manifest.json']
    manifest = dict(payload, status=status, outputs=records)
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def pairing_files(cfg, pairing):
    return pairing_paths(cfg['parameters']['pairing_dir'], pairing)


def check_fmri_inputs(cfg, pairing):
    """Inspect the complete selected cohort without opening recordings or changing it."""
    import pandas as pd
    from vs0_utils_load_and_config import read_matched_pairs
    if cfg['analysis'] != 'vs5_fMRI_construct':
        cfg = read_config(cfg['parameters']['construction_config'])
    p = cfg['parameters']
    pairs = read_matched_pairs(pairing_files(cfg, pairing)[0])
    correspondence = subject_correspondence(pairs, p['fmri'].get('subject_map_csv'))
    root = Path(p['fmri']['root'])
    available = sorted(path.name for path in root.iterdir() if path.is_dir() and path.name.isdigit()) if root.is_dir() else []
    rows = []
    for row in correspondence.itertuples(index=False):
        directory = root / row.fmri_subject
        feat = directory / f'{row.fmri_subject}.feat'
        missing = []
        if not root.is_dir():
            missing.append(f'fMRI root is unavailable: {root}')
        elif not directory.is_dir():
            missing.append(f'participant directory is absent: {directory}')
        elif not feat.is_dir():
            missing.append(f'FEAT directory is absent: {feat}')
        else:
            for filename in ('design.fsf', 'filtered_func_data.nii.gz', 'mask.nii.gz',
                             'example_func.nii.gz', 'reg/standard.nii.gz'):
                if not (feat / filename).is_file():
                    missing.append(f'missing {feat / filename}')
            if not any((feat / 'reg' / name).is_file() for name in
                       ('example_func2standard.mat', 'example_func2standard_warp.nii.gz')):
                missing.append(f'no functional-to-standard transform in {feat / "reg"}')
            if len(list((feat / 'mc').glob('*.par'))) != 1:
                missing.append(f'expected one motion parameter file in {feat / "mc"}')
        rows.append(dict(ieeg_subject=row.ieeg_subject, meg_subject=row.meg_subject,
                         fmri_subject=row.fmri_subject, available=not missing,
                         issue='; '.join(missing)))
    report = pd.DataFrame(rows)
    return correspondence, report, root, available


def require_fmri_inputs(cfg, pairing):
    correspondence, report, root, available = check_fmri_inputs(cfg, pairing)
    if not report.available.all():
        failed = report.loc[~report.available]
        detail = '\n'.join(f'  {r.meg_subject} -> {r.fmri_subject}: {r.issue}'
                           for r in failed.itertuples(index=False))
        raise FileNotFoundError(
            f'fMRI inputs are incomplete for pairing {pairing}: '
            f'{len(failed)}/{len(report)} selected participants unavailable.\n'
            f'Configured/resolved fMRI root: {root}\n{detail}\n'
            f'Numbered participant folders present: {", ".join(available) or "none"}.\n'
            'Check the fMRI root and participant correspondence. If a recording is genuinely absent, '
            'use a pairing whose MEG cohort has fMRI, or regenerate pairings with an explicitly '
            'restricted MEG cohort. subject_map_csv is only for verified IDs of the SAME participant. '
            'No participant was skipped or replaced. Use --check-inputs for a read-only cohort report.')
    return correspondence

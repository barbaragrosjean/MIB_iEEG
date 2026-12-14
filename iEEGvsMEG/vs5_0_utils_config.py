"""Configuration, participant identities, and provenance for the OLS fMRI workflow."""
from pathlib import Path
import hashlib
import json
import math
import re

from vs0_utils_pairing import pairing_paths

ROOT = Path(__file__).resolve().parent
ANALYSES = ('vs5_fMRI_BOLD_estimation', 'vs5_fMRI_pca', 'vs5_fMRI_ctrl')
PAIRINGS = ('match', 'order', 'random_001')
DEPENDENCIES = {
    'vs5_fMRI_BOLD_estimation': (),
    'vs5_fMRI_pca': ('vs5_fMRI_BOLD_estimation',),
    'vs5_fMRI_ctrl': ('vs5_fMRI_pca',),
}


def select_pairings(cfg, override=None):
    selected = cfg.get('pairings', list(PAIRINGS)) if override is None else override
    if selected == 'all' or selected == ['all']:
        return list(PAIRINGS)
    selected = [selected] if isinstance(selected, str) else list(selected)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(PAIRINGS):
        raise ValueError('Select match, order, and/or random_001.')
    return selected


def read_config(path):
    path = Path(path).resolve()
    path_keys = {'pairing_dir', 'root', 'reference', 'subject_map_csv', 'cache_dir',
                 'estimation_config', 'pca_config', 'maps', 'labels'}

    def expand(value, key=None):
        if isinstance(value, dict):
            return {k: expand(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, str):
            value = value.replace('{ROOT}', str(ROOT)).replace('{OUT}', str(path.parent.parent))
            if key in path_keys:
                candidate = Path(value).expanduser()
                value = str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())
        return value

    cfg = expand(json.loads(path.read_text()))
    if cfg.get('schema_version') != 3 or cfg.get('analysis') not in ANALYSES:
        raise ValueError('Use a schema_version 3 BOLD_estimation, pca, or ctrl configuration; legacy results are incompatible.')
    select_pairings(cfg)
    p = cfg['parameters']
    for key in ('feature_chunk', 'registration_chunk_frames', 'n_components'):
        if key in p and (isinstance(p[key], bool) or not isinstance(p[key], int) or p[key] < 1):
            raise ValueError(f'{key} must be a positive integer.')
    if cfg['analysis'] == ANALYSES[0]:
        if p['event_model'] not in ('impulse', 'duration'):
            raise ValueError('event_model must be impulse or duration.')
        if p['signal_units'] not in ('input', 'percent_signal_change'):
            raise ValueError('signal_units must be input or percent_signal_change.')
        if p['hrf']['model'] != 'gamma':
            raise ValueError('This workflow uses one single-gamma HRF.')
        for key in ('delay_seconds', 'dispersion_seconds', 'duration_seconds', 'dt_seconds'):
            if not math.isfinite(p['hrf'][key]) or p['hrf'][key] <= 0:
                raise ValueError(f'HRF {key} must be positive and finite.')
        if not math.isfinite(p['acquisition_time_offset_seconds']):
            raise ValueError('Acquisition offset must be finite.')
        if not math.isfinite(p['max_design_condition_number']) or p['max_design_condition_number'] <= 1:
            raise ValueError('max_design_condition_number must exceed one.')
        if p['min_residual_df'] < 1:
            raise ValueError('min_residual_df must be positive.')
        if bool(p['atlas'].get('maps')) != bool(p['atlas'].get('labels')):
            raise ValueError('Provide both local atlas maps and labels, or neither.')
    elif cfg['analysis'] == ANALYSES[1]:
        if p['subject_weighting'] not in ('equal_participant', 'equal_observation'):
            raise ValueError('Unknown subject_weighting.')
        if not isinstance(p['seed'], int):
            raise ValueError('PCA seed must be an integer.')
    else:
        if not p['event_start_seconds'] < p['event_stop_seconds']:
            raise ValueError('Residual epoch start must precede its exclusive endpoint.')
        if p['lag_step_seconds'] <= 0:
            raise ValueError('lag_step_seconds must be positive.')
    return cfg


def estimation_config(cfg):
    while cfg['analysis'] != ANALYSES[0]:
        key = 'pca_config' if cfg['analysis'] == ANALYSES[2] else 'estimation_config'
        cfg = read_config(cfg['parameters'][key])
    return cfg


def subject_correspondence(pairs, mapping_csv=None):
    """Use explicit fMRI IDs or the unambiguous numeric identity of the MEG subject."""
    import pandas as pd
    if not {'ieeg_subject', 'meg_subject'} <= set(pairs) or pairs.empty:
        raise ValueError('Pairing table requires nonempty ieeg_subject and meg_subject columns.')
    if pairs[['ieeg_subject', 'meg_subject']].isna().any().any():
        raise ValueError('Incomplete participant identities.')
    mapping = None
    if mapping_csv:
        table = pd.read_csv(mapping_csv, dtype=str)
        if not {'meg_subject', 'fmri_subject'} <= set(table) or table.meg_subject.duplicated().any():
            raise ValueError('Subject map requires unique meg_subject and fmri_subject columns.')
        if table[['meg_subject', 'fmri_subject']].isna().any().any():
            raise ValueError('Incomplete subject map.')
        mapping = dict(zip(table.meg_subject, table.fmri_subject))
    rows = []
    for row in pairs.itertuples(index=False):
        meg = str(row.meg_subject)
        if mapping is not None:
            if meg not in mapping:
                raise ValueError(f'No verified fMRI identity for {meg}.')
            subject = mapping[meg]
        elif 'meg_fmri_subject' in pairs:
            subject = row.meg_fmri_subject
            if pd.isna(subject):
                raise ValueError(f'Incomplete fMRI identity for {meg}.')
        else:
            match = re.fullmatch(r'(?:SUBJ[_ -]?)?(\d+)', meg, re.I)
            if match is None:
                raise ValueError(f'Supply a verified subject_map_csv for {meg}.')
            subject = f'{int(match[1]):04d}'
        subject = str(subject)
        if Path(subject).name != subject or subject in ('.', '..'):
            raise ValueError('fMRI identities must be folder names.')
        rows.append(dict(ieeg_subject=str(row.ieeg_subject), meg_subject=meg, fmri_subject=subject))
    result = pd.DataFrame(rows)
    if any(result[key].duplicated().any() for key in result):
        raise ValueError('Participant correspondence must be one-to-one.')
    return result.sort_values('fmri_subject').reset_index(drop=True)


def pairing_file(cfg, pairing):
    return pairing_paths(estimation_config(cfg)['parameters']['pairing_dir'], pairing)[0]


def check_fmri_inputs(cfg, pairing):
    import pandas as pd
    cfg = estimation_config(cfg)
    p = cfg['parameters']
    correspondence = subject_correspondence(pd.read_csv(pairing_file(cfg, pairing), dtype=str),
                                            p['fmri'].get('subject_map_csv'))
    root = Path(p['fmri']['root'])
    rows = []
    for row in correspondence.itertuples(index=False):
        feat = root / row.fmri_subject / f'{row.fmri_subject}.feat'
        missing = [name for name in ('design.fsf', 'filtered_func_data.nii.gz', 'mask.nii.gz',
                                    'example_func.nii.gz', 'reg/standard.nii.gz') if not (feat / name).is_file()]
        if not any((feat / 'reg' / name).exists() for name in
                   ('example_func2standard.mat', 'example_func2standard_warp.nii.gz')):
            missing.append('functional-to-MNI transform')
        if len(list((feat / 'mc').glob('*.par'))) != 1:
            missing.append('one motion parameter file')
        if not Path(p['fmri']['reference']).is_file():
            missing.append('MNI reference')
        rows.append(dict(fmri_subject=row.fmri_subject, available=not missing, issue='; '.join(missing)))
    return correspondence, pd.DataFrame(rows)


def file_record(path, content=False):
    path = Path(path).resolve()
    stat = path.stat()
    record = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if content:
        record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_manifest(folder, payload):
    folder = Path(folder)
    outputs = [dict(path=str(p.relative_to(folder)), size=p.stat().st_size)
               for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'manifest.json']
    (folder / 'manifest.json').write_text(json.dumps(dict(payload, status='complete', outputs=outputs), indent=2, allow_nan=False) + '\n')


def verify_manifest(folder, expected=None, allow_code_changes=False):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest.get('status') != 'complete' or (expected is not None and manifest.get('signature') != expected):
        raise ValueError(f'Incomplete or stale results: {folder}; use --recompute.')
    for record in manifest.get('inputs', []):
        current = file_record(record['path'], 'sha256' in record)
        # A copied or touched file can have identical content but a new mtime.
        # Hashed inputs are identified by their contents; large, unhashed
        # inputs retain the original size/mtime validation.
        keys = ('path', 'size', 'sha256') if 'sha256' in record else ('path', 'size', 'mtime_ns')
        changed = [key for key in keys if current.get(key) != record.get(key)]
        if changed:
            path = Path(record['path']).resolve()
            if (allow_code_changes and 'sha256' in record and path.suffix == '.py'
                    and path.parent == Path(__file__).resolve().parent):
                import warnings
                warnings.warn(f'Viewing saved results made with different analysis code: {path}. '
                              'No refit is performed.', stacklevel=2)
                continue
            raise ValueError(f'Input changed ({", ".join(changed)}): {record["path"]}; rerun the analysis.')
    for record in manifest['outputs']:
        path = folder / record['path']
        if not path.is_file() or path.stat().st_size != record['size']:
            raise ValueError(f'Missing/incomplete result: {path}')
    return manifest

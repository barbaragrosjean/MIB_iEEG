"""Configuration and provenance for the fMRI extension (independent native time axes)."""
from pathlib import Path
import hashlib
import json
import re

from vs0_utils_pairing import PAIRING_IDS, pairing_paths

ROOT = Path(__file__).resolve().parent
ANALYSES = ('vs5_fMRI_construct', 'vs5_fMRI_activity', 'vs5_fMRI_pca', 'vs5_fMRI_joint')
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
    if p.get('condition_mode') != 'average':
        raise ValueError('vs5 always uses the equal-weight mean of old and new conditions.')
    if not p.get('configurations') or not set(p['configurations']) <= set(SETUPS):
        raise ValueError(f'Configurations must be selected from {SETUPS}.')
    if len(set(p['configurations'])) != len(p['configurations']):
        raise ValueError('Duplicate configurations.')
    for key in ('n_components', 'feature_chunk', 'reference_chunk', 'target_chunk'):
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

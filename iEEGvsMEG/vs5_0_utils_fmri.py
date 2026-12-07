"""FEAT timing, registration, matched design filtering, and atlas metadata."""
from pathlib import Path
import json
import re
import subprocess
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd

from vs5_0_utils_config import file_record, fingerprint


def read_timing(feat, fmri_root, subject):
    settings = dict(re.findall(r'^set fmri\(([^)]+)\)[ \t]+([^\n]*)$',
                              (feat / 'design.fsf').read_text(), re.M))
    sources = {}
    for key, value in settings.items():
        match = re.fullmatch(r'custom(\d+)', key)
        if not match:
            continue
        ev = int(match[1])
        original = Path(value.strip().strip('"'))
        title = settings.get(f'evtitle{ev}', '').strip().strip('"').lower()
        names = re.findall(r'(?:^|_)(old|new)(?=[_.]|$)', original.name.lower())
        named = names[0] if len(names) == 1 else None
        if title in ('old', 'new') and named and title != named:
            raise ValueError(f'{subject}: conflicting condition labels for EV {ev}.')
        label = title if title in ('old', 'new') else named
        if label is None:
            continue
        candidates = [feat / 'custom_timing_files' / f'ev{ev}.txt',
                      fmri_root / 'fMRIBehavioralTask' / original.name, original]
        source = next((path for path in candidates if path.is_file()), None)
        if source:
            if label in sources:
                raise ValueError(f'{subject}: multiple sources for {label}.')
            sources[label] = source
    for label in ('old', 'new'):
        named = fmri_root / 'fMRIBehavioralTask' / f'SUBJ{subject}_{label.upper()}.txt'
        if not named.exists():
            continue
        if label in sources:
            a, b = (np.atleast_2d(np.loadtxt(path)) for path in (sources[label], named))
            if a.shape != b.shape or not np.allclose(a, b):
                raise ValueError(f'{subject}: saved and behavioral {label} timings differ.')
        else:
            sources[label] = named
    if set(sources) != {'old', 'new'}:
        raise ValueError(f'{subject}: cannot establish both conditions from named timing files.')
    frames, audit = [], []
    for condition in ('old', 'new'):
        array = np.atleast_2d(np.loadtxt(sources[condition]))
        if not array.size or array.shape[1] != 3 or not np.isfinite(array).all():
            raise ValueError(f'{subject}: invalid timing file {sources[condition]}')
        frame = pd.DataFrame(array, columns=['onset', 'duration', 'amplitude'])
        if (frame.duration < 0).any():
            raise ValueError('Negative event duration.')
        zero = frame.amplitude.eq(0)
        frame = frame.loc[~zero].copy()
        if frame.empty or not np.allclose(frame.amplitude, 1):
            raise ValueError(f'{subject}/{condition}: need nonempty unit-weight active events.')
        frame['condition'] = condition
        frames.append(frame)
        audit.append(dict(condition=condition, n_events=len(frame), omitted_zero_weight=int(zero.sum()),
                          min_duration=float(frame.duration.min()), max_duration=float(frame.duration.max())))
    return settings, pd.concat(frames, ignore_index=True), list(sources.values()), audit


def inspect_subject(fmri_root, subject, reference_file, params):
    fmri_root = Path(fmri_root)
    feat = fmri_root / subject / f'{subject}.feat'
    settings, events, timing_files, timing_audit = read_timing(feat, fmri_root, subject)
    image = nib.load(feat / 'filtered_func_data.nii.gz')
    tr = float(image.header.get_zooms()[3])
    if image.ndim != 4 or image.header.get_xyzt_units()[1] != 'sec' or not np.isclose(tr, float(settings['tr'])):
        raise ValueError(f'{subject}: invalid functional dimensions/TR.')
    if (events.onset < 0).any() or (events.onset >= image.shape[3] * tr).any():
        raise ValueError(f'{subject}: active event onset outside recording.')
    logs = [p for p in sorted((feat / 'logs').glob('*')) if p.is_file()]
    lines = [line for p in logs for line in p.read_text(errors='replace').splitlines()]
    sigmas = {float(value) for line in lines for value in re.findall(r'-bptf\s+([-+0-9.eE]+)', line)}
    if len(sigmas) != 1 and settings.get('temphp_yn') == '1':
        raise ValueError(f'{subject}: high-pass history is missing or ambiguous: {sigmas}')
    if len(sigmas) > 1 or settings.get('templp_yn', '0') != '0':
        raise ValueError(f'{subject}: unsupported/ambiguous filtering history.')
    hp_sigma = next(iter(sigmas)) if sigmas else None
    motion_files = sorted((feat / 'mc').glob('*.par'))
    if len(motion_files) != 1:
        raise ValueError(f'{subject}: expected exactly one MCFLIRT parameter file.')
    motion = np.atleast_2d(np.loadtxt(motion_files[0]))
    if motion.shape != (image.shape[3], 6) or not np.isfinite(motion).all():
        raise ValueError(f'{subject}: invalid/misaligned motion parameters.')
    delta = np.diff(motion, axis=0, prepend=motion[:1])
    fd = 50 * np.abs(delta[:, :3]).sum(axis=1) + np.abs(delta[:, 3:]).sum(axis=1)
    reg = feat / 'reg'
    reference = nib.load(reference_file)
    standard = nib.load(reg / 'standard.nii.gz')
    if standard.shape != reference.shape or not np.allclose(standard.affine, reference.affine):
        raise ValueError(f'{subject}: selected MNI reference differs from FEAT standard.')
    warp, affine = reg / 'example_func2standard_warp.nii.gz', reg / 'example_func2standard.mat'
    transform = warp if warp.exists() else affine
    if not transform.exists():
        raise FileNotFoundError(f'{subject}: functional-to-MNI transform is missing.')
    files = [Path(__file__), feat / 'filtered_func_data.nii.gz', feat / 'mask.nii.gz', feat / 'design.fsf',
             feat / 'example_func.nii.gz', reg / 'standard.nii.gz', transform,
             Path(reference_file), *timing_files, motion_files[0], *logs]
    # Track behavioral copies used to cross-check condition identity as well.
    files += [p for p in (fmri_root / 'fMRIBehavioralTask' / f'SUBJ{subject}_{c}.txt'
                          for c in ('OLD', 'NEW')) if p.is_file()]
    records = [file_record(p, content=p.suffix in ('.txt', '.fsf', '.par', '.mat')) for p in dict.fromkeys(files)]
    provenance = dict(inputs=records, parameters=params, profile_schema=2)
    return dict(feat=feat, settings=settings, events=events, image=image, tr=tr, motion=motion,
                hp_sigma=hp_sigma, transform=transform, inputs=records, signature=fingerprint(provenance),
                audit=dict(tr=tr, n_volumes=image.shape[3], mean_fd_mm=float(fd.mean()),
                           max_fd_mm=float(fd.max()), hp_sigma_volumes=hp_sigma,
                           timing=timing_audit, transform=str(transform),
                           fsf_analysis=settings.get('analysis'),
                           fsf_motion_regressors=settings.get('motionevs'),
                           fsf_additional_confounds=settings.get('confoundevs'),
                           registration_requires_visual_inspection=True,
                           preprocessing_evidence=[line for line in lines if any(token in line.lower()
                             for token in ('-bptf', 'susan', 'mcflirt', 'regfilt', 'aroma'))]))


def transform_image(source, destination, info, reference_file, nearest=False):
    transform = info['transform']
    if transform.name.endswith('.nii.gz'):
        command = ['applywarp', f'--in={source}', f'--ref={reference_file}',
                   f'--warp={transform}', f'--out={destination}',
                   '--interp=nn' if nearest else '--interp=trilinear']
    elif nib.load(source).ndim == 4:
        command = ['applyxfm4D', str(source), str(reference_file), str(destination),
                   str(transform), '-singlematrix']
    else:
        command = ['flirt', '-in', str(source), '-ref', str(reference_file), '-applyxfm',
                   '-init', str(transform), '-interp', 'nearestneighbour' if nearest else 'trilinear',
                   '-out', str(destination)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"FSL registration failed:\n{' '.join(command)}\n{result.stderr}")


def filter_design(task, nuisance, hp_sigma, temporary):
    """Apply FEAT's logged high-pass operation to task and nuisance columns."""
    joined = np.column_stack([task, nuisance])
    if hp_sigma is not None and hp_sigma > 0:
        source, target = temporary / 'design.nii.gz', temporary / 'design_filtered.nii.gz'
        nib.save(nib.Nifti1Image(joined.T[:, None, None, :].astype(np.float32), np.eye(4)), source)
        result = subprocess.run(['fslmaths', str(source), '-bptf', str(hp_sigma), '-1', str(target)],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'Design filtering failed: {result.stderr}')
        joined = nib.load(target).get_fdata()[:, 0, 0, :].T
    joined -= joined.mean(axis=0)
    return joined[:, :task.shape[1]], joined[:, task.shape[1]:]


def register_frames(frames, mask, info, reference, valid, output, frame_chunk):
    """Register a frames × native-voxels array in bounded batches."""
    with tempfile.TemporaryDirectory(prefix='vs5_registration_') as temp:
        temp = Path(temp)
        rows = np.flatnonzero(mask.ravel())
        for start in range(0, len(frames), frame_chunk):
            stop = min(start + frame_chunk, len(frames))
            volume = np.zeros(mask.shape + (stop-start,), np.float32)
            volume.reshape(-1, stop-start)[rows] = frames[start:stop].T
            source, target = temp / 'native.nii.gz', temp / 'mni.nii.gz'
            nib.save(nib.Nifti1Image(volume, info['image'].affine), source)
            transform_image(source, target, info, reference)
            output[start:stop] = nib.load(target).get_fdata(dtype=np.float32, caching='unchanged')[valid].T


def atlas_source(options):
    """Resolve one atlas image and label mapping; record both for cache provenance."""
    if options.get('maps'):
        image = Path(options['maps'])
        labels = pd.read_csv(options['labels'])
        if not {'index', 'label'} <= set(labels) or labels['index'].duplicated().any():
            raise ValueError('Atlas CSV needs unique index and label columns.')
        if labels[['index', 'label']].isna().any().any():
            raise ValueError('Incomplete atlas labels.')
        mapping = dict(zip(labels['index'].astype(int), labels.label.astype(str)))
        records = [file_record(image), file_record(options['labels'], True)]
    else:
        from nilearn.datasets import fetch_atlas_aal
        atlas = fetch_atlas_aal(version='SPM12')
        image = Path(atlas.maps)
        mapping = dict(zip(map(int, atlas.indices), atlas.labels))
        records = [file_record(image), dict(atlas_labels=mapping)]
    return nib.load(image), mapping, records


def spatial_metadata(valid, reference, atlas_image, atlas_labels):
    indices = np.flatnonzero(valid.ravel())
    ijk = np.column_stack(np.unravel_index(indices, reference.shape))
    xyz = nib.affines.apply_affine(reference.affine, ijk)
    atlas_ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(atlas_image.affine), xyz)).astype(int)
    inside = ((atlas_ijk >= 0) & (atlas_ijk < np.array(atlas_image.shape))).all(axis=1)
    labels = np.zeros(len(indices), int)
    labels[inside] = atlas_image.get_fdata()[tuple(atlas_ijk[inside].T)].astype(int)
    metadata = pd.DataFrame(xyz, columns=['x', 'y', 'z'])
    metadata['voxel_index'] = indices
    metadata['atlas_region'] = [atlas_labels.get(i, 'Background') for i in labels]
    metadata['bilateral_roi'] = metadata.atlas_region.str.replace(r'_[LR]$', '', regex=True)
    return metadata


def load_subject_index(folder):
    table = pd.read_csv(Path(folder) / 'subjects.csv', dtype={'fmri_subject': str})
    # Validate each referenced shared estimate, not just the small cohort index.
    from vs5_0_utils_config import verify_manifest
    for row in table.itertuples(index=False):
        verify_manifest(row.cache)
    return table


def common_features(subjects):
    """Use the intersection of valid MNI voxels, preserving a common column axis."""
    common = None
    first = None
    grid = None
    for row in subjects.itertuples(index=False):
        cache = Path(row.cache)
        metadata = pd.read_csv(cache / 'features.csv')
        with np.load(cache / 'spatial.npz') as spatial:
            shape, affine = spatial['shape'], spatial['affine']
            if grid is None:
                grid = (shape, affine)
            elif not np.array_equal(grid[0], shape) or not np.allclose(grid[1], affine):
                raise ValueError('Participants have different MNI grids.')
        if first is None:
            first = metadata
        common = metadata.voxel_index.to_numpy() if common is None else np.intersect1d(common, metadata.voxel_index)
    if common is None or not len(common):
        raise ValueError('No common MNI voxels across the selected participants.')
    return first.set_index('voxel_index').loc[np.sort(common)].reset_index(), grid


def feature_rows(cache, features):
    metadata = pd.read_csv(Path(cache) / 'features.csv', usecols=['voxel_index'])
    rows = pd.Index(metadata.voxel_index).get_indexer(features.voxel_index)
    if (rows < 0).any():
        raise ValueError('A group feature is absent from a participant mask.')
    return rows

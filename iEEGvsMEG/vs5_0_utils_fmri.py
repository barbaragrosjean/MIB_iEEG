"""Subject-level FIR profiles in MNI space, derived from the inspection notebook.

No plots or cross-modality temporal transformations are defined here.
"""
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


def fir_design(n_time, tr, events, lags, motion):
    frame_times = np.arange(n_time) * tr
    fir = np.zeros((n_time, 2 * len(lags)))
    for c, condition in enumerate(('old', 'new')):
        for onset in events.loc[events.condition.eq(condition), 'onset']:
            fir[:, c * len(lags):(c + 1) * len(lags)] += np.maximum(
                1 - np.abs((frame_times[:, None] - onset - lags[None, :]) / tr), 0)
    return np.column_stack([fir, motion, np.diff(motion, axis=0, prepend=motion[:1])])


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


def prepare_subject(fmri_root, subject, reference_file, params, cache_dir, recompute=False):
    """Cache only derived mean profiles, not the full registered 4D recording.

    Missing participants are errors: the selected MEG cohort is never silently reduced.
    """
    info = inspect_subject(fmri_root, subject, reference_file, params)
    cache = Path(cache_dir) / subject
    cache.mkdir(parents=True, exist_ok=True)
    profile_file, meta_file = cache / 'mean_profiles.npz', cache / 'manifest.json'
    if profile_file.exists() and meta_file.exists():
        manifest = json.loads(meta_file.read_text())
        if manifest.get('signature') == info['signature'] and manifest.get('size') == profile_file.stat().st_size:
            info['audit'] = manifest['audit']
            with np.load(profile_file) as values:
                return {key: values[key] for key in values.files}, info, profile_file
        if not recompute:
            raise ValueError(f'Stale fMRI preparation for {subject}; use --recompute.')
    image, tr, motion = info['image'], info['tr'], info['motion']
    # NIfTI stores TR as float32: arange(0, 21, 1.399999976) otherwise
    # introduces an unintended endpoint bin near 21 s.
    n_lags = int(np.ceil(params['response_window_seconds'] / tr - 1e-6))
    if n_lags < 2:
        raise ValueError('The response window must contain at least two FIR lags.')
    lags = np.arange(n_lags) * tr
    regressors = fir_design(image.shape[3], tr, info['events'], lags, motion)
    n_task = 2 * len(lags)
    with tempfile.TemporaryDirectory(prefix=f'vs5_{subject}_') as temp:
        temp = Path(temp)
        sigma = info['hp_sigma']
        if sigma is not None and sigma > 0:
            regfile, filtered = temp / 'regressors.nii.gz', temp / 'filtered.nii.gz'
            nib.save(nib.Nifti1Image(regressors.T[:, None, None, :].astype(np.float32), np.eye(4)), regfile)
            result = subprocess.run(['fslmaths', str(regfile), '-bptf', str(sigma), '-1', str(filtered)],
                                    capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f'FSL design filtering failed: {result.stderr}')
            regressors = nib.load(filtered).get_fdata()[:, 0, 0, :].T
        regressors -= regressors.mean(axis=0)
        u, s, _ = np.linalg.svd(regressors[:, n_task:], full_matrices=False)
        keep = s > s[0] * 1e-8 if len(s) else np.zeros(0, bool)
        design = np.column_stack([regressors[:, :n_task], u[:, keep], np.ones(image.shape[3])])
        norms = np.linalg.norm(design, axis=0)
        rank = np.linalg.matrix_rank(design)
        condition_number = np.linalg.cond(design / np.where(norms > 0, norms, 1))
        if rank != design.shape[1] or condition_number >= params['max_design_condition_number']:
            raise ValueError(f'{subject}: FIR not identifiable (rank {rank}/{design.shape[1]}, condition {condition_number}).')
        if image.shape[3] <= design.shape[1] + 20:
            raise ValueError(f'{subject}: insufficient residual degrees of freedom.')
        mask_image = nib.load(info['feat'] / 'mask.nii.gz')
        if mask_image.shape != image.shape[:3] or not np.allclose(mask_image.affine, image.affine):
            raise ValueError(f'{subject}: functional and mask grids differ.')
        mask = mask_image.get_fdata() > 0
        data = image.get_fdata(dtype=np.float32, caching='unchanged')[mask].T
        if not mask.any() or not np.isfinite(data).all():
            raise ValueError(f'{subject}: empty mask/nonfinite functional data.')
        data -= data.mean(axis=0)
        coefficients = np.linalg.pinv(design)[:n_task]
        native = np.zeros(image.shape[:3] + (n_task,), dtype=np.float32)
        # Bound regression working memory by processing feature chunks.
        rows = np.flatnonzero(mask.ravel())
        flattened = native.reshape(-1, n_task)
        chunk = params['feature_chunk']
        for start in range(0, len(rows), chunk):
            flattened[rows[start:start + chunk]] = (coefficients @ data[:, start:start + chunk]).T
        del data
        native_file = temp / 'profiles.nii.gz'
        nib.save(nib.Nifti1Image(native, image.affine), native_file)
        del native, flattened
        registered, registered_mask = temp / 'profiles_mni.nii.gz', temp / 'mask_mni.nii.gz'
        transform_image(native_file, registered, info, reference_file)
        transform_image(info['feat'] / 'mask.nii.gz', registered_mask, info, reference_file, nearest=True)
        reference = nib.load(reference_file)
        valid = (nib.load(registered_mask).get_fdata() > .5) & (reference.get_fdata() > 0)
        spatial_indices = np.flatnonzero(valid.ravel())
        ijk = np.column_stack(np.unravel_index(spatial_indices, reference.shape))
        coordinates = nib.affines.apply_affine(reference.affine, ijk)
        profiles = nib.load(registered).get_fdata(dtype=np.float32)[valid].T.reshape(2, len(lags), -1)
        if not len(spatial_indices) or not np.isfinite(profiles).all():
            raise ValueError(f'{subject}: empty/nonfinite MNI profiles.')
        # Always equal-weight condition means, independently of trial counts.
        result = dict(profiles=profiles.mean(axis=0).T.astype(np.float32), times=lags,
                      condition_profiles=profiles.transpose(0, 2, 1).astype(np.float32),
                      condition_labels=np.array(['old', 'new']),
                      coordinates=coordinates, voxel_index=spatial_indices,
                      affine=reference.affine, shape=np.array(reference.shape))
        info['audit'].update(design_rank=int(rank), design_condition_number=float(condition_number),
                             n_voxels=len(spatial_indices), condition_mode='average')
        temporary = cache / 'mean_profiles.tmp.npz'
        np.savez_compressed(temporary, **result)
        temporary.replace(profile_file)
        meta_file.write_text(json.dumps(dict(signature=info['signature'], inputs=info['inputs'],
                                            audit=info['audit'], size=profile_file.stat().st_size), indent=2))
    return result, info, profile_file

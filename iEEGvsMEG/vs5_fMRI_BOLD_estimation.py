"""One single-gamma amplitude per trial, estimated by OLS for each participant.

Save MNI beta maps, nuisance-adjusted measured BOLD, and the complete design.
Task predictions are reconstructed from design.npy @ betas.npy, without storing
a second full recording. Conditions retain all trials; no rank matching is used.
"""
from pathlib import Path
import json
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.stats import gamma

from vs5_0_utils_config import file_record, fingerprint, write_manifest, verify_manifest
from vs5_0_utils_fmri import (inspect_subject, transform_image, filter_design,
                            register_frames, atlas_source, spatial_metadata)


def trial_design(times, events, hrf, event_model):
    """One column per complete task event; HRF shape is fixed, not fitted."""
    t = np.arange(0, hrf['duration_seconds'] + hrf['dt_seconds']/2, hrf['dt_seconds'])
    delay, dispersion = hrf['delay_seconds'], hrf['dispersion_seconds']
    shape, scale = (delay/dispersion)**2, dispersion**2/delay
    h = gamma.pdf(t, a=shape, scale=scale)
    if not np.isfinite(h).all() or h.max() <= 0:
        raise ValueError('Invalid gamma HRF.')
    h /= h.max()
    integral = cumulative_trapezoid(h, t, initial=0)
    design = np.empty((len(times), len(events)))
    for r, event in enumerate(events.itertuples(index=False)):
        elapsed = times - event.onset
        if event_model == 'duration' and event.duration > 0:
            design[:, r] = (np.interp(elapsed, t, integral, left=0, right=integral[-1])
                            - np.interp(elapsed-event.duration, t, integral, left=0, right=integral[-1]))
        else:
            design[:, r] = np.interp(elapsed, t, h, left=0, right=0)
    return design, dict(shape=shape, scale_seconds=scale,
                        impulse_peak_seconds=max(0., (shape-1)*scale), normalization='unit peak of impulse HRF')


def ols_operator(task, nuisance, options):
    """Frisch–Waugh–Lovell OLS; reject unidentifiable or unstable trial designs."""
    nuisance = np.column_stack([nuisance, np.ones(len(task))])
    u, s, _ = np.linalg.svd(nuisance, full_matrices=False)
    nuisance_rank = int(np.sum(s > s[0]*np.finfo(float).eps*max(nuisance.shape)))
    q = u[:, :nuisance_rank]
    design = task - q @ (q.T @ task)
    norms = np.linalg.norm(design, axis=0)
    if (norms <= 1e-10).any():
        missing = np.flatnonzero(norms <= 1e-10).tolist()
        raise ValueError(f'Trial columns have no estimable response: {missing}. Check end-of-run onsets and event timing.')
    scaled = design / norms
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.sum(singular > singular[0]*np.finfo(float).eps*max(scaled.shape)))
    condition = float(singular[0]/singular[-1]) if rank == design.shape[1] else None
    residual_df = len(design) - nuisance_rank - rank
    if rank != design.shape[1] or condition is None or condition > options['max_design_condition_number']:
        raise ValueError(f'OLS trial design is not identifiable/stable: rank {rank}/{design.shape[1]}, condition {condition}. '
                         'Review the task design; no ridge or trial exclusion was applied automatically.')
    if residual_df < options['min_residual_df']:
        raise ValueError(f'Only {residual_df} residual degrees of freedom; review the single-trial design.')
    gram = scaled.T @ scaled
    np.fill_diagonal(gram, 0.)
    # Undo column scaling so saved coefficients correspond to the original HRF.
    operator = np.linalg.pinv(scaled) / norms[:, None]
    diagnostics = dict(estimator='OLS', n_observations=len(design), n_trials=design.shape[1],
                       task_rank=rank, nuisance_rank=nuisance_rank, residual_df=residual_df,
                       condition_number=condition, max_absolute_task_cosine=float(np.max(np.abs(gram))),
                       temporal_prewhitening=False, inferential_glm=False)
    return design, q, operator, singular, diagnostics


def prepare_subject(cfg, subject, recompute=False, onset_shift_seconds=None):
    from vs5_0_run_fmri import lock
    p = cfg['parameters']
    info = inspect_subject(p['fmri']['root'], subject, p['fmri']['reference'], p)
    atlas_image, atlas_labels, atlas_records = atlas_source(p['atlas'])
    code = [file_record(Path(__file__), True),
            file_record(Path(__file__).with_name('vs5_0_utils_fmri.py'), True),
            file_record(Path(__file__).with_name('vs5_0_utils_config.py'), True)]
    options = {k: v for k, v in p.items() if k not in ('pairing_dir', 'cache_dir')}
    if onset_shift_seconds is not None:
        if not np.isfinite(onset_shift_seconds):
            raise ValueError('Onset shift must be finite.')
        options = dict(options, onset_shift_seconds=float(onset_shift_seconds), save_reconstruction=True)
        code.append(file_record(Path(__file__).with_name('vs5_estimate_HRF.py'), True))
    signature = fingerprint(dict(source=info['inputs'], options=options, atlas=atlas_records, code=code))
    cache = Path(p['cache_dir']) / subject / signature
    with lock(Path(p['cache_dir']) / f'.{subject}.lock'):
        if cache.exists() and not recompute:
            verify_manifest(cache, signature)
            print(f'Reusing OLS estimate: {subject}', flush=True)
            return cache
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.ols_', dir=cache.parent) as temp:
            temporary = Path(temp)
            output = temporary / 'result'
            output.mkdir()
            image = info['image']
            mask_image = nib.load(info['feat'] / 'mask.nii.gz')
            if mask_image.shape != image.shape[:3] or not np.allclose(mask_image.affine, image.affine):
                raise ValueError('Functional image and mask grids differ.')
            mask = mask_image.get_fdata() > 0
            if not mask.any():
                raise ValueError('Empty native brain mask.')
            reference = nib.load(p['fmri']['reference'])
            registered = temporary / 'mask_mni.nii.gz'
            transform_image(info['feat'] / 'mask.nii.gz', registered, info, p['fmri']['reference'], nearest=True)
            valid = (nib.load(registered).get_fdata() > .5) & (reference.get_fdata() > 0)
            if not valid.any():
                raise ValueError('Empty registered brain mask.')
            metadata = spatial_metadata(valid, reference, atlas_image, atlas_labels)
            metadata.to_csv(output / 'features.csv', index=False)
            np.savez(output / 'spatial.npz', shape=reference.shape, affine=reference.affine)
            times = np.arange(image.shape[3])*info['tr'] + p['acquisition_time_offset_seconds']
            events = info['events'].sort_values('onset', kind='stable').reset_index(drop=True)
            events.insert(0, 'trial_index', np.arange(len(events)))
            if onset_shift_seconds is not None:
                events['original_onset'] = events['onset']
                events['onset_shift_seconds'] = float(onset_shift_seconds)
                events['onset'] = events['onset'] + onset_shift_seconds
            task, hrf_info = trial_design(times, events, p['hrf'], p['event_model'])
            # A single run's intercept is always present; no behavioral effect is treated as nuisance.
            nuisance = np.column_stack([info['motion'], np.diff(info['motion'], axis=0, prepend=info['motion'][:1])])
            filtered, nuisance = filter_design(task, nuisance, info['hp_sigma'], temporary)
            design, q, operator, singular, diagnostic = ols_operator(filtered, nuisance, p)
            np.save(output / 'raw_design.npy', task)
            np.save(output / 'filtered_design.npy', filtered)
            np.save(output / 'design.npy', design)
            np.save(output / 'nuisance_basis.npy', q)
            np.save(output / 'frame_times.npy', times)
            np.save(output / 'design_singular_values.npy', singular)
            events.to_csv(output / 'events.csv', index=False)
            data = image.get_fdata(dtype=np.float32, caching='unchanged')[mask].T
            if not np.isfinite(data).all():
                raise ValueError('Nonfinite BOLD samples.')
            native_beta = np.lib.format.open_memmap(temporary / 'beta.npy', mode='w+', dtype=np.float32,
                                                   shape=(len(events), int(mask.sum())))
            native_clean = np.lib.format.open_memmap(temporary / 'clean.npy', mode='w+', dtype=np.float32, shape=data.shape)
            sse = total = 0.
            for start in range(0, data.shape[1], p['feature_chunk']):
                stop = min(start + p['feature_chunk'], data.shape[1])
                y = data[:, start:stop].astype(float)
                if p['signal_units'] == 'percent_signal_change':
                    mean = y.mean(axis=0)
                    if (mean <= 1e-8).any():
                        raise ValueError('Percent signal change requires positive run means; use input units for already centered data.')
                    y = 100*(y/mean - 1)
                y -= q @ (q.T @ y)
                beta = operator @ y
                native_beta[:, start:stop] = beta
                native_clean[:, start:stop] = y
                sse += float(np.sum((y-design @ beta)**2))
                total += float(np.sum(y*y))
            del data
            native_beta.flush()
            native_clean.flush()
            beta = np.lib.format.open_memmap(output / 'betas.npy', mode='w+', dtype=np.float32,
                                            shape=(len(events), len(metadata)))
            clean = np.lib.format.open_memmap(output / 'clean.npy', mode='w+', dtype=np.float32,
                                             shape=(len(times), len(metadata)))
            print(f'Registering trial maps and nuisance-adjusted BOLD: {subject}', flush=True)
            register_frames(native_beta, mask, info, p['fmri']['reference'], valid, beta, p['registration_chunk_frames'])
            register_frames(native_clean, mask, info, p['fmri']['reference'], valid, clean, p['registration_chunk_frames'])
            beta.flush()
            clean.flush()
            if onset_shift_seconds is not None:
                reconstructed = np.lib.format.open_memmap(
                    output / 'reconstructed_signal.npy', mode='w+', dtype=np.float32,
                    shape=(len(times), len(metadata)))
                for start in range(0, len(metadata), p['feature_chunk']):
                    stop = min(start + p['feature_chunk'], len(metadata))
                    reconstructed[:, start:stop] = design @ beta[:, start:stop]
                reconstructed.flush()
                del reconstructed
            condition_means = np.stack([beta[events.condition.eq(c).to_numpy()].mean(axis=0, dtype=np.float64)
                                        for c in ('old', 'new')])
            np.save(output / 'condition_betas.npy', condition_means.astype(np.float32))
            del beta, clean, native_beta, native_clean
            diagnostic.update(fmri_subject=subject, hrf=hrf_info, source_audit=info['audit'],
                              signal_units=p['signal_units'], event_model=p['event_model'],
                              native_in_sample_r2=1-sse/total if total else None,
                              task_reconstruction='design.npy @ betas.npy; task design residualized against nuisance',
                              measured_control='clean.npy; identical nuisance projection, no task regression',
                              residual='clean.npy - design.npy @ betas.npy',
                              trial_counts={c: int(events.condition.eq(c).sum()) for c in ('old', 'new')})
            if onset_shift_seconds is not None:
                diagnostic.update(onset_shift_seconds=float(onset_shift_seconds),
                                  reconstructed_signal='reconstructed_signal.npy; frames by MNI features')
            (output / 'diagnostics.json').write_text(json.dumps(diagnostic, indent=2, allow_nan=False))
            (output / 'config_snapshot.json').write_text(json.dumps(cfg, indent=2))
            inputs = info['inputs'] + code + [r for r in atlas_records if 'path' in r]
            write_manifest(output, dict(signature=signature, inputs=inputs, analysis=cfg['analysis'], fmri_subject=subject))
            if cache.exists():
                from vs5_0_run_fmri import archive_result
                archive_result(cache)
            output.rename(cache)
    return cache


def run_estimation(cfg, pairing, destination, recompute=False, session=None):
    from vs5_0_utils_config import check_fmri_inputs, pairing_file
    correspondence, report = check_fmri_inputs(cfg, pairing)
    if not report.available.all():
        raise FileNotFoundError(f'Incomplete fMRI cohort for {pairing}; no subjects were dropped.\n{report.to_string(index=False)}')
    session = set() if session is None else session
    rows = []
    inputs = [file_record(pairing_file(cfg, pairing), True)]
    mapping = cfg['parameters']['fmri'].get('subject_map_csv')
    if mapping:
        inputs.append(file_record(mapping, True))
    for subject in correspondence.fmri_subject:
        key = (cfg['parameters']['cache_dir'], subject)
        cache = prepare_subject(cfg, subject, recompute and key not in session)
        session.add(key)
        rows.append(dict(fmri_subject=subject, cache=str(cache)))
        inputs.append(file_record(cache / 'manifest.json', True))
    table = correspondence.merge(pd.DataFrame(rows), on='fmri_subject', validate='one_to_one')
    table.to_csv(destination / 'subjects.csv', index=False)
    return inputs


if __name__ == '__main__':
    from vs5_0_run_fmri import main
    main(expected_analysis='vs5_fMRI_BOLD_estimation')

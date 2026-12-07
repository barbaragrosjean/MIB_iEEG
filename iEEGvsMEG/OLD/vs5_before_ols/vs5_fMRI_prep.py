"""Reusable participant-level fMRI preparation; no condition or pairing copies."""
from pathlib import Path
import json
import tempfile
import numpy as np
import pandas as pd
import nibabel as nib
from vs5_0_utils_config import file_record, fingerprint
from vs5_0_utils_fmri import inspect_subject, transform_image
import subprocess
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.stats import gamma


def lag_grid(stop, step):
    if not np.isfinite(stop) or not np.isfinite(step) or stop <= 0 or step <= 0:
        raise ValueError('Window endpoint and sampling interval must be positive.')
    count = int(np.ceil(stop / step - 1e-6))
    if count < 2:
        raise ValueError('The extraction window must contain at least two lag samples.')
    return np.arange(count) * step


def interpolation_plan(times, sample_times):
    """Linear interpolation with explicit boundary checks and no extrapolation."""
    times, sample_times = np.asarray(times), np.asarray(sample_times)
    if np.any(sample_times < times[0]) or np.any(sample_times > times[-1]):
        raise ValueError('Window exceeds acquired sampling times; extrapolation is forbidden.')
    right = np.searchsorted(times, sample_times, side='right').clip(1, len(times)-1)
    left = right - 1
    fraction = (sample_times-times[left]) / (times[right]-times[left])
    return left, right, fraction


def event_design(times, events, offsets, settings, trial_event_model):
    """One fixed-HRF column per trial or per trial × pitch position."""
    dt = settings['dt_seconds']
    t = np.arange(0, settings['duration_seconds'] + dt/2, dt)
    if settings['model'] == 'gamma':
        delay, dispersion = settings['delay_seconds'], settings['dispersion_seconds']
        h = gamma.pdf(t, a=(delay/dispersion)**2, scale=dispersion**2/delay)
    elif settings['model'] == 'spm':
        h = gamma.pdf(t, 6) - gamma.pdf(t, 16)/6
    else:
        raise ValueError('Choose gamma or spm HRF.')
    h /= h.max()
    integral = cumulative_trapezoid(h, t, initial=0)
    columns, descriptions = [], []
    for event_index, event in events.iterrows():
        for pitch, offset in enumerate(offsets):
            elapsed = np.asarray(times) - float(event.onset) - offset
            if trial_event_model == 'duration' and event.duration > 0:
                # Integrate the common HRF over the actual event duration.
                values = np.interp(elapsed, t, integral, left=0, right=integral[-1])
                values -= np.interp(elapsed-event.duration, t, integral, left=0, right=integral[-1])
            else:
                values = np.interp(elapsed, t, h, left=0, right=0)
            columns.append(values)
            descriptions.append(dict(event_index=int(event_index), condition=event.condition,
                                     pitch_position=pitch+1, offset_s=float(offset)))
    return np.column_stack(columns), pd.DataFrame(descriptions)


def filtered_design(task, nuisance, hp_sigma, temporary):
    joined = np.column_stack([task, nuisance])
    if hp_sigma is not None and hp_sigma > 0:
        source, target = temporary/'design.nii.gz', temporary/'design_filtered.nii.gz'
        nib.save(nib.Nifti1Image(joined.T[:, None, None, :].astype(np.float32), np.eye(4)), source)
        process = subprocess.run(['fslmaths', str(source), '-bptf', str(hp_sigma), '-1', str(target)],
                                 capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(f'Design filtering failed: {process.stderr}')
        joined = nib.load(target).get_fdata()[:, 0, 0, :].T
    joined -= joined.mean(axis=0)
    task, nuisance = joined[:, :task.shape[1]], joined[:, task.shape[1]:]
    u, s, _ = np.linalg.svd(np.column_stack([nuisance, np.ones(len(task))]), full_matrices=False)
    q = u[:, s > s[0] * 1e-10]
    return task, q


def ridge_operator(task, nuisance_basis, alpha):
    """Ridge on unit-L2 residualized task columns; nuisance is unpenalized."""
    residualized = task - nuisance_basis @ (nuisance_basis.T @ task)
    norms = np.linalg.norm(residualized, axis=0)
    absent = norms <= np.finfo(float).eps
    if absent.any() and alpha == 0:
        raise ValueError('An event regressor is absent or fully explained by nuisance terms; use ridge.')
    norms[absent] = 1.0  # Zero-information end-of-run columns have zero ridge amplitude.
    x = residualized / norms
    gram = x.T @ x
    eigenvalues = np.maximum(eigh(gram, eigvals_only=True), 0)
    tol = eigenvalues[-1] * np.finfo(float).eps * max(x.shape)
    rank = int(np.sum(eigenvalues > tol))
    condition = float(np.sqrt(eigenvalues[-1]/eigenvalues[0])) if eigenvalues[0] > tol else None
    if alpha == 0:
        if rank < x.shape[1] or condition is None or condition > 1e8:
            raise ValueError('HRF design is ill-conditioned; configure a positive ridge_alpha.')
        operator = np.linalg.pinv(x) / norms[:, None]
    else:
        operator = cho_solve(cho_factor(gram + alpha*np.eye(len(gram))), x.T) / norms[:, None]
    return operator, dict(n_regressors=x.shape[1], rank=rank, condition_number=condition,
                         ridge_alpha=alpha, n_unobservable_columns=int(absent.sum()), penalty='unit-L2 nuisance-residualized task columns',
                         effective_task_df=float(np.sum(eigenvalues/(eigenvalues+alpha))) if alpha else rank)


def balanced_trials(event_tables):
    count = min(int(table.condition.eq(c).sum()) for table in event_tables.values() for c in ('old','new'))
    if count < 1:
        raise ValueError('No common OLD/NEW trial pairs across the selected participants.')
    selections, rows = {}, []
    for subject, table in event_tables.items():
        selections[subject] = {}
        for condition in ('old','new'):
            indices = np.flatnonzero(table.condition.eq(condition).to_numpy())
            selections[subject][condition] = indices[:count]
            for rank, index in enumerate(indices):
                rows.append(dict(fmri_subject=subject, condition=condition, within_condition_rank=rank,
                                 source_window_row=int(index), onset_s=float(table.onset.iloc[index]),
                                 retained=rank<count, reason='retained' if rank<count else 'common_count_truncation'))
    return selections, pd.DataFrame(rows), count





def register_frames(frames, mask, info, reference_file, valid, output, frame_chunk):
    """Apply FEAT registration to bounded batches of native spatial frames."""
    with tempfile.TemporaryDirectory(prefix='vs5_registration_') as temporary:
        temporary = Path(temporary)
        rows = np.flatnonzero(mask.ravel())
        for start in range(0, len(frames), frame_chunk):
            stop = min(start+frame_chunk, len(frames))
            volume = np.zeros(mask.shape+(stop-start,), np.float32)
            volume.reshape(-1, stop-start)[rows] = frames[start:stop].T
            source, target = temporary/'native.nii.gz', temporary/'mni.nii.gz'
            nib.save(nib.Nifti1Image(volume, info['image'].affine), source)
            transform_image(source, target, info, reference_file)
            output[start:stop] = nib.load(target).get_fdata(dtype=np.float32, caching='unchanged')[valid].T


def prepare_subject(root, subject, reference_file, options, lags, cache_root, recompute=False):
    """Persist MNI amplitudes/templates and extraction metadata, never BOLD windows.

    Cache keys include source provenance and preparation settings, but exclude
    condition mode, spatial construction and pairing. Identical valid entries
    are reused even on --recompute of downstream stages.
    """
    from vs5_0_run_fmri import lock
    info = inspect_subject(root, subject, reference_file, options)
    code = [file_record(Path(__file__), True),
            file_record(Path(__file__).with_name('vs5_0_utils_fmri.py'), True)]
    signature = fingerprint(dict(inspected=info['signature'], options=options, lags=lags.tolist(), code=code))
    cache = Path(cache_root)/subject/signature
    with lock(Path(cache_root)/f'.{subject}.lock'):
        if cache.exists():
            manifest = json.loads((cache/'manifest.json').read_text())
            if all((cache/f['name']).is_file() and (cache/f['name']).stat().st_size == f['size'] for f in manifest['files']):
                return cache, info
            if not recompute:
                raise ValueError(f'Incomplete preparation cache {cache}; use --recompute.')
            # Keep damaged entries reviewable rather than deleting participant data.
            from datetime import datetime, timezone
            cache.rename(cache.with_name(signature+'_incomplete_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.prepare_', dir=cache.parent) as temp:
            temporary=Path(temp); output=temporary/'result';output.mkdir()
            image=info['image']; mask_image=nib.load(info['feat']/'mask.nii.gz')
            if mask_image.shape != image.shape[:3] or not np.allclose(mask_image.affine,image.affine):
                raise ValueError('Functional image and brain mask grids differ.')
            mask=mask_image.get_fdata()>0
            if not mask.any():raise ValueError('Empty functional mask.')
            reference=nib.load(reference_file)
            registered=temporary/'mask_mni.nii.gz'
            transform_image(info['feat']/'mask.nii.gz',registered,info,reference_file,nearest=True)
            valid=(nib.load(registered).get_fdata()>.5)&(reference.get_fdata()>0)
            if not valid.any():raise ValueError(f'{subject}: empty registered mask.')
            indices=np.flatnonzero(valid.ravel());ijk=np.column_stack(np.unravel_index(indices,reference.shape))
            coordinates=ijk@reference.affine[:3,:3].T+reference.affine[:3,3]
            np.savez(output/'spatial.npz',voxel_index=indices,coordinates=coordinates,shape=reference.shape,affine=reference.affine,lags=lags)
            frame_times=np.arange(image.shape[3])*info['tr']+options['acquisition_time_offset_seconds']
            events=info['events'].sort_values('onset',kind='stable').reset_index(drop=True).copy()
            events['event_index']=np.arange(len(events))
            events['complete_window']=(events.onset+lags[0]>=frame_times[0])&(events.onset+lags[-1]<=frame_times[-1])
            events['next_onset_s']=events.onset.shift(-1)
            events['next_event_within_window']=(events.next_onset_s-events.onset)<options['window_seconds']
            kept=events.loc[events.complete_window].reset_index(drop=True)
            if any(not kept.condition.eq(c).any() for c in ('old','new')):
                raise ValueError(f'{subject}: no complete windows in at least one condition.')
            events.to_csv(output/'all_events.csv',index=False);kept.to_csv(output/'events.csv',index=False)
            left,right,fraction=interpolation_plan(frame_times,kept.onset.to_numpy()[:,None]+lags)
            np.savez(output/'extraction.npz',left=left,right=right,fraction=fraction,frame_times=frame_times)
            settings=dict(options=options,source_image=str(info['feat']/'filtered_func_data.nii.gz'),
                          source_mask=str(info['feat']/'mask.nii.gz'),reference=str(reference_file),transform=str(info['transform']))
            (output/'source.json').write_text(json.dumps(settings,indent=2))
            diagnostics={}
            fitted=[m for m in options['models'] if m!='signal']
            # The full source run is loaded once; additional regression arrays are chunked.
            if fitted:
                data=image.get_fdata(dtype=np.float32,caching='unchanged')[mask].T
                if not np.isfinite(data).all():raise ValueError('Nonfinite BOLD samples.')
                motion=info['motion']; nuisance=np.column_stack([motion,np.diff(motion,axis=0,prepend=motion[:1])])
                for model in fitted:
                    offsets=[0.] if model=='hrf_trial' else options['pitch_offsets_seconds']
                    event_model=options['trial_event_model'] if model=='hrf_trial' else 'impulse'
                    unfiltered,columns=event_design(frame_times,events,offsets,options['hrf'],event_model)
                    task,q=filtered_design(unfiltered,nuisance,info['hp_sigma'],temporary)
                    operator,diagnostic=ridge_operator(task,q,options['ridge_alpha'])
                    native=np.lib.format.open_memmap(temporary/'amplitudes_native.npy',mode='w+',dtype=np.float32,
                               shape=(len(kept)*len(offsets),int(mask.sum())))
                    sse=total=0.
                    residualized_task=task-q@(q.T@task)
                    for start in range(0,data.shape[1],options['feature_chunk']):
                        stop=min(start+options['feature_chunk'],data.shape[1]);y=data[:,start:stop].astype(float)
                        y-=q@(q.T@y);beta=operator@y
                        native[:,start:stop]=beta.reshape(len(events),len(offsets),-1)[kept.event_index].reshape(len(native),-1)
                        sse+=float(np.sum((y-residualized_task@beta)**2));total+=float(np.sum(y*y))
                    amplitudes=np.lib.format.open_memmap(output/f'{model}_amplitudes.npy',mode='w+',dtype=np.float32,
                                   shape=(len(kept),len(offsets),len(indices)))
                    register_frames(native,mask,info,reference_file,valid,amplitudes.reshape(-1,len(indices)),options['registration_chunk_frames'])
                    amplitudes.flush();del amplitudes,native
                    template=[]
                    for event_index in kept.event_index:
                        single=events.iloc[[event_index]].copy();single['onset']=0.
                        template.append(event_design(lags,single,offsets,options['hrf'],event_model)[0])
                    np.save(output/f'{model}_templates.npy',np.asarray(template,dtype=np.float32))
                    columns.to_csv(output/f'{model}_regressors.csv',index=False)
                    diagnostic.update(in_sample_r2_after_nuisance=1-sse/total if total else None,
                                      target_component_only=True,hrf_shape_fitted=False,event_model=event_model)
                    diagnostics[model]=diagnostic
                del data
            audit=dict(info['audit'],models=diagnostics,window_seconds=options['window_seconds'],
                       pitch_timing_provisional=options['pitch_timing_provisional'],storage='amplitudes and metadata; no persistent trial windows')
            (output/'audit.json').write_text(json.dumps(audit,indent=2))
            manifest=dict(signature=signature,inputs=info['inputs'],files=[dict(name=f.name,size=f.stat().st_size) for f in output.iterdir()])
            (output/'manifest.json').write_text(json.dumps(manifest,indent=2));output.rename(cache)
    return cache,info


def materialize_windows(cache, model, destination, chunk=2048):
    """Create a temporary disk array for one model; caller owns its lifetime."""
    cache,destination=Path(cache),Path(destination)
    settings=json.loads((cache/'source.json').read_text());options=settings['options']
    events=pd.read_csv(cache/'events.csv')
    with np.load(cache/'spatial.npz') as spatial:
        lags=spatial['lags'];indices=spatial['voxel_index'];shape=tuple(spatial['shape'])
    output=np.lib.format.open_memmap(destination,mode='w+',dtype=np.float32,shape=(len(events),len(lags),len(indices)))
    if model!='signal':
        beta=np.load(cache/f'{model}_amplitudes.npy',mmap_mode='r');templates=np.load(cache/f'{model}_templates.npy')
        for start in range(0,len(indices),chunk):
            stop=min(start+chunk,len(indices));output[:,:,start:stop]=np.einsum('elp,epv->elv',templates,beta[:,:,start:stop])
    else:
        image=nib.load(settings['source_image']);mask=nib.load(settings['source_mask']).get_fdata()>0
        data=image.get_fdata(dtype=np.float32,caching='unchanged')[mask].T
        if not np.isfinite(data).all():raise ValueError('Nonfinite BOLD samples.')
        if options['demean_run']:data-=data.mean(axis=0,dtype=np.float64)
        with np.load(cache/'extraction.npz') as plan:
            left,right,fraction=plan['left'],plan['right'],plan['fraction']
        # Only one registration batch of raw windows exists in memory.
        valid=np.zeros(shape,bool);valid.ravel()[indices]=True
        info=dict(image=image,transform=Path(settings['transform']))
        for start in range(0,len(events)*len(lags),options['registration_chunk_frames']):
            stop=min(start+options['registration_chunk_frames'],len(events)*len(lags))
            a=left.ravel()[start:stop];b=right.ravel()[start:stop];f=fraction.ravel()[start:stop,None]
            frames=data[a]*(1-f)+data[b]*f
            register_frames(frames,mask,info,settings['reference'],valid,output.reshape(-1,len(indices))[start:stop],options['registration_chunk_frames'])
    output.flush();del output
    return destination

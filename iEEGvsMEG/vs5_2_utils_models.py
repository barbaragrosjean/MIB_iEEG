"""Measured 7-s windows and fixed-HRF reconstructions, followed by trial-window PCA.

Trials are ordered within condition, truncated to a common count across subjects,
and participants are concatenated along features. Ordinal pairing is not evidence
that the same stimulus was presented on the same trial number across subjects.
"""
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.stats import gamma

from vs5_0_utils_config import file_record, fingerprint
from vs5_0_utils_fmri import inspect_subject, transform_image

MODELS = ('signal', 'hrf_trial', 'hrf_pitch')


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


def prepare_model_subject(info, reference_file, options, lags, cache_root, recompute=False):
    """Cache source windows on the MNI grid. Reconstruct only the target event."""
    subject = info['feat'].parent.name
    cache = Path(cache_root)/subject
    manifest_path = cache/'manifest.json'
    signature = fingerprint(dict(inspected=info['signature'], options=options, lags=lags.tolist(),
                                 code=file_record(__file__, True), schema=1))
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        valid = all((cache/r['name']).is_file() and (cache/r['name']).stat().st_size == r['size']
                    for r in manifest['files'])
        if manifest['signature'] == signature and valid and not recompute:
            return cache, manifest
        if not recompute:
            raise ValueError(f'Stale model-window preparation for {subject}; use --recompute.')
    cache.parent.mkdir(parents=True, exist_ok=True)
    image = info['image']
    events = info['events'].sort_values('onset', kind='stable').reset_index(drop=True).copy()
    events['event_index'] = np.arange(len(events))
    frame_times = np.arange(image.shape[3])*info['tr'] + options['acquisition_time_offset_seconds']
    complete = ((events.onset.to_numpy()+lags[0] >= frame_times[0]) &
                (events.onset.to_numpy()+lags[-1] <= frame_times[-1]))
    events['complete_window'] = complete
    events['next_onset_s'] = events.onset.shift(-1)
    events['next_event_within_window'] = (events.next_onset_s-events.onset) < options['window_seconds']-1e-8
    kept = events.loc[complete].copy().reset_index(drop=True)
    if any(not kept.condition.eq(c).any() for c in ('old', 'new')):
        raise ValueError(f'{subject}: at least one condition has no complete 7-s window.')
    sample_times = kept.onset.to_numpy()[:, None] + lags
    left, right, fraction = interpolation_plan(frame_times, sample_times)
    mask_image = nib.load(info['feat']/'mask.nii.gz')
    if image.shape[:3] != mask_image.shape or not np.allclose(image.affine, mask_image.affine):
        raise ValueError('Functional image and mask grids differ.')
    mask = mask_image.get_fdata() > 0
    data = image.get_fdata(dtype=np.float32, caching='unchanged')[mask].T
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite BOLD samples inside the brain mask.')
    if options['demean_run']:
        data -= data.mean(axis=0, dtype=np.float64)
    models, diagnostics, operators, templates, nuisance_bases, task_designs = options['models'], {}, {}, {}, {}, {}
    with tempfile.TemporaryDirectory(prefix=f'.{subject}_', dir=cache.parent) as temp:
        temporary = Path(temp)
        output = temporary/'result'
        output.mkdir()
        events.to_csv(output/'all_events.csv', index=False)
        kept.to_csv(output/'events.csv', index=False)
        motion = info['motion']
        nuisance = np.column_stack([motion, np.diff(motion, axis=0, prepend=motion[:1])])
        for model in models:
            if model == 'signal':
                continue
            offsets = [0.] if model == 'hrf_trial' else options['pitch_offsets_seconds']
            event_model = options['trial_event_model'] if model == 'hrf_trial' else 'impulse'
            unfiltered, columns = event_design(frame_times, events, offsets, options['hrf'], event_model)
            task, q = filtered_design(unfiltered, nuisance, info['hp_sigma'], temporary)
            operator, diagnostic = ridge_operator(task, q, options['ridge_alpha'])
            # Templates refer to each target trial only, not the summed fitted run.
            template = []
            for event_index in kept.event_index:
                single = events.iloc[[event_index]].copy()
                single['onset'] = 0.
                block, _ = event_design(lags, single, offsets, options['hrf'], event_model)
                template.append(block)
            templates[model] = np.asarray(template)
            operators[model], nuisance_bases[model], task_designs[model] = operator, q, task
            diagnostic.update(hrf_shape_fitted=False, amplitudes='per_trial' if model=='hrf_trial' else 'per_trial_and_pitch',
                              target_component_only=True, trial_event_model=event_model)
            diagnostics[model] = diagnostic
            columns.to_csv(output/f'{model}_regressors.csv', index=False)
            np.savez_compressed(output/f'{model}_design.npz', times=frame_times, task=task)
        # Native masked epochs are temporary disk arrays; chunks bound working memory.
        native = {model:np.lib.format.open_memmap(temporary/f'{model}_native.npy', mode='w+', dtype=np.float32,
                  shape=(len(kept), len(lags), data.shape[1])) for model in models}
        errors = {model:[0.,0.] for model in models if model!='signal'}
        for start in range(0, data.shape[1], options['feature_chunk']):
            stop = min(start+options['feature_chunk'], data.shape[1])
            y = data[:, start:stop].astype(float)
            if 'signal' in native:
                native['signal'][:, :, start:stop] = y[left]*(1-fraction[...,None]) + y[right]*fraction[...,None]
            for model, operator in operators.items():
                q = nuisance_bases[model]
                residual = y-q@(q.T@y)
                beta = operator@residual
                count = 1 if model=='hrf_trial' else len(options['pitch_offsets_seconds'])
                event_beta = beta.reshape(len(events), count, -1)[kept.event_index.to_numpy()]
                native[model][:, :, start:stop] = np.einsum('elp,epv->elv', templates[model], event_beta)
                task = task_designs[model]
                residualized_task = task-q@(q.T@task)
                error = residual-residualized_task@beta
                errors[model][0] += float(np.sum(error**2))
                errors[model][1] += float(np.sum(residual**2))
        del data
        for model, (sse, total) in errors.items():
            diagnostics[model]['in_sample_r2_after_nuisance'] = 1-sse/total if total else None
        reference = nib.load(reference_file)
        registered_mask = temporary/'mask_mni.nii.gz'
        transform_image(info['feat']/'mask.nii.gz', registered_mask, info, reference_file, nearest=True)
        valid = (nib.load(registered_mask).get_fdata()>.5) & (reference.get_fdata()>0)
        indices = np.flatnonzero(valid.ravel())
        if not len(indices):
            raise ValueError(f'{subject}: empty registered mask.')
        ijk = np.column_stack(np.unravel_index(indices, reference.shape))
        coordinates = ijk@reference.affine[:3,:3].T + reference.affine[:3,3]
        np.savez(output/'spatial.npz', voxel_index=indices, coordinates=coordinates, affine=reference.affine,
                 shape=reference.shape, lags=lags)
        native_rows = np.flatnonzero(mask.ravel())
        n_frames = len(kept)*len(lags)
        for model in models:
            source = native[model]
            source.flush()
            target = np.lib.format.open_memmap(output/f'{model}.npy', mode='w+', dtype=np.float32,
                       shape=(len(kept), len(lags), len(indices)))
            source_frames = source.reshape(n_frames, -1)
            target_frames = target.reshape(n_frames, -1)
            for start in range(0, n_frames, options['registration_chunk_frames']):
                stop = min(start+options['registration_chunk_frames'], n_frames)
                volume = np.zeros(image.shape[:3]+(stop-start,), dtype=np.float32)
                volume.reshape(-1, stop-start)[native_rows] = source_frames[start:stop].T
                source_file, target_file = temporary/'native.nii.gz', temporary/'registered.nii.gz'
                nib.save(nib.Nifti1Image(volume, image.affine), source_file)
                transform_image(source_file, target_file, info, reference_file)
                target_frames[start:stop] = nib.load(target_file).get_fdata(dtype=np.float32, caching='unchanged')[valid].T
            target.flush()
            del target_frames, target, source_frames
        native.clear()
        info['audit'].update(models=diagnostics, source='preprocessed measured BOLD for signal; target-event fitted BOLD for HRF models',
                             demean_run=options['demean_run'], window_seconds=options['window_seconds'],
                             pitch_timing_provisional=options['pitch_timing_provisional'])
        (output/'audit.json').write_text(json.dumps(info['audit'], indent=2))
        files = [dict(name=p.name,size=p.stat().st_size) for p in output.iterdir() if p.is_file()]
        manifest = dict(signature=signature, files=files, inputs=info['inputs'])
        (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
        if cache.exists():
            # A staging result is complete before replacing a stale derived cache.
            previous = cache.parent/f'.{subject}_previous'
            if previous.exists():
                raise ValueError(f'Unresolved previous cache: {previous}')
            cache.rename(previous)
            output.rename(cache)
            shutil.rmtree(previous)
        else:
            output.rename(cache)
    return cache, manifest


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


def model_feature_chunks(caches, selections, model, condition_mode, chunk_size):
    offset = 0
    for subject, cache in caches.items():
        data = np.load(cache/f'{model}.npy', mmap_mode='r')
        for start in range(0, data.shape[2], chunk_size):
            stop = min(start+chunk_size, data.shape[2])
            # Slice features before fancy-indexing trials to avoid copying all voxels.
            block = data[:,:,start:stop]
            old = np.asarray(block[selections[subject]['old']], dtype=float)
            new = np.asarray(block[selections[subject]['new']], dtype=float)
            if condition_mode == 'average':
                fitted = ((old+new)/2).reshape(-1, stop-start)
            else:
                fitted = np.concatenate([old,new],axis=0).reshape(-1, stop-start)
            yield offset+start, offset+stop, fitted, old, new
        offset += data.shape[2]


def fit_model_pca(folder, caches, selections, model, lags, n_trials, params):
    """Exact observation-Gram PCA over participant-concatenated voxel features."""
    folder.mkdir(parents=True, exist_ok=True)
    mode = params['condition_mode']
    n = n_trials*len(lags)*(1 if mode=='average' else 2)
    if 3*n*n*8/2**30 > params['max_gram_gib']:
        raise MemoryError('PCA observation-Gram budget exceeded.')
    gram = np.zeros((n,n))
    n_features = 0
    for start,stop,x,_,_ in model_feature_chunks(caches,selections,model,mode,params['feature_chunk']):
        x -= x.mean(axis=0)
        gram += x@x.T
        n_features = stop
    total = float(np.trace(gram))
    if total <= 0:
        raise ValueError(f'{model}: no variance for PCA.')
    scale = np.sqrt((n-1)/total) if params['block_scaling'] else 1.
    eigenvalues,u = eigh(gram*scale**2)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues,u = np.maximum(eigenvalues[order],0),u[:,order]
    keep = eigenvalues > eigenvalues[0]*np.finfo(float).eps*max(n,n_features)
    rank = int(keep.sum())
    k = min(params['n_components'], rank)
    if not k:
        raise ValueError(f'{model}: no nonzero components.')
    if k < params['n_components']:
        warnings.warn(f'{model}: only {k} supported components.')
    singular = np.sqrt(eigenvalues[:k]); u=u[:,:k]
    scores = u*singular
    weights = np.lib.format.open_memmap(folder/'weights.npy', mode='w+', dtype=np.float32,shape=(n_features,k))
    conditions = np.zeros((2,n_trials,len(lags),k))
    for start,stop,x,old,new in model_feature_chunks(caches,selections,model,mode,params['feature_chunk']):
        mean = x.mean(axis=0)
        x -= mean
        w = (x*scale).T@u/singular
        weights[start:stop] = w
        conditions[0] += ((old-mean)@w)*scale
        conditions[1] += ((new-mean)@w)*scale
    reproduced = conditions.mean(axis=0).reshape(n,k) if mode=='average' else conditions.reshape(n,k)
    if not np.allclose(reproduced,scores,rtol=1e-6,atol=1e-7):
        raise ValueError('Condition projections do not reproduce the fitted PCA scores.')
    # One shared orientation per component; signs have no physiological meaning.
    extreme = np.zeros(k)
    for start in range(0,n_features,params['feature_chunk']):
        w = weights[start:start+params['feature_chunk']]
        candidate = w[np.argmax(np.abs(w),axis=0),np.arange(k)]
        replace = np.abs(candidate)>np.abs(extreme);extreme[replace]=candidate[replace]
    signs=np.where(extreme<0,-1.,1.)
    for start in range(0,n_features,params['feature_chunk']):
        weights[start:start+params['feature_chunk']] *= signs
    weights.flush()
    np.savez_compressed(folder/'pca.npz', scores=scores*signs, condition_scores=conditions*signs,
                        condition_mean_scores=conditions.mean(axis=1)*signs, condition_labels=['old','new'],
                        lags=lags, explained_variance_ratio=eigenvalues[:k]/(total*scale**2),
                        explained_variance=eigenvalues[:k]/(n-1), dataset_scale=scale,
                        n_features=n_features,n_observations=n,n_trials_per_condition=n_trials,
                        condition_mode=mode, rank=rank,
                        effective_dimensionality=total**2/float(np.sum(gram**2)))
    return dict(model=model,n_components=k,n_features=n_features,n_observations=n,rank=rank)


def run_models(cfg, pairing, folder, recompute=False):
    """Standalone vs5 stage; reads construction SETTINGS, not legacy FIR outputs."""
    from vs0_utils_load_and_config import read_matched_pairs
    from vs5_0_utils_config import read_config, pairing_files, subject_correspondence, require_fmri_inputs
    from vs5_1_utils_analysis import atlas_metadata
    from vs5_0_run_fmri import lock
    p = cfg['parameters']
    source_cfg = read_config(p['construction_config'])
    source = source_cfg['parameters']
    if p['pairing_dir'] != source['pairing_dir']:
        raise ValueError('Model preparation and construction settings must reference the same pairings.')
    require_fmri_inputs(source_cfg,pairing)
    pair_files = pairing_files(source_cfg,pairing)
    pairs = read_matched_pairs(pair_files[0])
    correspondence=subject_correspondence(pairs,source['fmri'].get('subject_map_csv'))
    correspondence.to_csv(folder/'participants.csv',index=False)
    inputs=[file_record(path,True) for path in (*pair_files,p['construction_config'])]
    options=p['preparation'].copy();options['models']=p['models'];options['feature_chunk']=p['feature_chunk']
    infos={s:inspect_subject(source['fmri']['root'],s,source['fmri']['reference'],options)
           for s in correspondence.fmri_subject}
    step=p['lag_step_seconds'] or next(iter(infos.values()))['tr']
    lags=lag_grid(options['window_seconds'],step)
    caches={};events={};spatials={};feature_frames=[];audits={}
    with lock(Path(p['cache_dir'])/'.models.lock'):
        for subject,info in infos.items():
            print(f'Preparing three-model fMRI windows: {subject}',flush=True)
            cache,manifest=prepare_model_subject(info,source['fmri']['reference'],options,lags,p['cache_dir'],recompute)
            caches[subject]=cache;events[subject]=pd.read_csv(cache/'events.csv')
            with np.load(cache/'spatial.npz') as data:
                spatials[subject]={key:data[key] for key in data.files}
            metadata=pd.DataFrame(spatials[subject]['coordinates'],columns=['x','y','z'])
            metadata['voxel_index']=spatials[subject]['voxel_index'];metadata['fmri_subject']=subject
            feature_frames.append(atlas_metadata(metadata,source['atlas']))
            audits[subject]=json.loads((cache/'audit.json').read_text())
            inputs += info['inputs']+[file_record(cache/'manifest.json',True)]
            inputs += [file_record(cache/record['name']) for record in manifest['files']]
    selections,trial_audit,count=balanced_trials(events)
    trial_audit.to_csv(folder/'trial_selection.csv',index=False)
    features=pd.concat(feature_frames,ignore_index=True);features['feature_index']=np.arange(len(features))
    features.to_csv(folder/'features.csv',index=False)
    summaries=[]
    for model in p['models']:
        print(f'Fitting {model}: {count} paired trials per condition, {len(lags)} lags, condition={p["condition_mode"]}',flush=True)
        summaries.append(fit_model_pca(folder/model,caches,selections,model,lags,count,p))
    pd.DataFrame(summaries).to_csv(folder/'model_index.csv',index=False)
    # A small saved measured/model comparison, read before any legacy notebook cells.
    preview_subject=next(iter(caches))
    preview={}
    preview_count=min(p['preview_voxels'],len(spatials[preview_subject]['voxel_index']))
    for model in p['models']:
        source_array=np.load(caches[preview_subject]/f'{model}.npy',mmap_mode='r')[:,:,:preview_count]
        preview[model]=np.stack([source_array[selections[preview_subject][c]] for c in ('old','new')])
    np.savez_compressed(folder/'preparation_preview.npz',**preview,lags=lags,models=p['models'],
                        condition_labels=['old','new'],fmri_subject=preview_subject,
                        coordinates=spatials[preview_subject]['coordinates'][:preview_count])
    (folder/'preparation_audit.json').write_text(json.dumps(audits,indent=2))
    (folder/'interpretation.json').write_text(json.dumps(dict(condition_mode=p['condition_mode'],
        subject_concatenation='features', trial_concatenation='chronological ordinal pairing, common count across all subjects/conditions',
        trial_identity_matched=False, window_seconds=options['window_seconds'], endpoint='exclusive',
        n_trials_per_condition=count, n_lags=len(lags), pitch_timing_provisional=options['pitch_timing_provisional'],
        raw_signal='preprocessed measured BOLD; run-demeaned if configured',
        hrf_signal='target-event component only; fixed HRF shape; per-trial ridge-fitted amplitudes',
        warning='Reconstructed HRF signals are model-dependent. Fixed shape constrains mean response shape; pitch amplitudes can be highly collinear.'),indent=2))
    for key in ('maps','labels'):
        if source['atlas'].get(key):inputs.append(file_record(source['atlas'][key],True))
    if source['fmri'].get('subject_map_csv'):inputs.append(file_record(source['fmri']['subject_map_csv'],True))
    if not source['atlas'].get('maps'):
        from nilearn.datasets import fetch_atlas_aal
        inputs.append(file_record(fetch_atlas_aal(version='SPM12').maps))
    return list({record['path']:record for record in inputs}.values()), 'complete'

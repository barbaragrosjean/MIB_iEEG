"""Stage orchestration for preparation -> spatial construction -> PCA."""
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import tempfile
import shutil
import numpy as np
import pandas as pd
from vs5_0_utils_config import (read_config, file_record, fingerprint, verify_manifest,
    write_manifest, require_fmri_inputs, pairing_files)
from vs5_fMRI_prep import prepare_subject, lag_grid, balanced_trials, materialize_windows
from vs5_fMRI_construct import (construct_mappings, feature_chunks, construct_electrophysiology,
                                 electrode_loadings, save_configuration_comparisons)
from vs5_fMRI_pca import fit_pca
from vs5_1_utils_analysis import atlas_metadata


def array_record(value):
    value=np.ascontiguousarray(value)
    return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.tobytes()).hexdigest())


def text_digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def records(folder):
    return [file_record(f, f.suffix in ('.json','.csv')) for f in sorted(Path(folder).rglob('*')) if f.is_file()]


def load_prepared(folder):
    table=pd.read_csv(Path(folder)/'prepared.csv',dtype={'fmri_subject':str})
    caches={row.fmri_subject:Path(row.cache) for row in table.itertuples(index=False)}
    return caches


def prepare(cfg,pairing,folder,recompute=False):
    p=cfg['parameters'];correspondence=require_fmri_inputs(cfg,pairing)
    correspondence=correspondence.sort_values('fmri_subject').reset_index(drop=True)
    correspondence.to_csv(folder/'participants.csv',index=False)
    options=dict(p['preparation'],models=p['models'],feature_chunk=p['feature_chunk'])
    # Fix one common lag grid across pairings; null means require matching native TRs.
    step=p['lag_step_seconds']
    if step is None:
        import nibabel as nib
        trs=[float(nib.load(Path(p['fmri']['root'])/s/f'{s}.feat'/'filtered_func_data.nii.gz').header.get_zooms()[3]) for s in correspondence.fmri_subject]
        if not np.allclose(trs,trs[0],rtol=1e-6):raise ValueError('Different TRs: configure a common lag_step_seconds.')
        step=round(trs[0],6)
    lags=lag_grid(options['window_seconds'],step)
    rows=[];inputs=[file_record(f,True) for f in pairing_files(cfg,pairing)]
    for subject in correspondence.fmri_subject:
        print(f'Preparing/reusing fMRI {subject}',flush=True)
        cache,info=prepare_subject(p['fmri']['root'],subject,p['fmri']['reference'],options,lags,p['cache_dir'],recompute)
        rows.append(dict(fmri_subject=subject,cache=str(cache)))
        inputs+=info['inputs']+records(cache)
    pd.DataFrame(rows).to_csv(folder/'prepared.csv',index=False)
    (folder/'interpretation.json').write_text(json.dumps(dict(window_seconds=options['window_seconds'],endpoint='exclusive',lags=lags.tolist(),
        models=p['models'],condition_modes=p['condition_modes'],conditions_saved_separately=True,
        trial_identity_matched=False,pitch_timing_provisional=options['pitch_timing_provisional'],
        storage='participant amplitudes and extraction metadata; trial windows are temporary'),indent=2))
    return inputs,'complete'


def construct(cfg,pairing,folder,parent,recompute=False):
    from vs5_0_run_fmri import lock
    import os
    p=cfg['parameters'];prep_cfg=read_config(p['preparation_config'])
    available=prep_cfg['parameters']['models']
    if not set(p['models'])<=set(available):raise ValueError('Requested model was not prepared.')
    caches=load_prepared(parent);spatials={};events={};inputs=records(parent)
    for subject,cache in caches.items():
        with np.load(cache/'spatial.npz') as data:spatials[subject]={key:data[key] for key in data.files}
        events[subject]=pd.read_csv(cache/'events.csv')
    first=next(iter(spatials.values()))
    if any(not np.array_equal(s['lags'],first['lags']) or not np.array_equal(s['shape'],first['shape']) or not np.allclose(s['affine'],first['affine']) for s in spatials.values()):
        raise ValueError('Prepared participants differ in time or MNI grid.')
    selections,audit,count=balanced_trials(events)
    audit.to_csv(folder/'trial_selection.csv',index=False)
    np.savez(folder/'trial_indices.npz',**{f'{s}_{c}':v for s,d in selections.items() for c,v in d.items()},lags=first['lags'],n_trials=count)
    correspondence=pd.read_csv(parent/'participants.csv',dtype=str);correspondence.to_csv(folder/'participants.csv',index=False)
    # Use already validated electrode correspondence; no electrophysiological recordings are loaded.
    elect_file=pairing_files(prep_cfg,pairing)[1];inputs.append(file_record(elect_file,True))
    electrodes=pd.read_csv(elect_file,dtype={'ieeg_subject':str,'meg_subject':str})
    needed={'ieeg_subject','meg_subject','channel_index','ieeg_x','ieeg_y','ieeg_z'}
    if not needed<=set(electrodes):raise ValueError('Incomplete electrode correspondence.')
    assigned=dict(zip(correspondence.ieeg_subject,correspondence.meg_subject))
    if not electrodes.meg_subject.eq(electrodes.ieeg_subject.map(assigned)).all():raise ValueError('Electrode and demographic pairing disagree.')
    electrodes=electrodes.rename(columns={'ieeg_x':'x','ieeg_y':'y','ieeg_z':'z'})
    outputs,mapping_audit=construct_mappings(spatials,correspondence,electrodes,p['configurations'],p['seed'])
    atlas=prep_cfg['parameters']['atlas']
    ordered=electrodes.sort_values(['ieeg_subject','channel_index'],kind='stable').reset_index(drop=True)
    labelled_electrodes=atlas_metadata(ordered,atlas)
    labelled_electrodes.to_csv(folder/'electrodes.csv',index=False)
    for kind,(mapping,metadata) in outputs.items():
        target=folder/kind;target.mkdir()
        labelled_metadata=atlas_metadata(metadata,atlas)
        content=fingerprint(dict(mapping={k:array_record(v) for k,v in mapping.items()},features=text_digest(labelled_metadata.to_csv(index=False))))
        shared=Path(p['cache_dir'])/content
        with lock(shared.parent/f'.{content}.lock'):
            if not (shared/'manifest.json').exists():
                with tempfile.TemporaryDirectory(prefix='.mapping_',dir=shared.parent) as temp:
                    result=Path(temp)/'result';result.mkdir()
                    np.savez_compressed(result/'mapping.npz',**mapping)
                    labelled_metadata.to_csv(result/'features.csv',index=False)
                    write_manifest(result,dict(signature=content,inputs=[]))
                    result.rename(shared)
            verify_manifest(shared,content)
        for name in ('mapping.npz','features.csv'):
            # Hard links avoid duplicate whole-brain mapping tables across pairings.
            # A different configured filesystem uses an absolute symlink instead.
            try:os.link(shared/name,target/name)
            except OSError:(target/name).symlink_to((shared/name).resolve())
        inputs+=records(shared)
    # Keep per-contributor atlas identity for coverage averages as well as display metadata.
    labelled=[]
    for subject,spatial in spatials.items():
        meta=atlas_metadata(pd.DataFrame(spatial['coordinates'],columns=['x','y','z']),atlas)
        subset=mapping_audit.loc[mapping_audit.fmri_subject.eq(subject)].copy()
        subset['voxel_atlas_region']=meta.atlas_region.to_numpy()[subset.voxel_row.to_numpy()]
        subset['random_voxel_atlas_region']=meta.atlas_region.to_numpy()[subset.random_voxel_row.to_numpy()]
        subset['electrode_atlas_region']=labelled_electrodes.atlas_region.to_numpy()[subset.electrode_index.to_numpy()]
        labelled.append(subset)
    pd.concat(labelled,ignore_index=True).to_csv(folder/'voxel_mapping.csv',index=False)
    pd.DataFrame([dict(fmri_subject=s,cache=str(c)) for s,c in caches.items()]).to_csv(folder/'prepared.csv',index=False)
    for key in ('maps','labels'):
        if atlas.get(key):inputs.append(file_record(atlas[key],True))
    if not atlas.get('maps'):
        from nilearn.datasets import fetch_atlas_aal
        inputs.append(file_record(fetch_atlas_aal(version='SPM12').maps))
    inputs+=construct_electrophysiology(cfg,pairing,folder,prep_cfg,caches,selections,first['lags'],ordered)
    return inputs,'complete'


def pca(cfg,pairing,folder,parent,recompute=False,session=None):
    from vs5_0_run_fmri import lock, code_inputs
    p=cfg['parameters'];construction=read_config(p['construction_config'])
    if not set(p['configurations'])<=set(construction['parameters']['configurations']) or not set(p['models'])<=set(construction['parameters']['models']):
        raise ValueError('Requested PCA model/construction was not configured upstream.')
    caches=load_prepared(parent);subjects=sorted(caches)
    with np.load(parent/'trial_indices.npz') as data:
        selections={s:{c:data[f'{s}_{c}'] for c in ('old','new')} for s in subjects}
        lags=data['lags'];count=int(data['n_trials'])
    inputs=records(parent);index=[];preview={};preview_rows=[];preview_subject=subjects[0]
    session=set() if session is None else session
    # Cohort/order and actual construction content, not pairing names, determine reuse.
    for model in p['models']:
        pending=[]
        preview_key=fingerprint(dict(cache=str(caches[preview_subject]),model=model,trials={c:selections[preview_subject][c].tolist() for c in ('old','new')},voxels=p['preview_voxels']))
        preview_file=Path(p['cache_dir']).parent/'previews'/f'{preview_key}.npz'
        for kind in p['configurations']:
            with np.load(parent/kind/'mapping.npz') as data:mapping={k:data[k] for k in data.files}
            metadata=pd.read_csv(parent/kind/'features.csv',dtype={'fmri_subject':str,'ieeg_subject':str})
            for mode in p['condition_modes']:
                computational=dict(model=model,kind=kind,mode=mode,caches={s:json.loads((caches[s]/'manifest.json').read_text())['signature'] for s in subjects},
                    trials={s:{c:selections[s][c].tolist() for c in ('old','new')} for s in subjects},
                    mapping={k:array_record(v) for k,v in mapping.items()},features=text_digest(metadata.to_csv(index=False)),
                    n_components=p['n_components'],comparison_components=p.get('comparison_components',10),block_scaling=p['block_scaling'],code=[r['sha256'] for r in code_inputs()])
                signature=fingerprint(computational);shared=Path(p['cache_dir'])/signature
                latest=shared/'latest.json';reuse=None
                with lock(shared/'.lock'):
                    if latest.exists() and (not recompute or signature in session):
                        candidate=shared/json.loads(latest.read_text())['generation']
                        try:verify_manifest(candidate,signature);reuse=candidate
                        except (ValueError,FileNotFoundError):
                            if not recompute:raise
                if reuse is not None:
                    index.append(dict(model=model,configuration=kind,condition_mode=mode,result=str(reuse),reused=True))
                    inputs+=records(reuse);continue
                pending.append((kind,mode,mapping,metadata,signature,shared,computational))
        # Only materialize one model, and only if a fit actually needs it.
        if pending:
            temporary_root=Path(p['temporary_dir']) if p.get('temporary_dir') else None
            if temporary_root:temporary_root.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='vs5_windows_',dir=temporary_root) as temp:
                temp=Path(temp);windows={}
                required_bytes=0
                for subject in subjects:
                    with np.load(caches[subject]/'spatial.npz') as spatial:
                        required_bytes+=len(pd.read_csv(caches[subject]/'events.csv'))*len(lags)*len(spatial['voxel_index'])*4
                if shutil.disk_usage(temp).free < required_bytes + 64*2**20:
                    raise OSError(f'Temporary window arrays require {required_bytes/2**30:.2f} GiB plus working space; configure temporary_dir on a larger scratch filesystem.')
                for subject in subjects:
                    print(f'Temporary {model} windows: {subject}',flush=True)
                    windows[subject]=materialize_windows(caches[subject],model,temp/f'{subject}.npy',p['feature_chunk'])
                preview_data=np.load(windows[preview_subject],mmap_mode='r')[:,:,:p['preview_voxels']]
                preview[model]=np.stack([preview_data[selections[preview_subject][c]] for c in ('old','new')])
                del preview_data
                preview_file.parent.mkdir(parents=True,exist_ok=True)
                if not preview_file.exists():
                    with tempfile.NamedTemporaryFile(dir=preview_file.parent,suffix='.npz',delete=False) as handle:
                        temporary_preview=Path(handle.name)
                        np.savez_compressed(handle,windows=preview[model],lags=lags,fmri_subject=preview_subject,condition_labels=['old','new'])
                    temporary_preview.replace(preview_file)
                for kind,mode,mapping,metadata,signature,shared,computational in pending:
                    with lock(shared/'.lock'):
                        # Another pairing/process may have completed the identical fit.
                        latest=shared/'latest.json';reuse=None
                        if latest.exists() and (not recompute or signature in session):
                            candidate=shared/json.loads(latest.read_text())['generation']
                            verify_manifest(candidate,signature);reuse=candidate
                        if reuse is None:
                            generation=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                            target=shared/generation
                            with tempfile.TemporaryDirectory(prefix='.fit_',dir=shared) as staging:
                                result=Path(staging)/'result';params=dict(p,condition_mode=mode)
                                chunks=lambda:feature_chunks(windows,selections,mapping,kind,mode,p['feature_chunk'])
                                print(f'PCA {model} / {kind} / {mode}',flush=True)
                                fit_pca(result,chunks,model,lags,count,params)
                                metadata.to_csv(result/'features.csv',index=False)
                                electrodes=pd.read_csv(parent/'electrodes.csv',dtype={'ieeg_subject':str})
                                correspondence=pd.read_csv(parent/'participants.csv',dtype=str)
                                sampled=electrode_loadings(np.load(result/'weights.npy',mmap_mode='r'),metadata,electrodes,correspondence,kind)
                                np.save(result/'electrode_weights.npy',sampled.astype(np.float32))
                                (result/'configuration.json').write_text(json.dumps(dict(model=model,configuration=kind,condition_mode=mode,trial_identity_matched=False),indent=2))
                                write_manifest(result,dict(signature=signature,inputs=[],computation=computational))
                                result.rename(target)
                            pointer=shared/'latest.tmp';pointer.write_text(json.dumps(dict(generation=generation)));pointer.replace(latest)
                            session.add(signature);reuse=target
                        index.append(dict(model=model,configuration=kind,condition_mode=mode,result=str(reuse),reused=False))
                        inputs+=records(reuse)
        if preview_file.exists():
            preview_rows.append(dict(model=model,file=str(preview_file)))
            inputs.append(file_record(preview_file))
    result_index=pd.DataFrame(index)
    result_index.to_csv(folder/'pca_index.csv',index=False)
    save_configuration_comparisons(result_index,folder,range(1,p.get('comparison_components',10)+1))
    pd.DataFrame(preview_rows).to_csv(folder/'preview_index.csv',index=False)
    (folder/'interpretation.json').write_text(json.dumps(dict(condition_modes=p['condition_modes'],models=p['models'],
        subject_axis='features for full_concatenated; spatial averaging/sampling for other constructions',
        n_trials_per_condition=count,n_lags=len(lags),trial_identity_matched=False,
        preview_models=[row['model'] for row in preview_rows],storage='immutable shared PCA results; temporary trial windows removed after fitting'),indent=2))
    return inputs,'complete'

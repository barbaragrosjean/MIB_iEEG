"""Persist spatial instructions for five constructions, not constructed signals."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from vs5_0_utils_config import SETUPS


def construct_mappings(spatials, correspondence, electrodes, kinds, seed=2026):
    """Use a canonical subject order so equivalent cohorts give identical inputs."""
    subjects=sorted(spatials)
    if set(subjects)!=set(correspondence.fmri_subject):raise ValueError('Prepared cohort differs from pairing.')
    electrodes=electrodes.sort_values(['ieeg_subject','channel_index'],kind='stable').reset_index(drop=True)
    if electrodes.duplicated(['ieeg_subject','channel_index']).any():raise ValueError('Duplicate electrode identity.')
    owner=electrodes.ieeg_subject.astype(str).to_numpy()
    paired=dict(zip(correspondence.ieeg_subject,correspondence.fmri_subject))
    if set(owner)!=set(paired):raise ValueError('Electrode owners differ from participant pairing.')
    xyz=electrodes[['x','y','z']].to_numpy(float)
    if not np.isfinite(xyz).all():raise ValueError('Nonfinite electrode coordinates.')
    nearest={};random={};audit=[]
    # Stable subject/electrode ordering makes random draws reproducible across equivalent cohorts.
    rng=np.random.default_rng(seed)
    for subject in subjects:
        distance,rows=cKDTree(spatials[subject]['coordinates']).query(xyz)
        nearest[subject]=rows;random[subject]=rng.integers(len(spatials[subject]['voxel_index']),size=len(owner))
        for e,(row,d) in enumerate(zip(rows,distance)):
            audit.append(dict(electrode_index=e,ieeg_subject=owner[e],channel_index=int(electrodes.channel_index.iloc[e]),
                              fmri_subject=subject,voxel_row=int(row),voxel_index=int(spatials[subject]['voxel_index'][row]),
                              distance_mm=float(d),random_voxel_row=int(random[subject][e]),
                              random_voxel_index=int(spatials[subject]['voxel_index'][random[subject][e]]),
                              random_distance_mm=float(np.linalg.norm(spatials[subject]['coordinates'][random[subject][e]]-xyz[e]))))
    outputs={}
    for kind in kinds:
        if kind not in SETUPS:raise ValueError(f'Unknown construction {kind}')
        if kind=='full_concatenated':
            frames=[]
            for subject in subjects:
                frame=pd.DataFrame(spatials[subject]['coordinates'],columns=['x','y','z'])
                frame['fmri_subject']=subject;frame['voxel_index']=spatials[subject]['voxel_index'];frames.append(frame)
            outputs[kind]=(dict(subjects=np.array(subjects),indices=np.empty((0,0),dtype=np.int64)),pd.concat(frames,ignore_index=True))
            continue
        if kind=='full_average':
            common=spatials[subjects[0]]['voxel_index']
            for subject in subjects[1:]:common=np.intersect1d(common,spatials[subject]['voxel_index'])
            if not len(common):raise ValueError('No common MNI voxels.')
            indices=np.stack([pd.Index(spatials[s]['voxel_index']).get_indexer(common) for s in subjects])
            meta=pd.DataFrame(spatials[subjects[0]]['coordinates'][indices[0]],columns=['x','y','z'])
            meta['voxel_index']=common;meta['fmri_subject']='participant_average'
        elif kind=='coverage_average':
            indices=np.stack([nearest[s] for s in subjects])
            coords=np.mean([spatials[s]['coordinates'][nearest[s]] for s in subjects],axis=0)
            meta=pd.DataFrame(coords,columns=['x','y','z']);meta['fmri_subject']='participant_average'
        else:
            indices=np.full((len(subjects),len(owner)),-1,dtype=np.int64);coords=np.zeros((len(owner),3));voxel=np.zeros(len(owner),dtype=np.int64)
            selected=[]
            for e,ieeg in enumerate(owner):
                subject=paired[ieeg];s=subjects.index(subject)
                row=(nearest if kind=='paired_coverage' else random)[subject][e]
                indices[s,e]=row;coords[e]=spatials[subject]['coordinates'][row];voxel[e]=spatials[subject]['voxel_index'][row];selected.append(subject)
            meta=pd.DataFrame(coords,columns=['x','y','z']);meta['voxel_index']=voxel;meta['fmri_subject']=selected
        if kind!='full_average':
            meta['electrode_index']=np.arange(len(owner));meta['ieeg_subject']=owner;meta['channel_index']=electrodes.channel_index.to_numpy()
        outputs[kind]=(dict(subjects=np.array(subjects),indices=indices),meta)
    return outputs,pd.DataFrame(audit)


def feature_chunks(windows, selections, mapping, kind, condition_mode, chunk_size):
    """Construct only a bounded feature block and apply shared condition handling."""
    subjects=list(mapping['subjects']);offset=0
    if kind=='full_concatenated':
        for subject in subjects:
            data=np.load(windows[subject],mmap_mode='r')
            for start in range(0,data.shape[-1],chunk_size):
                stop=min(start+chunk_size,data.shape[-1]);block=data[:,:,start:stop]
                old=np.asarray(block[selections[subject]['old']],dtype=float)
                new=np.asarray(block[selections[subject]['new']],dtype=float)
                fitted=condition_matrix(old,new,condition_mode)
                yield offset+start,offset+stop,fitted,old,new
            offset+=data.shape[-1]
        return
    indices=mapping['indices'];counts=(indices>=0).sum(axis=0)
    if np.any(counts==0):raise ValueError('Unmapped construction features.')
    for start in range(0,indices.shape[1],chunk_size):
        stop=min(start+chunk_size,indices.shape[1]);old=new=None
        for s,subject in enumerate(subjects):
            rows=indices[s,start:stop];valid=rows>=0
            if not valid.any():continue
            data=np.load(windows[subject],mmap_mode='r')
            # Select voxels before trials; avoid copying the complete subject array.
            selected=np.asarray(data[:,:,rows[valid]],dtype=float)
            a=selected[selections[subject]['old']];b=selected[selections[subject]['new']]
            if old is None:
                old=np.zeros(a.shape[:-1]+(stop-start,));new=np.zeros_like(old)
            old[:,:,valid]+=a/counts[start:stop][valid];new[:,:,valid]+=b/counts[start:stop][valid]
        yield start,stop,condition_matrix(old,new,condition_mode),old,new


def condition_matrix(old,new,mode):
    if mode=='average':return ((old+new)/2).reshape(-1,old.shape[-1])
    if mode=='concatenate':return np.concatenate([old,new],axis=0).reshape(-1,old.shape[-1])
    raise ValueError('Condition mode must be average or concatenate.')


COMPARISONS = (
    ('averaging','full_concatenated','full_average','Participant averaging'),
    ('coverage','full_average','coverage_average','Coverage restriction in averaged data'),
    ('paired_coverage','full_concatenated','paired_coverage','Coverage and participant contributions'),
)


def trial_snr(conditions):
    """OLD/NEW x trials x lags x features -> reproducibility SNR per feature.

    Var_l(mean_r B) / mean_l Var_r(B). No noise-bias correction or trial-count
    multiplication. Fewer than two trials or zero noise returns NaN.
    """
    conditions=np.asarray(conditions,dtype=float)
    signal=np.var(conditions.mean(axis=1),axis=1,ddof=1)
    if conditions.shape[1]<2:return np.full_like(signal,np.nan),signal,np.full_like(signal,np.nan)
    noise=np.var(conditions,axis=1,ddof=1).mean(axis=1)
    ratio=np.divide(signal,noise,out=np.full_like(signal,np.nan),where=noise>0)
    return ratio,signal,noise


def save_configuration_comparisons(index, folder, dimensions=range(1,11)):
    """Same temporal overlap and directional capture definitions as vs1 MEG."""
    folder=Path(folder);summary=[];spectra=[];metrics=[]
    for (model,mode),group in index.groupby(['model','condition_mode']):
        fits={}
        for row in group.itertuples(index=False):
            with np.load(Path(row.result)/'pca.npz') as data:
                fits[row.configuration]={key:data[key] for key in ('comparison_basis','spectrum','rank','n_observations','effective_dimensionality')}
            fit=fits[row.configuration];values=fit['spectrum'];ratio=values/values.sum()
            summary.append(dict(model=model,condition_mode=mode,configuration=row.configuration,
                                effective_dimensionality=float(fit['effective_dimensionality']),rank=int(fit['rank'])))
            spectra.extend(dict(model=model,condition_mode=mode,configuration=row.configuration,component=k+1,
                                cumulative_variance=float(value)) for k,value in enumerate(np.cumsum(ratio)))
        for name,a,b,title in COMPARISONS:
            if a not in fits or b not in fits:continue
            A,B=fits[a],fits[b]
            if A['n_observations']!=B['n_observations']:raise ValueError('Configuration observation axes differ.')
            for k in dimensions:
                valid=k<=min(A['comparison_basis'].shape[1],B['comparison_basis'].shape[1])
                overlap=capture_a=capture_b=np.nan
                if valid:
                    cross=A['comparison_basis'][:,:k].T@B['comparison_basis'][:,:k]
                    square=cross**2
                    overlap=float(np.clip(square.sum()/k,0,1))
                    capture_a=float(np.clip(np.sum(square*A['spectrum'][:k,None])/A['spectrum'][:k].sum(),0,1))
                    capture_b=float(np.clip(np.sum(square*B['spectrum'][None,:k])/B['spectrum'][:k].sum(),0,1))
                metrics.append(dict(model=model,condition_mode=mode,manipulation=name,title=title,dataset_A=a,dataset_B=b,
                                    k=k,temporal_overlap=overlap,A_variance_captured_by_B=capture_a,
                                    B_variance_captured_by_A=capture_b,status='ok' if valid else 'insufficient_rank'))
    for name,rows in [('configuration_summary',summary),('configuration_spectra',spectra),('configuration_metrics',metrics)]:
        pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)


def electrode_loadings(weights, metadata, electrodes, correspondence, kind):
    """Put loadings on the common ordered electrode locations for spatial r."""
    result=np.zeros((len(electrodes),weights.shape[1]))
    xyz=electrodes[['x','y','z']].to_numpy(float)
    if 'electrode_index' in metadata:
        ordered=metadata.sort_values('electrode_index').index.to_numpy()
        if len(ordered)!=len(electrodes):raise ValueError('Coverage does not match electrode count.')
        return np.asarray(weights[ordered],dtype=float)
    if kind=='full_concatenated':
        mapping=dict(zip(correspondence.ieeg_subject,correspondence.fmri_subject))
        for subject in sorted(metadata.fmri_subject.unique()):
            e=np.flatnonzero(electrodes.ieeg_subject.map(mapping).eq(subject))
            rows=np.flatnonzero(metadata.fmri_subject.eq(subject))
            _,nearest=cKDTree(metadata.loc[rows,['x','y','z']].to_numpy()).query(xyz[e])
            result[e]=weights[rows[nearest]]
    else:
        _,rows=cKDTree(metadata[['x','y','z']].to_numpy()).query(xyz)
        result[:]=weights[rows]
    return result


@lru_cache(maxsize=32)
def _convolution_samples(times, lags, model, delay, dispersion, duration):
    """Evaluate only requested BOLD samples: identical to interpolated convolution."""
    from scipy.stats import gamma
    times=np.asarray(times);lags=np.asarray(lags)
    if len(times)<2:raise ValueError('Need at least two post-onset electrophysiological samples.')
    dt=float(np.median(np.diff(times)))
    if dt<=0 or not np.allclose(np.diff(times),dt,rtol=1e-4,atol=1e-6):raise ValueError('Electrophysiological sampling must be uniform.')
    kernel_times=np.arange(0,duration+dt/2,dt)
    if model=='gamma':kernel=gamma.pdf(kernel_times,a=(delay/dispersion)**2,scale=dispersion**2/delay)
    elif model=='spm':kernel=gamma.pdf(kernel_times,6)-gamma.pdf(kernel_times,16)/6
    else:raise ValueError('Unknown HRF model.')
    area=kernel.sum()*dt
    if not np.isfinite(area) or area<=0:raise ValueError('Invalid HRF normalization.')
    kernel/=area
    return np.column_stack([np.interp(lag-times,kernel_times,kernel,left=0,right=0)*dt for lag in lags])


def electrophysiology_representation(values, times, lags, model, templates, settings):
    """Condition-mean evoked signal -> matched BOLD proxy; no repeated fake trials."""
    times=np.asarray(times);values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(times).all():raise ValueError('Nonfinite electrophysiological data.')
    offsets=settings['pitch_offsets_seconds'];width=settings['pitch_window_seconds']
    end=offsets[-1]+width;dt=float(np.median(np.diff(times)))
    if times[0]>0 or times[-1]+dt<end-1e-7:raise ValueError('Electrophysiological epochs do not cover the configured pitch windows.')
    representation=settings['representation']
    if representation=='absolute_evoked':values=np.abs(values)
    elif representation=='squared_evoked':values=values**2
    elif representation!='signed_evoked':raise ValueError('Unknown evoked representation.')
    if model=='signal':
        keep=(times>=0)&(times<end)
        hrf=settings['hrf']
        kernel=_convolution_samples(tuple(times[keep]),tuple(lags),hrf['model'],hrf['delay_seconds'],hrf['dispersion_seconds'],hrf['duration_seconds'])
        return np.einsum('cft,tl->cfl',values[:,:,keep],kernel)
    intervals=[(0,end)] if model=='hrf_trial' else [(offset,offset+width) for offset in offsets]
    amplitudes=[]
    for start,stop in intervals:
        selected=(times>=start-1e-9)&(times<stop-1e-9)
        if not selected.any():raise ValueError('A pitch amplitude window contains no samples.')
        amplitudes.append(values[:,:,selected].mean(axis=-1))
    amplitudes=np.stack(amplitudes,axis=-1)  # conditions x features x pitch
    return np.einsum('cfp,clp->cfl',amplitudes,templates)


def fit_electrophysiology(arrays, times, lags, model, templates, settings, mode, electrode_indices, n_components=5, chunk=2048):
    """Small observation-Gram fit; retain only temporal scores and electrode weights."""
    n=len(lags)*(1 if mode=='average' else 2);gram=np.zeros((n,n));offset=0
    def blocks():
        offset=0
        for array in arrays:
            for start in range(0,array.shape[1],chunk):
                stop=min(start+chunk,array.shape[1])
                transformed=electrophysiology_representation(array[:,start:stop],times,lags,model,templates,settings)
                x=transformed.mean(axis=0).T if mode=='average' else transformed.transpose(0,2,1).reshape(n,-1)
                yield offset+start,offset+stop,np.array(x,copy=True),transformed
            offset+=array.shape[1]
    for start,stop,x,transformed in blocks():
        x-=x.mean(axis=0);gram+=x@x.T
    eigenvalues,u=np.linalg.eigh(gram);order=np.argsort(eigenvalues)[::-1]
    eigenvalues=np.maximum(eigenvalues[order],0);u=u[:,order]
    rank=int(np.sum(eigenvalues>eigenvalues[0]*np.finfo(float).eps*max(n,offset+sum(a.shape[1] for a in arrays)))) if eigenvalues[0]>0 else 0
    k=min(n_components,rank)
    if not k:raise ValueError(f'{model}: electrophysiological proxy has no variance.')
    singular=np.sqrt(eigenvalues[:k]);u=u[:,:k];conditions=np.zeros((2,len(lags),k))
    electrode_indices=np.asarray(electrode_indices);electrode_weights=np.zeros((len(electrode_indices),k))
    extreme=np.zeros(k)
    for start,stop,x,transformed in blocks():
        mean=x.mean(axis=0);x-=mean;w=x.T@u/singular
        conditions+=(transformed.transpose(0,2,1)-mean)@w
        selected=(electrode_indices>=start)&(electrode_indices<stop)
        electrode_weights[selected]=w[electrode_indices[selected]-start]
        candidate=w[np.argmax(np.abs(w),axis=0),np.arange(k)];replace=np.abs(candidate)>np.abs(extreme);extreme[replace]=candidate[replace]
    signs=np.where(extreme<0,-1.,1.)
    return dict(condition_scores=conditions*signs,electrode_weights=electrode_weights*signs,lags=lags,
                explained_variance_ratio=eigenvalues[:k]/eigenvalues.sum(),rank=rank,condition_mode=mode,
                trial_level=False,representation=settings['representation'],model=model)


def construct_electrophysiology(config, pairing, destination, prep_cfg, caches, selections, lags, electrodes):
    """Run with construct; use the authoritative vs0 MEG spatial mappings."""
    import json
    from vs0_run_analysis import read_config as read_shared
    from vs0_utils_load_and_config import load_project_data
    from vs0_utils_pairing import pairing_context
    from vs1_utils_coverage_matching import construct_five_datasets
    from vs5_0_utils_config import file_record
    p=config['parameters'];options=p.get('electrophysiology',{})
    if not options.get('enabled',False):return []
    print('Constructing matched HRF iEEG/MEG representations',flush=True)
    data_cfg=read_shared(options['data_config']);data_options=dict(data_cfg['parameters']['data'])
    meta=electrodes.rename(columns={'ieeg_subject':'subject'}).copy()
    data_options.pop('metadata_csv',None)
    data_options['electrode_metadata']=meta
    data_options['ieeg_coordinate_unit']='mm'  # Pairing coordinates are authoritative MNI millimeters.
    if data_options.get('meg_tmin') is None and data_options.get('meg_times_file') is None:
        first=meta.subject.iloc[0];info=Path(data_options['ieeg_dir'])/f'{first}_info.json'
        data_options['meg_tmin']=float(json.loads(info.read_text())['time_epoch'][0])
    inputs=[file_record(options['data_config'],True)]
    with pairing_context(p['pairing_dir'],pairing):
        data=load_project_data(**data_options)
        order=np.lexsort((data['electrode_metadata'].channel_index.to_numpy(),data['electrode_subjects']))
        data['ieeg']=data['ieeg'][:,order];data['electrode_positions']=data['electrode_positions'][order]
        data['electrode_subjects']=data['electrode_subjects'][order]
        if not np.array_equal(data['electrode_subjects'],electrodes.ieeg_subject):raise ValueError('Electrode ordering differs across modalities.')
        meg_datasets,_,_=construct_five_datasets(data['meg'],data['meg_positions'],data['meg_subjects'],data['electrode_positions'],data['electrode_subjects'],kinds=p['configurations'])
    settings=dict(pitch_offsets_seconds=prep_cfg['parameters']['preparation']['pitch_offsets_seconds'],
                  pitch_window_seconds=options['pitch_window_seconds'],representation=options['representation'],
                  hrf=prep_cfg['parameters']['preparation']['hrf'])
    index=[]
    for model in p['models']:
        templates=None
        if model!='signal':
            templates=np.mean([np.stack([np.load(cache/f'{model}_templates.npy')[selections[s][c]].mean(axis=0) for c in ('old','new')]) for s,cache in caches.items()],axis=0)
        for mode in p['condition_modes']:
            datasets=[('ieeg','all',[data['ieeg']],np.arange(len(electrodes)))]
            datasets += [('meg',kind,ds.arrays,ds.electrode_to_feature) for kind,ds in meg_datasets.items()]
            for modality,kind,arrays,indices in datasets:
                fit=fit_electrophysiology(arrays,data['times'],lags,model,templates,settings,mode,indices,options['n_components'],options['feature_chunk'])
                path=Path(destination)/'electrophysiology'/model/mode;path.mkdir(parents=True,exist_ok=True)
                filename=f'{modality}_{kind}.npz';np.savez_compressed(path/filename,**fit)
                index.append(dict(model=model,condition_mode=mode,modality=modality,configuration=kind,file=str((path/filename).relative_to(destination))))
    pd.DataFrame(index).to_csv(Path(destination)/'electrophysiology_index.csv',index=False)
    interpretation=dict(trial_level=False,temporal_alignment='condition-average projected trajectories on identical BOLD lags; average or concatenate OLD/NEW',
        signal_proxy='HRF convolution of measured post-onset electrophysiological epoch; zero drive beyond configured pitch sequence',
        hrf_trial_proxy='one mean signed evoked amplitude over the pitch sequence times mean fMRI trial template',
        hrf_pitch_proxy='five mean evoked amplitudes over configured pitch windows times shifted HRF templates',
        pitch_window_seconds=options['pitch_window_seconds'],pitch_timing_provisional=True,
        warning='Descriptive, in-sample, fixed-shape proxies; not simultaneous coupling or a measured seven-second electrophysiological epoch. Trial-HRF shape similarity is strongly constrained by construction.')
    (Path(destination)/'electrophysiology_interpretation.json').write_text(json.dumps(interpretation,indent=2))
    for subject in data['ieeg_subjects']:
        inputs += [file_record(Path(data_options['ieeg_dir'])/f'{subject}{suffix}',suffix.endswith('json')) for suffix in ('_epochs.p','_info.json')]
    if data_options.get('meg_times_file'):inputs.append(file_record(data_options['meg_times_file']))
    for subject in data['meg_subjects']:
        source=Path(data_options['meg_dir'])/f'{subject}_norm0_abs_0.mat'
        inputs += [file_record(source)] if source.exists() else [file_record(Path(data_options['meg_dir'])/f'{subject}{suffix}') for suffix in ('_source.p','_pos.csv')]
    return inputs

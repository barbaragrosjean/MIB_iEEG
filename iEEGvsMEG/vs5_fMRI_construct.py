"""Persist spatial instructions for five constructions, not constructed signals."""
from pathlib import Path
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

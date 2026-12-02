"""Synthetic checks for trial-window preparation and participant-feature PCA."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import nibabel as nib
import unittest
import tempfile
from unittest.mock import patch
import vs5_2_utils_models as models

def test_condition_and_subject_axes(tmp_path, mode):
    rng=np.random.default_rng(42)
    caches={}; tables={}
    for subject,features in [('0001',3),('0002',4)]:
        cache=tmp_path/subject;cache.mkdir();caches[subject]=cache
        np.save(cache/'signal.npy',rng.normal(size=(5,4,features)))
        tables[subject]=pd.DataFrame({'condition':['old','new','old','new','old'],'onset':np.arange(5)*9})
    selection,audit,count=models.balanced_trials(tables)
    assert count==2 and audit.retained.sum()==8
    chunks=list(models.model_feature_chunks(caches,selection,'signal',mode,2))
    x=np.concatenate([item[2] for item in chunks],axis=1)
    params=dict(condition_mode=mode,feature_chunk=2,n_components=5,max_gram_gib=1,block_scaling=False)
    folder=tmp_path/'fit';models.fit_model_pca(folder,caches,selection,'signal',np.arange(4),count,params)
    result=np.load(folder/'pca.npz');weights=np.load(folder/'weights.npy')
    u,s,vt=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    np.testing.assert_allclose(result['explained_variance'],s[:5]**2/(len(x)-1))
    np.testing.assert_allclose((x-x.mean(axis=0))@weights,result['scores'],atol=2e-6)
    projected=result['condition_scores']
    expected=projected.mean(axis=0).reshape(-1,5) if mode=='average' else projected.reshape(-1,5)
    np.testing.assert_allclose(expected,result['scores'],atol=1e-10)
    assert weights.shape==(7,5)


def test_hrf_design_and_amplitude_recovery():
    settings=dict(model='gamma',dt_seconds=.01,duration_seconds=32.,delay_seconds=6.,dispersion_seconds=3.)
    events=pd.DataFrame({'onset':[3.,25.],'duration':[2.,2.],'condition':['old','new']})
    t=np.arange(80.)
    design,columns=models.event_design(t,events,[0],settings,'duration')
    q=np.ones((80,1))/np.sqrt(80)
    operator,diagnostic=models.ridge_operator(design,q,0.)
    beta=np.array([[2.,-3.],[4.,5.]])
    y=design@beta+30
    np.testing.assert_allclose(operator@(y-q@(q.T@y)),beta,atol=1e-10)
    pitch,_=models.event_design(t,events,[0,.35,.7,1.05,1.4],settings,'impulse')
    assert pitch.shape==(80,10)
    _,diagnostic=models.ridge_operator(pitch,q,.1)
    assert diagnostic['effective_task_df']<10


def test_window_preparation_and_cache(tmp_path, monkeypatch):
    feat=tmp_path/'0001'/'0001.feat';feat.mkdir(parents=True)
    affine=np.eye(4);t=np.arange(70.)
    signal=np.stack([np.sin(t/4),np.cos(t/5)],axis=0).reshape(2,1,1,70).astype('float32')
    image=nib.Nifti1Image(signal,affine)
    mask=nib.Nifti1Image(np.ones((2,1,1)),affine);nib.save(mask,feat/'mask.nii.gz')
    reference=tmp_path/'reference.nii.gz';nib.save(mask,reference)
    events=pd.DataFrame({'onset':[2.,15.,30.,44.,68.],'duration':[2.]*5,'condition':['old','new','old','new','old']})
    info=dict(feat=feat,image=image,tr=1.,events=events,motion=np.zeros((70,6)),hp_sigma=None,signature='fixture',audit={},inputs=[])
    import shutil
    patcher=patch.object(models,'transform_image',lambda source,destination,*args,**kwargs:shutil.copyfile(source,destination))
    patcher.start()
    unittest.TestCase().addCleanup(patcher.stop)
    options=dict(models=['signal','hrf_trial','hrf_pitch'],feature_chunk=1,acquisition_time_offset_seconds=0.,window_seconds=7.,demean_run=True,trial_event_model='duration',pitch_offsets_seconds=[0,.35,.7,1.05,1.4],ridge_alpha=.1,registration_chunk_frames=3,pitch_timing_provisional=True,hrf=dict(model='gamma',dt_seconds=.01,duration_seconds=32.,delay_seconds=6.,dispersion_seconds=3.))
    lags=models.lag_grid(7.,1.)
    cache,manifest=models.prepare_model_subject(info,reference,options,lags,tmp_path/'cache')
    actual=np.load(cache/'signal.npy')
    expected=signal.reshape(2,70).T-signal.reshape(2,70).mean(axis=1)
    np.testing.assert_allclose(actual[0],expected[2:9],atol=1e-6)
    assert actual.shape==(4,7,2)
    for name in options['models']:
        assert np.isfinite(np.load(cache/f'{name}.npy')).all()
    same,_=models.prepare_model_subject(info,reference,options,lags,tmp_path/'cache')
    assert same==cache
    changed=dict(options,ridge_alpha=.2)
    with unittest.TestCase().assertRaisesRegex(ValueError,'recompute'):
        models.prepare_model_subject(info,reference,changed,lags,tmp_path/'cache')
    with unittest.TestCase().assertRaisesRegex(ValueError,'extrapolation'):
        models.interpolation_plan(np.arange(5),np.array([5.]))

class ModelTests(unittest.TestCase):
    def test_axes(self):
        for mode in ('average', 'concatenate'):
            with tempfile.TemporaryDirectory() as folder:
                test_condition_and_subject_axes(Path(folder), mode)
    def test_hrf(self):
        test_hrf_design_and_amplitude_recovery()
    def test_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            try:
                test_window_preparation_and_cache(Path(folder), None)
            finally:
                patch.stopall()

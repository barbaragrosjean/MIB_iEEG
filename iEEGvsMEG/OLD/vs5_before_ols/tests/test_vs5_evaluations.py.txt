"""Diagnostics, matched HRF proxies, and end-to-end electrophysiology checks."""
from pathlib import Path
import sys,json,pickle,tempfile,shutil,warnings,unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import test_vs5_pipeline as pipeline_tests
from vs5_0_run_fmri import run
from vs5_fMRI_construct import trial_snr, electrophysiology_representation, fit_electrophysiology
from vs5_fMRI_prep import event_design


def fixture_with_ephys(root):
    paths=pipeline_tests.PipelineTests().fixture(root)
    directory=root/'electrophysiology';directory.mkdir()
    rng=np.random.default_rng(23);times=np.arange(201)/100
    positions=np.array([[0,0,1],[1,1,1],[2,2,2],[0,2,1],[2,0,2]],float)
    xyz=np.array([[0,0,1],[1,1,1],[2,2,2],[0,2,1]],float)
    for subject in ('I1','I2'):
        epochs=rng.normal(size=(6,2,len(times)))+np.sin(times*8)[None,None,:]
        with (directory/f'{subject}_epochs.p').open('wb') as stream:pickle.dump(epochs,stream)
        (directory/f'{subject}_info.json').write_text(json.dumps(dict(event_id=[1,1,1,2,2,2],time_epoch=times.tolist())))
    for subject in ('SUBJ_0001','SUBJ_0002'):
        values=rng.normal(size=(2,len(positions),len(times)))+np.sin(times*6)[None,None,:]
        with (directory/f'{subject}_source.p').open('wb') as stream:pickle.dump(values,stream)
        pd.DataFrame(positions,columns=['x','y','z']).to_csv(directory/f'{subject}_pos.csv',index=False)
    for pairing,meg in [('match',['SUBJ_0001','SUBJ_0002']),('order',['SUBJ_0002','SUBJ_0001'])]:
        _,nearest=cKDTree(positions).query(xyz)
        assigned=np.repeat(meg,2);coords=positions[nearest]
        table=pd.DataFrame(dict(ieeg_subject=['I1','I1','I2','I2'],meg_subject=assigned,channel_index=[0,1,0,1],
            ieeg_x=xyz[:,0],ieeg_y=xyz[:,1],ieeg_z=xyz[:,2],meg_x=coords[:,0],meg_y=coords[:,1],meg_z=coords[:,2],
            source_index=nearest,random_source_index=(nearest+1)%len(positions),distance_mm=np.zeros(4),
            coverage_source_indices=[json.dumps({s:int(row) for s in ('SUBJ_0001','SUBJ_0002')}) for row in nearest]))
        table.to_csv(root/f'pairs/{pairing}_pairing_elect.csv',index=False)
    data_config=root/'ephys_config.json'
    data_config.write_text(json.dumps(dict(schema_version=1,analysis='vs1_construct',parameters=dict(data=dict(
        meg_dir=str(directory),ieeg_dir=str(directory),meg_coordinate_unit='mm',ieeg_coordinate_unit='mm',meg_scaling='none',ieeg_scaling='none',ieeg_multiplier=1.,sfreq=100.,conditions=[1,2],meg_tmin=0.)))))
    path=paths['vs5_fMRI_construct'];cfg=json.loads(path.read_text());cfg['parameters']['electrophysiology'].update(enabled=True,data_config=str(data_config),n_components=3)
    path.write_text(json.dumps(cfg))
    return paths


class EvaluationTests(unittest.TestCase):
    def test_snr_definition_and_degenerate_cases(self):
        mean=np.arange(3.)[:,None]
        old=np.stack([mean-1,mean+1]);new=np.stack([mean-2,mean+2])
        ratio,signal,noise=trial_snr(np.stack([old,new]))
        np.testing.assert_allclose(ratio[:,0],[.5,.125])
        np.testing.assert_allclose(signal[:,0],[1,1]);np.testing.assert_allclose(noise[:,0],[2,8])
        np.testing.assert_allclose(trial_snr(np.stack([old,new])*10)[0],ratio)
        self.assertTrue(np.isnan(trial_snr(np.stack([old[:1],new[:1]]))[0]).all())
        self.assertTrue(np.isnan(trial_snr(np.stack([np.stack([mean,mean])]*2))[0]).all())

    def test_matched_proxies_and_shared_condition_projection(self):
        times=np.arange(201)/100;lags=np.arange(5)*1.4
        hrf=dict(model='gamma',dt_seconds=.01,duration_seconds=32.,delay_seconds=6.,dispersion_seconds=3.)
        settings=dict(hrf=hrf,pitch_offsets_seconds=[0,.35,.7,1.05,1.4],pitch_window_seconds=.35,representation='signed_evoked')
        event=pd.DataFrame(dict(onset=[0.],duration=[2.],condition=['old']))
        values=np.random.default_rng(22).normal(size=(2,4,len(times)))
        for model in ('signal','hrf_trial','hrf_pitch'):
            offsets=[0] if model=='hrf_trial' else settings['pitch_offsets_seconds']
            template=event_design(lags,event,offsets,hrf,'duration' if model=='hrf_trial' else 'impulse')[0]
            templates=np.stack([template,template])
            if model=='signal':templates=None
            transformed=electrophysiology_representation(values,times,lags,model,templates,settings)
            self.assertEqual(transformed.shape,(2,4,5))
            for mode in ('average','concatenate'):
                fitted=fit_electrophysiology([values],times,lags,model,templates,settings,mode,np.arange(4),3,1)
                x=transformed.mean(axis=0).T if mode=='average' else transformed.transpose(0,2,1).reshape(10,4)
                x=x-x.mean(axis=0)
                u,s,vt=np.linalg.svd(x,full_matrices=False)
                k=fitted['electrode_weights'].shape[1]
                np.testing.assert_allclose(fitted['explained_variance_ratio'],s[:k]**2/np.sum(s*s),rtol=1e-8)
                actual=fitted['condition_scores'].mean(axis=0) if mode=='average' else fitted['condition_scores'].reshape(10,k)
                np.testing.assert_allclose(actual,x@fitted['electrode_weights'],atol=1e-10)
        with self.assertRaisesRegex(ValueError,'cover'):
            electrophysiology_representation(values[:,:,:100],times[:100],lags,'signal',None,settings)

    def test_fast_convolution_matches_full_convolution(self):
        from vs5_1_utils_analysis import hrf_transform
        times=-.103+np.arange(510)*.004;lags=np.arange(5)*1.4
        values=np.random.default_rng(42).normal(size=(2,3,len(times)))
        hrf=dict(model='gamma',dt_seconds=.01,duration_seconds=32.,delay_seconds=6.,dispersion_seconds=3.)
        settings=dict(hrf=hrf,pitch_offsets_seconds=[0,.35,.7,1.05,1.4],pitch_window_seconds=.35,representation='signed_evoked')
        actual=electrophysiology_representation(values,times,lags,'signal',None,settings)
        keep=times<1.75
        expected=np.stack([hrf_transform(row[:,keep],times[keep],lags,dict(hrf,representation='signed_evoked')) for row in values])
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)

    def test_construct_runs_ephys_and_saves_all_diagnostics(self):
        with tempfile.TemporaryDirectory() as temp,patch('vs5_fMRI_prep.transform_image',side_effect=lambda a,b,*args,**kwargs:shutil.copyfile(a,b)),warnings.catch_warnings():
            warnings.simplefilter('ignore');paths=fixture_with_ephys(Path(temp));output=run(paths['vs5_fMRI_pca'],'match',True)
            construction=paths['vs5_fMRI_construct'].parent/'match'
            ephys=pd.read_csv(construction/'electrophysiology_index.csv');self.assertEqual(len(ephys),36)
            for row in ephys.itertuples():
                with np.load(construction/row.file) as result:
                    self.assertEqual(result['condition_scores'].shape[:2],(2,5))
                    self.assertEqual(result['electrode_weights'].shape[0],4)
                    self.assertFalse(bool(result['trial_level']))
                    if row.model=='hrf_trial' and row.condition_mode=='average':self.assertEqual(int(result['rank']),1)
            index=pd.read_csv(output/'pca_index.csv');self.assertEqual(len(index),30)
            for row in index.itertuples():
                folder=Path(row.result)
                self.assertEqual(np.load(folder/'electrode_weights.npy').shape[0],4)
                with np.load(folder/'snr.npz') as data:
                    self.assertEqual(data['snr'].shape[0],2);self.assertEqual(int(data['n_trials']),2)
                with np.load(folder/'pca.npz') as data:
                    self.assertEqual(len(data['spectrum']),int(data['n_observations']))
                    self.assertLessEqual(data['comparison_basis'].shape[1],int(data['rank']))
            metrics=pd.read_csv(output/'configuration_metrics.csv')
            self.assertEqual(len(metrics),3*2*3*10)
            for key in ('temporal_overlap','A_variance_captured_by_B','B_variance_captured_by_A'):
                self.assertTrue(metrics.loc[metrics.status.eq('ok'),key].between(0,1).all())
            self.assertEqual(len(pd.read_csv(output/'configuration_summary.csv')),30)

if __name__=='__main__':unittest.main()

"""Synthetic end-to-end checks; FSL registration is replaced by identity copying."""
from pathlib import Path
import sys
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vs5_0_run_fmri import run, plan
from vs0_run_analysis import run_analysis as shared_run
from vs5_0_utils_config import read_config, SETUPS, verify_manifest
from vs5_fMRI_prep import materialize_windows
from vs5_fMRI_construct import construct_mappings, feature_chunks
from vs5_fMRI_pca import fit_pca


class PipelineTests(unittest.TestCase):
    def fixture(self,root):
        data=root/'fmri';data.mkdir();pairdir=root/'pairs';pairdir.mkdir()
        affine=np.eye(4);shape=(3,3,3);reference=data/'reference.nii.gz'
        nib.save(nib.Nifti1Image(np.ones(shape),affine),reference)
        atlas=data/'atlas.nii.gz';nib.save(nib.Nifti1Image(np.ones(shape),affine),atlas)
        labels=data/'labels.csv';pd.DataFrame({'index':[1],'label':['TestRegion']}).to_csv(labels,index=False)
        rng=np.random.default_rng(42)
        for subject in ('0001','0002'):
            feat=data/subject/f'{subject}.feat';(feat/'reg').mkdir(parents=True);(feat/'mc').mkdir();(feat/'custom_timing_files').mkdir()
            image=nib.Nifti1Image(rng.normal(size=shape+(70,)).astype('float32')+100,affine)
            image.header.set_zooms((1,1,1,1.4));image.header.set_xyzt_units('mm','sec')
            nib.save(image,feat/'filtered_func_data.nii.gz')
            mask=np.ones(shape);mask[0,0,0]=subject=='0001'
            nib.save(nib.Nifti1Image(mask,affine),feat/'mask.nii.gz')
            nib.save(nib.Nifti1Image(np.ones(shape),affine),feat/'example_func.nii.gz')
            shutil.copyfile(reference,feat/'reg/standard.nii.gz');np.savetxt(feat/'reg/example_func2standard.mat',np.eye(4))
            np.savetxt(feat/'mc/prefiltered.par',np.zeros((70,6)))
            old=[3,37,71] if subject=='0001' else [3,37]
            new=[20,54] if subject=='0001' else [20,54,80]
            for i,onsets in enumerate((old,new),1):np.savetxt(feat/f'custom_timing_files/ev{i}.txt',np.column_stack([onsets,np.full(len(onsets),2),np.ones(len(onsets))]))
            (feat/'design.fsf').write_text('set fmri(tr) 1.4\nset fmri(temphp_yn) 0\nset fmri(custom1) "OLD.txt"\nset fmri(evtitle1) "old"\nset fmri(custom2) "NEW.txt"\nset fmri(evtitle2) "new"\n')
        for pairing,meg in [('match',['SUBJ_0001','SUBJ_0002']),('order',['SUBJ_0002','SUBJ_0001'])]:
            pd.DataFrame({'ieeg_subject':['I1','I2'],'meg_subject':meg}).to_csv(pairdir/f'{pairing}_pairing_dem.csv',index=False)
            pd.DataFrame({'ieeg_subject':['I1','I2'],'meg_subject':meg,'channel_index':[0,0], 'ieeg_x':[0.,2.], 'ieeg_y':[0.,2.],'ieeg_z':[1.,2.]}).to_csv(pairdir/f'{pairing}_pairing_elect.csv',index=False)
        template=Path(__file__).resolve().parents[1]/'out'
        configs={name:json.loads((template/name/'config.json').read_text()) for name in ('vs5_fMRI_prep','vs5_fMRI_construct','vs5_fMRI_pca')}
        paths={name:root/name/'config.json' for name in configs}
        for name,cfg in configs.items():
            p=cfg['parameters'];p['pairing_dir']=str(pairdir)
            if name=='vs5_fMRI_prep':
                p['fmri'].update(root=str(data),reference=str(reference));p['cache_dir']=str(root/'subjects')
                p['atlas']=dict(name='test',maps=str(atlas),labels=str(labels));p['feature_chunk']=7
            if name=='vs5_fMRI_construct':p['electrophysiology']['enabled']=False;p.update(preparation_config=str(paths['vs5_fMRI_prep']),cache_dir=str(root/'mappings'))
            if name=='vs5_fMRI_pca':
                p.update(construction_config=str(paths['vs5_fMRI_construct']),cache_dir=str(root/'fits'),n_components=3,feature_chunk=7,preview_voxels=2)
            paths[name].parent.mkdir();paths[name].write_text(json.dumps(cfg))
        return paths

    def test_end_to_end_and_pairing_reuse(self):
        with tempfile.TemporaryDirectory() as temp,patch('vs5_fMRI_prep.transform_image',side_effect=lambda source,destination,*a,**k:shutil.copyfile(source,destination)),warnings.catch_warnings():
            warnings.simplefilter('ignore');root=Path(temp);paths=self.fixture(root);session=set()
            output=shared_run(paths['vs5_fMRI_pca'],'match',recompute=True,fmri_session=session)
            index=pd.read_csv(output/'pca_index.csv');self.assertEqual(len(index),30)
            self.assertEqual(len(pd.read_csv(output/'preview_index.csv')),3)
            verify_manifest(output)
            for row in index.itertuples():
                result=Path(row.result);saved=np.load(result/'pca.npz');weights=np.load(result/'weights.npy')
                projected=saved['condition_scores'];k=weights.shape[1]
                expected=projected.mean(axis=0).reshape(-1,k) if row.condition_mode=='average' else projected.reshape(-1,k)
                np.testing.assert_allclose(expected,saved['scores'],atol=2e-6)
                self.assertEqual(int(saved['n_trials_per_condition']),2)
                self.assertEqual(int(saved['n_observations']),10 if row.condition_mode=='average' else 20)
                self.assertTrue((result/'feature_means.npy').exists())
                self.assertEqual(json.loads((result/'manifest.json').read_text())['computation']['kind'],row.configuration)
            prepared=pd.read_csv(paths['vs5_fMRI_prep'].parent/'match/prepared.csv',dtype=str)
            before={row.cache:Path(row.cache,'manifest.json').stat().st_mtime_ns for row in prepared.itertuples()}
            for row in prepared.itertuples():
                cache=Path(row.cache)
                self.assertFalse((cache/'signal.npy').exists())
                self.assertFalse((cache/'hrf_pitch.npy').exists())
                with tempfile.TemporaryDirectory() as work:
                    target=materialize_windows(cache,'signal',Path(work)/'signal.npy',7)
                    windows=np.load(target)
                    source=json.loads((cache/'source.json').read_text());image=nib.load(source['source_image'])
                    mask=nib.load(source['source_mask']).get_fdata()>0
                    y=image.get_fdata(dtype=np.float32)[mask].T;y-=y.mean(axis=0,dtype=np.float64)
                    with np.load(cache/'extraction.npz') as plan:
                        expected=y[plan['left']]*(1-plan['fraction'][...,None])+y[plan['right']]*plan['fraction'][...,None]
                    np.testing.assert_allclose(windows,expected,atol=2e-6)
            other=run(paths['vs5_fMRI_pca'],'order',True,session)
            second=pd.read_csv(other/'pca_index.csv');both=index.merge(second,on=['model','configuration','condition_mode'],suffixes=('_first','_second'))
            invariant=both.configuration.isin(['full_average','full_concatenated','coverage_average'])
            self.assertTrue((both.loc[invariant,'result_first']==both.loc[invariant,'result_second']).all())
            first_map=paths['vs5_fMRI_construct'].parent/'match/full_average/mapping.npz'
            second_map=paths['vs5_fMRI_construct'].parent/'order/full_average/mapping.npz'
            self.assertEqual(first_map.stat().st_ino,second_map.stat().st_ino)
            self.assertTrue((both.loc[~invariant,'result_first']!=both.loc[~invariant,'result_second']).all())
            for cache,mtime in before.items():self.assertEqual(Path(cache,'manifest.json').stat().st_mtime_ns,mtime)
            # Cached rerun does not extract any windows and preserves index references.
            with patch('vs5_fMRI_pipeline.materialize_windows',side_effect=AssertionError('Should reuse fits')):
                self.assertEqual(run(paths['vs5_fMRI_pca'],'match'),output)
            self.assertFalse(list(root.rglob('signal.npy')))
            self.assertFalse(list(root.rglob('vs5_windows_*')))
            # Changed source data invalidates existing manifests without silently reusing results.
            feat=root/'fmri/0001/0001.feat/filtered_func_data.nii.gz'
            feat.touch()
            with self.assertRaisesRegex(ValueError,'changed|Stale'):
                run(paths['vs5_fMRI_pca'],'match')

    def test_constructions_and_pca_against_dense_svd(self):
        rng=np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);spatials={};windows={};selection={}
            for subject,n in [('0001',5),('0002',4)]:
                rows=np.arange(n)
                spatials[subject]=dict(voxel_index=rows,coordinates=np.column_stack([rows,rows*0,rows*0]))
                windows[subject]=root/f'{subject}.npy';np.save(windows[subject],rng.normal(size=(4,3,n)))
                selection[subject]={'old':np.array([0,2]),'new':np.array([1,3])}
            corr=pd.DataFrame({'ieeg_subject':['I1','I2'],'fmri_subject':['0001','0002']})
            elect=pd.DataFrame({'ieeg_subject':['I1','I2'],'channel_index':[0,0],'x':[0.,3.],'y':[0.,0.],'z':[0.,0.]})
            mappings,_=construct_mappings(spatials,corr,elect,SETUPS)
            for kind,(mapping,meta) in mappings.items():
                for mode in ('average','concatenate'):
                    chunks=lambda:feature_chunks(windows,selection,mapping,kind,mode,2)
                    blocks=list(chunks());x=np.concatenate([b[2] for b in blocks],axis=1)
                    self.assertEqual(x.shape[1],len(meta))
                    if kind=='full_average':
                        a=np.load(windows['0001'])[:,:,:4];b=np.load(windows['0002'])
                        average=(a+b)/2
                        old,new=average[selection['0001']['old']],average[selection['0001']['new']]
                        expected=((old+new)/2).reshape(6,4) if mode=='average' else np.concatenate([old,new]).reshape(12,4)
                        np.testing.assert_allclose(x,expected)
                    folder=root/f'{kind}_{mode}';params=dict(condition_mode=mode,feature_chunk=2,n_components=2,max_gram_gib=1,block_scaling=False)
                    fit_pca(folder,chunks,'signal',np.arange(3),2,params)
                    u,s,vt=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
                    result=np.load(folder/'pca.npz');weights=np.load(folder/'weights.npy')
                    np.testing.assert_allclose(result['explained_variance'],s[:2]**2/(len(x)-1),rtol=1e-8)
                    np.testing.assert_allclose((x-x.mean(axis=0))@weights,result['scores'],atol=2e-6)
                    np.testing.assert_allclose(np.load(folder/'feature_means.npy'),x.mean(axis=0))

    def test_fixed_hrf_fit_and_reconstruction(self):
        from vs5_fMRI_prep import event_design, ridge_operator, interpolation_plan
        hrf=dict(model='gamma',dt_seconds=.01,duration_seconds=32.,delay_seconds=6.,dispersion_seconds=3.)
        events=pd.DataFrame({'onset':[3.,25.],'duration':[2.,2.],'condition':['old','new']})
        times=np.arange(80.)
        task,_=event_design(times,events,[0.],hrf,'duration')
        q=np.ones((80,1))/np.sqrt(80)
        operator,diagnostic=ridge_operator(task,q,0.)
        beta=np.array([[2.,-3.],[4.,5.]])
        y=task@beta+30.
        np.testing.assert_allclose(operator@(y-q@(q.T@y)),beta,atol=1e-10)
        pitch,_=event_design(times,events,[0,.35,.7,1.05,1.4],hrf,'impulse')
        _,diagnostic=ridge_operator(pitch,q,.1)
        self.assertLess(diagnostic['effective_task_df'],pitch.shape[1])
        with self.assertRaisesRegex(ValueError,'extrapolation'):
            interpolation_plan(np.arange(5),np.array([5.]))
        with tempfile.TemporaryDirectory() as temp:
            cache=Path(temp);lags=np.arange(5)*1.4
            (cache/'source.json').write_text(json.dumps({'options':{}}))
            events.to_csv(cache/'events.csv',index=False)
            np.savez(cache/'spatial.npz',lags=lags,voxel_index=[0,1],shape=[2,1,1])
            amplitudes=np.arange(20,dtype=np.float32).reshape(2,5,2)
            templates=np.arange(50,dtype=np.float32).reshape(2,5,5)/10
            np.save(cache/'hrf_pitch_amplitudes.npy',amplitudes)
            np.save(cache/'hrf_pitch_templates.npy',templates)
            target=materialize_windows(cache,'hrf_pitch',cache/'windows.npy',1)
            np.testing.assert_allclose(np.load(target),np.einsum('elp,epv->elv',templates,amplitudes),rtol=1e-6)

    def test_config_and_dispatch(self):
        from vs0_run_analysis import read_config as shared_read, required_analyses
        root=Path(__file__).resolve().parents[1]
        cfg=shared_read(root/'out/vs5_fMRI_pca/config.json')
        self.assertEqual(cfg['schema_version'],2)
        self.assertEqual(required_analyses('vs5_fMRI_construct'),['vs5_fMRI_prep'])
        self.assertEqual(len(plan(root/'out/vs5_fMRI_pca/config.json',['all'])),22)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'old.json';path.write_text(json.dumps(dict(schema_version=1,analysis='vs5_fMRI_activity',parameters={})))
            with self.assertRaisesRegex(ValueError,'Inactive'):read_config(path)

if __name__=='__main__':unittest.main()

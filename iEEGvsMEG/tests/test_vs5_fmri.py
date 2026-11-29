"""Numerical and workflow checks for vs5; no cluster recordings/downloads required."""
import ast
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vs5_0_run_fmri as runner
from vs5_0_utils_config import (subject_correspondence, read_config, verify_manifest,
                              check_fmri_inputs, require_fmri_inputs)
from vs5_0_utils_fmri import read_timing, fir_design, prepare_subject
from vs5_1_utils_analysis import construct_fmri, hrf_transform, write_activity


class FmriNumericalTests(unittest.TestCase):
    def test_condition_identity_and_zero_weight_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            feat = root / '0011.feat'
            feat.mkdir()
            (feat / 'design.fsf').write_text('set fmri(analysis) 1\n')
            (root / 'fMRIBehavioralTask').mkdir()
            for condition, onset in [('OLD', 10), ('NEW', 20)]:
                np.savetxt(root / 'fMRIBehavioralTask' / f'SUBJ0011_{condition}.txt', [[0, 0, 0], [onset, 2, 1]])
            _, events, _, audit = read_timing(feat, root, '0011')
            self.assertEqual(set(events.condition), {'old', 'new'})
            self.assertEqual(len(events), 2)
            self.assertEqual(sum(row['omitted_zero_weight'] for row in audit), 2)

    def test_subject_identity_and_collision(self):
        pairs = pd.DataFrame(dict(ieeg_subject=['I1', 'I2'], meg_subject=['SUBJ_0002', 'SUBJ_0004']))
        self.assertEqual(subject_correspondence(pairs).fmri_subject.tolist(), ['0002', '0004'])
        pairs.meg_subject = ['0002', 'SUBJ_0002']
        with self.assertRaises(ValueError):
            subject_correspondence(pairs)
        pairs.meg_subject = ['arbitrary', '0004']
        with self.assertRaises(ValueError):
            subject_correspondence(pairs)

    def test_coverage_and_controls_preserve_owner_order(self):
        times = np.arange(5.)
        records = {}
        for subject, voxels, offset in [('0002', [0, 1, 2], 0), ('0004', [1, 2, 3], 10)]:
            records[subject] = dict(times=times, voxel_index=np.array(voxels),
                coordinates=np.column_stack([voxels, np.zeros(3), np.zeros(3)]),
                profiles=np.array(voxels)[:, None] + offset + times[None, :],
                shape=np.array([4, 1, 1]), affine=np.eye(4))
        pairs = pd.DataFrame(dict(ieeg_subject=['I1', 'I2'], fmri_subject=['0002', '0004']))
        electrodes = pd.DataFrame(dict(subject=['I2', 'I1', 'I2'], x=[3., 0., 2.], y=0., z=0.))
        kinds = list(runner.read_config(ROOT / 'out/vs5_fMRI_construct/config.json')['parameters']['configurations'])
        datasets, audit, _ = construct_fmri(records, pairs, electrodes, kinds, 4)
        average, meta = datasets['full_average']
        np.testing.assert_allclose(average[0], np.array([1, 2])[:, None] + 5 + times)
        self.assertEqual(meta.voxel_index.tolist(), [1, 2])
        values, meta = datasets['paired_coverage']
        self.assertEqual(meta.ieeg_subject.tolist(), ['I2', 'I1', 'I2'])
        np.testing.assert_allclose(values[0][:, 0], [13, 0, 12])
        second, _, _ = construct_fmri(records, pairs, electrodes, kinds, 4)
        np.testing.assert_array_equal(datasets['random_control'][0][0], second['random_control'][0][0])
        self.assertEqual(len(audit), len(electrodes) * 2)
        self.assertEqual(sum(len(a) for a in datasets['full_concatenated'][0]), 6)

    def test_hrf_is_linear_for_signed_evoked_and_ignores_prestimulus(self):
        times = np.arange(-.2, 2, .02)
        signal = np.sin(times)[None, :]
        params = dict(model='gamma', representation='signed_evoked', duration_seconds=32,
                      delay_seconds=6, dispersion_seconds=3)
        lags = np.arange(0, 21, 1.4)
        a = hrf_transform(signal, times, lags, params)
        np.testing.assert_allclose(hrf_transform(signal * 3, times, lags, params), a * 3)
        altered = signal.copy()
        altered[:, times < 0] = 999
        np.testing.assert_allclose(hrf_transform(altered, times, lags, params), a)
        self.assertEqual(a.shape, (1, len(lags)))
        with self.assertRaises(ValueError):
            hrf_transform(signal, times[::-1], lags, params)

    def test_fir_joint_regression_recovers_overlapping_responses(self):
        rng = np.random.default_rng(5)
        events = pd.DataFrame(dict(onset=[4.2, 9.8, 15.4, 24.6, 35.1, 45.2],
                                   condition=['old', 'new'] * 3))
        matrix = fir_design(80, 1.4, events, np.arange(4) * 1.4, np.zeros((80, 6)))[:, :8]
        coefficients = rng.normal(size=(8, 3))
        np.testing.assert_allclose(np.linalg.lstsq(matrix, matrix @ coefficients, rcond=None)[0], coefficients, atol=1e-12)

    def test_fmri_preparation_recovers_profiles_and_reuses_cache(self):
        """Exercise image loading, regression and caching; mock only FSL resampling."""
        import subprocess
        rng = np.random.default_rng(55)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            feat = root / '0002/0002.feat'
            for name in ('mc', 'reg', 'logs'):
                (feat/name).mkdir(parents=True, exist_ok=True)
            behavior = root/'fMRIBehavioralTask'
            behavior.mkdir()
            for condition, onsets in [('OLD', [10.1, 30.2, 50.3]), ('NEW', [20.4, 40.5, 60.6])]:
                np.savetxt(behavior/f'SUBJ0002_{condition}.txt', np.column_stack([onsets, np.ones(3)*2, np.ones(3)]))
            (feat/'design.fsf').write_text('set fmri(tr) 1.4\nset fmri(temphp_yn) 0\nset fmri(templp_yn) 0\n')
            motion = rng.normal(size=(100,6)) * .001
            np.savetxt(feat/'mc/motion.par', motion)
            _, events, _, _ = read_timing(feat, root, '0002')
            lags = np.arange(0, 5.6, 1.4)
            matrix = fir_design(100, 1.4, events, lags, motion)
            coefficients = rng.normal(size=(len(lags)*2,12))
            data = (matrix[:, :len(lags)*2] @ coefficients + 1000).T.reshape(3,2,2,100)
            affine = np.diag([2.,2.,2.,1.])
            image = nib.Nifti1Image(data.astype(np.float32), affine)
            image.header.set_zooms((2.,2.,2.,1.4))
            image.header.set_xyzt_units('mm','sec')
            nib.save(image, feat/'filtered_func_data.nii.gz')
            reference = nib.Nifti1Image(np.ones((3,2,2),np.float32), affine)
            for path in [root/'reference.nii.gz', feat/'mask.nii.gz', feat/'example_func.nii.gz', feat/'reg/standard.nii.gz']:
                nib.save(reference,path)
            np.savetxt(feat/'reg/example_func2standard.mat', np.eye(4))
            def fsl(command, **kwargs):
                self.assertEqual(command[0],'flirt')
                nib.save(nib.load(command[command.index('-in')+1]),command[command.index('-out')+1])
                return subprocess.CompletedProcess(command,0,stdout='',stderr='')
            params=dict(response_window_seconds=5.6,max_design_condition_number=1e6,feature_chunk=3)
            with patch('vs5_0_utils_fmri.subprocess.run',side_effect=fsl) as resample:
                result, info, file = prepare_subject(root,'0002',root/'reference.nii.gz',params,root/'cache')
                count=resample.call_count
                repeated, _, _ = prepare_subject(root,'0002',root/'reference.nii.gz',params,root/'cache')
                self.assertEqual(resample.call_count,count)
            expected=coefficients.reshape(2,len(lags),12).mean(axis=0).T
            np.testing.assert_allclose(result['profiles'],expected,atol=2e-3)
            np.testing.assert_array_equal(result['profiles'],repeated['profiles'])
            self.assertTrue(file.exists())
            self.assertEqual(info['audit']['condition_mode'],'average')

    def test_all_pair_correlations_and_exact_distances(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            reference = np.array([[0, 1, 2], [2, 1, 0.]])
            target = np.array([[0, 2, 4], [1, 1, 1.], [2, 1, 0.]])
            ref_meta = pd.DataFrame(dict(x=[0., 3.], y=0., z=0., atlas_region=['A', 'B']))
            target_meta = pd.DataFrame(dict(x=[0., 4., 8.], y=0., z=0., atlas_region=['C', 'D', 'E']))
            write_activity(folder, 'ieeg', [reference], ref_meta, np.arange(3),
                           [target[:2], target[2:]], target_meta, np.arange(3),
                           dict(reference_chunk=1, target_chunk=1))
            index = pd.read_csv(folder / 'blocks.csv')
            self.assertEqual(index.n_pairs.sum(), 6)
            recovered, distances = np.zeros((2, 3)), np.zeros((2, 3))
            for name in index.file:
                with np.load(folder / name) as block:
                    selection = np.ix_(block['reference_index'], block['target_index'])
                    recovered[selection] = block['correlation']
                    distances[selection] = block['distance_mm']
            np.testing.assert_allclose(recovered[:, [0, 2]], [[1, -1], [-1, 1]])
            self.assertTrue(np.isnan(recovered[:, 1]).all())
            np.testing.assert_allclose(distances, [[0, 4, 8], [3, 1, 5]])

    def test_notebooks_have_no_functions_and_all_cells_compile(self):
        for path in ROOT.glob('vs5_fMRI_*.ipynb'):
            notebook = json.loads(path.read_text())
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    source = ''.join(cell['source'])
                    tree = ast.parse(source)
                    self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) for node in ast.walk(tree)))
                    compile(source, str(path), 'exec')


class FmriWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.out = self.base / 'out'
        self.raw = self.base / 'raw'
        self.raw.mkdir()
        self.fmri = self.base / 'fmri'
        for subject in ('0002', '0004'):
            feat = self.fmri / subject / f'{subject}.feat'
            for filename in ('design.fsf', 'filtered_func_data.nii.gz', 'mask.nii.gz',
                             'example_func.nii.gz', 'reg/standard.nii.gz',
                             'reg/example_func2standard.mat', 'mc/motion.par'):
                file = feat / filename
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text('preflight fixture; preparation is mocked')
        self.rng = np.random.default_rng(2)
        times = np.arange(50) / 25 - .2
        self.bold_times = np.arange(0, 21, 1.4)
        meta, elect = [], []
        self.meg_subjects = ['SUBJ_0002', 'SUBJ_0004']
        for owner, meg in zip(['I1', 'I2'], self.meg_subjects):
            with (self.raw / f'{owner}_epochs.p').open('wb') as stream:
                pickle.dump(self.rng.normal(size=(8, 2, len(times))), stream)
            (self.raw / f'{owner}_info.json').write_text(json.dumps(dict(event_id=[1, 2] * 4, time_epoch=times.tolist())))
            for channel in range(2):
                xyz = [2. * channel, 0., 0.]
                meta.append(dict(subject=owner, channel_index=channel, x=xyz[0], y=0., z=0.))
                elect.append(dict(ieeg_subject=owner, meg_subject=meg, channel_index=channel,
                    source_index=channel, random_source_index=2, distance_mm=0.,
                    ieeg_x=xyz[0], ieeg_y=0., ieeg_z=0., meg_x=xyz[0], meg_y=0., meg_z=0.,
                    coverage_source_indices=json.dumps({s: channel for s in self.meg_subjects})))
            with (self.raw / f'{meg}_source.p').open('wb') as stream:
                pickle.dump(self.rng.normal(size=(2, 3, len(times))), stream)
            pd.DataFrame(dict(x=[0., 2., 4.], y=0., z=0.)).to_csv(self.raw / f'{meg}_pos.csv', index=False)
        pd.DataFrame(meta).to_csv(self.raw / 'metadata.csv', index=False)
        pairdir = self.out / 'vs0_pairs'
        pairdir.mkdir(parents=True)
        for pairing in ('match', 'random_001'):
            pd.DataFrame(dict(ieeg_subject=['I1', 'I2'], meg_subject=self.meg_subjects)).to_csv(pairdir / f'{pairing}_pairing_dem.csv', index=False)
            pd.DataFrame(elect).to_csv(pairdir / f'{pairing}_pairing_elect.csv', index=False)
        atlas = nib.Nifti1Image(np.ones((5, 2, 2), dtype=np.int16), np.diag([2., 2., 2., 1.]))
        nib.save(atlas, self.raw / 'atlas.nii.gz')
        pd.DataFrame(dict(index=[1], label=['Test_ROI'])).to_csv(self.raw / 'atlas.csv', index=False)
        for analysis in ('vs5_fMRI_construct', 'vs5_fMRI_pca', 'vs5_fMRI_activity', 'vs5_fMRI_joint'):
            config = json.loads((ROOT / 'out' / analysis / 'config.json').read_text())
            config = json.loads(json.dumps(config).replace('{ROOT}', str(ROOT)).replace('{OUT}', str(self.out)))
            p = config['parameters']
            if analysis == 'vs5_fMRI_construct':
                p['data'].update(meg_dir=str(self.raw), ieeg_dir=str(self.raw), metadata_csv=str(self.raw/'metadata.csv'),
                                 meg_coordinate_unit='mm', meg_tmin=-.2, sfreq=25.)
                p['atlas'] = dict(name='fixture', maps=str(self.raw/'atlas.nii.gz'), labels=str(self.raw/'atlas.csv'))
                p['fmri']['cache_dir'] = str(self.out / 'shared')
                p['fmri']['reference'] = str(self.raw/'atlas.nii.gz')
                p['fmri']['root'] = str(self.fmri)
            if analysis == 'vs5_fMRI_activity':
                p.update(reference_chunk=2, target_chunk=3)
            p['n_components'] = 5
            folder = self.out / analysis
            folder.mkdir()
            (folder / 'config.json').write_text(json.dumps(config))

    def tearDown(self):
        self.temp.cleanup()

    def prepared(self, root, subject, reference, params, cache_dir, recompute):
        from vs5_0_utils_config import file_record
        cache = Path(cache_dir) / subject
        cache.mkdir(parents=True, exist_ok=True)
        file = cache / 'mean_profiles.npz'
        if not file.exists():
            np.savez(file, fixture=np.ones(1))
            (cache / 'manifest.json').write_text('{"fixture": true}')
        profiles = np.vstack([np.sin(self.bold_times / (i+1)) + i for i in range(4)])
        if subject == '0004':
            profiles = profiles * 2
        return dict(profiles=profiles, times=self.bold_times, coordinates=np.column_stack([np.arange(4)*2., np.zeros(4), np.zeros(4)]),
                    voxel_index=np.arange(4), shape=np.array([5,2,2]), affine=np.diag([2.,2.,2.,1.])), dict(audit={'fixture':True}, inputs=[file_record(file)]), file

    def test_end_to_end_all_stages_and_stale_protection(self):
        from vs0_run_analysis import run_analysis
        with patch('vs5_0_utils_fmri.prepare_subject', side_effect=self.prepared) as prepare:
            pca = run_analysis(self.out/'vs5_fMRI_pca/config.json', 'match')
            self.assertEqual(prepare.call_count, 2)
            index = pd.read_csv(pca/'pca_index.csv')
            self.assertEqual(len(index), 17)  # iEEG × 2; MEG × 5 × 2; fMRI × 5.
            self.assertEqual(set(index.variant), {'native', 'hrf'})
            verify_manifest(pca)
            activity = run_analysis(self.out/'vs5_fMRI_activity/config.json', 'match')
            for modality in ['ieeg', 'meg']:
                blocks = pd.read_csv(activity/'full_average'/f'{modality}_fmri/blocks.csv')
                self.assertEqual(blocks.n_pairs.sum(), (4 if modality=='ieeg' else 3)*4)
            self.assertEqual(prepare.call_count, 2)  # Derived jobs reuse construction.
            runner.run(self.out/'vs5_fMRI_pca/config.json', 'random_001')
            self.assertTrue((self.out/'vs5_fMRI_pca/random_001/native/ieeg.npz').exists())
            with (self.raw/'I1_info.json').open('a') as stream:
                stream.write(' ')
            with self.assertRaisesRegex(ValueError, 'Input changed'):
                runner.run(self.out/'vs5_fMRI_pca/config.json', 'match')

    def test_dry_run_and_joint_placeholder(self):
        jobs = runner.plan(self.out/'vs5_fMRI_pca/config.json', ['match', 'random_001'])
        self.assertEqual([job['pairing'] for job in jobs], ['match', 'random_001'])
        self.assertFalse((self.out/'vs5_fMRI_pca/match').exists())
        result = runner.run(self.out/'vs5_fMRI_joint/config.json', 'match')
        self.assertEqual(json.loads((result/'manifest.json').read_text())['status'], 'not_implemented')
        self.assertEqual(json.loads((result/'joint_model.json').read_text())['status'], 'not_implemented')

    def test_failure_does_not_publish_partial_result(self):
        with patch('vs5_0_utils_fmri.prepare_subject', side_effect=ValueError('subject failure')):
            with self.assertRaisesRegex(ValueError, 'subject failure'):
                runner.run(self.out/'vs5_fMRI_construct/config.json', 'match')
        self.assertFalse((self.out/'vs5_fMRI_construct/match').exists())

    def test_preflight_reports_missing_cohort_before_preparation(self):
        path = self.out/'vs0_pairs/match_pairing_dem.csv'
        pairs = pd.read_csv(path, dtype=str)
        pairs.loc[0, 'meg_subject'] = 'SUBJ_0056'
        pairs.to_csv(path, index=False)
        cfg = read_config(self.out/'vs5_fMRI_construct/config.json')
        _, report, _, available = check_fmri_inputs(cfg, 'match')
        self.assertEqual(available, ['0002', '0004'])
        self.assertEqual(report.loc[~report.available, 'fmri_subject'].tolist(), ['0056'])
        with self.assertRaisesRegex(FileNotFoundError, 'SUBJ_0056 -> 0056'):
            require_fmri_inputs(cfg, 'match')
        with patch('vs5_0_utils_fmri.prepare_subject') as prepare:
            with self.assertRaisesRegex(FileNotFoundError, 'No participant was skipped or replaced'):
                runner.run(self.out/'vs5_fMRI_construct/config.json', 'match')
            prepare.assert_not_called()
        self.assertFalse((self.out/'vs5_fMRI_construct/match').exists())

    def test_check_inputs_mode_does_not_run_analyses(self):
        import contextlib
        import io
        with patch.object(runner, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            runner.main(['--config', str(self.out/'vs5_fMRI_pca/config.json'), '--check-inputs'])
        run.assert_not_called()

    def test_inline_figure_cells_execute_against_saved_results(self):
        import contextlib
        import io
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with patch('vs5_0_utils_fmri.prepare_subject', side_effect=self.prepared):
            runner.run(self.out/'vs5_fMRI_pca/config.json','match')
            runner.run(self.out/'vs5_fMRI_activity/config.json','match')
        for filename in ('vs5_fMRI_coverage_visualization.ipynb','vs5_fMRI_pca.ipynb','vs5_fMRI_activity.ipynb'):
            notebook=json.loads((ROOT/filename).read_text())
            scope={}
            for cell in notebook['cells']:
                if cell['cell_type']!='code':
                    continue
                source=''.join(cell['source'])
                if 'ROOT = Path.cwd()' in source:
                    lines=source.splitlines()
                    source='\n'.join(f'ROOT = Path({str(self.base)!r})' if line.startswith('ROOT = Path.cwd()') else line for line in lines)
                # Check spatial marker rendering on one representative dataset;
                # all numerical PCA variants are exercised in the workflow test.
                if source.startswith('from nilearn import plotting'):
                    scope['PCA']={key:value for key,value in scope['PCA'].items() if key==('native','ieeg')}
                    scope['METADATA']={key:value for key,value in scope['METADATA'].items() if key==('native','ieeg')}
                with contextlib.redirect_stdout(io.StringIO()), patch.object(plt,'show',side_effect=lambda:plt.close('all')):
                    exec(compile(source,filename,'exec'),scope)
            plt.close('all')


if __name__ == '__main__':
    unittest.main()

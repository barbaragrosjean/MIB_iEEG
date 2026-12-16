"""Synthetic scientific checks; no cluster inputs or HRF fitting are required."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
import vs5_fMRI_final as final
from vs5_0_utils_config import read_config, write_manifest


class FinalPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pairs = self.root / 'pairs'
        self.pairs.mkdir()
        self.shared = self.root / 'shared' / 'subjects'
        self.output = self.root / 'final'
        self.cfg = json.loads((SOURCE / 'out/vs5_fMRI_BOLD_estimation/config.json').read_text())
        parameters = self.cfg['parameters']
        parameters['pairing_dir'] = str(self.pairs)
        parameters['cache_dir'] = str(self.shared)
        parameters['fmri']['root'] = str(self.root / 'raw')
        parameters['fmri']['reference'] = str(self.root / 'reference.nii.gz')
        parameters['fmri']['subject_map_csv'] = None
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps(self.cfg))
        self.cfg = read_config(self.config)
        rng = np.random.default_rng(814)
        spatial = rng.normal(size=(3, 7))
        self.data = []
        for si, subject in enumerate(('0001', '0002')):
            cache = self.shared / subject / 'signature'
            cache.mkdir(parents=True)
            n = 12+si
            clean = rng.normal(size=(n, 3)) @ spatial + (si+1)*10
            self.data.append(clean)
            order = np.arange(7) if si == 0 else np.arange(7)[::-1]
            np.save(cache / 'clean.npy', clean[:, order])
            np.save(cache / 'frame_times.npy', np.arange(n)*2.)
            pd.DataFrame(dict(voxel_index=order, bilateral_roi=['ROI']*7)).to_csv(cache / 'features.csv', index=False)
            np.savez(cache / 'spatial.npz', shape=[2, 2, 2], affine=np.eye(4))
            pd.DataFrame(dict(trial_index=np.arange(5), onset=[-1., 0., 3., 7., 30.],
                              condition=['old', 'old', 'new', 'old', 'new'])).to_csv(cache / 'events.csv', index=False)
            (cache / 'config_snapshot.json').write_text(json.dumps(self.cfg))
            (cache / 'diagnostics.json').write_text(json.dumps(dict(fmri_subject=subject)))
            write_manifest(cache, dict(inputs=[], signature=subject))
        for group in final.PAIRING_IDS:
            ieeg = ['A', 'B'] if group == 'match' else ['B', 'A']
            pd.DataFrame(dict(ieeg_subject=ieeg, meg_subject=['SUBJ_1', 'SUBJ_2'])).to_csv(
                self.pairs / f'{group}_pairing_dem.csv', index=False)
        self.command = ['--config', str(self.config), '--output', str(self.output), '--existing-only',
                        '--feature-chunk', '2', '--component-chunk', '2', '--trial-chunk', '2']

    def tearDown(self):
        self.temp.cleanup()

    def test_all_groups_pca_epoch_correlation_and_notebook(self):
        with redirect_stdout(io.StringIO()):
            final.main(self.command)
        folders = [p for p in (self.output / '_cohorts').iterdir() if p.is_dir()]
        self.assertEqual(len(folders), 1)
        numerical = folders[0]
        with np.load(numerical / 'pca.npz') as pca:
            self.assertEqual(int(pca['n_components']), 3)
            x = np.concatenate([(d-d.mean(axis=0))/np.sqrt(len(d)-1) for d in self.data])
            _, singular, _ = np.linalg.svd(x, full_matrices=False)
            np.testing.assert_allclose(pca['singular_values'], singular[:3], rtol=1e-10)
            self.assertAlmostEqual(float(pca['explained_variance_ratio'].sum()), 1.)
        weights = np.load(numerical / 'weights.npy')
        scores = np.load(numerical / 'scores.npy')
        np.testing.assert_allclose(weights.T @ weights, np.eye(3), atol=1e-6)
        centered = np.concatenate([d-d.mean(axis=0) for d in self.data])
        np.testing.assert_allclose(scores, centered @ weights, atol=2e-6)
        np.testing.assert_allclose(scores @ weights.T, centered, atol=2e-6)
        indices = np.load(numerical / 'epoch_scan_indices.npy')
        np.testing.assert_array_equal(np.load(numerical / 'epoch_relative_seconds.npy'), [0, 2, 4, 6, 8])
        np.testing.assert_array_equal(indices[1], [1, 2, 3, 4, 5])  # exact onset tie -> earlier volume
        self.assertEqual(indices.shape, (6, 5))
        index = json.loads((numerical / 'correlations.json').read_text())
        matrices = np.concatenate([np.load(numerical / c['path']) for c in index['chunks']])
        for component in range(3):
            expected = np.corrcoef(scores[indices, component].astype(float))
            np.testing.assert_allclose(matrices[component], expected, atol=1e-6)
        for group in final.PAIRING_IDS:
            trials = pd.read_csv(self.output / group / 'trials.csv', dtype={'fmri_subject': str})
            self.assertEqual(len(trials), 6)
            self.assertEqual(trials.matrix_trial_index.tolist(), list(range(6)))
        match = pd.read_csv(self.output / 'match' / 'trials.csv')
        order = pd.read_csv(self.output / 'order' / 'trials.csv')
        self.assertNotEqual(match.ieeg_subject.tolist(), order.ieeg_subject.tolist())
        # Execute exactly the notebook loading code against the synthetic 22-group output.
        notebook = json.loads((SOURCE / 'vs5_fMRI_final.ipynb').read_text())
        env = dict(Path=Path, json=json, np=np, pd=pd, OUTPUT_ROOT=self.output, GROUPS=list(final.PAIRING_IDS))
        with redirect_stdout(io.StringIO()):
            exec(''.join(notebook['cells'][2]['source']), env)
        self.assertEqual(len(env['correlation_matrices']), 22)
        self.assertEqual(len(env['_loaded_cohorts']), 1)
        # Reruns reuse the completed output, including --recompute once per shared cohort.
        with redirect_stdout(io.StringIO()):
            final.main(self.command)
            final.main(self.command + ['--recompute'])
        self.assertEqual(len(list((numerical.parent / 'archive').iterdir())), 1)

    def test_full_rank_and_recording_grid_checks(self):
        subjects = pd.DataFrame(dict(fmri_subject=['0001', '0002'],
            cache=[str(self.shared / sid / 'signature') for sid in ('0001', '0002')]))
        rng = np.random.default_rng(815)
        for row in subjects.itertuples(index=False):
            cache = Path(row.cache)
            data = np.load(cache / 'clean.npy')
            np.save(cache / 'clean.npy', data+rng.normal(scale=.05, size=data.shape))
        settings = dict(subject_weighting='equal_participant', feature_chunk=2, component_chunk=3, max_gram_gb=1.)
        folder = self.root / 'full_rank'
        folder.mkdir()
        with redirect_stdout(io.StringIO()):
            blocks, scores = final.fit_all_pca(subjects, folder, settings)
        self.assertEqual(scores.shape[1], 7)
        from vs5_0_utils_fmri import common_features
        features, _ = common_features(subjects)
        np.save(Path(subjects.cache.iloc[1]) / 'frame_times.npy', np.arange(13)*2.1)
        with self.assertRaisesRegex(ValueError, 'same TR'):
            final.recording_blocks(subjects, features, 'equal_participant')

    def test_constant_epochs_nan_and_chunk_edges(self):
        destination = self.root / 'constant'
        destination.mkdir()
        scores = np.column_stack([np.arange(9.), np.ones(9), np.sin(np.arange(9.))])
        indices = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        with redirect_stdout(io.StringIO()):
            chunks = final.save_trial_correlations(scores, indices, destination, component_chunk=2, trial_chunk=2)
        self.assertEqual([c['shape'] for c in chunks], [[2, 3, 3], [1, 3, 3]])
        first = np.load(destination / chunks[0]['path'])
        np.testing.assert_allclose(first[0], 1.)
        self.assertTrue(np.isnan(first[1]).all())
        self.assertFalse(np.load(destination / 'valid_trial_components.npy')[1].any())

    def test_missing_group_and_missing_cache_fail(self):
        (self.pairs / 'random_020_pairing_dem.csv').unlink()
        with redirect_stdout(io.StringIO()), self.assertRaises(FileNotFoundError):
            final.main(self.command + ['--dry-run'])
        with self.assertRaises(FileNotFoundError):
            final.resolve_estimate(self.cfg, '9999', self.shared, existing_only=True)


if __name__ == '__main__':
    unittest.main()

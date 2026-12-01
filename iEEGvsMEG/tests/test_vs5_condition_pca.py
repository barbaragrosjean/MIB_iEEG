"""Synthetic checks for shared-basis condition projections; no project data/FSL needed.

Run: python -m unittest discover -s iEEGvsMEG/tests -p 'test_vs5_condition_pca.py'
"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vs5_0_run_fmri import save_dataset, load_dataset, load_condition_arrays
from vs5_1_utils_analysis import construct_fmri, hrf_transform, save_pca
from vs5_0_utils_config import SETUPS


class ConditionProjectionTests(unittest.TestCase):
    def test_projection_uses_average_center_and_scale_across_blocks(self):
        rng = np.random.default_rng(42)
        # A condition-specific constant offset detects accidental per-condition centering.
        conditions = [rng.normal(size=(2, p, 15)) for p in (4, 7)]
        for block in conditions:
            block[0] += 3
            block[1] -= 3
        arrays = [block.mean(axis=0) for block in conditions]
        metadata = pd.DataFrame({'feature_index': np.arange(11)})
        for scaling in (False, True):
            params = dict(block_scaling=scaling, n_components=4,
                          feature_chunk=3, max_gram_gib=1)
            with tempfile.TemporaryDirectory() as folder:
                baseline = save_pca(folder, 'baseline', arrays, metadata, np.arange(15), params)
                fit = save_pca(folder, 'conditions', arrays, metadata, np.arange(15), params,
                               condition_arrays=conditions)
                np.testing.assert_allclose(fit.weights, baseline.weights)
                np.testing.assert_allclose(fit.scores, baseline.scores)
                mean = np.concatenate(arrays).T
                np.testing.assert_allclose(
                    np.linalg.svd(mean - mean.mean(axis=0), compute_uv=False)[:4] * fit.dataset_scale,
                    np.linalg.norm(fit.scores, axis=0),
                )
                with np.load(Path(folder) / 'conditions.npz') as saved:
                    joined = np.concatenate(conditions, axis=1).transpose(0, 2, 1)
                    expected = ((joined - mean.mean(axis=0)) @ fit.weights) * fit.dataset_scale
                    np.testing.assert_allclose(saved['condition_scores'], expected, atol=1e-12)
                    np.testing.assert_allclose(saved['condition_scores'].mean(axis=0), fit.scores, atol=1e-12)
                    self.assertEqual(list(saved['condition_labels']), ['old', 'new'])
                    # Projection preserves the condition offset instead of removing it.
                    self.assertGreater(np.linalg.norm(saved['condition_scores'][0].mean(axis=0)), 0.1)

    def test_all_coverage_setups_keep_conditions_and_feature_order(self):
        rng = np.random.default_rng(7)
        records = {}
        for subject, indices in [('0001', np.array([0, 1, 2, 3])),
                                 ('0002', np.array([1, 2, 3, 4]))]:
            conditions = rng.normal(size=(2, len(indices), 15))
            records[subject] = dict(
                profiles=conditions.mean(axis=0), condition_profiles=conditions,
                condition_labels=np.array(['old', 'new']), times=np.arange(15),
                coordinates=np.column_stack([indices, np.zeros((len(indices), 2))]),
                voxel_index=indices, shape=np.array([5, 1, 1]), affine=np.eye(4),
            )
        pairs = pd.DataFrame({'ieeg_subject': ['A', 'B'], 'fmri_subject': ['0001', '0002']})
        electrodes = pd.DataFrame({'subject': ['A', 'B', 'A'],
                                   'x': [1, 2, 1], 'y': [0, 0, 0], 'z': [0, 0, 0]})
        means, mapping, times = construct_fmri(records, pairs, electrodes, SETUPS)
        conditions, condition_mapping, condition_times = construct_fmri(
            records, pairs, electrodes, SETUPS, conditions=True)
        pd.testing.assert_frame_equal(mapping, condition_mapping)
        np.testing.assert_array_equal(times, condition_times)
        for kind in SETUPS:
            mean_arrays, mean_meta = means[kind]
            condition_arrays, condition_meta = conditions[kind]
            pd.testing.assert_frame_equal(mean_meta, condition_meta)
            for mean, block in zip(mean_arrays, condition_arrays):
                np.testing.assert_allclose(block.mean(axis=0), mean)
            with tempfile.TemporaryDirectory() as folder:
                save_dataset(folder, kind, mean_arrays, mean_meta, times, condition_arrays)
                loaded, loaded_meta, _ = load_dataset(folder, kind)
                restored = load_condition_arrays(folder, kind)
                self.assertEqual(len(loaded_meta), len(mean_meta))
                for mean, block in zip(loaded, restored):
                    np.testing.assert_allclose(block.mean(axis=0), mean, atol=1e-7)

    def test_signed_hrf_average_is_unchanged(self):
        rng = np.random.default_rng(8)
        conditions = rng.normal(size=(2, 5, 51))
        times, bold_times = np.linspace(0, 1, 51), np.arange(0, 21, 1.4)
        params = dict(model='gamma', representation='signed_evoked', duration_seconds=32,
                      delay_seconds=6, dispersion_seconds=3)
        transformed = np.stack([hrf_transform(c, times, bold_times, params) for c in conditions])
        np.testing.assert_allclose(transformed.mean(axis=0),
                                   hrf_transform(conditions.mean(axis=0), times, bold_times, params),
                                   atol=1e-14)

    def test_legacy_mean_only_dataset_requires_recompute(self):
        with tempfile.TemporaryDirectory() as folder:
            save_dataset(folder, 'legacy', [np.ones((2, 3))], pd.DataFrame({'x': [0, 1]}), np.arange(3))
            with self.assertRaisesRegex(ValueError, '--recompute'):
                load_condition_arrays(folder, 'legacy')


if __name__ == '__main__':
    unittest.main()

"""Synthetic checks; no participant data required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vs5_fMRI_corr import summarize_correlations, match_components


class CorrelationTests(unittest.TestCase):
    def test_unique_pairs_and_empty_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'match'
            (folder / 'correlations').mkdir(parents=True)
            a = np.array([[1, .2, .4], [.2, 1, np.nan], [.4, np.nan, 1]])
            chunks = []
            for i, data in enumerate([a, np.full((3, 3), np.nan)]):
                path = f'correlations/components_{i:06d}_{i+1:06d}.npy'
                np.save(folder / path, data[None])
                chunks.append(dict(path=path, component_start=i, component_stop=i+1))
            (folder / 'correlations.json').write_text(json.dumps(dict(shape=[2, 3, 3], chunks=chunks)))
            table = summarize_correlations(tmp, ['match'])['match']
            self.assertAlmostEqual(table.pearson_score.iloc[0], .3)
            self.assertEqual(table.n_valid_pairs.tolist(), [2, 0])
            self.assertTrue(np.isnan(table.pearson_score.iloc[1]))
            self.assertEqual(table.components.tolist(), [1, 2])
            chunks.pop()
            (folder / 'correlations.json').write_text(json.dumps(dict(shape=[2, 3, 3], chunks=chunks)))
            with self.assertRaisesRegex(ValueError, 'missing component'):
                summarize_correlations(tmp, ['match'])

    def write_group(self, root, group, weights, variance, scores=None, order=None):
        folder = Path(root) / group
        folder.mkdir()
        order = np.arange(len(weights)) if order is None else order
        pd.DataFrame({'voxel_index': order}).to_csv(folder / 'features.csv', index=False)
        np.save(folder / 'weights.npy', weights[order])
        np.savez(folder / 'spatial.npz', shape=[2, 2, 2], affine=np.eye(4))
        np.savez(folder / 'pca.npz', explained_variance_ratio=variance)
        pd.DataFrame({'components': np.arange(len(variance))+1,
                      'pearson_score': scores if scores is not None else [.9]*len(variance),
                      'n_valid_pairs': [10]*len(variance)}).to_csv(
                          folder / 'component_correlations.csv', index=False)

    def test_sign_voxel_order_singletons_and_variance_ranking(self):
        x = np.array([1., -1, 1, -1]) / 2
        y = np.array([1., 1, -1, -1]) / 2
        with tempfile.TemporaryDirectory() as tmp:
            self.write_group(tmp, 'a', np.column_stack([x, y]), [.05, .2])
            self.write_group(tmp, 'b', np.column_stack([-x, y]), [.06, .3], [.9, .1], [3, 1, 0, 2])
            result = match_components(tmp, ['a', 'b'])
            self.assertEqual(result.a.tolist(), [2, 1])
            self.assertTrue(pd.isna(result.b.iloc[0]))
            self.assertEqual(result.b.iloc[1], 1)
            self.assertTrue((Path(tmp) / 'component_matches_sync-0.70_spatial-0.70.csv').is_file())
            empty = match_components(tmp, ['a', 'b'], sync_threshold=1)
            self.assertEqual(empty.shape, (0, 2))

    def test_complete_linkage_and_one_component_per_group(self):
        x = np.array([1., -1, 1, -1]) / 2
        y = np.array([1., 1, -1, -1]) / 2
        def at(degrees):
            radians = np.deg2rad(degrees)
            return x*np.cos(radians) + y*np.sin(radians)
        with tempfile.TemporaryDirectory() as tmp:
            self.write_group(tmp, 'a', np.column_stack([at(0), at(0)]), [.1, .09])
            self.write_group(tmp, 'b', at(25)[:, None], [.1])
            self.write_group(tmp, 'c', at(60)[:, None], [.1])
            result = match_components(tmp, ['a', 'b', 'c'])
            # a-b and b-c qualify, but a-c does not: no three-member chain.
            self.assertEqual(int(result.notna().sum().sum()), 4)
            self.assertEqual(int(result.notna().sum(axis=1).max()), 2)
            self.assertEqual(sorted(result.a.dropna().tolist()), [1, 2])
            reversed_result = match_components(tmp, ['c', 'b', 'a'])
            pd.testing.assert_frame_equal(result, reversed_result[['a', 'b', 'c']])


if __name__ == '__main__':
    unittest.main()

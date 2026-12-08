import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from coverage_information import (MEG_KINDS, compare_meg_information, temporal_spectrum,
    reference_fraction, _trial_halves, save_information, load_information,
    plot_meg_information, plot_split_half_reliability)


class MatrixDataset:
    source_data = None
    condition_mode = 'average'

    def __init__(self, x):
        self.x = x
        self.n_observations, self.n_features = x.shape

    def blocks(self):
        yield self.x


class ManipulationTests(unittest.TestCase):
    def test_direction_and_symmetric_overlap(self):
        # A and B share one temporal axis; it carries 90% vs 20% of variance.
        q, _ = np.linalg.qr(np.array([[1., 1, 1], [-1, 1, 1], [0, -2, 1], [0, 0, -3]]))
        a = MatrixDataset(q[:, [0, 1]]*np.sqrt([9., 1.]))
        b = MatrixDataset(q[:, [2, 0]]*np.sqrt([8., 2.]))
        ds = dict(zip(MEG_KINDS, [a, b, b, a]))
        result = compare_meg_information(ds, dimensions=[1, 2, 3])
        row = result['metrics'].query("manipulation == 'averaging' and k == 2").iloc[0]
        self.assertAlmostEqual(row.temporal_overlap, .5)
        self.assertAlmostEqual(row.A_variance_captured_by_B, .9)
        self.assertAlmostEqual(row.B_variance_captured_by_A, .2)
        self.assertTrue(result['metrics'].query('k == 3').temporal_overlap.isna().all())
        same = result['metrics'].query("manipulation == 'coverage' and k == 2").iloc[0]
        self.assertAlmostEqual(same.temporal_overlap, 1.)
        self.assertAlmostEqual(same.A_variance_captured_by_B, 1.)

    def test_full_spectrum_and_projection(self):
        rng = np.random.default_rng(7)
        x, y = rng.normal(size=(30, 8)), rng.normal(size=(30, 6))
        a, b = temporal_spectrum(MatrixDataset(x)), temporal_spectrum(MatrixDataset(y))
        eigen = np.linalg.svd(x-x.mean(0), compute_uv=False)**2/29
        np.testing.assert_allclose(a['eigenvalues'][:8], eigen)
        self.assertAlmostEqual(a['effective_dimensionality'], eigen.sum()**2/(eigen**2).sum())
        t = a['basis'][:, :3]*np.sqrt(a['eigenvalues'][:3])
        q = b['basis'][:, :3]
        expected = 1-np.sum((t-q@q.T@t)**2)/np.sum(t**2)
        self.assertAlmostEqual(reference_fraction(a, b, 3), expected)

    def test_trial_split_and_persistence_plots(self):
        import pandas as pd
        import matplotlib.pyplot as plt
        data = np.arange(7*2*9.).reshape(7, 2, 9)
        halves, audit = _trial_halves([data], np.random.default_rng(2))
        ids = [[r['trial_index'] for r in audit if r['half'] == h] for h in (0, 1)]
        self.assertFalse(set(ids[0]) & set(ids[1]))
        self.assertEqual(sorted(ids[0]+ids[1]), list(range(7)))
        for h in (0, 1):
            np.testing.assert_allclose(halves[h][0], data[ids[h]].mean(0))
        rng = np.random.default_rng(5)
        result = compare_meg_information({name: MatrixDataset(rng.normal(size=(25, 10))) for name in MEG_KINDS}, dimensions=[1, 2, 5])
        with tempfile.TemporaryDirectory() as tmp:
            save_information(result, Path(tmp)/'run')
            loaded = load_information(Path(tmp)/'run')
            pd.testing.assert_frame_equal(result['metrics'], loaded['metrics'])
            with self.assertRaises(FileExistsError):
                save_information(result, Path(tmp)/'run')
            fig = plot_meg_information(loaded)
            fig.savefig('/tmp/meg_manipulations_test.png'); plt.close(fig)
            reliability = dict(reliability=pd.DataFrame([dict(dataset=name, k=k, repeat=r, overlap=.7+.05*r)
                for name in MEG_KINDS for k in [1, 2, 5] for r in [0, 1]]))
            fig = plot_split_half_reliability(reliability)
            fig.savefig('/tmp/meg_reliability_test.png'); plt.close(fig)


if __name__ == '__main__':
    unittest.main()

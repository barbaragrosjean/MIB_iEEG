"""Fixed-fold nulls must reuse the sole observed partition without duplicating it."""
from pathlib import Path
import json
import sys
import unittest
from dataclasses import replace
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import test_vs4_pairing_runner as fixtures
from vs0_utils_pairing import pairing_context
from vs2_1_utils_plssvd_eval import ValidationOptions,fit_plssvd,load_trial_cache,_checked_options
from vs2_1_run_plssvd_postprocess import evaluate_run,prepare_comparison
from vs2_1_utils_plssvd_figures import load_comparison
from vs2_1_utils_plssvd_diagnostics import _audit


class FixedCVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.DecodingRunnerTests.setUpClass()
        cls.out=fixtures.DecodingRunnerTests.out
        cls.trials=load_trial_cache(cls.out/'vs1_construct/shared/trials')
        cls.runs=cls.out/'vs2_plssvd_fit/match'
        cls.options=ValidationOptions(cv_design='fixed',n_permutations=3,repeats=5,n_components=2,
                                      block_scaling='equal_variance',seed=91)
        with pairing_context(cls.out/'vs0_pairs','match'):
            fit_plssvd(cls.trials,'paired_coverage',cls.options,cls.runs/'none')
            fit_plssvd(cls.trials,'paired_coverage',replace(cls.options,perm='meg',perm_type='time_point_shared'),
                       cls.runs/'meg__time_point_shared')
        for name in ['none','meg__time_point_shared']:
            evaluate_run(cls.runs/name,[2])
        prepare_comparison(cls.runs,'meg__time_point_shared',2)
        cls.comparison=load_comparison(cls.runs,'meg__time_point_shared',2)

    @classmethod
    def tearDownClass(cls):
        fixtures.DecodingRunnerTests.tearDownClass()

    def test_one_observed_and_three_nulls_reuse_five_folds(self):
        baseline=self.runs/'none';null=self.runs/'meg__time_point_shared'
        self.assertEqual(len(list(baseline.glob('iteration_*/COMPLETE.json'))),1)
        self.assertEqual(len(list(null.glob('iteration_*/COMPLETE.json'))),3)
        for i in range(3):
            pd.testing.assert_frame_equal(_audit(baseline,0),_audit(null,i))
        audit=_audit(baseline,0)
        self.assertEqual(sorted(audit['repeat'].unique().tolist()),list(range(5)))
        for _,frame in audit.groupby(['repeat','modality','subject','condition']):
            self.assertFalse(set(frame.query("partition == 'train'").trial_index)&set(frame.query("partition == 'test'").trial_index))
        for _,frame in audit.query("partition == 'test'").groupby(['modality','subject','condition']):
            self.assertEqual(len(frame),frame.trial_index.nunique())

    def test_observed_comparison_rows_are_not_duplicated(self):
        data=self.comparison
        self.assertEqual(data['metadata']['comparison_design'],'fixed_cv')
        self.assertEqual(data['metadata']['observed_iterations'],[0])
        metrics=data['metrics']
        self.assertEqual(len(metrics.query("run == 'Unpermuted'")),2)  # train + test
        self.assertEqual(len(metrics.query("run == 'Permuted'")),6)
        self.assertEqual(len(data['differences']),6)
        self.assertEqual(data['components'].query("run == 'Unpermuted'").iteration.nunique(),1)
        self.assertEqual(data['components'].query("run == 'Permuted'").iteration.nunique(),3)
        for key,value in data['arrays'].items():
            if key.startswith('Unpermuted_') and key.endswith('_count'):
                self.assertLessEqual(np.max(value),1)
        from vs2_1_run_plssvd_postprocess import METRIC_NAMES
        observed=metrics.query("run == 'Unpermuted'").set_index('partition')
        null=metrics.query("run == 'Permuted'").set_index(['iteration','partition'])
        expected=observed.reindex(null.index.get_level_values('partition'))
        np.testing.assert_allclose(data['differences'][METRIC_NAMES],
            null[METRIC_NAMES].to_numpy()-expected[METRIC_NAMES].to_numpy(),equal_nan=True)


    def test_null_draws_change_scores_but_not_trial_partition(self):
        null=self.runs/'meg__time_point_shared'
        with np.load(null/'iteration_000/scores_000.npz') as a,np.load(null/'iteration_001/scores_000.npz') as b:
            self.assertTrue(any(not np.allclose(a[k],b[k]) for k in a.files if 'meg' in k))

    def test_changed_resume_options_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'settings differ'):
            fit_plssvd(self.trials,'paired_coverage',replace(self.options,n_permutations=4),self.runs/'none',resume=True)
        for value in [0,True,1.5]:
            with self.assertRaises(ValueError):_checked_options(replace(self.options,n_permutations=value))

    def test_fixed_comparison_rejects_changed_trial_folds(self):
        from vs2_1_run_plssvd_postprocess import snapshot_path
        path=snapshot_path(self.runs/'meg__time_point_shared',2)/'manifest.json'
        original=path.read_text();meta=json.loads(original);meta['audit_hashes']['1']='different'
        try:
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'trial assignments differ'):
                prepare_comparison(self.runs,'meg__time_point_shared',2)
        finally:path.write_text(original)

    def test_selection_uses_null_quantile_without_replicating_observed(self):
        from vs2_1_run_plssvd_select_components import prepare_selection
        result=prepare_selection(self.runs,2,perm='meg',perm_type='time_point_shared')
        self.assertEqual(result['summary']['selection_rule'],'fixed_null_quantile')
        self.assertEqual(result['summary']['n_observed'],1)
        self.assertEqual(result['summary']['n_permutations'],3)
        null=self.comparison['components'].query("run == 'Permuted' and partition == 'test'")
        expected=null.pivot(index='iteration',columns='component',values='covariance').quantile(.95).to_numpy()
        np.testing.assert_allclose(result['selection'].effective_threshold,np.maximum(expected,0))

    def test_selection_stops_at_first_failed_rank_and_floors_null(self):
        from vs2_1_run_plssvd_select_components import select_components
        rows=[]
        for rank,value in enumerate([2.,.1,3.],1):
            rows.append(dict(run='Unpermuted',partition='test',iteration=0,component=rank,covariance=value))
            for i,v in enumerate([1.,1.2,1.4]):
                rows.append(dict(run='Permuted',partition='test',iteration=i,component=rank,covariance=v))
        table,summary=select_components(pd.DataFrame(rows),3,selection_rule='fixed_null_quantile')
        self.assertEqual(table.retained.tolist(),[True,False,False])
        self.assertEqual(summary['selected_k'],1)
        frame=pd.DataFrame(rows);frame.loc[frame.run=='Permuted','covariance']=-2.
        frame.loc[frame.run=='Unpermuted','covariance']=-1.
        table,summary=select_components(frame,3,selection_rule='fixed_null_quantile')
        np.testing.assert_array_equal(table.effective_threshold,0.)
        self.assertEqual(summary['selected_k'],0)

    def test_repeated_cv_legacy_design_still_varies_folds(self):
        folder=self.out/'legacy_repeated'
        with pairing_context(self.out/'vs0_pairs','match'):
            fit_plssvd(self.trials,'paired_coverage',replace(self.options,cv_design='repeated',n_iterations=2),folder)
        self.assertEqual(len(list(folder.glob('iteration_*/COMPLETE.json'))),2)
        self.assertFalse(_audit(folder,0).equals(_audit(folder,1)))

    def test_fixed_cv_diagnostic_figures_use_single_observed_value(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from vs2_1_utils_plssvd_figures import plot_prepared_diagnostics
        from vs2_1_run_plssvd_select_components import prepare_selection,plot_selection
        result=prepare_selection(self.runs,2,perm='meg',perm_type='time_point_shared')
        figures=plot_prepared_diagnostics(self.comparison)
        for figure in list(figures.values())+[plot_selection(result)]:
            figure.canvas.draw()
        plt.close('all')


if __name__=='__main__':unittest.main()

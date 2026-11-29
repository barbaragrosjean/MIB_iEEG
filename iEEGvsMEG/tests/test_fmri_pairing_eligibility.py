"""fMRI availability is a prerequisite for the entire pair-generation pool."""
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vs0_utils_load_and_config import select_subject, read_matched_pairs
from vs0_run_create_pairs import create_pairs
from vs0_utils_pairing import PAIRING_IDS, pairing_paths


class FmriPairingEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.raw = self.base/'raw'
        self.raw.mkdir()
        self.fmri = self.base/'fmri'
        self.fmri.mkdir()
        self.project = self.base/'project'
        (self.project/'misc/electrodes').mkdir(parents=True)
        self.dem = self.base/'dem.csv'
        pd.DataFrame(dict(subject=['I1'], age=[30], sex=['male'])).to_csv(self.dem,index=False)
        self.xlsx = self.base/'meg.xlsx'
        self.xlsx.write_text('read_excel is mocked')
        self.behavior_dir = self.base/'behavior'
        self.behavior_dir.mkdir()
        self.meg_dem = pd.DataFrame(dict(Subject=[2,4,56],Age=[30,31,30],Sex=['male']*3))
        self.behavior = pd.DataFrame(dict(subject=['2','4','56'],eligible=[True]*3))
        for subject in ('SUBJ_0002','SUBJ_0004','SUBJ_0056'):
            (self.raw/f'{subject}_norm0_abs_0.mat').write_text('fixture')
        with (self.raw/'I1_epochs.p').open('wb') as stream:
            pickle.dump(np.ones((4,2,5)),stream)
        for name in ('I1_info.json','I1_coords.csv'):
            (self.raw/name).write_text('fixture')
        (self.project/'misc/electrodes/I1_electrodes.csv').write_text('fixture')
        for subject in ('0002','0004'):
            feat=self.fmri/subject/f'{subject}.feat'
            feat.mkdir(parents=True)
            for name in ('design.fsf','filtered_func_data.nii.gz','mask.nii.gz'):
                (feat/name).write_text('fixture')
        self.options=dict(ieeg_dem_csv=self.dem,meg_dem_xlsx=self.xlsx,ieeg_dir=self.raw,
                          meg_dir=self.raw,behavior_dir=self.behavior_dir,project_path=self.project,
                          require_fmri=True,fmri_dir=self.fmri)

    def tearDown(self):
        self.temp.cleanup()

    def selection(self, **updates):
        with patch('pandas.read_excel',return_value=self.meg_dem), patch(
                'vs0_utils_meg_behavior.meg_behavior_performance',return_value=self.behavior):
            return select_subject(**dict(self.options,**updates))

    def test_missing_fmri_is_excluded_before_matching(self):
        _,meg,audit=self.selection()
        self.assertEqual(meg.subject.tolist(),['SUBJ_0002','SUBJ_0004'])
        self.assertEqual(meg.fmri_subject.tolist(),['0002','0004'])
        rejected=audit.loc[audit.recording_subject.eq('SUBJ_0056')].iloc[0]
        self.assertFalse(rejected.eligible)
        self.assertIn('missing_fmri_data',rejected.reason)

    def test_incomplete_feat_is_not_eligible(self):
        (self.fmri/'0004/0004.feat/mask.nii.gz').unlink()
        _,meg,audit=self.selection()
        self.assertEqual(meg.subject.tolist(),['SUBJ_0002'])
        self.assertEqual(audit.loc[audit.recording_subject.eq('SUBJ_0004'),'fmri_missing_files'].iloc[0],'mask.nii.gz')

    def test_optional_legacy_mode_and_invalid_root(self):
        _,meg,_=self.selection(require_fmri=False)
        self.assertEqual(len(meg),3)
        with self.assertRaisesRegex(FileNotFoundError,'root is unavailable'):
            self.selection(fmri_dir=self.base/'not-mounted')

    def test_insufficient_cohort_writes_audit(self):
        self.meg_dem=self.meg_dem.iloc[[2]]
        audit=self.base/'selection_audit.csv'
        with self.assertRaisesRegex(ValueError,'No eligible meg'):
            self.selection(selection_audit_csv=audit)
        self.assertTrue(audit.exists())
        self.assertIn('missing_fmri_data',audit.read_text())

    def test_all_22_pairings_use_only_fmri_eligible_participants(self):
        out=self.base/'out/vs0_pairs'
        out.mkdir(parents=True)
        cfg=json.loads((ROOT/'out/vs0_pairs/config.json').read_text())
        cfg['parameters'].update({key:str(value) for key,value in self.options.items() if key!='require_fmri'})
        cfg['parameters']['require_fmri']=True
        path=out/'config.json'
        path.write_text(json.dumps(cfg))
        with patch('pandas.read_excel',return_value=self.meg_dem), patch(
                'vs0_utils_meg_behavior.meg_behavior_performance',return_value=self.behavior), patch(
                'vs0_run_create_pairs.GetInfo',return_value=(np.zeros((2,3)),None,['a','b'],['I1','I1'],['HPC','HPC'])), patch(
                'vs0_run_create_pairs.load_meg_mat',return_value={'pos_brainsources_MNI8':np.array([[0.,0,0],[.002,0,0],[.004,0,0]])}), patch(
                'vs0_utils_region_labels.get_region_label',side_effect=lambda coords:['HPC']*len(coords)):
            create_pairs(path)
            create_pairs(path,recompute=True)
        archives=list((out/'archive').iterdir())
        self.assertEqual(len(archives),1)
        self.assertEqual(len(list(archives[0].glob('*_pairing_*.csv'))),44)
        self.assertTrue((archives[0]/'manifest.json').is_file())
        self.assertTrue((archives[0]/'selection_audit.csv').is_file())
        selected=set()
        for pairing in PAIRING_IDS:
            dem,elect=pairing_paths(out,pairing)
            frame=pd.read_csv(dem,dtype={'meg_fmri_subject':str})
            self.assertTrue(set(frame.meg_subject)<={'SUBJ_0002','SUBJ_0004'})
            self.assertTrue(set(frame.meg_fmri_subject)<={'0002','0004'})
            saved=read_matched_pairs(dem)
            self.assertTrue(set(saved.meg_fmri_subject)<={'0002','0004'})
            self.assertTrue(elect.is_file())
            selected.update(frame.meg_subject)
        self.assertEqual(selected,{'SUBJ_0002','SUBJ_0004'})
        manifest=json.loads((out/'manifest.json').read_text())
        self.assertEqual(len(manifest['fmri_inputs']),6)
        with self.assertRaises(FileExistsError):
            create_pairs(path)


if __name__=='__main__':
    unittest.main()

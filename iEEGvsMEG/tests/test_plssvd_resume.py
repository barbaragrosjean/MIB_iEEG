"""Checkpoint reuse and selection metadata must not trigger numerical refits."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vs0_run_analysis as runner


class ResumeTests(unittest.TestCase):
    def test_existing_fingerprints_remain_compatible(self):
        payload = dict(configs={'vs2_plssvd_fit': next(iter(runner._LEGACY_PLSSVD_CONFIGS))},
                       code={'vs0_run_analysis.py': 'current', 'numerics.py': 'unchanged'}, inputs=['data'])
        old = dict(payload, configs={k: runner._LEGACY_PLSSVD_CONFIGS[v] for k, v in payload['configs'].items()},
                   code=dict(payload['code'], **{'vs0_run_analysis.py': runner._LEGACY_RUNNER}))
        digest = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
        self.assertIn(digest, runner.compatible_signatures('current', payload))
        payload['inputs'] = ['changed data']
        self.assertNotIn(digest, runner.compatible_signatures('current', payload))

    def test_historical_fmri_changes_do_not_invalidate_plssvd(self):
        key = next(iter(runner._LEGACY_PLSSVD_CONFIGS))
        payload = dict(configs={'vs2_plssvd_fit': key},
                       code={'vs0_run_analysis.py': 'current', 'vs5_2_utils_models.py': 'new',
                             'numerics.py': 'unchanged'}, inputs=['data'])
        historical = dict(payload,
                          configs={'vs2_plssvd_fit': runner._LEGACY_PLSSVD_CONFIGS[key]},
                          code=dict(runner._PRE_FMRI_CODE, **{'vs0_run_analysis.py': runner._PRE_FMRI_RUNNER,
                                                             'numerics.py': 'unchanged'}))
        digest = hashlib.sha256(json.dumps(historical, sort_keys=True).encode()).hexdigest()
        self.assertIn(digest, runner.compatible_signatures('current', payload))
        payload['code']['numerics.py'] = 'changed'
        self.assertNotIn(digest, runner.compatible_signatures('current', payload))
        payload['code']['numerics.py'] = 'unchanged'
        payload['configs']['vs2_plssvd_fit'] = 'changed options'
        self.assertNotIn(digest, runner.compatible_signatures('current', payload))

    def test_stale_dependency_reports_changed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = root/'vs1_construct'/'match'; folder.mkdir(parents=True)
            saved = dict(configs={}, code={'numerics.py': 'old'})
            current = dict(configs={}, code={'numerics.py': 'new'})
            (folder/'manifest.json').write_text(json.dumps(dict(status='complete', signature='old', provenance=saved, outputs=[])))
            with patch.object(runner, 'signature', return_value=('new', current)):
                with self.assertRaisesRegex(ValueError, r'code.numerics.py: saved='):
                    runner.validate_result(root, 'vs1_construct', 'match')

    def test_interrupted_fit_is_reused_and_summary_is_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); analysis = 'vs2_plssvd_fit'; folder = root/analysis; folder.mkdir()
            cfg = dict(schema_version=1, analysis=analysis, pairings=['match','order','random_001'], parameters={})
            config = folder/'config.json'; config.write_text(json.dumps(cfg))
            output = folder/'random_001'; output.mkdir(); checkpoint = output/'saved_iteration'; checkpoint.write_text('keep')
            (folder/'.random_001.pending.json').write_text(json.dumps(dict(signature='same')))
            with patch.object(runner, 'required_analyses', return_value=[]), patch.object(runner, 'signature', return_value=('same', {'configs': {}, 'code': {}})), patch.object(runner, 'pairing_context'), patch.object(runner, 'execute') as execute:
                runner._run_analysis(config, 'random_001')
                execute.assert_called_once()
            self.assertEqual(checkpoint.read_text(), 'keep')
            extra = folder/'random_002'; extra.mkdir(); (extra/'manifest.json').write_text(json.dumps(dict(status='complete', signature='unused')))
            runner.update_summary_index(root, analysis)
            summary = json.loads((folder/'summary/manifest.json').read_text())
            self.assertEqual(summary['selected_pairings'], cfg['pairings'])
            self.assertEqual(summary['random_pairings'], ['random_001'])


if __name__ == '__main__':
    unittest.main()

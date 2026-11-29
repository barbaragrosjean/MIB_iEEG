"""One explicit rerun flag across every configuration-driven analysis family."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import vs0_run_analysis as workflow
import vs0_run_create_pairs as pairing
import vs5_0_run_fmri as fmri
from vs5_0_utils_config import ANALYSES as FMRI_ANALYSES


class RecomputeCliTests(unittest.TestCase):
    def test_all_vs0_through_vs4_analyses_forward_recompute(self):
        for analysis in workflow.ANALYSES:
            with (self.subTest(analysis=analysis), patch.object(workflow,'plan',return_value=[
                    dict(analysis=analysis,pairing='match')]), patch.object(workflow,'run_analysis') as run,
                    contextlib.redirect_stdout(io.StringIO())):
                workflow.main(['--config','config.json','--recompute'])
                run.assert_called_once_with(Path('config.json'),'match',recompute=True)

    def test_pair_creation_both_entry_points(self):
        with patch.object(pairing,'create_pairs') as create,contextlib.redirect_stdout(io.StringIO()):
            pairing.main(['--config','config.json','--recompute'])
            create.assert_called_once_with(Path('config.json'),recompute=True)
        with patch.object(workflow,'plan',return_value=[dict(analysis='vs0_pairs',pairing='all')]),patch.object(
                pairing,'create_pairs') as create,contextlib.redirect_stdout(io.StringIO()):
            workflow.main(['--config','config.json','--recompute'])
            create.assert_called_once_with(Path('config.json'),recompute=True)

    def test_all_vs5_analyses_forward_recompute(self):
        for analysis in FMRI_ANALYSES:
            with (self.subTest(analysis=analysis),patch.object(fmri,'plan',return_value=[
                    dict(analysis=analysis,pairing='match')]),patch.object(fmri,'run') as run,
                    contextlib.redirect_stdout(io.StringIO())):
                fmri.main(['--config','config.json','--recompute'])
                run.assert_called_once_with(Path('config.json'),'match',True)

    def test_pair_dry_run_does_not_regenerate_or_write(self):
        with tempfile.TemporaryDirectory() as temp:
            config=Path(temp)/'config.json'
            config.write_text(json.dumps(dict(schema_version=1,analysis='vs0_pairs',parameters={})))
            for entry in (pairing.main,workflow.main):
                with patch.object(pairing,'create_pairs') as create,contextlib.redirect_stdout(io.StringIO()):
                    entry(['--config',str(config),'--recompute','--dry-run'])
                    create.assert_not_called()
            self.assertEqual(list(Path(temp).iterdir()),[config])

    def test_no_obsolete_overwrite_flags_in_active_sources_or_documentation(self):
        for path in [*ROOT.glob('*.py'),*ROOT.glob('*.md')]:
            self.assertNotIn('--over'+'write',path.read_text(),str(path))


if __name__=='__main__':
    unittest.main()

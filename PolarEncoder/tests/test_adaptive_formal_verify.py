import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from polarenc.adaptive_formal_verify import _read
from polarenc.pilot import digest_object


class TestAdaptiveFormalVerify(unittest.TestCase):
    def test_no_material_open_for_incomplete_or_released_run(self):
        for status, count, released in (('paused_time_slice', 10, False), ('internal_training_complete', 40, True)):
            with self.subTest(status=status, released=released), TemporaryDirectory() as tmp:
                base = Path(tmp)
                run, original = base/'run', base/'original'
                run.mkdir()
                original.mkdir()
                plan = {'stage': 'pe9-adaptive-formal'}
                (run/'plan.json').write_text(json.dumps(plan), encoding='utf-8')
                summary = dict(status=status, plan_digest=digest_object(plan), complete_cells=count,
                               external_evaluation_performed=released)
                (run/'summary.json').write_text(json.dumps(summary), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'internal-only'):
                    _read(run, original)

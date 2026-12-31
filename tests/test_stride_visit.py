"""A beginner replay must keep different outcomes distinct and never write goals."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import unittest
from tools import stride_visit as visit


class Visit(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "opt in to MuJoCo"
    )
    def test_both_old_failures_are_present_in_the_beginner_replay(self):
        rows = list(visit.exercises("quick", None))
        self.assertEqual(
            [r["outcome"] for r in rows], ["failed", "complete", "failed", "complete"]
        )
        self.assertEqual(rows[0]["saturation_substeps"], 1)
        self.assertGreater(rows[2]["twist_deg"], 0.5)
        self.assertEqual([r["landings"] for r in rows], [12] * 4)
        for row in rows:
            self.assertIn("步", visit.line(row))
            self.assertNotIn("commands", row)
            self.assertTrue(all(dt <= 700 for dt in row["intervals_ms"]))
            self.assertGreaterEqual(min(row["steps_mm"]), 20)

    def test_outcome_does_not_promote_partial_or_failed_attempts(self):
        for n, s in ((0, "hold"), (2, "short"), (11, "short"), (12, "complete")):
            self.assertEqual(visit.kind(n, 12, []), s)
            self.assertEqual(visit.kind(n, 12, ["slip"]), "failed")
        self.assertEqual(visit.kind(12, 84, []), "short")
        for n in (-1, True, None, 12.5, 85):
            with self.assertRaises(ValueError):
                visit.kind(n, 84, [])

    def test_preserves_before_after_and_real_motion_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "answer.json"
            rows = [dict(exercise="level", outcome="failed", failures=["step_length"])]
            visit.save(f, "quick", rows)
            saved = json.loads(f.read_text(encoding="utf-8"))
            self.assertEqual(saved["counts"], {"failed": 1})
            self.assertEqual(saved["rows"], rows)
            self.assertIs(saved["hardware_output"], False)
            self.assertIs(saved["authorizes_motion"], False)
            self.assertIs(saved["real_motion_data"], False)
            with self.assertRaises(FileExistsError):
                visit.save(f, "quick", rows)
            self.assertEqual(saved, json.loads(f.read_text(encoding="utf-8")))

    @unittest.skipUnless(
        all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies"
    )
    def test_missing_calibration_does_not_fall_back_to_fixed(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ("walk", "long", "vision"):
                with self.assertRaises(FileNotFoundError):
                    list(visit.exercises(mode, Path(folder)))

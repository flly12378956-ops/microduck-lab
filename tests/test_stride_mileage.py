"""The long-run review must compare identical inputs, not just row counts."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class Runs(unittest.TestCase):
    def setUp(self):
        from tools import distance_trial as t

        self.t = t

    def test_families_cover_physical_and_sensor_ranges_separately(self):
        t = self.t
        self.assertEqual(len(t.jobs("dev")), 75)
        self.assertEqual(len(t.jobs("power")), 144)
        self.assertEqual(len(t.jobs("demo")), 3)
        self.assertEqual(len(t.jobs("range")), 108)
        self.assertEqual(len(set(t.SEEDS.values())), len(t.SEEDS))
        for name in ("local", "range"):
            jobs = t.jobs(name)
            self.assertEqual(len(set(t.stream.identity(j) for j in jobs)), len(jobs))
            self.assertEqual({j.run.case["delay_ms"] for j in jobs}, set(range(9)))
            self.assertEqual(
                {j.run.case["terrain"] for j in jobs}, {"level", "strip", "pulse"}
            )
            for i in range(0, len(jobs), 6):
                group = jobs[i : i + 6]
                self.assertEqual(len(set(j.run.case["seed"] for j in group)), 2)
                self.assertEqual(len(set(j.run.case["delta_g"] for j in group)), 1)

    def test_reject_incomplete_run_bad_pair_and_wrong_flags(self):
        t = self.t
        with TemporaryDirectory() as folder:
            block = Path(folder) / "unfinished"
            with self.assertRaises(ValueError):
                with t.protocol.Log(block, t.manifest("demo", 12, "raw", 1)) as log:
                    log.append({"test": True})
            with self.assertRaises(ValueError):
                t.review(block)
        old = t.manifest("demo", 12, "raw", 1)
        new = t.manifest("dev", 12, "trim", 1)
        with self.assertRaises(ValueError):
            t.compatible(old, new)
        with self.assertRaises(ValueError):
            t.manifest("demo", 84, "unknown", 1)
        with self.assertRaises(ValueError):
            t.compatible(old, dict(old, steps=84))
        with self.assertRaises(ValueError):
            t.compatible(old, dict(old, authorizes_motion=True))

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt-in"
    )
    def test_rebuild_adjustments_and_reject_wrong_timing_or_forged_pass(self):
        from copy import deepcopy

        t = self.t
        job = t.jobs("demo")[0]
        record = t.process(job, 12, "integral", None)
        t.check(record, job, 12, "integral")
        for key, value in (
            ("saturation", 1),
            ("errors", ["other"]),
            ("authorizes_motion", True),
        ):
            changed = deepcopy(record)
            changed["metrics"][key] = value
            with self.assertRaises(ValueError):
                t.check(changed, job, 12, "integral")
        changed = deepcopy(record)
        changed["metrics"]["actions"][0]["tick"] += 1
        with self.assertRaises(ValueError):
            t.check(changed, job, 12, "integral")
        with self.assertRaises(ValueError):
            t.process(job, 12, "corrected", None)

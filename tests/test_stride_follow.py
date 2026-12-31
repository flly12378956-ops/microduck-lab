"""Offline check of the optional right action after the left balance trim."""

from copy import deepcopy
from importlib.util import find_spec
import os
from pathlib import Path
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class FollowTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from tools import distance_follow as experiment

        self.f = experiment
        self.g = experiment.gyro
        self.np = np

    def test_follow_is_explicit_and_excludes_selective(self):
        with self.assertRaises(ValueError):
            self.g.Response({}, follow=True)
        with self.assertRaises(ValueError):
            self.g.Response({}, taper=True, follow=True, selective=True)
        with self.assertRaises(ValueError):
            self.g.Response({}, taper=True, follow="true")

    def choices(self, scores, follow):
        weights = {
            key: self.g.Estimate(score, self.np.zeros(size))
            for key, score, size in zip(
                self.g.MOVES, scores, self.g.SIZES, strict=True
            )
        }
        live = self.g.Response(weights, taper=True, follow=follow)
        frame = self.np.zeros(3)
        for j in range(self.g.FINISH):
            previous = (5.0,) * 5 if j + 1 == self.g.MIDDLE else ()
            live.push(j * 5, frame, j * 5 + 10, previous)
        return live.decisions

    def test_only_one_history_changes(self):
        for scores, before, after in (
            ((0.40, 20.0, 22.0), None, "taper"),
            ((0.40, 19.5, 22.0), None, "taper"),
            ((0.40, 19.49, 22.0), None, None),
            ((0.40, 21.0, 22.0), "left", "left"),
            ((0.35, 20.0, 22.0), None, None),
            ((0.36, 20.6, 19.9), "taper", "taper"),
            ((0.35, 22.0, 19.0), "right", "right"),
        ):
            old, new = (self.choices(scores, enabled) for enabled in (False, True))
            self.assertEqual(old[:2], new[:2])
            self.assertEqual(old[-1]["command"], before)
            self.assertEqual(new[-1]["command"], after)
            if before != after:
                self.assertEqual(
                    [z["command"] for z in new], ["launch", "balance_left", "taper"]
                )

    def test_drive_pairs_share_sensor_and_wire_inputs(self):
        first, second = map(self.f.jobs, self.f.EXTRA)
        self.assertEqual(len(first), 96)
        for a, b in zip(first, second, strict=True):
            self.assertEqual(a.run.case, b.run.case)
            self.assertEqual(a.channel, b.channel)
            self.assertEqual(self.f.base.delays(a), self.f.base.delays(b))
            self.assertEqual(a.run.drive.torque_scale, 1.0)
            self.assertEqual(b.run.drive.torque_scale, 0.9)

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1"
        and os.getenv("MICRODUCK_D1_FIT")
        and os.getenv("MICRODUCK_RESPONSE_FIT"),
        "opt in with both calibration files",
    )
    def test_known_missed_short_step_and_provenance(self):
        weights = self.g.estimates(os.environ["MICRODUCK_RESPONSE_FIT"])
        model = self.f.t.training.load(Path(os.environ["MICRODUCK_D1_FIT"]))
        job = self.f.jobs("turn20")[49]
        row = self.f.compare((job, None), model, weights, True)
        now = self.f.check(row, job, weights, False, True)
        old = row["previous"]["original"]["arms"]["response"]
        self.assertEqual(old["first"], dict(foot="R", kind="short", ms=57566))
        self.assertEqual(row["events"][-1]["command"], "taper")
        self.assertEqual(row["events"][-1]["first_target"], 5746)
        self.assertEqual(row["events"][-1]["margin_ms"], 1400)
        self.assertEqual(now["metrics"]["samples"], 6116)
        self.assertEqual(now["metrics"]["errors"], [])
        self.assertGreater(now["metrics"]["dist"][82], old["metrics"]["dist"][82])
        altered = deepcopy(row)
        altered["changed"]["commands_sha"] = "0" * 64
        with self.assertRaises(ValueError):
            self.f.check(altered, job, weights, False, True)
        altered = deepcopy(row)
        altered["events"][-1]["decision_ms"] -= 10
        with self.assertRaises(ValueError):
            self.f.check(altered, job, weights, False, True)

        # Stronger predicted left deficits need their original terminal table.
        job = self.f.jobs("clock18")[73]
        row = self.f.compare((job, None), model, weights, True)
        now = self.f.check(row, job, weights, False, True)
        self.assertLess(row["events"][1]["score"], self.g.CONFLICT[0])
        self.assertEqual(row["events"][1]["command"], "balance_left")
        self.assertIsNone(row["events"][-1]["command"])
        self.assertIsNone(row["changed"])
        self.assertEqual(now["metrics"]["errors"], [])
        self.assertAlmostEqual(now["metrics"]["dist"][83], 20.136810, places=5)


if __name__ == "__main__":
    unittest.main()

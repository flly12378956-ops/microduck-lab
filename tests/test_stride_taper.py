"""Optional smaller terminal action with unchanged heading and scoring."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import os
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class TaperTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from tools import distance_taper as taper

        self.tool, self.r, self.np = taper, taper.gyro, np

    def test_terminal_modes_are_exclusive_and_explicit(self):
        with self.assertRaises(ValueError):
            self.r.Response({}, selective=True, taper=True)
        with self.assertRaises(ValueError):
            self.r.Response({}, taper="yes")

    def test_does_not_modify_a_sent_target(self):
        d = self.tool.t.d
        reference = d.reference(84)
        revised = reference.copy()
        event = dict(command="taper", decision_ms=56040)
        self.r.commit(event, revised)
        self.assertTrue(d.within_limits(revised))
        self.assertGreater(event["margin_ms"], 0)
        self.assertGreaterEqual(event["first_target"], 5607)
        self.np.testing.assert_array_equal(revised[:5607], reference[:5607])
        late = dict(command="taper", decision_ms=event["first_target"] * 10)
        with self.assertRaises(ValueError):
            self.r.commit(late, reference)
        self.np.testing.assert_array_equal(reference, d.reference(84))

    def test_both_scales_share_sensor_and_surface_generation(self):
        first, second = map(self.tool.jobs, self.tool.EXTRA)
        self.assertEqual(len(first), 120)
        for a, b in zip(first, second, strict=True):
            self.assertEqual(a.run.case, b.run.case)
            self.assertEqual(a.channel, b.channel)
            self.assertEqual(a.jitter, b.jitter)
            self.assertEqual(a.run.drive.torque_scale, 1)
            self.assertEqual(b.run.drive.torque_scale, 0.9)

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1"
        and os.getenv("MICRODUCK_D1_FIT")
        and os.getenv("MICRODUCK_RESPONSE_FIT"),
        "opt in with offline calibration files",
    )
    def test_real_time_choice_and_replay_in_simulation(self):
        tool = self.tool
        model = tool.t.training.load(Path(os.environ["MICRODUCK_D1_FIT"]))
        weights = self.r.estimates(os.environ["MICRODUCK_RESPONSE_FIT"])
        for family, i, changed in (
            ("mirror24", 24, True),
            ("mirror24low", 37, True),
            ("range", 79, False),
        ):
            job = tool.jobs(family)[i - 1]
            row = tool.compare((job, None), model, weights)
            measured = tool.check(row, job, weights, False)
            self.assertEqual(row["changed"] is not None, changed)
            self.assertEqual(measured["metrics"]["samples"], 6116)
            self.assertEqual(measured["metrics"]["errors"], [])
            self.assertTrue(row["rerun"])
            if changed:
                self.assertEqual(row["events"][-1]["command"], "taper")
                bad = deepcopy(row)
                bad["changed"]["commands_sha"] = "0" * 64
                with self.assertRaises(ValueError):
                    tool.check(bad, job, weights, False)
                bad = deepcopy(row)
                bad["events"][-1]["margin_ms"] += 1
                with self.assertRaises(ValueError):
                    tool.check(bad, job, weights, False)
            else:
                self.assertEqual(row["events"][-1]["command"], "right")


if __name__ == "__main__":
    unittest.main()

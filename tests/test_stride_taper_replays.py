"""Replay one recovery and two retained failures of the 84-step gyro policy."""

from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco"))
    and os.getenv("MICRODUCK_NATIVE_PARITY") == "1"
    and os.getenv("MICRODUCK_D1_FIT")
    and os.getenv("MICRODUCK_RESPONSE_FIT"),
    "opt in with the offline D1 and gyro fits",
)
class TaperReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools import distance_taper as tool

        cls.tool = tool
        cls.model = tool.t.training.load(
            Path(os.environ["MICRODUCK_D1_FIT"]), profile=tool.base.D1
        )
        cls.weights = tool.gyro.estimates(os.environ["MICRODUCK_RESPONSE_FIT"])
        tool.t.d.engine.build()

    def observe(self, job):
        row = self.tool.compare((job, None), self.model, self.weights)
        actual = self.tool.check(row, job, self.weights, False)
        self.assertIs(row["rerun"], True)
        self.assertEqual(actual["metrics"]["samples"], 6116)
        self.assertEqual(len(actual["metrics"]["dist"]), 84)
        self.assertIsNone(actual["metrics"]["stop_s"])
        return row, row["original"]["arms"], actual

    def test_smaller_action_recovers_a_short_step_after_veto(self):
        row, arms, actual = self.observe(self.tool.jobs("pairs36")[113])
        clock = arms["anchored"]
        self.assertEqual(clock["metrics"]["errors"], ["step_length"])
        self.assertEqual(clock["first"], dict(foot="R", kind="short", ms=57562))
        self.assertTrue(self.tool.selector.projection(row["original"])[0])
        self.assertEqual(arms["response"]["metrics"]["errors"], [])
        self.assertIs(actual, row["changed"])
        self.assertEqual(actual["metrics"]["errors"], [])
        event = row["events"][-1]
        self.assertEqual(event["command"], "taper")
        self.assertEqual(event["decision_ms"], 56040)
        self.assertEqual(event["first_target"], 5746)
        self.assertEqual(event["margin_ms"], 1400)
        self.assertAlmostEqual(clock["metrics"]["dist"][82], 19.936676, places=5)
        self.assertAlmostEqual(actual["metrics"]["dist"][82], 20.601909, places=5)

    def test_earlier_twist_is_still_a_failure(self):
        row, arms, actual = self.observe(self.tool.jobs("pairs36")[68])
        self.assertEqual(arms["anchored"]["metrics"]["errors"], [])
        self.assertEqual([v["command"] for v in row["events"]], ["launch", None, "left"])
        self.assertIsNone(row["changed"])
        self.assertEqual(actual["metrics"]["errors"], ["twist"])
        self.assertEqual(actual["first"], dict(foot="L", kind="raw_twist", ms=49723))
        self.assertLess(actual["first"]["ms"], row["events"][-1]["decision_ms"])

    def test_right_correction_can_still_be_wrong_near_the_boundary(self):
        reference = self.tool.jobs("mirror24")[23]
        case = dict(
            reference.run.case,
            seed=388730891,
            delay_ms=2,
            delta_g=-23.854483,
            trunk_shift_mm=[-0.34979, 0.050985, -0.578195],
            mu=0.774908,
        )
        run = self.tool.t.cases.Run("adjacent", 15, case)
        job = replace(reference, family="adjacent", condition="local", jitter=0, run=run)
        row, arms, actual = self.observe(job)
        self.assertEqual(arms["anchored"]["metrics"]["errors"], [])
        self.assertEqual(row["events"][-1]["command"], "right")
        self.assertIsNone(row["changed"])
        self.assertEqual(actual["metrics"]["errors"], ["twist"])
        self.assertEqual(actual["first"], dict(foot="R", kind="raw_twist", ms=57842))
        self.assertAlmostEqual(max(actual["metrics"]["twist"]), 0.520734, places=5)


if __name__ == "__main__":
    unittest.main()

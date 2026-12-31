"""Offline checks on effort comparisons and substep intervals."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim import drive_margin, stride_cases, stride_stream
from tools import effort_scan


class EffortStudy(unittest.TestCase):
    def test_nominal_pair(self):
        rows = list(effort_scan.jobs("development"))
        self.assertEqual(len(rows), 288)
        self.assertEqual(rows[:144], list(stride_stream.select("supply")))
        self.assertEqual(rows[144:], list(stride_stream.select("rails")))
        self.assertEqual(
            list(effort_scan.jobs("frames")), list(stride_stream.select("frames"))
        )
        with self.assertRaises(ValueError):
            list(effort_scan.jobs("unknown"))

    def test_signed_slope_and_interval(self):
        force = np.zeros((10, 10))
        speed = np.zeros_like(force)
        force[[3, 4, 6], 3] = [1.2, -1.0, 1.4]
        speed[4, 3] = -4.75
        window = drive_margin.DriveMargin(1, 0.85, 2, 3)
        out = effort_scan.window(force, speed, window)
        self.assertEqual(out["peak_demand_Nm"], 1.0)
        self.assertEqual(out["peak_axis"], 3)
        self.assertEqual(out["peak_ms"], 2)
        self.assertGreater(out["voltage_bound"], 0.85)
        self.assertEqual(out["first_clipped_ms"], 2)
        speed[4, 3] = 4.75
        other = effort_scan.window(force, speed, window)
        self.assertIsNone(other["first_clipped_ms"])
        self.assertAlmostEqual(other["voltage_bound"], 1.0 / 1.43825)
        with self.assertRaises(ValueError):
            effort_scan.window(force[:4], speed[:4], window)
        force[4, 3] = float("nan")
        with self.assertRaises(ValueError):
            effort_scan.window(force, speed, window)

    def test_returns_keep_full_count_separate(self):
        from sim import stride_effort_full as e8

        for deadline, steps in e8.DEADLINES:
            if steps:
                table = effort_scan.reference("e8", steps, deadline)
                np.testing.assert_array_equal(table, e8.choice(deadline)[1])
        for steps, deadline in ((0, 250), (12, 1068), (3, 624), (3, None)):
            with self.assertRaises(ValueError):
                effort_scan.reference("e8", steps, deadline)
        with self.assertRaises(ValueError):
            effort_scan.reference("m18", 6, 624)

    def test_counterexample_survives_summary(self):
        def sample():
            return SimpleNamespace(
                sim=SimpleNamespace(saturated=0),
                audit=dict(
                    landing_exact_mm=[21.0] * 12,
                    slip_exact_mm=1.75,
                    demand_Nm=[1.0] * 10,
                ),
                sensor=SimpleNamespace(first_sat_ms=None),
            )

        trial = sample()
        metrics = dict(
            duration_reasons=["twist"],
            intervals_ms=[630] * 11,
            sides="RL" * 6,
            peak_twist_deg=0.5,
            joined_twist_deg=0.5,
            first_over_ms=5207,
            filled=dict(twist_deg=0.50000001, slip_mm=1.91),
            peak_abs_motor_Nm=1.0,
            peak_tilt_deg=10,
            dx_mm=253,
            stop_s=None,
            warnings=0,
            rest_tail=dict(quiet_diagnostic=True),
        )
        job = next(effort_scan.jobs("frames"))
        with (
            patch.object(effort_scan.stride_fast, "rollout", return_value=trial),
            patch.object(effort_scan.stride_score, "motion", return_value=metrics),
        ):
            row = effort_scan.run(job, "e8")
        self.assertFalse(row["motion_complete"])
        self.assertFalse(row["twelve_complete"])
        self.assertEqual(row["first_over_ms"], 5207)
        self.assertEqual(row["peak_twist_deg"], 0.50000001)
        self.assertEqual(row["peak_slip_mm"], 1.91)
        self.assertTrue(row["quiet_tail"])
        self.assertEqual(row["reasons"], ["twist"])

    def test_original_windows(self):
        self.assertEqual(
            [d.start_ms for d in stride_cases.margins()[10:]], [3100, 4600]
        )
        self.assertEqual([d.end_ms for d in stride_cases.margins()[10:]], [4100, 5600])


if __name__ == "__main__":
    unittest.main()

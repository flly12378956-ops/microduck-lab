"""Pure offline checks for the walk explorer and physical measurement exercise."""

import json
from pathlib import Path
import unittest

from tools import step_review as ui, step_log


def trial():
    # An intentionally clean synthetic four-step example.
    return dict(
        hardware_output=False,
        sides="RLRL",
        steps_mm=[21] * 4,
        intervals_ms=[640] * 3,
        landings=[
            dict(ms=3900 + 640 * i, side=c, length_mm=21) for i, c in enumerate("RLRL")
        ],
        switch=dict(
            trigger_ms=None,
            planned_steps=4,
            fork_ms=None,
            switched=False,
            too_late=False,
            baseline_first_ms=230,
            used_veto=False,
        ),
        rest_tail=dict(
            min_load_left_N=12,
            min_load_right_N=12,
            quiet_diagnostic=True,
            max_xy_from_first_mm=0,
            peak_com_speed_mm_s=1,
            tilt_span_deg=0,
            yaw_span_deg=0,
        ),
        peak_twist_deg=0.23,
        joined_twist_deg=0.25,
        peak_slip_mm=1.19,
        filled=dict(
            intervals=[dict(slip_mm=1.26, max_slip_ms=4300)],
            twist_deg=0.28,
            slip_mm=1.26,
            within=True,
        ),
        peak_tilt_deg=3,
        peak_abs_motor_Nm=1.32,
        peak_axis="left_knee",
        samples=1400,
        saturation_substeps=0,
        stop_s=None,
        warnings=0,
        first_float_goal_ms=None,
        first_float_applied_ms=None,
        first_changed_goal_ms=None,
        first_applied_ms=None,
        planned_fork_ms=None,
        later_landings=None,
        max_post_request_xy_mm=None,
        checks_pass=True,
        four_clean=True,
        physical_screen=True,
        branch_ok=True,
        screen=dict(
            completed_14s=True,
            four_alternating=True,
            every_step_20mm=True,
            interval_max_700ms=True,
            twist_max_half_degree=True,
            slip_max_2mm=True,
            no_saturation=True,
        ),
        dx_mm=79,
        dy_mm=1,
    )


class Review(unittest.TestCase):
    def test_reject_inconsistent_data(self):
        for group, key, value in (
            ("switch", "trigger_ms", 6030),
            ("rest_tail", "max_xy_from_first_mm", 25),
            ("switch", "fork_ms", 4350),
            ("screen", "no_saturation", False),
            ("filled", "slip_mm", 2.00001),
            ("rest_tail", "min_load_right_N", 1),
            (None, "saturation_substeps", 1),
            (None, "first_applied_ms", 4357),
            (None, "hardware_output", True),
            (None, "four_clean", False),
        ):
            with self.subTest(field=key):
                row = trial()
                (row[group] if group else row)[key] = value
                with self.assertRaises(ValueError):
                    ui.condensed(row, 7)

    def test_advisory_is_not_the_stop_request(self):
        x = ui.condensed(trial(), 5)
        self.assertEqual(x["advisory"], 230)
        self.assertIsNone(x["req"])
        self.assertTrue(x["four"])
        v = trial()
        v["switch"].update(trigger_ms=6030, too_late=True)
        v.update(branch_ok=False, four_clean=False, later_landings=0)
        x = ui.condensed(v, 5)
        self.assertTrue(x["seven"])
        self.assertTrue(x["late"])
        self.assertFalse(x["four"])

    def test_projected_snapshot_is_offline_and_current(self):
        text = ui.PAGE.read_text(encoding="utf8")
        a, data, b = ui.embedded(text)
        self.assertEqual(data["source"], ui.hashes())
        self.assertFalse(data["previous"])
        self.assertEqual(
            {s: len(rows) * 3 for s, rows in data["suites"].items()}, ui.SUITES
        )
        self.assertIn("connect-src 'none'", a)
        self.assertNotIn("fetch(", b)
        self.assertNotIn("navigator.serial", b)
        self.assertNotIn("getUserMedia(", b)
        self.assertIsInstance(json.dumps(data, allow_nan=False), str)
        self.assertTrue(
            (Path(__file__).resolve().parents[1] / "docs" / "sessions.html").is_file()
        )

    def test_teaching_card_87_frame_counterexample(self):
        rows = step_log.demo_rows()
        example = step_log.score(rows)["events"]
        self.assertEqual(example[2]["interval_ms"]["result"], step_log.RECHECK)
        self.assertEqual(example[3]["step_mm"]["bounds"][1], 19.10)
        rows[-1]["frame"] = "371"
        final = step_log.score(rows)["events"][-1]["interval_ms"]
        self.assertEqual(
            final,
            {"result": step_log.OUTSIDE, "nominal": 725.0, "bounds": [708.66, 741.34]},
        )


if __name__ == "__main__":
    unittest.main()

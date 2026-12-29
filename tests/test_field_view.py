"""Synthetic parser tests for the offline viewer. No captures and no solver required."""

from contextlib import redirect_stderr
import io
import itertools
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from tools import field_view as view
from tools import weigh_in


def sample():
    """Shape fixture only. Motion values below are invented, never lab observations."""
    w = weigh_in.measure("single", [1], [(2850,), (2851,), (2850,)], demo=True)
    stamps = {
        name: dict(
            capture_source="fixture",
            noise_only=True,
            hardware_output=False,
            static_warnings=[view.DEMO_WARNING],
            axes=[[0, 1], [1, 1], [2, 1]],
            estimate_sha256=digest,
            simulated_bus_delay_unmodified=True,
            bias_dps=[0] * 3,
            noise_std_dps=[0.05] * 3,
        )
        for name, digest in view.DEMO_DIGESTS.items()
    }
    screen = dict(
        completed_14s=True,
        four_alternating=True,
        every_step_20mm=True,
        interval_max_700ms=True,
        twist_max_half_degree=True,
        slip_max_2mm=True,
        no_saturation=True,
    )
    rows = []
    for terrain, case, noise in itertools.product(
        view.TERRAINS, view.MASSES, view.NOISE
    ):
        rows.append(
            dict(
                feedback_sha256=f"{len(rows):064x}",
                mass_case=case,
                mass_g=view.BASE if case == "stock" else w["mean_g"],
                residual=noise,
                terrain=terrain,
                checks_pass=True,
                screen=screen.copy(),
                failed=[],
                landings=[
                    dict(ms=1000 + 640 * i, side=s, length_mm=21)
                    for i, s in enumerate("RLRL")
                ],
                sides="RLRL",
                steps_mm=[21] * 4,
                intervals_ms=[640] * 3,
                peak_twist_deg=0.4,
                first_over_ms=None,
                peak_slip_mm=0.8,
                peak_tilt_deg=7,
                dx_mm=80,
                dy_mm=1,
                saturation_substeps=0,
                peak_abs_motor_Nm=1.2,
                peak_axis="left_knee",
                stop_s=None,
                warnings=0,
                samples=1400,
                guard=dict(
                    trigger_ms=None,
                    branch=None,
                    fork_ms=None,
                    too_late=False,
                    dwell=5,
                    threshold_dps=1.2,
                ),
                rest_tail=dict(
                    max_xy_from_first_mm=0,
                    peak_com_speed_mm_s=0,
                    tilt_span_deg=0,
                    yaw_span_deg=0,
                    min_load_left_N=12,
                    min_load_right_N=14,
                    quiet_diagnostic=True,
                ),
            )
        )
    return dict(
        demo=True,
        source="synthetic_demo",
        axes="x,y,z",
        weight=w,
        inputs=dict(
            demo_seeds=[1234, 2309],
            independent_capture_check="not_applicable",
            residuals=stamps,
        ),
        stock_mass_g=view.BASE,
        applied_trunk_delta_g=w["mean_g"] - view.BASE,
        archive_check=dict(
            match=True, max_coordinate_difference=1e-10, samples=1400, tolerance=1e-6
        ),
        controller="trim",
        reference="stock_level",
        hardware_output=False,
        hardware_validated=False,
        motion_permitted=False,
        measured_servo_delay_ms=None,
        fixed_upper_body=True,
        model_sha256=view.MODEL,
        python="3.12.3",
        numpy="2.4.1",
        mujoco="3.10.0",
        workers=4,
        rows=rows,
    )


class FieldView(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name).resolve()
        hook = patch.object(view, "ROOT", root)
        hook.start()
        self.addCleanup(hook.stop)
        self.path = root / "runs" / "trial_20260101_000000_000000" / "joint"
        self.path.mkdir(parents=True)
        self.private = root / "private"
        self.private.mkdir()
        self.report = self.path / "report.json"
        self.out = self.path.parent / "compare.html"

    def write(self, data):
        self.report.write_text(json.dumps(data), encoding="utf8")

    def test_html_private_projection_and_no_overwrite(self):
        self.write(sample())
        original = self.report.read_bytes()
        view.build(self.report, self.out)
        before = self.out.read_bytes()
        text = before.decode()
        for token in (
            "default-src 'none'",
            "全为模拟练习",
            "未验证真实 R2",
            "反馈序列不同",
            "无残余",
        ):
            self.assertIn(token, text)
        for forbidden in (
            "https://",
            "http://",
            "fetch(",
            "hardware_output",
            view.DEMO_DIGESTS["A"],
            "estimate_sha256",
            "feedback_sha256",
            "net_readings_g",
            str(self.path),
        ):
            self.assertNotIn(forbidden, text)
        self.assertNotIn("__DATA__", text)
        with self.assertRaises(ValueError):
            view.build(self.report, self.out)
        self.assertEqual(original, self.report.read_bytes())
        self.assertEqual(before, self.out.read_bytes())

    def test_reject_duplicate_key_and_harmful_content(self):
        original = json.dumps(sample())
        for item in (
            '{"demo":true,' + original[1:],
            original[:-1] + ',"note":"<script>alert(1)</script>"}',
            original.replace("left_knee", "</script><img src=x>"),
            original[:400],
        ):
            self.report.write_text(item, encoding="utf8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(
                    view.main(["--report", str(self.report), "--out", str(self.out)]), 2
                )
            self.assertFalse(self.out.exists())

    def test_provenance_and_safety_flags(self):
        for key, bad in (
            ("demo", False),
            ("hardware_output", True),
            ("motion_permitted", 0),
            ("hardware_validated", True),
            ("fixed_upper_body", False),
            ("controller", "fake"),
            ("measured_servo_delay_ms", 0),
            ("source", "manual_and_s6_format_checked"),
            ("applied_trunk_delta_g", 0),
            ("model_sha256", "a" * 64),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                view.validate({**sample(), key: bad})
        for key, bad in (
            ("capture_source", "jetson-i2c"),
            ("noise_only", False),
            ("hardware_output", 1),
            ("static_warnings", []),
            ("axes", [[0, 1], [1, 1], [2, -1]]),
            ("simulated_bus_delay_unmodified", False),
            ("bias_dps", [0, float("nan"), 0]),
        ):
            data = sample()
            data["inputs"]["residuals"]["A"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                view.validate(data)

    def test_recompute_screen_timing_and_branch(self):
        for key, bad in (
            ("samples", 1300),
            ("saturation_substeps", 1),
            ("warnings", 1),
            ("checks_pass", 0),
            ("failed", ["no_saturation"]),
            ("stop_s", 4.2),
            ("sides", "RLLR"),
            ("intervals_ms", [1, 2, 3]),
            ("mass_g", 9999),
            ("peak_tilt_deg", 45),
            ("peak_slip_mm", 3),
            ("first_over_ms", 340),
            ("peak_twist_deg", 1),
            ("steps_mm", [18] * 4),
            ("foo", None),
        ):
            data = sample()
            data["rows"][1][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                view.validate(data)
        for change in (
            lambda r: r["guard"].update(trigger_ms=3410, branch="strip", fork_ms=3300),
            lambda r: r["guard"].update(trigger_ms=4820, branch="strip", fork_ms=4350),
            lambda r: r["guard"].update(too_late=True),
            lambda r: r["rest_tail"].update(quiet_diagnostic=False),
            lambda r: r["screen"].update(four_alternating=1),
            lambda r: r["landings"][1].update(ms=999),
        ):
            data = sample()
            change(data["rows"][7])
            with self.assertRaises(ValueError):
                view.validate(data)
        data = sample()
        data["rows"][-1] = data["rows"][0]
        with self.assertRaises(ValueError):
            view.validate(data)

    def test_early_stop_and_saturation_are_separate(self):
        data = sample()
        early, saturated = data["rows"][1:3]
        early.update(
            stop_s=4.0005,
            samples=401,
            checks_pass=False,
            failed=["completed_14s"],
            rest_tail=None,
            peak_tilt_deg=31,
        )
        early["screen"]["completed_14s"] = False
        saturated.update(
            saturation_substeps=7, checks_pass=False, failed=["no_saturation"]
        )
        saturated["screen"]["no_saturation"] = False
        selected = {
            row["noise"]: row
            for row in view.validate(data)["rows"]
            if row["terrain"] == "level" and row["mass"] == "stock"
        }
        self.assertEqual(selected["A"]["sat"], 0)
        self.assertEqual(selected["A"]["stop"], 4.0005)
        self.assertIsNone(selected["B"]["stop"])
        self.assertEqual(selected["B"]["sat"], 7)
        self.assertTrue(selected["B"]["feedbackChanged"])
        self.assertFalse(selected["B"]["sameEvents"])

    def test_same_events_do_not_imply_same_feedback(self):
        records = view.validate(sample())["rows"]
        self.assertEqual(len(records), 18)
        self.assertTrue(all(row["sameEvents"] for row in records))
        self.assertEqual(sum(r["feedbackChanged"] for r in records), 12)

    def test_paths_separate_sources(self):
        self.write(sample())
        private = self.private / "report.json"
        private.write_bytes(self.report.read_bytes())
        for src, dest in (
            (self.report, self.private / "compare.html"),
            (private, self.out),
            (private, self.private / "compare.html"),
            (self.report, self.path / ".." / "escaping.html"),
            (self.report, self.path / "bad.js"),
        ):
            with self.subTest(src=src, dest=dest), self.assertRaises(ValueError):
                view.build(src, dest)
            self.assertFalse(dest.exists())

    def test_reject_links(self):
        self.write(sample())
        link = self.path / "linked"
        try:
            link.symlink_to(self.private, target_is_directory=True)
            os.link(self.report, self.path / "copy.json")
        except (NotImplementedError, OSError):
            self.skipTest("link creation unavailable")
        with self.assertRaises(ValueError):
            view.safe_file(link / "test.html", ".html", False)
        with self.assertRaises(ValueError):
            view.build(self.report, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()

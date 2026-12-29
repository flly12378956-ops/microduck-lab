"""Offline-only axis rehearsal. No device, port, network or third-party libraries."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import axis_rehearsal as axis


class AxisRehearsalTest(unittest.TestCase):
    def test_pass_cases_stop_cases_and_trajectory(self):
        expected = {
            "roundtrip": (240, "RETURNED"),
            "over_limit": (0, "OUT_OF_RANGE"),
            "reversed": (27, "WRONG_DIRECTION"),
            "dropout": (60, "NO_FEEDBACK"),
            "frozen": (50, "NOT_TRACKING"),
            "pause": (130, "PAUSED"),
        }
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "axis01"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(axis.main(["--out", str(out)]), 0)
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIs(report["all_matched"], True)
            self.assertIs(report["authorizes_motion"], False)
            self.assertIs(report["hardware_access"], False)
            self.assertEqual(report["units"], "dimensionless")
            self.assertEqual(report["source"], "synthetic")
            self.assertEqual(len(report["cases"]), len(expected))
            with (out / "trace.csv").open(encoding="utf-8", newline="") as stream:
                trace = list(csv.DictReader(stream))
            self.assertEqual(len(trace), 6 * 261)
            self.assertEqual(report["row_count"], len(trace))
            for case in report["cases"]:
                key = case["scenario"]
                first, why = expected[key]
                state = "COMPLETE" if key == "roundtrip" else "STOP_LATCHED"
                self.assertEqual(case["targets_from_decision"], 0)
                self.assertTrue(case["matched"])
                self.assertEqual(case["observed_state"], state)
                self.assertEqual(case["observed_reason"], why)
                self.assertEqual(case["decision_frame"], first)
                self.assertAlmostEqual(case["decision_s"], first * 0.02)
                rows = [r for r in trace if r["scenario"] == key]
                self.assertEqual([int(r["frame"]) for r in rows], list(range(261)))
                for r in rows[:first]:
                    self.assertFalse(r["reason"])
                for r in rows[first:]:
                    self.assertEqual(r["state"], state)
                    self.assertEqual(r["reason"], why)
                    self.assertEqual(r["virtual_target_u"], "")
                if key == "pause":
                    self.assertEqual(rows[140]["event"], "RESUME_ATTEMPT")
                if key == "dropout":
                    self.assertFalse(rows[first]["measured_u"])
                    self.assertTrue(rows[first + 1]["measured_u"])
                if key == "roundtrip":
                    targets = [
                        float(r["virtual_target_u"])
                        for r in rows
                        if r["virtual_target_u"]
                    ]
                    self.assertEqual(len(targets), 221)
                    self.assertAlmostEqual(targets[0], float(rows[0]["measured_u"]))
                    self.assertAlmostEqual(targets[-1], targets[0])
                    self.assertAlmostEqual(max(targets), 0.32)
                    self.assertAlmostEqual(
                        float(rows[-1]["measured_u"]), targets[0], delta=0.001
                    )
                    self.assertEqual(sorted(targets[:101]), targets[:101])
                    self.assertEqual(targets[100:121], [0.32] * 21)
                    self.assertEqual(targets[120:], sorted(targets[120:], reverse=True))
                    steps = [b - a for a, b in zip(targets, targets[1:])]
                    self.assertLessEqual(max(map(abs, steps)), 0.0024)
                    self.assertLess(
                        max(abs(b - a) for a, b in zip(steps, steps[1:])), 0.00008
                    )
            page = (out / "index.html").read_text(encoding="utf-8")
            self.assertEqual(page.count("<svg "), 6)
            self.assertIn("不能据此启动机器人", page)
            self.assertNotIn("<script", page)
            self.assertNotIn("://", page)
            self.assertIn("default-src 'none'", page)

    def test_invalid_unstable_or_missing_feedback(self):
        for value in (float("inf"), float("nan"), -0.66, 0.69):
            self.assertEqual(axis._check(value, 0.2, 0.2, None, 1), "BAD_VALUE")
        self.assertEqual(axis._check(None, 0.2, 0.2, None, 1), "NO_FEEDBACK")
        self.assertEqual(axis._check(0.2, 0.2, 0.2, 0.4, 15), "OVERSPEED")
        self.assertEqual(axis._check(0.2, 0.2, 0.2, -0.69, 15), "OUT_OF_RANGE")
        with self.assertRaises(ValueError):
            axis._simulate("real")

    def test_detects_leak_and_bad_latch(self):
        spec = next(case for case in axis.SCENARIOS if case[0] == "pause")
        rows = axis._simulate("pause")
        rows[130]["virtual_target_u"] = 0.3
        result = axis._summary(spec, rows)
        self.assertFalse(result["matched"])
        self.assertEqual(result["targets_from_decision"], 1)
        rows[130]["virtual_target_u"] = None
        rows[140]["state"] = "OUT"
        result = axis._summary(spec, rows)
        self.assertFalse(result["checks"]["latched_to_end"])
        self.assertFalse(result["matched"])

    def test_repeatable_output_and_refuses_overwrite_or_device_options(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "a"
            b = Path(folder) / "b"
            axis._write(a)
            axis._write(b)
            for file in ("index.html", "report.json", "trace.csv"):
                self.assertEqual((a / file).read_bytes(), (b / file).read_bytes())
            with contextlib.redirect_stderr(io.StringIO()):
                for more in ([], ["--device", "unused"], ["--axes-file", "unused"]):
                    where = a if not more else Path(folder) / "unchanged"
                    with self.assertRaises(SystemExit) as err:
                        axis.main(["--out", str(where), *more])
                    self.assertEqual(err.exception.code, 2)
                self.assertFalse((Path(folder) / "unchanged").exists())

    def test_returns_one_when_expectation_wrong(self):
        spec = ("roundtrip", "正常往返", "PAUSED", "故意换错预期")
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(axis, "SCENARIOS", (spec,)):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        axis.main(["--out", str(Path(folder) / "fail")]), 1
                    )


if __name__ == "__main__":
    unittest.main()

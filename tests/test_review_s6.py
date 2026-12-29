"""S6 report checks using tiny synthetic metadata and a generated stationary trace.

All files are created only in temporary unit-test directories. No device is used.
"""

import contextlib
import copy
import io
import json
from pathlib import Path
import statistics
import tempfile
import unittest

from tools import review_s6 as target


def timing(n):
    return {
        "planned_slots": n,
        "wakeups": n,
        "skipped_slots": 0,
        "covered_slots": n,
        "over_10ms": 0,
        "lateness_us": {
            "n": n,
            "minimum": 2,
            "median": 12,
            "p95": 25,
            "p99": 88,
            "maximum": 909,
        },
    }


def fake_report():
    before = {
        "0x4E": "0x00",
        "0x16": "0x00",
        "0x5F": "0x00",
        "0x54": "0x23",
        "0x4F": "0x06",
        "0x50": "0x06",
        "0x4C": "0x30",
        "0x4D": "0x91",
    }
    during = {
        "0x4F": "0x67",
        "0x50": "0x47",
        "0x54": "0x21",
        "0x5F": "0x07",
        "0x16": "0x80",
        "0x4E": "0x0F",
    }
    data = [0.01 * (-1) ** i for i in range(7000)]
    axis = dict(mean=0.0, std=statistics.stdev(data), drift=0.0, peak_abs=0.01)
    return {
        "test_only": True,
        "source": "jetson-i2c",
        "mode": "fifo",
        "version": "S6.1",
        "failure": None,
        "motors_opened": False,
        "static_confirmed": True,
        "mass_g": None,
        "servo_bus_ms": None,
        "frame_ms": None,
        "encoder_ms": None,
        "seconds_requested": 35,
        "info": {
            "board": "Jetson Orin Nano synthetic unit test",
            "arch": "aarch64",
            "system": "linux",
            "kernel": "unit",
            "python": "unit",
            "buses": [{"is_j12": True, "number": 7}],
        },
        "device": {
            "bus": 7,
            "pins": "J12 3 SDA, 5 SCL",
            "address": "0x68",
            "who_am_i": "0x47",
            "before": before,
            "after": before.copy(),
            "during": during,
            "restored": True,
            "lost_counter_zero": True,
        },
        "imu": {
            "mode": "fifo",
            "blocked": [],
            "warnings": [],
            "estimated_trace_ready": True,
            "samples": 7000,
            "gravity_g": [0.0, 0.0, 1.0],
            "norm_g": {"median": 1.0},
            "max_deviation_g": 0.01,
            "seconds_by_rx": 34.995,
            "rate_hz": 200,
            "fifo_clock": {"visibility_uncertainty_ms": {"p99": 1.1}},
            "gyro_dps": {k: axis.copy() for k in "xyz"},
            "accel_g": {k: {"std": 0.01} for k in "xyz"},
        },
        "idle": timing(3000),
        "during": timing(3500),
    }


class TestReview(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.path = folder / "review.json"
        self.report = fake_report()
        self.trace = folder / "imu_estimated.csv"
        self.trace.write_text(
            "stream,seq,sample_ms,receive_ms,gx_dps,gy_dps,gz_dps,quiet\n"
            + "".join(
                f"imu,{i},{5 * i},{5 * i + 1},{a},{a},{a},1\n"
                for i in range(7000)
                for a in [(-1) ** i * 0.01]
            ),
            encoding="utf8",
        )

    def run_cli(self, status, report=None):
        data = self.report if report is None else report
        self.path.write_text(
            data if type(data) is str else json.dumps(data), encoding="utf8"
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = target.main([str(self.path)])
        self.assertEqual(result, status, out.getvalue())
        self.assertIn(("READY_FOR_REVIEW", "RECHECK", "STOP")[status], out.getvalue())

    def test_software_only(self):
        self.run_cli(0)

    def test_blocked_and_fixture(self):
        for key, value in [
            ("source", "fixture"),
            ("mode", "direct"),
            ("failure", "fault"),
            ("static_confirmed", False),
            ("motors_opened", True),
            ("encoder_ms", 4),
            ("seconds_requested", 30),
        ]:
            with self.subTest(key=key):
                self.run_cli(2, {**self.report, key: value})
        for key, value in [
            ("samples", True),
            ("fifo_clock", {"visibility_uncertainty_ms": {"p99": -1}}),
            ("blocked", ["movement"]),
            ("estimated_trace_ready", False),
            ("rate_hz", 150),
            ("gravity_g", [0, 0, 0]),
            ("gravity_g", [1, 0, float("nan")]),
        ]:
            with self.subTest(key=key):
                copy1 = copy.deepcopy(self.report)
                copy1["imu"][key] = value
                self.run_cli(2, copy1)

    def test_incomplete_and_missing(self):
        for bad in ("{}", '{"x":1, "x":2}', '{"x":', '["x"]'):
            self.run_cli(2, bad)
        self.trace.unlink()
        self.run_cli(2)

    def test_imu_registers(self):
        for key, value in [
            ("restored", False),
            ("restored", 1),
            ("before", {}),
            ("during", {}),
            ("lost_counter_zero", False),
            ("who_am_i", "0x68"),
            ("after", {}),
        ]:
            with self.subTest(key=key):
                test = copy.deepcopy(self.report)
                test["device"][key] = value
                self.run_cli(2, test)
        self.report["device"].update(before={}, after={})
        self.run_cli(2)

    def test_broken_and_mismatched_trace(self):
        original = self.trace.read_text(encoding="utf8")
        for changed in (
            original[:-60],
            original.replace("0.01,0.01", "0.01,0.91", 1),
            original.replace("imu,11,55", "imu,11,57"),
        ):
            self.trace.write_text(changed, encoding="utf8")
            self.run_cli(2)

    def test_warning_or_skipped(self):
        self.report["imu"]["warnings"].append("warning")
        self.run_cli(1)
        self.report["imu"]["warnings"].clear()
        self.report["idle"].update(skipped_slots=1, wakeups=2999, over_10ms=1)
        self.report["idle"]["lateness_us"].update(n=2999, maximum=12000)
        self.run_cli(1)
        self.report["idle"]["covered_slots"] = 2919
        self.run_cli(2)

    def test_identity_cannot_be_confirmed(self):
        self.report["info"]["buses"] = []
        self.run_cli(1)
        self.report["info"]["arch"] = "x86_64"
        self.run_cli(2)


if __name__ == "__main__":
    unittest.main()

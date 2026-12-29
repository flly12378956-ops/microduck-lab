"""Compare synthetic S6.1 reports and generated traces in temporary folders only."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import compare_imu as target

if __package__:
    from .test_review_s6 import fake_report
else:
    from test_review_s6 import fake_report


def synthetic_pair_member(path, start, origin, offset):
    path.parent.mkdir(exist_ok=True)
    r = fake_report()
    r["started"] = start
    q = r["imu"]
    q["fifo_clock"]["origin_monotonic_ns"] = origin
    q["fifo_clock"]["visibility_uncertainty_ms"]["maximum"] = 2.5
    q["gyro_dps"]["x"].update(mean=offset, peak_abs=abs(offset) + 0.01)
    path.with_name("imu_estimated.csv").write_text(
        "stream,seq,sample_ms,receive_ms,gx_dps,gy_dps,gz_dps,quiet\n"
        + "".join(
            f"imu,{i},{5 * i},{5 * i + 1},{a + offset:.5f},{a},{a},1\n"
            for i in range(7000)
            for a in [(-1) ** i * 0.01]
        ),
        encoding="utf8",
    )
    return r


class TestCompare(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a = Path(temp.name) / "A" / "review.json"
        self.b = Path(temp.name) / "B" / "review.json"
        self.ra = synthetic_pair_member(self.a, "2026-01-01T12:00:00+08:00", 10**9, 0)
        self.rb = synthetic_pair_member(
            self.b, "2026-01-01T12:05:00+08:00", 301 * 10**9, 0.02
        )

    def cli(self, expected, *, same=False, reverse=False):
        self.a.write_text(json.dumps(self.ra), encoding="utf8")
        self.b.write_text(json.dumps(self.rb), encoding="utf8")
        paths = [str(self.a), str(self.a if same else self.b)]
        if reverse:
            paths.reverse()
        folder = self.a.parent.parent
        original = {p: p.read_bytes() for p in folder.glob("*/*")}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = target.main(paths)
        self.assertEqual({p: p.read_bytes() for p in folder.glob("*/*")}, original)
        msg = out.getvalue()
        self.assertEqual(status, expected, msg)
        self.assertIn(("READY_FOR_REVIEW", "RECHECK", "STOP")[expected], msg)
        return msg

    def test_distinct_traces(self):
        msg = self.cli(0)
        for field in (
            "X 静置均值",
            "差 +0.020000",
            "标准差",
            "漂移",
            "绝对峰值",
            "跳过 0 槽",
            "P99 88.0 µs",
            "最大 909.0 µs",
            "P99 1.100 ms",
            "最大 2.500 ms",
        ):
            self.assertIn(field, msg)

    def test_no_same_path_and_no_copied_sequence(self):
        self.cli(2, same=True)
        self.rb = synthetic_pair_member(
            self.b, "2026-01-01T12:05:00+08:00", 301 * 10**9, 0
        )
        self.assertIn("重复", self.cli(2))

    def test_duplicate_clock_or_timestamp(self):
        self.rb["started"] = "2026-01-01T04:00:00+00:00"
        self.cli(2)
        self.rb["started"] = "2026-01-01T12:05:00+08:00"
        self.rb["imu"]["fifo_clock"]["origin_monotonic_ns"] = 10**9
        self.cli(2)

    def test_reversed_or_overlapping_runs(self):
        self.cli(1, reverse=True)
        self.rb["started"] = "2026-01-01T12:00:20+08:00"
        self.cli(1)

    def test_reject_fixture_and_invalid_trace(self):
        self.rb["source"] = "fixture"
        self.cli(2)
        self.rb["source"] = "jetson-i2c"
        self.b.with_name("imu_estimated.csv").write_text("invalid\n", encoding="utf8")
        self.cli(2)

    def test_missing_or_inconsistent_timing(self):
        self.rb["started"] = "2026-01-01T12:05:00"
        self.cli(2)
        self.rb["started"] = "2026-01-01T12:05:00+08:00"
        self.rb["imu"]["fifo_clock"]["visibility_uncertainty_ms"]["maximum"] = 0
        self.cli(2)

    def test_warning_in_either_run(self):
        self.ra["imu"]["warnings"] = ["温度通道异常"]
        self.assertIn("温度通道异常", self.cli(1))
        self.ra["imu"]["warnings"] = []
        self.rb["during"]["lateness_us"]["maximum"] = 12000
        self.rb["during"]["over_10ms"] = 1
        self.assertIn("10 ms", self.cli(1))

    def test_pose_and_device_mismatch(self):
        self.rb["imu"]["gravity_g"] = [0, 1, 0]
        self.assertIn("核对姿态", self.cli(1))
        self.rb["imu"]["gravity_g"] = [0, 0, 1]
        self.rb["device"]["address"] = "0x69"
        self.assertIn("地址", self.cli(1))

    def test_bias_change_under_single_run_warning_threshold(self):
        self.rb = synthetic_pair_member(
            self.b, "2026-01-01T12:05:00+08:00", 301 * 10**9, -0.09
        )
        self.assertIn("0.08", self.cli(1))


if __name__ == "__main__":
    unittest.main()

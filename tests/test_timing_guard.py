"""Deterministic offline gyro and planner timeline checks."""

from contextlib import redirect_stdout
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

from sim import timing_guard as t

MS = 1_000_000


def stream(n=600, period=5 * MS):
    for i in range(n):
        x = (-1) ** i * 0.01
        yield t.Sample(i, i * period, i * period + MS, (x, -x, x))


def ticks(n=300, period=10 * MS):
    return [t.Tick(i, MS + i * period) for i in range(n)]


class Timeline(unittest.TestCase):
    def test_regular_and_first_frame(self):
        first = t.replay(stream(1))
        self.assertEqual(first["status"], "INSUFFICIENT")
        self.assertIsNone(first["sensor_hz"])
        self.assertIsNone(first["planner_hz"])
        self.assertIsNone(first["max_planner_gap_ms"])
        result = t.replay(stream())
        self.assertEqual(result["status"], "OBSERVED")
        self.assertEqual((result["samples"], result["ticks"]), (600, 300))
        self.assertEqual((result["sensor_hz"], result["planner_hz"]), (200, 100))
        self.assertEqual(result["last_used_seq"], 598)
        self.assertEqual(result["max_age_ms"], 1)
        self.assertEqual(result["max_receive_delay_ms"], 1)
        self.assertIsNone(result["command_rtt_ms"])
        self.assertIsNone(result["planner_compute_ms"])
        self.assertIsNone(result["max_wake_late_ms"])
        self.assertFalse(result["authorizes_motion"] or result["hardware_output"])

    def test_arrival_controls_visibility_and_equal_time_batches(self):
        seq = list(stream(4))
        seq[2] = replace(seq[2], receive_ns=12 * MS)
        r = t.replay(seq, ticks(2))
        self.assertEqual((r["last_used_seq"], r["max_age_ms"]), (1, 6))
        # A different future packet cannot change the earlier observation.
        seq[2] = replace(seq[2], gyro_dps=(1.0, -2.0, 3.0), receive_ns=16 * MS)
        self.assertEqual(t.replay(seq, ticks(2))["last_used_seq"], 1)
        self.assertEqual(t.replay(seq, [t.Tick(0, 16 * MS)])["last_used_seq"], 3)

    def test_no_new_sample_and_no_fill_after_dropout(self):
        r = t.replay(stream(2), ticks(4))
        self.assertEqual(r["fault"]["reason"], "stale_sample")
        self.assertEqual(r["fault"]["at_ns"], 21 * MS)
        self.assertEqual(r["last_used_seq"], 1)
        self.assertEqual(t.replay([], ticks())["fault"]["reason"], "no_sample")
        self.assertEqual(t.replay(stream(), [])["fault"]["reason"], "no_tick")
        self.assertEqual(t.replay(stream(), ticks(5))["fault"]["reason"], "tick_ended")
        repeated = t.replay(stream(1), [t.Tick(0, MS), t.Tick(1, 10 * MS)])
        self.assertEqual(repeated["fault"]["reason"], "no_update")

    def test_first_deadline_and_queued_first_packet(self):
        # One early wake is not a sensor observation. A second empty wake is a fault.
        wakeups = [t.Tick(0, 0), t.Tick(1, 10 * MS)]
        self.assertEqual(t.replay(stream(3), wakeups)["last_used_seq"], 1)
        late = [t.Tick(0, 3 * MS, late_ns=2 * MS + 1)]
        report = t.replay(stream(), late)
        self.assertEqual(report["fault"]["reason"], "wake_late")
        self.assertEqual(report["max_wake_late_ms"], 2.000001)
        first = replace(next(stream()), receive_ns=8_740_048)
        report = t.replay([first])
        self.assertEqual(report["fault"]["reason"], "receive_delay")
        self.assertEqual(report["max_receive_delay_ms"], 8.740048)
        self.assertIsNone(report["max_age_ms"])
        self.assertIsNone(report["last_used_seq"])

    def test_first_fault_and_monotonicity(self):
        for k, change, reason in [
            (0, dict(seq=1), "sequence_gap"),
            (2, dict(seq=1), "duplicate"),
            (2, dict(seq=0), "reordered"),
            (2, dict(seq=4), "sequence_gap"),
            (2, dict(sample_ns=5 * MS), "sample_order"),
            (2, dict(sample_ns=8 * MS), "sample_interval"),
            (2, dict(receive_ns=4 * MS), "receive_order"),
            (2, dict(receive_ns=9 * MS), "future_sample"),
            (2, dict(receive_ns=19 * MS), "receive_delay"),
        ]:
            samples = list(stream())
            samples[k] = replace(samples[k], **change)
            with self.subTest(change=change):
                r = t.replay(samples)
                self.assertEqual(r["status"], "RECHECK")
                self.assertEqual(r["fault"]["reason"], reason)
                self.assertEqual(r["samples"], k)

    def test_planner_timestamps_and_sustained_rate(self):
        for change, why in [
            (dict(slot=3), "tick_sequence"),
            (dict(when_ns=11 * MS), "tick_order"),
            (dict(when_ns=24 * MS), "tick_interval"),
            (dict(skipped_after=1), "tick_skipped"),
        ]:
            clock = ticks()
            clock[2] = replace(clock[2], **change)
            with self.subTest(change=change):
                self.assertEqual(t.replay(stream(), clock)["fault"]["reason"], why)
        for period in (4_800_000, 5_200_000):
            r = t.replay(stream(period=period))
            self.assertEqual(r["fault"]["reason"], "sensor_rate")
        r = t.replay(stream(), ticks(period=10_500_000))
        self.assertEqual(r["fault"]["reason"], "planner_rate")

    def test_noise_drift_and_a_frozen_axis_at_200_hz(self):
        for why, signal in [
            ("noise", lambda i: (-1) ** i * 0.4),
            ("frozen", lambda i: 0.0),
            ("drift", lambda i: 0.11 + (-1) ** i * 0.01),
        ]:
            seq = list(stream())
            for i in range(200, len(seq)):
                seq[i] = replace(seq[i], gyro_dps=(*seq[i].gyro_dps[:2], signal(i)))
            result = t.replay(seq)
            self.assertEqual(result["fault"]["reason"], why)
            self.assertEqual(result["fault"]["axis"], "z")
            self.assertFalse(result["authorizes_motion"])

    def test_invalid_numbers_do_not_enter_the_timeline(self):
        s = next(stream())
        for field in ("seq", "sample_ns", "receive_ns"):
            for value in (True, -1, 1.0, 2**70, float("nan")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    t.replay([replace(s, **{field: value})])
        for value in (True, "1", float("inf"), float("nan"), 1e308):
            with self.subTest(value=value), self.assertRaises(ValueError):
                t.replay([replace(s, gyro_dps=(0, 0, value))])
        with self.assertRaises(ValueError):
            t.replay(stream(), [t.Tick(0, False)])
        for samples, clock in [([{}], ticks()), (stream(), [object()])]:
            with self.assertRaises(ValueError):
                t.replay(samples, clock)


class CommandLine(unittest.TestCase):
    def launch(self, code, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(t.main(args), code, out.getvalue())
        result = json.loads(out.getvalue())
        self.assertFalse(result["hardware_output"] or result["authorizes_motion"])
        return result

    def test_demo(self):
        base = self.launch(0, "--demo", "nominal")
        self.assertEqual(base["source"], "synthetic")
        for scenario, reason, ms in (
            ("duplicate", "duplicate", 1011),
            ("loss", "sequence_gap", 1016),
            ("reorder", "reordered", 1011),
            ("delay", "receive_delay", 1019),
            ("stale", "stale_sample", 1021),
            ("noise", "noise", 1996),
            ("drift", "drift", 1996),
            ("rate", "sensor_rate", 1041),
        ):
            with self.subTest(scenario=scenario):
                report = self.launch(1, "--demo", scenario)
                self.assertEqual(report["status"], "RECHECK")
                self.assertEqual(report["fault"]["reason"], reason)
                self.assertEqual(report["fault"]["at_ns"], ms * MS)
                times = [p.receive_ns for p in t.demo(scenario)]
                self.assertEqual(sorted(times), times)

    def test_rejects_mixed_schemas_and_inconsistent_wake_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            imu = Path(temp) / "imu.csv"
            clock = Path(temp) / "clock.csv"
            header = ",".join(t.IMU) + "\n"
            for data in (
                "imu,0,0,1,0,0,0,0",
                "imu,0,0,1,nan,0,0,1",
                "imu,0,0,1,0,0,0,1,1",
                "imu,0,0,1,1,2,1",
            ):
                imu.write_text(header + data + "\n", encoding="utf8")
                self.launch(2, "--imu", str(imu))
            imu.write_text(header + "imu,0,0,1,0,0,0,1\n", encoding="utf8")
            clock.write_text(",".join(t.WAKE) + "\n0,0,10,9,0\n", encoding="utf8")
            self.launch(2, "--imu", str(imu), "--ticks", str(clock), "--origin-ns", "0")

    def test_read_only_s6_estimates_and_same_clock_wakes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            imu = folder / "imu_estimated.csv"
            clock = folder / "clock_with_imu.csv"
            origin = 1_234_567_891_234_567
            with imu.open("w", encoding="utf-8-sig", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow("stream seq sample_ms receive_ms gx_dps gy_dps gz_dps quiet".split())
                for p in stream(7000):
                    writer.writerow(["imu", p.seq, f"{p.sample_ns / MS:.6f}",
                                     f"{p.receive_ns / MS:.6f}", *p.gyro_dps, 1])
            with clock.open("w", encoding="utf8", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow("slot deadline_ns wake_ns late_ns skipped_after".split())
                for k in ticks(3500):
                    now = origin + k.when_ns
                    writer.writerow([k.slot, now - 1000, now, 1000, 0])
            initial = {p: p.read_bytes() for p in folder.iterdir()}
            a = self.launch(0, "--imu", str(imu))
            b = self.launch(0, "--imu", str(imu), "--ticks", str(clock),
                            "--origin-ns", str(origin))
            self.assertEqual(a["planner_clock"], "synthetic_100_hz")
            self.assertEqual(b["planner_clock"], "recorded_wake")
            self.assertEqual(b["max_wake_late_ms"], 0.001)
            self.assertEqual(b["source"], "user_csv_unverified")
            self.assertEqual((b["samples"], b["ticks"]), (7000, 3500))
            self.assertEqual(initial, {p: p.read_bytes() for p in folder.iterdir()})
            for bad in ("nan", "1e999", "-1", "1.0000001"):
                broken = initial[imu].replace(b"0.000000,", bad.encode() + b",", 1)
                imu.write_bytes(broken)
                self.launch(2, "--imu", str(imu))


if __name__ == "__main__":
    unittest.main()

"""Clock-independent tests of the 100 Hz local monitor timing exercise."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import shadow_clock as sc


class Clock:
    """Injected oversleep and callback durations in nanoseconds, keyed by wake number."""

    def __init__(self, delays=None, costs=None):
        self.delays = delays or {}
        self.costs = costs or {}
        self.t = 0
        self.i = -1
        self.awake = False

    def sleep(self, seconds):
        if not seconds > 0:
            raise AssertionError("should sleep between scheduled ticks")
        self.i += 1
        self.t += round(seconds * 1e9) + self.delays.get(self.i, 0)
        self.awake = True

    def now(self):
        t = self.t
        if self.awake:
            self.t += self.costs.get(self.i, 0)
            self.awake = False
        return t


def measure(label="B", seconds=5, **options):
    fake = Clock(**options)
    return sc.phase(label, seconds, fake.now, fake.sleep)


class ClockTests(unittest.TestCase):
    def test_replay_and_stable_task_stamp_under_jitter(self):
        r, rows = measure(
            seconds=10,
            delays={0: 900000, 1: 120000, 2: 20000, 3: 10000},
            costs={0: 17000},
        )
        self.assertEqual(len(rows), 1000)
        self.assertEqual((r["monitor_calls"], r["task_calls"]), (1000, 200))
        self.assertIsNone(r["first_fault"])
        self.assertFalse(r["recheck"])
        self.assertEqual(r["wake_us"]["maximum"], 900)
        self.assertEqual(r["process_us"]["maximum"], 17)
        self.assertEqual(r["completion_us"]["maximum"], 917)
        self.assertEqual(r["completion_us"]["worst_slot"], 0)
        self.assertEqual(r["gap_us"]["n"], 999)

    def test_idle_never_calls_algorithm(self):
        with patch.object(sc, "ShadowWork", side_effect=AssertionError):
            r, _ = measure("A")
        self.assertEqual((r["task_calls"], r["monitor_calls"]), (0, 0))
        self.assertEqual(r["planned_slots"], 500)

    def test_period_fault_without_deadline_miss(self):
        r, rows = measure(delays={1: 6000000})
        self.assertEqual(r["deadline_misses"], 0)
        self.assertEqual(r["over_period_limit"], 1)
        self.assertEqual(r["gap_us"]["maximum"], 16000)
        self.assertEqual(rows[2]["gap_ns"], 4000000)
        self.assertEqual(r["first_fault"], dict(slot=1, reason="period_outside_budget"))
        self.assertTrue(r["recheck"])

    def test_expired_wake_drops_stale_data(self):
        r, rows = measure(delays={1: sc.NS})
        self.assertEqual(rows[1]["result"], "expired")
        self.assertIsNone(rows[1]["process_ns"])
        self.assertEqual(rows[2]["slot"], 3)
        self.assertEqual(
            (r["expired_wakeups"], r["skipped_slots"], r["deadline_misses"]), (1, 1, 2)
        )
        self.assertEqual(r["monitor_calls"], 498)
        self.assertEqual(r["first_fault"]["reason"], "sequence_gap")

    def test_slow_callback_and_clamp_last_slot(self):
        r, rows = measure("A", costs={0: 2 * sc.NS + 2000, 497: 20 * sc.NS})
        self.assertEqual(rows[0]["result"], "late")
        self.assertEqual(rows[1]["slot"], 3)
        self.assertEqual(rows[-1]["slot"], 499)
        self.assertEqual(rows[-1]["omitted_after"], 0)
        self.assertEqual(
            (r["late_completions"], r["skipped_slots"], r["deadline_misses"]), (2, 2, 4)
        )
        self.assertEqual(r["processed"] + r["skipped_slots"], 500)

    def test_expired_entire_run(self):
        r, rows = measure(delays={0: 1000 * sc.NS})
        self.assertEqual(len(rows), 1)
        self.assertEqual(r["deadline_misses"], 500)
        self.assertIsNone(r["process_us"])
        self.assertIsNone(r["gap_us"])
        self.assertIsNone(r["completion_us"])

    def test_percentiles_are_nearest_rank(self):
        values = [{"slot": k, "v": k * 1000} for k in range(1, 101)]
        q = sc.quantiles(values, "v")
        self.assertEqual(
            (q["p50"], q["p95"], q["p99"], q["maximum"]), (50, 95, 99, 100)
        )

    def test_invalid_time_configuration(self):
        for label, seconds in [("X", 5), ("A", 0), ("B", 1000), ("B", True)]:
            with self.assertRaises(ValueError):
                measure(label, seconds)

    def test_cli_preserves_existing_directory_and_limits_output(self):
        phase = sc.phase
        order = []

        def run(label, seconds):
            order.append(label)
            t = Clock()
            return phase(label, seconds, t.now, t.sleep)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(sc, "phase", side_effect=run),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(folder) / "fresh"
            args = ["--seconds", "5", "--order", "BA", "--out", str(out)]
            self.assertEqual(sc.main(args), 0)
            report = (out / "summary.json").read_bytes()
            self.assertEqual(json.loads(report)["status"], "TIMING_SAMPLE_ONLY")
            self.assertEqual(
                {p.name for p in out.iterdir()}, {"summary.json", "A.csv", "B.csv"}
            )
            with (out / "B.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 500)
            self.assertNotIn("target_deg", rows[0])
            self.assertEqual(sc.main(args), 2)
            self.assertEqual((out / "summary.json").read_bytes(), report)
            self.assertEqual(order, ["B", "A"])

    def test_coarse_clock_is_rejected_before_timing(self):
        with (
            patch.object(sc.time, "get_clock_info") as timer,
            patch.object(sc, "phase", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            timer.return_value.monotonic = True
            timer.return_value.resolution = 0.015625
            self.assertEqual(sc.main([]), 2)
            timer.assert_called_once_with("perf_counter")

    def test_cli_returns_recheck_for_skips(self):
        bad = measure(delays={0: 1000 * sc.NS})
        with (
            patch.object(sc, "phase", return_value=bad),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(sc.main(["--seconds", "5"]), 1)


if __name__ == "__main__":
    unittest.main()

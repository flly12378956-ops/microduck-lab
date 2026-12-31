"""Release clock tests use synthetic integer clocks only. No timed loop."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import release_clock as rc


MS = 1_000_000
STEP = 10 * MS


class Virtual:
    def __init__(self, extra=None, costs=None, base=0):
        self.now = base
        self.reads = self.waits = 0
        self.extra = extra or {}
        self.costs = costs or {}

    def clock(self):
        self.reads += 1
        self.now += self.costs.get(self.reads, 0)
        return self.now

    def sleep(self, seconds):
        if seconds <= 0:
            raise AssertionError("waiting must sleep")
        self.waits += 1
        self.now += round(seconds * 1e9) + self.extra.get(self.waits, 0)


def trial(mode="hold", slots=10, **kwargs):
    tick = Virtual(**kwargs)
    with patch.object(rc, "SLOTS", slots):
        rows = rc.phase(mode, tick.clock, tick.sleep)
        return rows, rc.analyse(mode, rows)


class ReleaseClock(unittest.TestCase):
    def test_monotonic_stages_and_gate(self):
        for mode, lower in (("hold", 0), ("gate1", MS), ("gate2", 2 * MS)):
            # 1 origin, 2 before sleep, 3 wake, 4 after work, 5 release check.
            rows, stats = trial(mode, costs={4: 125000, 5: 9})
            first = rows[0]
            self.assertEqual(first["wake_ns"], STEP)
            self.assertEqual(first["ready_ns"], STEP + 125000)
            self.assertEqual(first["planned_ns"], STEP + max(lower, 125000))
            self.assertEqual(first["release_ns"], first["planned_ns"] + (9 if not lower else 0))
            self.assertEqual(stats["marked"], 10)
            self.assertEqual(stats["deadline_misses"], 0)
            self.assertEqual(stats["prepare_us"]["maximum"], 125)
            self.assertEqual(stats["monitor_calls"], 10)
            self.assertEqual(stats["task_calls"], 2)
            self.assertIsNone(stats["first_fault"])
            self.assertEqual(stats["plan_us"]["maximum"], max(lower / 1000, 125))

    def test_plan_maps_milliseconds_but_never_clips(self):
        for mode, floor in (("hold", 0), ("gate1", 1), ("gate2", 2)):
            for ready in (0, MS, 2 * MS, 2 * MS + 1):
                self.assertEqual(
                    rc.plan(mode, STEP, STEP + ready), STEP + max(floor * MS, ready)
                )
        for args in [
            ("unknown", 0, 1), ("hold", True, 1), ("hold", 0, 1.0),
            ("gate1", -1, 0), ("gate1", 2, 1), ("gate2", 0, STEP),
        ]:
            with self.assertRaises(ValueError):
                rc.plan(*args)

    def test_sub_microsecond_overrun_preserved(self):
        rows, stats = trial("gate2", extra={2: 1})
        self.assertEqual(rows[0]["release_ns"] - rows[0]["planned_ns"], 1)
        self.assertEqual(stats["release_over_2ms"], 1)
        self.assertEqual(stats["ready_over_2ms"], 0)
        self.assertEqual(stats["overshoot_us"]["maximum"], 0.001)
        self.assertEqual(stats["off_ms_grid"], 1)
        self.assertEqual(stats["release_us"]["maximum"], 2000.001)
        self.assertEqual(stats["deadline_misses"], 0)
        self.assertEqual(stats["outside_8_12ms"], 0)

    def test_model_limit_and_fault_differ(self):
        rows, stats = trial(extra={2: 6 * MS})
        self.assertEqual(stats["ready_over_2ms"], 1)
        self.assertEqual(stats["release_over_2ms"], 1)
        self.assertEqual(stats["deadline_misses"], 0)
        self.assertEqual(stats["outside_8_12ms"], 2)
        self.assertEqual(stats["first_fault"], dict(slot=1, reason="period_outside_budget"))
        self.assertTrue(stats["recheck"])

    def test_expired_wake_processing_and_release(self):
        for mode, options, reason in [
            ("hold", {"extra": {1: STEP}}, "expired_wake"),
            ("hold", {"costs": {4: STEP}}, "expired_ready"),
            ("gate1", {"extra": {2: STEP - MS}}, "expired_wait"),
        ]:
            rows, stats = trial(mode, **options)
            self.assertEqual(rows[0]["result"], reason)
            self.assertIsNone(rows[0]["release_ns"])
            self.assertEqual(rows[0]["skipped_after"], 1)
            self.assertEqual(rows[1]["slot"], 2)
            self.assertEqual(stats["skipped_slots"], 1)
            self.assertEqual(stats["deadline_misses"], 2)
            self.assertEqual(stats["marked"], 8)
            self.assertTrue(stats["recheck"])
            self.assertTrue(stats["schedule_recheck"])
            if reason == "expired_wait":
                self.assertEqual(stats["overshoot_us"]["maximum"], 9000)
                self.assertEqual(stats["wait_us"]["maximum"], 10000)
                self.assertEqual(stats["release_us"]["maximum"], 1000)

    def test_off_grid_ready_is_distinct_from_late_release(self):
        _, stats = trial("gate1", costs={4: 125000})
        self.assertEqual(stats["ready_off_ms_grid"], 1)
        self.assertEqual(stats["off_ms_grid"], 0)
        self.assertFalse(stats["model_recheck"])
        self.assertFalse(stats["schedule_recheck"])
        _, stats = trial("gate2", extra={2: 1})
        self.assertTrue(stats["model_recheck"])
        self.assertFalse(stats["schedule_recheck"])
        self.assertTrue(stats["recheck"])

    def test_all_expired_and_trailing_skip(self):
        rows, stats = trial(extra={1: STEP * 100})
        self.assertEqual(len(rows), 1)
        self.assertEqual(stats["skipped_slots"], 9)
        self.assertEqual(stats["deadline_misses"], 10)
        self.assertIsNone(stats["release_us"])
        self.assertIsNone(stats["release_gap_us"])
        self.assertEqual(stats["monitor_calls"], 0)

    def test_early_wake_retries_and_clock_regression_fails(self):
        rows, _ = trial("gate1", extra={1: -10000, 3: -5000})
        self.assertEqual(rows[0]["wake_ns"], STEP)
        self.assertEqual(rows[0]["release_ns"], STEP + MS)
        for costs in ({4: -1}, {5: -1}, {2: -1}):
            with self.assertRaises(ValueError):
                trial(costs=costs, base=40)

    def test_replay_rejects_impossible_and_missing_data(self):
        rows, _ = trial("gate2")
        with patch.object(rc, "SLOTS", 10):
            for key, value in [
                ("slot", 1), ("late_ns", 1), ("release_ns", STEP),
                ("wake_ns", STEP - 1), ("ready_ns", True), ("ready_ns", 10000000.0),
                ("planned_ns", STEP), ("skipped_after", 1), ("result", "expired_wait"),
                ("checked_ns", STEP - 1), ("unknown", 0),
            ]:
                bad = [dict(rows[0], **{key: value})] + rows[1:]
                with self.subTest(key=key), self.assertRaises(ValueError):
                    rc.analyse("gate2", bad)
            for bad in [rows[:-1], rows[1:], rows[1::-1] + rows[2:], rows + rows[-1:], []]:
                with self.assertRaises(ValueError):
                    rc.analyse("gate2", bad)

    def test_default_full_length_uses_nominal_grid(self):
        tick = Virtual()
        rows = rc.phase("gate1", tick.clock, tick.sleep)
        self.assertEqual(len(rows), 1400)
        stats = rc.analyse("gate1", rows)
        self.assertEqual(stats["release_gap_us"]["n"], 1399)
        self.assertEqual(stats["release_gap_us"]["maximum"], 10000)
        self.assertEqual(stats["task_calls"], 280)
        self.assertFalse(stats["recheck"])


class LogTests(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stderr(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        limit = patch.object(rc, "SLOTS", 10)
        limit.start()
        self.addCleanup(limit.stop)

    def make(self, number=1, extra=None):
        folder = self.root / f"r{number}"
        original = rc.phase
        virtual = Virtual(extra=extra, base=number * 100 * STEP)

        def measure(mode):
            return original(mode, virtual.clock, virtual.sleep)

        with (
            patch.object(rc, "phase", side_effect=measure),
            patch.object(rc, "resolution_ns", return_value=1),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            status = rc.main(["--round", str(number), "--out", str(folder)])
        return status, folder

    def test_three_orders_and_readonly_replay(self):
        folders = []
        starts = set()
        for i in (1, 2, 3):
            status, folder = self.make(i)
            folders.append(folder)
            self.assertEqual(status, 0)
            self.assertEqual(
                {p.name for p in folder.iterdir()},
                {"hold.csv", "gate1.csv", "gate2.csv", "summary.json"},
            )
            data = (folder / "summary.json").read_bytes()
            result = rc.review(folder)
            self.assertEqual(json.loads(data), result)
            starts.add(result["order"][0])
            self.assertFalse(result["hardware_output"])
            self.assertFalse(result["authorizes_motion"])
            self.assertIsNone(result["command_rtt_ms"])
            self.assertIsNone(result["link_delay_ms"])
            self.assertEqual(result["clock"], "monotonic_ns")
            with (folder / "hold.csv").open(newline="") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 10)
            self.assertEqual(list(records[0])[:5],
                             "slot deadline_ns wake_ns late_ns skipped_after".split())
            self.assertFalse(any("target" in key for key in records[0]))
            with (
                patch.object(rc, "phase", side_effect=AssertionError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(rc.main(["--review", str(folder)]), 0)
                self.assertEqual(rc.main(["--out", str(folder), "--round", str(i)]), 2)
            self.assertEqual((folder / "summary.json").read_bytes(), data)
        self.assertEqual(starts, {"hold", "gate1", "gate2"})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rc.main(["--compare", *map(str, folders)]), 0)
            self.assertEqual(rc.main(["--compare", *[str(folders[0])] * 3]), 2)

    def test_overrun_retained_and_replay_rechecks(self):
        status, folder = self.make(extra={1: STEP})
        self.assertEqual(status, 1)
        self.assertEqual(rc.review(folder)["phases"]["hold"]["deadline_misses"], 2)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rc.main(["--review", str(folder)]), 1)

    def test_coarse_clock_fails_before_timing(self):
        with (
            patch.object(rc.time, "get_clock_info") as timer,
            patch.object(rc, "phase", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            timer.return_value.monotonic = True
            timer.return_value.adjustable = False
            timer.return_value.resolution = 0.015625
            folder = self.root / "coarse"
            self.assertEqual(rc.main(["--round", "1", "--out", str(folder)]), 2)
            self.assertFalse(folder.exists())
            timer.assert_called_once_with("monotonic")

    def test_model_and_schedule_status_are_both_retained(self):
        status, folder = self.make(1, extra={1: 2 * MS + 5})
        self.assertEqual(status, 1)
        report = rc.review(folder)
        self.assertTrue(report["phases"]["hold"]["model_recheck"])
        status, second = self.make(2)
        status, third = self.make(3)
        combined = rc.compare([folder, second, third])
        self.assertEqual(combined["status"], "RECHECK")
        self.assertEqual(combined["phases"]["hold"]["release_over_2ms"], [1, 0, 0])

    def test_swapping_stage_data_or_reusing_an_epoch_fails(self):
        _, folder = self.make()
        file = folder / "hold.csv"
        other = folder / "gate1.csv"
        file.write_bytes(other.read_bytes())
        with self.assertRaises(ValueError):
            rc.review(folder)
        traces = {mode: trial(mode)[0] for mode in rc.MODES}
        with self.assertRaises(ValueError):
            rc.summarize(1, 1, [3, 12, 3], traces)

    def test_invalid_raw_bytes_and_manifest(self):
        _, folder = self.make()
        path = folder / "gate2.csv"
        raw = path.read_bytes()
        for broken in [raw[:-5], raw + b"\n", raw.replace(b"slot,", b"extra,", 1),
                       raw.replace(b"0,", b"+0,", 1), b"NaN", b"0" * 1048577]:
            path.write_bytes(broken)
            with self.assertRaises(ValueError):
                rc.review(folder)
        path.write_bytes(raw)
        summary = folder / "summary.json"
        original = summary.read_text()
        summary.write_text(original.replace('"hardware_output":false', '"hardware_output":true'))
        with self.assertRaises(ValueError):
            rc.review(folder)
        summary.write_text(original)
        path.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rc.main(["--review", str(folder)]), 2)


if __name__ == "__main__":
    unittest.main()

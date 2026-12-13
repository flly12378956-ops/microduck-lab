"""Reproducibility, provenance, schema and fail-closed regression cases."""

import csv
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest

from microduck_lab.__main__ import main
from microduck_lab.metrics import WAVES, metrics
from microduck_lab.recording import analyze, pack, parse_line, record, replay, rows
from microduck_lab.shadow import Monitor, samples, SCENARIOS, TOTAL


class TestLog(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.dest = self.root / "run"

    def test_scenarios(self):
        expected = {
            "tilt": "tilt",
            "stale": "imu_age",
            "late": "period_outside_budget",
            "frozen": "imu_frozen",
            "sequence": "sequence_gap",
            "estop": "operator_stop",
            "bus_timeout": "reply_timeout",
            "tracking": "tracking_error",
            "lost_target": "target_lost",
            "nominal": None,
        }
        self.assertEqual(set(expected), set(SCENARIOS))
        for case, reason in expected.items():
            with self.subTest(case=case):
                path = self.root / case
                meta = record(path, scenario=case)
                self.assertEqual(meta, replay(path))
                self.assertFalse(meta["hardware_output"])
                s = meta["summary"]
                self.assertEqual(s["frames"], TOTAL)
                self.assertEqual(s["states"]["WARMUP"], 20)
                if reason is None:
                    self.assertIsNone(s["first_fault"])
                    self.assertEqual(s["incident_rows"], 0)
                    continue
                record_index = 302 if case == "tracking" else 300
                self.assertEqual(s["first_fault"]["reason"], reason)
                self.assertEqual(s["first_fault"]["index"], record_index)
                self.assertEqual(s["states"]["STOP_LATCHED"], TOTAL - record_index)
                self.assertEqual(s["incident_rows"], 401)
                self.assertEqual(s["incident_range"], [record_index - 200, record_index + 200])
                final = list(rows(path / "decisions.jsonl"))[-1]
                self.assertEqual(final["reason"], reason)
                self.assertEqual(final["state"], "STOP_LATCHED")

    def test_no_overwrite(self):
        record(self.dest, "estop")
        with self.assertRaises(FileExistsError):
            record(self.dest, "nominal")
        self.assertEqual(replay(self.dest)["scenario"], "estop")

    def test_repeatable_files(self):
        for path in [self.dest, self.root / "other"]:
            record(path, "tracking")
        for f in self.dest.iterdir():
            self.assertEqual(f.read_bytes(), (self.root / "other" / f.name).read_bytes())

    def test_no_trust_in_exported_decisions(self):
        record(self.dest, "tilt")
        for name in (
            "frames.jsonl",
            "decisions.jsonl",
            "incident.jsonl",
            "report.html",
            "manifest.json",
        ):
            target = self.dest / name
            data = target.read_bytes()
            target.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                replay(self.dest)
            target.write_bytes(data)

    def test_external(self):
        original = self.root / "input.jsonl"
        fs = list(samples())[:10]
        fs[0]["stop_requested"] = True
        original.write_bytes(b"".join(map(pack, fs)))
        receipt = record(self.dest, input_file=original)
        self.assertEqual(receipt["source"], "external_unverified")
        self.assertEqual(receipt["summary"]["incident_range"], [0, 9])
        self.assertEqual(receipt, replay(self.dest))

    def test_invalid_streams(self):
        for contents in (
            b"",
            b"{}\n",
            b"\n",
            b'{"x":1,"x":2}\n',
            b"{" * 4097 + b"\n",
            b'{"x":NaN}\n',
            b'{"x":-Infinity}\n',
            b'{"x":0}',
            b"\xff\n",
        ):
            path = self.root / "corrupt.jsonl"
            path.write_bytes(contents)
            with self.assertRaises(ValueError):
                record(self.dest, input_file=path)
            self.assertFalse(self.dest.exists())

    def test_strict_values(self):
        base = next(samples())
        for key, value in (
            ("observed_deg", [0] * 9),
            ("reply_us", True),
            ("seq", False),
            ("clock_us", -1),
            ("tilt_deg", float("nan")),
            ("tilt_deg", 181),
            ("imu_us", 1.23),
            ("target_visible", 1),
            ("target_deg", [0] * 9 + [None]),
            ("stop_requested", "false"),
            ("extra_field", "x"),
        ):
            with self.assertRaises(ValueError):
                Monitor().tick({**base, key: value})
        with self.assertRaises(ValueError):
            parse_line(b'{"a":1,"a":2}')

    def test_faults_are_latched(self):
        first, second, *_ = samples()
        for key, value, reason in [
            ("imu_us", second["clock_us"] + 1, "imu_age"),
            ("intent_us", 0, "intent_expired"),
            ("reply_us", 12001, "reply_timeout"),
            ("intent_us", first["intent_us"] - 1, "intent_regressed"),
            ("clock_us", first["clock_us"], "period_outside_budget"),
        ]:
            monitor = Monitor()
            monitor.tick(first)
            d = monitor.tick({**second, key: value})
            self.assertEqual(d.reason, reason)
            self.assertEqual(monitor.tick(second).reason, reason)

    def test_alternating_error_is_not_three_on_one_axis(self):
        m = Monitor()
        for i, f in zip(range(10), samples()):
            f["observed_deg"][i % 2] += 9
            self.assertEqual(m.tick(f).reason, "ok")

    def test_cli(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["demo", "--out", str(self.dest)]), 0)
            self.assertEqual(main(["replay", str(self.dest)]), 0)
            self.assertEqual(
                main(["inspect", str(self.dest / "frames.jsonl"), "--out", str(self.root / "test")]),
                0,
            )
            self.assertEqual(main(["replay", str(self.root / "test")]), 0)
            self.assertEqual(main(["demo", "--out", str(self.dest)]), 2)
            self.assertEqual(main(["replay", str(self.root / "bad")]), 2)

    def test_wave_breakdown(self):
        m = metrics()
        self.assertEqual(m["cases"], 54)
        self.assertEqual(m["outcomes"], {"受控停车": 30, "未达标": 21, "行走通过": 3})
        self.assertEqual(m["stop_review"]["满足附加检查"], 23)
        self.assertEqual(m["late_median_ms"], 310)
        self.assertEqual(m["paired_clock_cases"], 18)

    def test_invalid_wave_rows(self):
        bad = self.root / "wave.csv"
        with WAVES.open(encoding="utf8") as f:
            table = list(csv.reader(f))
        for idx, field, val in (
            (28, 8, "-1"),
            (29, 3, "先超限，后请求"),
            (27, 0, "W28_pulse"),
            (12, 9, "NaN"),
            (2, 16, "bad"),
        ):
            saved = table[idx][field]
            table[idx][field] = val
            with bad.open("w", encoding="utf8", newline="") as f:
                csv.writer(f).writerows(table)
            with self.assertRaises(ValueError):
                metrics(bad)
            table[idx][field] = saved

    def test_empty_run_refused(self):
        with self.assertRaises(ValueError):
            analyze([])

"""Only virtual S6 inputs. No live clocks, hardware or recordings."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab packages")
class Cadence(unittest.TestCase):
    def setUp(self):
        from tools import s6_cadence as mod
        self.m = mod
        blocked = patch.object(mod.d, "Adapter", side_effect=AssertionError("virtual only"))
        self.addCleanup(blocked.stop)
        blocked.start()

    def test_delay_depends_only_on_elapsed_calls(self):
        m = self.m
        self.assertEqual(m.pause("fixed", 0, 900_000, 2_000_000, 1), m.MS)
        for mode in m.MODES:
            for packets in (0, 1, 3):
                delay = m.pause(mode, 1_000_000, 2_000_000, 4_000_000, packets)
                self.assertGreaterEqual(delay, 100_000)
                self.assertLessEqual(delay, 4_000_000)
                self.assertEqual(delay, m.pause(mode, 5_000_000, 6_000_000, 8_000_000, packets))
            for bad in ((-1, 2, 4, 1), (0, 5, 4, 0), (0, 1, 5, True), (1, 2.0, 3, 1)):
                with self.assertRaises(ValueError):
                    m.pause(mode, *bad)
        with self.assertRaises(ValueError):
            m.pause("other", 0, 1, 2, 0)

    def test_current_immediate_start_and_original_sample_loop(self):
        m = self.m
        case = m.Case(m.DEV[0], 0, "steady")
        raw = m.capture(case, "fixed")
        host = m.Calendar(case.seed)
        dev = m.Sensor(host, seed=case.seed)
        address, _ = m.d.identify(dev)
        rows, meta = [], dict(bus=7, address=hex(address), who_am_i="0x47")
        m.d.collect(dev, m.config(), rows, [], meta, host, False)
        self.assertEqual(rows, raw.rows)
        self.assertEqual(meta, raw.meta)
        self.assertEqual(meta["first_tick_deadline_ns"], raw.wakes[0][1])
        self.assertGreaterEqual(len(raw.rows), 7000)
        self.assertTrue(any(a[9] > b[9] for a, b in zip(rows, rows[1:])))

    def test_burst_is_not_revealed_before_the_stall(self):
        m = self.m
        v = m.capture(m.Case(m.DEV[0], -1500, "steady"), "adaptive")
        w = m.capture(m.Case(m.DEV[0], -1500, "bursts"), "adaptive")
        self.assertEqual(v.rows[:200], w.rows[:200])
        self.assertEqual(v.wakes, w.wakes)
        self.assertNotEqual(v.rows, w.rows)

    def test_batch_decomposition_and_equal_time_latest(self):
        m = self.m
        def row(seq, prior, start, counted, reading, done, size, index):
            return (seq, prior, start, counted, reading, done, size, index,
                    104, (round(seq * 4687.5) + 65000) & 65535, 10, 1, 2, 8192, 1, 2, 3)
        rows = [
            row(i, 0, 5*m.MS, 6*m.MS, 7*m.MS, 8*m.MS, 2, i) for i in range(2)
        ]
        rows.append(row(2, 10*m.MS, 15*m.MS, 16*m.MS, 17*m.MS, 25*m.MS, 1, 0))
        ticks = [m.t.Tick(0, 8*m.MS), m.t.Tick(1, 18*m.MS), m.t.Tick(2, 28*m.MS)]
        diag = m.diagnostics(rows, ticks)
        self.assertEqual(diag["first_batch"]["upper_ns"], 8*m.MS)
        self.assertEqual(diag["read"]["certain"], 1)
        self.assertEqual(diag["read"]["uncertain"], 0)
        self.assertEqual(diag["age"]["worst"]["seq"], 1)
        self.assertEqual(diag["age"]["worst"]["upper_ns"], 18*m.MS)
        self.assertEqual(diag["read"]["worst"]["transfer_ns"], 8*m.MS)
        with self.assertRaises(m.d.Stop):
            m.diagnostics(rows[1:], ticks)

    def test_faults_cannot_be_rebranded(self):
        m = self.m
        for kind in ("first_read", "blocked", "planner", "joint", "loss"):
            with self.subTest(kind=kind):
                result = m.simulate(m.Case(m.DEV[0], 0, kind), "adaptive")
                self.assertEqual(result["status"], "RECHECK")
                self.assertTrue(result["reasons"])
                self.assertIs(result["hardware_output"], False)
                self.assertIs(result["authorizes_motion"], False)
                self.assertIsNone(result["command_rtt_ms"])
                if kind == "loss":
                    self.assertIn("no_trace", result["reasons"])
                if kind == "joint":
                    self.assertGreater(result["skipped"], 0)

    def test_cross_arm_input_clocks_and_virtual_truth_bounds(self):
        m = self.m
        rows = [m.simulate(m.Case(m.DEV[0], 1500, "steady"), a) for a in m.MODES]
        self.assertEqual(len({r["wakes_sha"] for r in rows}), 1)
        self.assertEqual(len({r["prefix_sha"] for r in rows}), 1)
        for row in rows:
            self.assertEqual(row["source"], "fixture")
            self.assertNotEqual(row["status"], "PASS")
            self.assertEqual(row["ticks"], 3600)
            self.assertGreater(row["queries"], row["samples"])
            self.assertLessEqual(row["truth"]["read_max_ns"], row["diag"]["read"]["worst"]["upper_ns"])
            self.assertLessEqual(row["truth"]["age_max_ns"], row["diag"]["age"]["worst"]["upper_ns"])

    def test_archive_reconstruction_never_promotes_fixture(self):
        m = self.m
        case = m.Case(m.DEV[0], 0, "steady")
        captured = m.capture(case, "fixed")
        with TemporaryDirectory() as tmp:
            path = m.archive(captured, Path(tmp))
            before = path.read_bytes()
            with self.assertRaises(m.d.Stop):
                m.inspect(path)
            report = m.inspect(path, virtual=True)
            self.assertEqual(report["source"], "fixture")
            self.assertEqual(report["diag"], m.evaluate(captured)["diag"])
            self.assertIs(report["authorizes_motion"], False)
            self.assertEqual(before, path.read_bytes())


    def test_final_wait_preserves_warmup_and_first_retained_packet(self):
        m = self.m
        case = m.Case(m.DEV[0], -1500, "first_read")
        ordinary = m.capture(case, "paced")
        early = m.capture(case, "early")
        self.assertEqual(early.meta["discarded_bytes"], ordinary.meta["discarded_bytes"])
        self.assertEqual(early.warm_started, ordinary.warm_started)
        self.assertGreaterEqual(early.start - early.warm_started, 3*m.SECOND)
        self.assertTrue(0 < ordinary.start - early.start < 4*m.MS + 100_000)
        self.assertEqual(ordinary.start - early.start, ordinary.wakes[0][1] - early.wakes[0][1])
        self.assertLess(early.rows[0][5], ordinary.rows[0][5])
        self.assertEqual([r[8:] for r in early.rows[:7000]], [r[8:] for r in ordinary.rows[:7000]])
        for c in (ordinary, early):
            report = m.evaluate(c)
            truth = report["truth"]
            self.assertEqual(truth["scheduled"], truth["lost"] + truth["pending"] + report["samples"])
            self.assertEqual(report["warm_ns"], c.start - c.warm_started)
            self.assertEqual(report["discarded"], c.meta["discarded_bytes"] // 16)
            self.assertEqual(report["wakes_sha"], m.sha256(m.d.to_csv(m.d.TICKS, c.wakes)).hexdigest())
            self.assertIs(report["hardware_output"], False)

    def test_timestamp_error_recorded_without_feed_forward(self):
        m = self.m
        case = m.Case(m.DEV[0], 1500, "steady")
        sim = m.simulate(case, "adaptive")
        truth = sim["truth"]
        self.assertLess(truth["error_abs_max_ns"], m.MS)
        self.assertLessEqual(truth["error_abs_p99_ns"], truth["error_abs_max_ns"])
        self.assertLess(abs(truth["drift_ppm"] - case.ppm), 100)
        self.assertIs(sim["actual_timing_used_for_control"], False)
        gap = m.simulate(m.Case(m.DEV[0], 1500, "loss"), "adaptive")
        self.assertIsNone(gap["truth"]["drift_ppm"])
        self.assertIsNone(gap["truth"]["error_abs_max_ns"])
        self.assertEqual(gap["status"], "RECHECK")

    def test_paced_uses_only_last_two_count_results(self):
        m = self.m
        for n, was_one, gap in ((1, False, 1_850_000), (0, True, 1_850_000),
                                (0, False, 950_000), (2, True, 950_000)):
            self.assertEqual(m.pause("paced", 0, m.MS, 1_250_000, n, was_one), gap - 250_000)
            self.assertEqual(m.pause("paced", 0, m.MS, 6*m.MS, n, was_one), 100_000)
        with self.assertRaises(ValueError):
            m.pause("paced", 0, m.MS, 1_250_000, 0, 1)

    def test_phase_sweep_and_failure_diagnostics(self):
        m = self.m
        case = m.Case(m.DEV[0], -1500, "sweep")
        blocks = m.windows(case, 0, False)
        self.assertEqual(len(blocks), 128)
        self.assertEqual(m.windows(case, 0, True), [])
        self.assertEqual({b-a for a,b in blocks}, {3_500_000, 4_000_000, 4_500_000, 5_000_000})
        row = m.simulate(case, "paced")
        self.assertEqual(row["status"], "RECHECK")
        self.assertIsNotNone(row["diag"]["age"]["first_over"])
        self.assertGreater(row["diag"]["age"]["n"], row["timeline"]["ticks"])
        first = row["diag"]["first_batch"]
        self.assertLessEqual(first["lower_ns"], row["first_estimated_delay_ns"])
        self.assertLessEqual(row["first_estimated_delay_ns"], first["upper_ns"])

    def test_pending_tail_is_visible_without_changing_gate(self):
        m = self.m
        raw = m.capture(m.Case(m.DEV[0], 0, "steady"), "fixed")
        self.assertEqual(raw.rows[-1][6], 1)
        raw.rows.pop()
        row = m.evaluate(raw)
        self.assertEqual(row["truth"]["pending"], 1)
        self.assertEqual(row["timeline"]["status"], "OBSERVED")
        self.assertEqual(row["status"], "RECHECK")
        self.assertIn("fixture_tail", row["reasons"])

    def test_reject_incomplete_clock_or_query_overlap(self):
        m = self.m
        raw = m.capture(m.Case(m.DEV[0], 0, "steady"), "fixed")
        raw.wakes.pop()
        with self.assertRaises(m.d.Stop):
            m.evaluate(raw)
        rows = raw.rows[:2]
        rows[1] = rows[1][:1] + (rows[0][2] + 1,) + rows[1][2:]
        with self.assertRaises(ValueError):
            m.diagnostics(rows, [])

    def test_splits_and_fixed_starts_are_distinct(self):
        m = self.m
        dev = m.jobs("development")
        other = m.jobs("cross")
        self.assertEqual(len(dev), 204)
        self.assertEqual(len(other), 408)
        self.assertEqual(len(m.jobs("drift")), 272)
        self.assertFalse({c.seed for c, _ in dev} & {c.seed for c, _ in other})
        self.assertFalse(set(m.jobs("drift")) & set(other))
        self.assertEqual(len(set(dev)), len(dev))
        self.assertTrue(all(name != "early" or c.kind in ("steady", "first_read")
                            for c, name in dev + other))
        with self.assertRaises(ValueError):
            m.jobs("fake")

    def test_replay_recomputes_all_rows_and_preserves_rechecks(self):
        m = self.m
        case = m.Case(m.DEV[0], 0, "first_read")
        jobs = [(case, name) for name in m.MODES]
        with TemporaryDirectory() as tmp, patch.object(m, "jobs", return_value=jobs):
            folder = Path(tmp) / "new"
            result = m.run("demo", folder)
            self.assertEqual(result["status"], "RECHECK")
            self.assertIs(result["authorizes_motion"], False)
            self.assertEqual(result, m.review(folder))
            with self.assertRaises(FileExistsError):
                m.run("demo", folder)
            header, entries = m.stride_review.read_log(folder)
            self.assertEqual(len(entries), len(jobs))
            entries[0]["status"] = "DIAGNOSTIC_ONLY"
            other = folder.parent / "altered"
            with m.protocol.Log(other, header) as log:
                for row in entries:
                    log.append(row)
            with self.assertRaises(ValueError):
                m.review(other)
            with patch.object(m, "simulate", side_effect=entries):
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(m.main(["--review", str(folder)]), 2)
                self.assertEqual(json.loads(output.getvalue())["status"], "INVALID")

    def test_cli_blocks_fixture_and_never_opens_adapter(self):
        m = self.m
        with TemporaryDirectory() as tmp:
            path = m.archive(m.capture(m.Case(m.DEV[0], 0, "steady"), "fixed"), Path(tmp))
            out = io.StringIO()
            with redirect_stdout(out):
                code = m.main(["--inspect", str(path)])
            self.assertEqual(code, 2)
            result = json.loads(out.getvalue())
            self.assertEqual(result["status"], "INVALID")
            self.assertIs(result["hardware_output"], False)
            self.assertIs(result["authorizes_motion"], False)

    def test_idle_hiccup_not_erased_by_an_observed_active_clock(self):
        m = self.m
        c = m.capture(m.Case(m.DEV[0], 0, "steady"), "fixed")
        tickloop = m.d.tickloop

        def idle(rows, start, seconds, clock):
            clock.blocks = [(start, start + 13_400_000)]
            tickloop(rows, start, seconds, clock)

        with TemporaryDirectory() as tmp, patch.object(m.d, "tickloop", idle):
            path = m.archive(c, Path(tmp))
            row = m.inspect(path, virtual=True)
            self.assertEqual(row["timeline"]["status"], "OBSERVED")
            self.assertEqual(row["status"], "RECHECK")
            self.assertIn("s6_clock", row["reasons"])
            self.assertEqual(row["idle_skipped"], 1)
            self.assertIs(row["authorizes_motion"], False)

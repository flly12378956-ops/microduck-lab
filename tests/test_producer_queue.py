"""Counterfactual host queue. No device calls or real-time sleeps."""
import os
import unittest

import numpy as np

from tools import producer_queue as q


class BufferCases(unittest.TestCase):
    def test_no_future_branch_and_exact_deadline(self):
        self.assertTrue(np.array_equal(q.r.table(6)[:626], q.r.table(12)[:626]))
        self.assertFalse(np.array_equal(q.r.table(6)[626], q.r.table(12)[626]))
        for n in (6, 12):
            buf = q.Buffer(2)
            buf.event(623 * q.T, "prepare")
            self.assertEqual(sorted(buf.pending), [623, 624, 625])
            buf.event(624 * q.T, "prepare")
            self.assertNotIn(626, buf.pending)
            buf.event(624 * q.T, "choice", n)
            self.assertNotIn(626, buf.pending)
            buf.event(625 * q.T, "prepare")
            self.assertEqual(buf.pending[626][1], n)
            self.assertLessEqual(buf.depth, 3)
        late = q.Buffer(2)
        late.event(624 * q.T + 1, "choice", 6)
        self.assertEqual(late.stop[1], "late_choice")
        undecided = q.Buffer(2)
        undecided.event(625 * q.T, "prepare")
        self.assertEqual(undecided.stop[1], "no_choice")

    def test_no_repeat_no_future_clock_no_early_release(self):
        for bad in (True, -1, 3, 1.0):
            with self.assertRaises(ValueError):
                q.Buffer(bad)
        for stamp, kind, arg in ((True, "prepare", None), (3, "guard", 4),
                                 (1.0, "prepare", None), (1, "choice", True)):
            with self.assertRaises(ValueError):
                q.Buffer(1).event(stamp, kind, arg)
        b = q.Buffer(1)
        b.event(1, "guard", 0)
        b.event(2, "prepare")
        with self.assertRaises(ValueError):
            b.event(1, "prepare")
        with self.assertRaises(ValueError):
            b.event(q.PHASES[0] - 1, "consume")
        b.event(q.PHASES[0], "consume")
        self.assertEqual(b.tx[0], q.PHASES[0])
        with self.assertRaises(ValueError):
            b.event(q.PHASES[1], "consume")
        self.assertEqual(b.tx[0], q.PHASES[0])

    def test_bounded_release_guard_continuity_and_branch_visibility(self):
        base = [(0, "guard", 0), (1, "prepare", None)]
        for event, reason in [
            ((2_500_001, "consume", None), "missing_guard_or_late_release"),
            ((1_000, "guard", 500), "invalid_guard"),
            ((q.T + 1, "guard", 1), "invalid_guard"),
        ]:
            b = q.run(2, base + [event])
            self.assertEqual(b.stop[1], reason)
            self.assertFalse(b.pending)
        early = q.run(2, base + [(2_500_000, "consume", None)])
        self.assertEqual(early.tx[0], 2_500_000)
        revised = q.run(2, [(540 * q.T, "choice", 12), (541 * q.T, "choice", 6)])
        self.assertIsNotNone(revised.stop)
        for lead in (0, 1, 2):
            self.assertEqual(
                q.schedule(q.synthetic(q.PHASES[1], None, False), lead, False).tx.tolist(),
                (q.r.GRID + q.PHASES[1]).tolist(),
            )

    def test_stop_wins_ties_and_never_resumes(self):
        p = q.PHASES[1]
        events = [(0, "guard", 0), (1, "prepare", None), (p, "consume", None),
                  (p, "stop", "operator_stop"), (q.T, "guard", q.T),
                  (q.T + 1, "prepare", None), (q.T + p, "consume", None)]
        b = q.run(2, events)
        self.assertEqual(b.stop, (p, "operator_stop"))
        self.assertFalse(b.pending)
        self.assertTrue((b.tx == -1).all())

    def test_heartbeat_checked_before_using_queue(self):
        p = q.PHASES[1]
        b = q.run(2, [(0, "guard", 0), (1, "prepare", None)] + [
            (k * q.T + p, "consume", None) for k in (0, 1, 2)
        ])
        self.assertEqual(b.tx[:3].tolist(), [p, q.T + p, -1])
        self.assertEqual(b.stop[1], "stale_guard")
        missing = q.run(2, [(0, "guard", 0), (p, "consume", None),
                            (p + 1, "prepare", None)])
        self.assertEqual(missing.stop[1], "unprepared")
        self.assertTrue((missing.tx == -1).all())

    def test_disjoint_producer_and_shared_stall(self):
        p = q.PHASES[1]
        for lead in (0, 1, 2):
            events = q.synthetic(p, 196, False)
            b = q.run(lead, events + [(540 * q.T, "choice", 6)], diagnostic=True)
            self.assertEqual(np.flatnonzero(b.tx < 0).tolist(), [196, 197][lead:])
            self.assertLessEqual(b.depth, lead + 1)
            self.assertLessEqual(b.age, lead * q.T + p)
            self.assertIsNone(b.stop)
            c = q.run(lead, q.synthetic(p, 196, True) + [(540 * q.T, "choice", 12)],
                      diagnostic=True)
            self.assertEqual(np.flatnonzero(c.tx < 0).tolist(), [196, 197])

    def test_fork_delivery_and_non_integral_phase(self):
        for p in q.PHASES:
            for lead in (0, 1, 2):
                events = q.synthetic(p, 626, False) + [(540 * q.T, "choice", 6)]
                b = q.run(lead, events, diagnostic=True)
                at = q.r.arrival(b.tx, q.wire(3))
                change = q.r.transition(6, at, 28_000)
                self.assertEqual(change["missed_fork"], lead == 0)
                shift = 20 if not lead else 0
                extra = 0.5 if p > 2_000_000 else 0
                self.assertEqual(change["first_tick_ms"], 6265 + shift + extra)

    def test_seed_lock_and_no_pass_for_rescued_gap(self):
        self.assertFalse(set(q.SEEDS) & set(q.r.SEEDS))
        self.assertEqual(q.r.j.digest(q.wire(q.SEEDS[0])),
                         "ad0a81d93e38780828e2f73e0caa0584d900b5da2b9ec984188f4686f2bc73ce")
        matrix, times = q.design("sparse", None)
        candidates = [v for v in matrix if v["arm"] == "ahead2"]
        self.assertEqual(len(candidates), 22)
        for row in candidates:
            self.assertEqual(row["ideal"], row["sha"])
            self.assertTrue(row["recheck"])
            self.assertTrue((times[row["sha"]] >= 0).all())
        for row in matrix:
            if row["arm"] == "shared":
                self.assertEqual(row["base"], row["sha"])

    def test_recorded_guard_latch_and_no_blind_coverage(self):
        rows = []
        for k in [0, 1, 2, 4]:
            due = k * q.T
            wake = due + (14_600_000 if k == 2 else 50_000)
            ready = None if k == 2 else wake + 10_000
            checked = wake if k == 2 else due + q.PHASES[1]
            rows.append(q.r.host.row_for("gate2", k, due, wake, ready, checked))
        fault = dict(slot=4, reason="sequence_gap")
        for lead in (0, 1, 2):
            independent = q.run(lead, q.recorded(rows, fault, False))
            shared = q.run(lead, q.recorded(rows, fault, True))
            self.assertEqual(np.flatnonzero(independent.tx >= 0).tolist(),
                             [0, 1, 2] if lead else [0, 1])
            self.assertEqual(np.flatnonzero(shared.tx >= 0).tolist(), [0, 1])
            self.assertEqual(independent.stop[1], "stale_guard" if lead else "unprepared")
            self.assertEqual(shared.stop[1], "expired_wake")

    def test_aggregate_counts_independent_failures(self):
        matrix = [dict(phase_ns=2_000_000, link=3, arm="ahead1", ideal="ideal",
                       sha="lead", base="base", recheck=True, stop=None)]
        rows = [dict(n=n, terrain=terrain, timing_sha=key, physical=failed,
                     missed_fork=False, delivery=[]) for key, failed in (
                         ("base", ["twist"]), ("ideal", []), ("lead", [])
                     ) for n in (6, 12) for terrain in q.r.j.TERRAINS]
        result = q.summarize(matrix, rows)
        stats = next(iter(result["comparisons"].values()))
        self.assertEqual(stats["recovered"], 6)
        self.assertEqual(stats["recheck"], 6)
        self.assertEqual(result["status"], "RECHECK")
        self.assertFalse(result["hardware_output"] or result["authorizes_motion"])

    @unittest.skipUnless(os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "native integration")
    def test_motion_identical_to_reference_and_latch_is_not_a_stop(self):
        at = q.r.arrival(q.r.GRID + q.PHASES[1], q.wire(3))
        item = (6, "level", at)
        row = q.simulate(item)
        motion = row.pop("motion_after_mm")
        self.assertEqual(q.r.protocol.pack(row), q.r.protocol.pack(q.r.simulate(item)))
        self.assertGreater(motion["540"], 0)
        at[197:] = -1
        held = q.simulate(item)
        self.assertIn("missing", held["delivery"])
        self.assertIn("missed_fork", held["delivery"])
        self.assertTrue(held["physical"])
        self.assertFalse(held["hardware_output"] or held["authorizes_motion"])

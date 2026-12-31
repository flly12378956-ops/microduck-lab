"""Checks for causal output-rate comparisons. Native parity is opt-in."""
import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if not all(find_spec(x) for x in ("numpy", "mujoco")):
    raise unittest.SkipTest("install lab dependencies")

import numpy as np

from sim import plant
from tools import stride_jitter as old, stride_host as host
from tools import stride_rate as m


class RateTests(unittest.TestCase):
    def test_frozen_timing(self):
        self.assertEqual(
            m.clocks_sha("validation"),
            "61323e9f64b5803098d2fca5d52941c3229ad3a2acc4b2ddeb293ee709d787d9",
        )
        self.assertEqual(
            m.clocks_sha("validation", extended=True),
            "8f713fbcd1d220674cfcecc8aa986897af04a4364579d4239409e153100c8df4",
        )
        prior = {
            old.digest(host.times(*x))
            for group in host.SETS for x in host.cases(group)
        }
        dev = {old.digest(m.clocks(x, "hold")[1]) for x in m.cases("development")}
        extra = {old.digest(m.clocks(x, "hold")[1]) for x in m.cases("validation")}
        self.assertEqual(len(extra), 52)
        self.assertTrue(extra.isdisjoint(prior | dev))

    def test_split(self):
        for x in m.cases("development"):
            tx, rx = m.clocks(x, "hold")
            dtx, drx = m.clocks(x, "direct")
            ltx, lrx = m.clocks(x, "local")
            np.testing.assert_array_equal(ltx, tx)
            np.testing.assert_array_equal(tx, dtx[::2])
            np.testing.assert_array_equal(rx, lrx[::2])
            np.testing.assert_array_equal(rx, drx[::2])
            np.testing.assert_array_equal(rx + 5, lrx[1::2])
            self.assertGreaterEqual(min(np.diff(drx)), 1)
            self.assertGreaterEqual(min(np.diff(lrx)), 1)
            if x[0] != "mixed":
                np.testing.assert_array_equal(rx, old.arrivals(*x))
            else:
                a, b = m.clocks(("random", 1, x[2]), "direct")
                np.testing.assert_array_equal(b - a - 1, drx - dtx)

    def test_host_gate_keeps_remaining_delay(self):
        for x in m.cases("development"):
            if x[0] != "mixed":
                continue
            ready, at = m.clocks(x, "hold")
            for mode in m.FLOORS:
                send, apply = m.clocks(x, mode)
                np.testing.assert_array_equal(send, np.maximum(ready, old.TICKS + m.FLOORS[mode]))
                np.testing.assert_array_equal(at - ready, apply - send)
                self.assertLessEqual(max(apply - old.TICKS), 6)
                np.testing.assert_array_equal(m.events(6, mode), host.table("s43", 6))
        self.assertEqual(m.release_ms("gate2", 10, 10), 12)
        self.assertEqual(m.release_ms("gate1", 10, 12), 12)
        for t in (True, 9, 13, 10.0):
            with self.assertRaises(ValueError):
                m.release_ms("gate1", 10, t)
        with self.assertRaises(ValueError):
            m.clocks(("random", 2, old.SEEDS[0]), "gate2")

    def test_pairs_and_failures(self):
        self.assertEqual(len(m.inputs("controls")), 54)
        self.assertEqual(len(m.inputs("validation")), 1080)
        rows = [
            dict(item=[mode, 6, ["mixed", 2, m.SEEDS[0]], "level"],
                 errors=["slip"] if mode == "local" else [])
            for mode in m.MODES + tuple(m.FLOORS)
        ]
        stats = m.summarize(rows)["errors_per_mode"]["6 steps, mixed, +/-2 ms"]
        self.assertEqual(stats["local_lost"], 1)
        self.assertEqual(stats["local_recovered"], 0)
        with self.assertRaises(ValueError):
            m.summarize(rows[:-1])
        with self.assertRaises(ValueError):
            m.summarize(rows + rows[:1])

    def test_bad_input(self):
        for mode, case in [
            ("fixed", ("zero", 0, 0)), ("direct", ("random", True, old.SEEDS[0])),
            ("hold", ("mixed", 1, m.SEEDS[0])), ("local", ("slow", 1, 80)),
        ]:
            with self.assertRaises(ValueError):
                m.clocks(case, mode)
        with self.assertRaises(ValueError):
            m.cases("other")

    def test_index_reconstruction(self):
        for x in m.cases("development"):
            for mode in m.MODES:
                at = m.clocks(x, mode)[1]
                order, offset = m.map_slots(at, mode)
                self.assertEqual(order.shape, (28000,))
                self.assertEqual(order.dtype, np.int32)
                reconstructed = order + np.repeat(offset, 10)
                expected = np.searchsorted(2 * at, np.arange(28000), side="right")
                np.testing.assert_array_equal(reconstructed[40:], expected[40:])
                self.assertTrue((reconstructed[:40] == 0).all())
                self.assertLessEqual(max(order), 2)
        grid = np.arange(2800) * 5
        for bad in [grid[:-1], grid + 7, grid - 1, grid * 1.0, np.zeros_like(grid)]:
            with self.assertRaises(ValueError):
                m.map_slots(bad, "direct")

    def test_midpoint(self):
        for n in (12, 6):
            original = host.table("s43", n)
            mid = m.events(n, "local")
            np.testing.assert_array_equal(mid[1::2], original)
            np.testing.assert_array_equal(mid[:4], np.repeat(original[:2], 2, axis=0))
            np.testing.assert_array_equal(mid, m.events(n, "direct"))
            q = np.rint(original / plant.TICK)
            np.testing.assert_array_equal(
                mid[4::2], np.rint((q[1:-1] + q[2:]) / 2) * plant.TICK
            )
            self.assertFalse(mid.flags.writeable)

    def test_actual_forks_and_limits(self):
        for mode in m.MODES:
            for n in (12, 6):
                at = m.clocks(("standard", 2, 0), mode)[1]
                faults, result = m.check_actions(n, mode, len(at), at, 14000)
                self.assertEqual(faults, [])
                self.assertLessEqual(result["diff10"], 8)
                self.assertLessEqual(result["acc10"], 3)
                if n == 6:
                    self.assertEqual(result["output_slot_ms"], 6300)
                    self.assertEqual(
                        result["output_applied_ms"], at[630 if mode == "hold" else 1260]
                    )
                else:
                    self.assertIsNone(result["output_applied_ms"])
                if mode != "hold":
                    self.assertLessEqual(result["diff5"], 4)
                    self.assertLessEqual(result["late_duplicates"], 1)
        at = m.clocks(("zero", 0, 0), "direct")[1]
        errors, _ = m.check_actions(6, "direct", 1261, at, 6301)
        self.assertIn("output_transition", errors)
        self.assertIn("late_target", errors)


@unittest.skipUnless(os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "opt-in native")
class NativeTests(unittest.TestCase):
    def test_old_metrics(self):
        x = ("random", 2, old.SEEDS[0])
        for n in (6, 12):
            item = ("hold", n, x, "strip")
            row = m.simulate(item)
            prior = host.simulate(("s43", n, x, "strip"))
            self.assertEqual(row["metrics"], prior["metrics"])
            self.assertEqual(row["errors"], prior["errors"])
            forged = dict(row, errors=["fabricated"])
            with self.assertRaises(ValueError):
                m.check(item, forged)

    def test_rebased_windows_match_duplicated_baseline(self):
        case = ("random", 2, old.SEEDS[1])
        job = old.jobs()[50]
        sig = old.stream.signals(job)
        at = m.clocks(case, "direct")[1]

        def policy():
            return old.dispatch.Queue(host.Player("s43", 6), sig.channel)

        expected = m.engine.rollout(
            job.run, policy(), sig.even, sig.odd, job.variant, arrivals=at[::2]
        )
        doubled = np.repeat(host.table("s43", 6), 2, axis=0)
        with (
            patch.object(m, "midpoint", lambda k, prev, goal: goal.copy()),
            patch.object(m, "events", return_value=doubled),
        ):
            actual = m.integrate(job, policy(), sig, "direct", at)
        np.testing.assert_array_equal(actual.sim.qpos, expected.sim.qpos)
        np.testing.assert_array_equal(actual.sim.loads, expected.sim.loads)
        self.assertEqual(actual.audit["filled"], expected.audit["filled"])

    def test_constant_per_pair_delay(self):
        x = ("standard", 2, 0)
        a, b = [m.simulate((mode, 6, x, "strip")) for mode in ("local", "direct")]
        self.assertEqual(a["metrics"], b["metrics"])
        self.assertEqual(a["timing"], [])
        self.assertEqual(a["output_applied_ms"], b["output_applied_ms"])
        self.assertFalse(a["authorizes_motion"])
        self.assertFalse(a["hardware_output"])
        self.assertEqual(a["physical"], ["twist"])


if __name__ == "__main__":
    unittest.main()

"""Receipt-only classification and matched replays on simulated inputs."""

from importlib.util import find_spec
import unittest

from sim import stride_probeclock as gate


class ProbeTests(unittest.TestCase):
    def test_translation_and_uniform_rate(self):
        for gap in (9, 10, 11):
            for start in (0, -1000, 213):
                x = gate.ProbeClock()
                for k in range(-100, 0):
                    x.observe(k, start + gap * k)
                self.assertEqual(x.lock(), ("anchored", None))
                with self.assertRaises(ValueError):
                    x.observe(0, start)
                with self.assertRaises(ValueError):
                    x.lock()

    def test_single_interval_change_anywhere(self):
        for p in range(-99, 0):
            x = gate.ProbeClock()
            for k in range(-100, 0):
                x.observe(k, 10 * k + int(k >= p))
            self.assertEqual(x.lock(), ("shaped", max(-98, p)))

    def test_reject_short_duplicate_skipped_reordered_or_noninteger(self):
        for bad in (
            (-98, 10), (-100, 10), (-99, -5), (-99, 0),
            (-99, 10.0), (-99, True), (-99.0, 10),
        ):
            x = gate.ProbeClock()
            x.observe(-100, 0)
            with self.assertRaises(ValueError):
                x.observe(*bad)
            with self.assertRaises(ValueError):
                x.lock()
        x = gate.ProbeClock()
        for k in range(-100, -1):
            x.observe(k, 10 * k)
        with self.assertRaises(ValueError):
            x.lock()
        with self.assertRaises(ValueError):
            x.observe(-1, -10)


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class ProbeFixtureTests(unittest.TestCase):
    def setUp(self):
        from tools import distance_probeclock as p

        self.p = p

    def test_only_observed_gaps_choose_the_schedule(self):
        p = self.p
        for family in (*p.f.FAMILIES, p.CROSS):
            for j in p.jobs(family):
                raw = p.prelude(j)
                self.assertEqual(len(raw), 100)
                self.assertLessEqual(raw[-1], -p.f.clock.LEAD)
                selected, first = p.decision(raw)
                gaps = [b - a for a, b in zip(raw, raw[1:])]
                equal = len(set(gaps)) == 1
                self.assertEqual(selected, "anchored" if equal else "shaped")
                self.assertEqual(first is None, equal)
                self.assertEqual(p.decision(tuple(t + 7000 for t in raw)), (selected, first))
                if family in ("demo", "local", "power"):
                    self.assertTrue(equal)
        with self.assertRaises(ValueError):
            p.jobs("unknown")

    def test_crossed_experiment_keeps_motion_independent(self):
        p = self.p
        jobs = p.jobs(p.CROSS)
        self.assertEqual(len(jobs), 72)
        self.assertEqual(len({p.t.stream.identity(j) for j in jobs}), 72)
        for i in range(0, len(jobs), 12):
            for j in range(3):
                items = jobs[i + j : i + 12 : 3]
                self.assertTrue(all(x.run.case == items[0].run.case for x in items))
                self.assertEqual([x.condition for x in items], list(p.STATES))
                pres = [p.prelude(x) for x in items]
                sig = [p.decision(z)[0] for z in pres]
                self.assertEqual(sig, ["anchored", "anchored", "shaped", "shaped"])
                self.assertEqual(pres[0], pres[1])
                self.assertEqual(pres[2], pres[3])
                now = [p.f.delays(x) for x in items]
                self.assertEqual(now[0], now[2])
                self.assertEqual(now[1], now[3])
                self.assertNotEqual(now[0], now[1])
                self.assertEqual(len({z[0] for z in now}), 1)


if __name__ == "__main__":
    unittest.main()

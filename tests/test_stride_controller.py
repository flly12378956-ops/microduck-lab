"""Offline sensor-only command selection under delayed acknowledgements."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("sim.stride_controller"), "missing causal policy"
        )
        from sim import stride_controller as c
        import numpy as np

        self.c = c
        self.np = np
        self.z = np.zeros(3)
        self.data = np.zeros((3, 2800, 3))

    def build(self, name="s1", ref=None):
        np = self.np
        guide = self.c.library(
            self.data if ref is None else ref, window=4, ridge=0.3, quadratic=0.6
        )
        return self.c.Guard(name, guide, np.zeros(3), 0.1)

    def run_samples(self, b, start, end, gen=None):
        y = []
        for k in range(start, end):
            reading = self.z if gen is None else self.np.asarray(gen(k))
            y.append(b.tick(k, reading, self.np.full(10, 77)))
            b.observe_half(k, self.z)
        return y

    def test_faults_on_missing_swapped_and_corrupt_samples(self):
        g = self.build()
        with self.assertRaises(ValueError):
            g.observe_half(0, self.z)
        g.tick(0, self.z, None)
        for i in [0, 1, 100]:
            with self.assertRaises(ValueError):
                g.tick(i, self.z, None)
        with self.assertRaises(ValueError):
            g.observe_half(0, 0.0)
        with self.assertRaises(ValueError):
            g.observe_half(0, [1, self.np.inf, 2])
        g.observe_half(0, self.z)
        with self.assertRaises(ValueError):
            g.observe_half(0, self.z)
        for b, s in [([0.0, 0.0], 0.1), ([0, 0, self.np.nan], 0.1), ([0] * 3, -1.0)]:
            with self.assertRaises(ValueError):
                self.c.Guard("s1", g.fitted, b, s)

    def test_early_refusal_is_not_a_four_step_pass(self):
        p = self.build()
        self.run_samples(p, 0, 50, lambda i: [0.4] * 3)
        self.assertIsNone(p.status()["trigger_ms"])
        t = self.run_samples(p, 50, 70)
        self.assertEqual(p.status()["trigger_ms"], 500)
        self.assertEqual(p.status()["planned_steps"], 0)
        self.assertEqual(p.status()["fork_ms"], 520)
        self.np.testing.assert_array_equal(t[2:], self.np.tile(t[1], (18, 1)))

    def test_prior_80_gate_excludes_current_and_does_not_undo_alarms(self):
        p = self.build()

        def reading(i):
            if 350 <= i < 355:
                return [1.3, 0.0, 0.0]
            return self.z

        self.run_samples(p, 0, 433, reading)
        self.assertEqual(p.status()["trigger_ms"], 3540)
        self.assertEqual(p.status()["planned_steps"], 2)
        self.run_samples(p, 433, 540)
        self.assertEqual(p.status()["trigger_ms"], 3540)
        y = self.build()
        self.run_samples(y, 0, 433)
        y.tick(433, [2.0, 0.0, 0.0], None)
        self.assertIsNone(y.status()["trigger_ms"])

    def test_no_data_after_time_can_change_an_emitted_command(self):
        a, b = self.build("e3"), self.build("e3")
        x = self.run_samples(a, 0, 700)
        y = self.run_samples(
            b, 0, 700, lambda i: [2.0, 0.0, 0.0] if i >= 570 else self.z
        )
        self.np.testing.assert_array_equal(x[:626], y[:626])
        self.assertEqual(b.status()["trigger_ms"], 5740)
        self.assertEqual(b.status()["fork_ms"], 6260)
        self.assertEqual(b.status()["planned_steps"], 6)
        self.assertIsNone(a.status()["trigger_ms"])
        self.assertTrue(self.np.any(self.np.asarray(x) != self.np.asarray(y)))

    def test_unhandled_alarms_stay_failed(self):
        for name, start in (("s1", 550), ("e3", 898)):
            p = self.build(name)
            self.run_samples(
                p, 0, start + 10, lambda i: [1.3, 0.0, 0.0] if i >= start else self.z
            )
            self.assertTrue(p.status()["too_late"])
            self.assertFalse(p.status()["switched"])

    def test_exact_threshold_is_not_a_streak_and_history_matters(self):
        g = self.build()
        self.run_samples(g, 0, 320)
        self.run_samples(g, 320, 325, lambda k: [1.2, 0.0, 0.0])
        self.assertIsNone(g.status()["trigger_ms"])
        self.run_samples(g, 325, 330, lambda k: [1.2 + 1e-6, 0.0, 0.0])
        self.assertEqual(g.status()["trigger_ms"], 3290)

    def test_prior_veto_uses_only_the_observed_prefix(self):
        p, q = self.build(), self.build()
        for guard in (p, q):
            self.run_samples(guard, 0, 350)
            # An independent nominal trace can disagree while predictions
            # remain under the streak limit. Preserve the original raw alarm.
            guard.advisory = 3000
            self.run_samples(guard, 350, 433, lambda k: [0.48, 0.0, 0.0])
        p.tick(433, self.z, None)
        q.tick(433, [99.0, 0.0, 0.0], None)
        self.assertEqual(p.status()["trigger_ms"], 4330)
        self.assertTrue(p.status()["used_veto"])
        self.assertEqual(p.status(), q.status())


if __name__ == "__main__":
    unittest.main()

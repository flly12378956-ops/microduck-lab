"""Check that the conservative option only adds a stop to the matched guard."""

from importlib.util import find_spec
import json
import unittest

AVAILABLE = all(find_spec(n) is not None for n in ("numpy", "mujoco"))
if AVAILABLE:
    import numpy as np
    from sim import plant
    from tools import gyro_veto as guard


@unittest.skipUnless(AVAILABLE, "optional numpy and mujoco required")
class VetoTest(unittest.TestCase):
    def setUp(self):
        self.model = plant.model()
        self.library = np.zeros((2, plant.SAMPLES, 3))
        self.library[1, 10:, 0] = 1.8

    def simulate(self, change):
        p = guard.Veto(self.model, self.library, np.zeros(3), 0.0)
        out = []
        for i in range(546):
            a = self.library[1, i].copy()
            if i >= change:
                a[0] += 0.8
            out.append(p.tick(i, a, None))
        return p, np.array(out)

    def test_unclear_early_or_late(self):
        for t, deadline, plan in ((350, 4330, 2), (437, 5210, 3)):
            p, out = self.simulate(t)
            s = p.status()
            self.assertTrue(s["used_veto"])
            self.assertEqual(s["trigger_ms"], deadline)
            self.assertEqual(s["planned_steps"], plan)
            prefix = 435 if plan == 2 else 523
            np.testing.assert_array_equal(out[:prefix], p.extra.first.walk[:prefix])
            ref = p.extra.first.short if plan == 2 else p.extra.third
            np.testing.assert_array_equal(out, ref[: len(out)])

    def test_stable_matching_may_continue(self):
        p, out = self.simulate(600)
        self.assertEqual(p.status()["baseline_first_ms"], 140)
        self.assertFalse(p.status()["used_veto"])
        self.assertEqual(p.status()["planned_steps"], 4)
        np.testing.assert_array_equal(out, p.extra.first.walk[: len(out)])

    def test_independent_alarm_kept(self):
        p = guard.Veto(self.model, self.library, np.zeros(3), 0.2)
        for i in range(420):
            v = self.library[1, i].copy()
            if i >= 415:
                v[1] = 1.21
            p.tick(i, v, None)
        self.assertEqual(p.status()["trigger_ms"], 4190)
        self.assertFalse(p.status()["used_veto"])
        self.assertEqual(p.status()["planned_steps"], 2)

    def test_excess_limit_and_bad_inputs(self):
        x = np.ones((80, 3)) * 0.5
        self.assertAlmostEqual(guard.unexplained(x, 9.0), 0.3)
        self.assertAlmostEqual(guard.unexplained(x, 0.0), 0.5)
        with self.assertRaises(ValueError):
            guard.unexplained(x[:40], 0.0)
        with self.assertRaises(ValueError):
            guard.unexplained(x, np.nan)
        with self.assertRaises(ValueError):
            guard.unexplained(x, -0.2)

    def test_conditions_are_new(self):
        def key(rows):
            return {
                json.dumps(
                    {
                        k: v
                        for k, v in r.items()
                        if k not in ("seed", "group", "bias", "drift", "noise_dps")
                    },
                    sort_keys=True,
                )
                for r in rows
            }

        a = guard.final_cases()
        self.assertEqual(len(a), 72)
        self.assertEqual(len(key(a)), 72)
        self.assertTrue(key(a).isdisjoint(key(guard.gm.cases())))
        self.assertTrue(key(a).isdisjoint(key(guard.gm.frozen.holdout())))
        self.assertTrue(key(a).isdisjoint(key(guard.late.new_cases())))

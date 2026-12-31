"""Regression tests for M27. No drivers, simulated data only."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Caution(unittest.TestCase):
    def test_old_branches_and_missed_window_all_ticks(self):
        from sim import stride_caution as c, stride_focus as v, stride_plans as p

        for tick in range(1400):
            count, target = c.choice(tick)
            a, w = v.choice(tick)
            if 1110 <= tick <= 1124:
                self.assertEqual(a, 12)
                self.assertIsNone(w)
                self.assertIs(target, c.damped())
                self.assertEqual(count, 12)
                self.assertGreaterEqual(p.first(target, v.full())[1], 10 * tick + 20)
            else:
                self.assertEqual(count, a)
                self.assertIs(target, w)
        for k in (-1, True, 1122.0, 1400):
            with self.assertRaises(ValueError):
                c.choice(k)

    def test_damping_respects_integer_limits_and_returns(self):
        from sim import stride_caution as c, stride_focus as v, stride_plans as p, plant
        import numpy as np

        w = c.damped()
        self.assertFalse(w.flags.writeable)
        self.assertEqual(p.first(w, v.full()), (11260, 11260))
        self.assertIs(p.check(w), w)
        np.testing.assert_array_equal(w[-1], v.full()[-1])
        before = np.rint(v.full() / plant.TICK)
        now = np.rint(w / plant.TICK)
        self.assertGreater(np.count_nonzero(before != now), 400)
        self.assertLess(
            np.linalg.norm(now[1160:] - before[-1]),
            0.54 * np.linalg.norm(before[1160:] - before[-1]),
        )

    def test_joint_screen_is_finite_and_does_not_read_truth(self):
        from sim import stride_caution as c
        import inspect

        self.assertEqual(
            tuple(inspect.signature(c.side).parameters), ("estimated", "error")
        )
        self.assertTrue(c.side((8, 0.81), 0.215))
        self.assertTrue(c.side((42, -0.76), 0.175))
        self.assertFalse(c.side((0, 0.74), 0.00))
        self.assertFalse(c.side((42, 0.7), 0.25))
        self.assertTrue(c.forward(38, 0.62))
        self.assertFalse(c.forward(38, -0.62))
        self.assertFalse(c.forward(-38, -0.62))
        for value in (True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                c.forward(value, 0.2)
            with self.assertRaises(ValueError):
                c.side((3, value), 0.1)
            with self.assertRaises(ValueError):
                c.side((3, 0.7), value)
        with self.assertRaises(ValueError):
            c.side((0, 0.8), -0.1)

    def test_old_alarms_preserved(self):
        from sim import stride_caution as c, stride_focus as v

        u = object.__new__(c.M27)
        u.estimated = (40, 0.8)
        u.longitudinal = 0.69
        u.audit = [dict(at=250, dps=0.2, source="support")]
        for cause in ("support_fit", "longitudinal_fit", "opening", "history"):
            with patch.object(v.M26, "_gates", return_value=cause):
                self.assertEqual(u._gates(250), cause)
                self.assertEqual(u._gates(433), cause)
        with patch.object(v.M26, "_gates", return_value=None):
            self.assertEqual(u._gates(250), "lateral_envelope")
            self.assertEqual(u._gates(433), "forward_envelope")
            self.assertIsNone(u._gates(434))
            u.audit = []
            with self.assertRaises(ValueError):
                u._gates(250)

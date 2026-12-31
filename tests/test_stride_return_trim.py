"""M33 must never consume a future gyro sample or rewrite a frozen prefix."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class ReturnTrim(unittest.TestCase):
    def test_decision_on_released_support_only(self):
        from sim import stride_return_trim as c

        for mass, residual, expected in [
            (1.0, 0.21, True),
            (-1.0, 0.24, False),
            (0.0, 0.24, False),
            (15.0, 0.20, False),
            (20.0, 0.25, True),
            (20.0, 0.0, False),
        ]:
            self.assertIs(c.precaution(mass, residual), expected)
        for a, b in [
            (None, 0),
            (False, 0.2),
            ("1", 0.2),
            (10, -1),
            (1, float("nan")),
            (float("inf"), 0),
            (1, True),
        ]:
            with self.assertRaises(ValueError):
                c.precaution(a, b)

    def test_support_cannot_override_earlier_protection(self):
        from unittest.mock import patch
        from sim import stride_return_trim as c, stride_route_check as alt

        v = object.__new__(c.M33)
        v.estimated = (31.0, 0.0)
        v.seen = 501
        v.audit = [dict(source="support", at=250, dps=0.21)]
        with patch.object(alt.M32, "_gates", return_value="history"):
            self.assertEqual(v._gates(251), "history")
        with patch.object(alt.M32, "_gates", return_value=None):
            self.assertIsNone(v._gates(250))
            self.assertIsNone(v._gates(252))
            self.assertEqual(v._gates(251), c.REASON)
            v.seen = 497
            with self.assertRaises(ValueError):
                v._gates(251)
            v.seen = 501
            v.audit = []
            with self.assertRaises(ValueError):
                v._gates(251)

    def test_all_deadlines_and_whole_tick_edits(self):
        import numpy as np
        from sim import (
            stride_return_trim as c,
            stride_pitch_hold as parent,
            stride_plans as plan,
            plant,
        )

        done = set()
        for k in range(1400):
            p, old = parent.choice(k)
            n, y = c.choice(k)
            self.assertEqual(p, n)
            self.assertIs(y, c.choice(k)[1])
            if n not in (4, 6):
                self.assertIs(y, old)
                continue
            if n in done:
                continue
            done.add(n)
            a = np.zeros_like(y)
            if n == 4:
                a[572:605, 5] = -1
            else:
                a[649:651, 3] = 1
            np.testing.assert_array_equal(y, old + a * plant.TICK)
            self.assertFalse(y.flags.writeable)
            self.assertIs(plan.check(y), y)
            self.assertEqual(
                plan.first(old, parent.full()), plan.first(y, parent.full())
            )
            self.assertEqual(
                plan.first(y, old), (5720, 5720) if n == 4 else (6490, 6490)
            )
        self.assertEqual(done, {4, 6})
        self.assertEqual(c.choice(251)[0], 2)
        for k in (-1, False, None, 3.5, 1400):
            with self.assertRaises(ValueError):
                c.choice(k)

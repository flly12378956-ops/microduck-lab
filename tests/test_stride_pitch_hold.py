"""Frozen longer relief profile. Tests use simulation indices, never servo IDs."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(n) for n in ("numpy", "mujoco")), "lab dependencies")
class LongPitch(unittest.TestCase):
    def test_prefix_steps_and_braking(self):
        import numpy as np
        from sim import (
            stride_pitch_window as window,
            stride_pitch_hold as long,
            stride_plans as p,
            plant,
            stride_takeoff as base,
        )

        a, b = window.full(), long.full()
        self.assertEqual(
            p.digest(b),
            "2e9c9557eaf95ac44d0a0f8663fe39a5dfd32bc20e2e9ec2573e94943d13c65b",
        )
        self.assertEqual(p.first(b, a), (4570, 4570))
        self.assertFalse(b.flags.writeable)
        delta = np.rint((b - base.full()) / plant.TICK)
        self.assertEqual((delta.min(), delta.max()), (0, 8))
        self.assertEqual(np.flatnonzero(delta.any(0)).tolist(), [2, 7])
        np.testing.assert_array_equal(delta[:, 2], delta[:, 7])
        np.testing.assert_array_equal(delta[497:1084, 2], 8)
        self.assertTrue(np.array_equal(b[1190:], a[1190:]))
        unique = set()
        for k in range(1400):
            n, x = window.choice(k)
            m, y = long.choice(k)
            self.assertEqual(n, m)
            if x is None:
                self.assertIsNone(y)
                continue
            if n == 0:
                self.assertIs(y, x)
            if id(x) not in unique:
                self.assertEqual(p.first(x, a), p.first(y, b))
                np.testing.assert_array_equal(x[:457], y[:457])
                self.assertFalse(y.flags.writeable)
                self.assertIs(p.check(y), y)
                self.assertIs(long.choice(k)[1], y)
                unique.add(id(x))
        self.assertEqual(len(unique), 12)
        for k in (-1, False, None, 3.5, 1400):
            with self.assertRaises(ValueError):
                long.choice(k)

    def test_calibration_keeps_its_own_bank(self):
        import numpy as np
        from tools import pitch_fit, hold_fit, pitch_trial

        ids = np.arange(1, 3)
        x = np.zeros((2, 2800, 3))
        self.assertNotEqual(
            hold_fit.signature("basic", ids, x), pitch_fit.signature("basic", ids, x)
        )
        with self.assertRaises(ValueError):
            hold_fit.sample(pitch_trial.panel("blind")[0].run)
        with self.assertRaises(ValueError):
            hold_fit.signature("broad", ids[::-1], x)
        with self.assertRaises(ValueError):
            hold_fit.signature("basic", ids, x[:1])
        self.assertEqual(hold_fit.manifest("basic", 2)["plan"], "m31")

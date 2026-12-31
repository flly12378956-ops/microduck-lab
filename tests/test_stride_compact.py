"""New motion must use the original scorer and a fixed ordered target stream."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Fixed(unittest.TestCase):
    def test_sparse_edit_and_immutability(self):
        import numpy as np
        from sim import stride_compact as fixed, plant, stride_plans

        a, b = fixed.table("j4"), fixed.table("j5")
        expected = np.zeros_like(a)
        expected[514:517, 5] = [-1, -2, -1]
        expected[907:912, 0] = [-1, -1, 0, 1, 1]
        np.testing.assert_allclose((b - a) / plant.TICK, expected, rtol=0, atol=1e-10)
        self.assertIs(stride_plans.check(b), b)
        self.assertFalse(b.flags.writeable)
        with self.assertRaises(ValueError):
            fixed.table("auto")

    def test_frozen_panels_share_cases(self):
        from tools import effort_challenge as t

        self.assertEqual(len(t.inputs("forward")), 162)
        self.assertEqual(len(t.inputs("repeat")), 324)
        self.assertEqual(len(t.inputs("reserve")), 378)
        jobs = t.inputs("new")
        self.assertEqual(len(jobs), 216)
        self.assertEqual(t.reserve.signature(jobs), t.FINGERPRINT)
        for a, b in zip(jobs[::2], jobs[1::2], strict=True):
            self.assertEqual(a.run.case, b.run.case)
            self.assertNotEqual(a.run.drive, b.run.drive)
            self.assertEqual(a.jitter, b.jitter)
        self.assertRaises(ValueError, t.inputs, "unknown")

    def test_are_not_live_actions(self):
        from tools import effort_challenge as t

        self.assertFalse(t.manifest("new", "direct", 3)["authorizes_motion"])
        self.assertFalse(t.manifest("new", "direct", 3)["protective_return"])
        self.assertFalse(t.manifest("new", "direct", 3)["uses_gyro"])
        self.assertRaises(ValueError, t.manifest, "new", "ideal", 3)

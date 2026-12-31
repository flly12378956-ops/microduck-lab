"""The existing finite returns stop accepting new requests at 10.43 s."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(p) for p in ("numpy", "mujoco")), "lab environment")
class ReturnWindows(unittest.TestCase):
    def test_deadlines_not_all_steps_can_be_recalled(self):
        from sim import floor_return as f

        slots = list(f.windows())
        self.assertEqual(
            [n for a, b, n, _ in slots], [0, 0, 2, 2, 3, 4, 6, 8, 10, 11, 12]
        )
        self.assertEqual(
            [b for a, b, n, _ in slots],
            [500, 2500, 3740, 4330, 4930, 5650, 6240, 7550, 8860, 10430, 13990],
        )
        self.assertEqual(
            [k for a, b, n, _ in slots for k in range(a, b + 1, 10)],
            list(range(0, 14000, 10)),
        )
        self.assertEqual(slots[-1][0], 10440)

    def test_forward_budget_includes_rotation_and_data_age(self):
        from sim import floor_return as f
        import numpy as np

        q = np.zeros((1400, 7))
        q[:, 3] = 1
        q[100:, 0] = 0.030
        q[150:, 3] = np.cos(np.pi / 8)
        q[150:, 6] = np.sin(np.pi / 8)
        v = f.sweep(q, 1000, 1000)
        expected = 260 / np.sqrt(2)
        self.assertAlmostEqual(v["advance_mm"], 30 + expected - 160)
        self.assertAlmostEqual(v["lateral_mm"], expected)
        self.assertAlmostEqual(v["after_alert_mm"], 0)
        q[22, 0] = np.nan
        with self.assertRaises(ValueError):
            f.sweep(q, 1000, 1000)

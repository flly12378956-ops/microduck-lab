"""Causal checks for the offline continuous-distance experiment."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class HeadingTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import stride_heading

        self.h = stride_heading
        self.np = np

    def test_decision_deadline_and_causality(self):
        h = self.h
        a, b = h.Heading(84), h.Heading(84)
        for j in range(1512):
            for c in (a, b):
                self.assertIsNone(c.push(j * 5, [0, 0, 0.721], 5 * j + 10))
        first = a.push(7560, [0, 0, 0.721], 7570)
        self.assertEqual(first, b.push(7560, [0, 0, 0.721], 7567))
        self.assertEqual((first.tick, first.gain), (757, 2))
        self.assertAlmostEqual(first.yaw, 1513 * 0.005 * 0.721, 10)
        for j in range(1513, 1775):
            u = a.push(j * 5, [0, 0, 2.1], 5 * j + 9)
            v = b.push(j * 5, [0, 0, -2.1], 5 * j + 10)
            if j < 1774:
                self.assertEqual((u, v), (None, None))
        self.assertEqual((u.tick, u.gain, v.gain), (888, 3, 1))

    def test_missing_late_or_reordered_sample_invalidates_the_run(self):
        h = self.h
        for stamp, reading, ready in [
            (10, [0] * 3, 11),
            (0, [0] * 3, 10),
            (5, [float("nan")] * 3, 7),
            (5, [0] * 3, 4),
            (5, [0] * 3, 16),
            (5, [0, 0], 10),
            (5, [0] * 3, 6),
            (5, [True] * 3, 10),
            (5, [0] * 3, 12.0),
        ]:
            q = h.Heading(84)
            q.push(0, [0, 0, 0], 6)
            with self.assertRaises(ValueError):
                q.push(stamp, reading, ready)
            with self.assertRaises(ValueError):
                q.push(5, [0, 0, 0], 11)

    def test_regressor_uses_shape_instead_of_absolute_bias(self):
        h, np = self.h, self.np
        rng = np.random.default_rng(38510437)
        obs = rng.normal(0, 0.4, (3, 4, 262, 3))
        prev = np.zeros((3, 4), int)
        gains = rng.integers(1, 4, (3, 4))
        z = h.features(obs, prev, gains)
        self.assertEqual(z.shape, (3, 4, 794))
        np.testing.assert_allclose(
            z, h.features(obs + [2.5, 0.03, -0.8], prev, gains), atol=1e-13
        )
        m = h.fit(obs, gains)
        np.testing.assert_allclose(
            m.predict(obs[0, 0], 0, gains[0, 0]),
            m.predict(obs[0, 0] + [0.1, 0, 2.0], 0, gains[0, 0]),
            atol=1e-13,
        )
        with self.assertRaises(ValueError):
            h.fit(obs, gains * 0)
        with self.assertRaises(ValueError):
            h.fit(obs[:1] + np.nan, gains[:1])

    def test_corrected_window_rejects_injected_bias_after_first_period(self):
        h, np = self.h, self.np
        m = h.fit(np.zeros((2, 3, 262, 3)), np.ones((2, 3), int))
        a = h.Heading(12, m)
        for j in range(1513):
            first = a.push(5 * j, [0, 0, 0.728], 5 * j + 10)
        for j in range(1513, 1775):
            second = a.push(5 * j, [0, 0, 2], 5 * j + 10)
        self.assertAlmostEqual(second.yaw, first.yaw, 12)
        self.assertEqual(second.bias, (0, 0, 2))
        for j in range(1775, 2800):
            self.assertIsNone(a.push(5 * j, [0, 0, 2], 5 * j + 10))
        self.assertEqual(len(a.actions), 2)
        for n in (-1, 0, 11, 15, 13, 86, 84.0, True):
            with self.assertRaises(ValueError):
                h.Heading(n)

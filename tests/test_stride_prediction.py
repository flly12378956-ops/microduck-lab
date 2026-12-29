"""Offline sensor histories. No physical interfaces."""

import importlib.util
import unittest

READY = importlib.util.find_spec("numpy") is not None


@unittest.skipUnless(READY, "install numpy for offline tests")
class PredictionTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        self.assertIsNotNone(
            importlib.util.find_spec("sim.innovation"),
            "past-only stride predictor unavailable",
        )
        from sim import innovation

        self.mod = innovation

    def test_manual_prediction_and_causality(self):
        np = self.np
        # t=1 axis 0 uses weights: cov(x,y) = 6, var(x)+2*lambda^2 = 4.
        a = np.zeros((2, 6, 3))
        a[:, 0, 0] = (-1, 1)
        a[:, 1, 0] = (-2, 4)
        mean, w = self.mod.fit(a, window=3, ridge=1.0)
        pred = self.mod.Innovation(mean, w)
        y0 = pred.step(0, [2.0, 0.0, 0.0])
        y1 = pred.step(1, [900.0, 0.0, 0.0])
        np.testing.assert_array_equal(y0, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(y1, [4.0, 0.0, 0.0], atol=1e-10)
        other = self.mod.Innovation(mean, w)
        other.step(0, [2.0, 0.0, 0.0])
        np.testing.assert_array_equal(other.step(1, [-400.0, 0.0, 0.0]), y1)
        with self.assertRaises(ValueError):
            other.step(1, [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            other.step(2, [np.nan, 0.0, 0.0])

    def test_suffix_never_changes_prefix(self):
        np = self.np
        c = np.random.default_rng(85).normal(size=(8, 20, 3))
        a = self.mod.fit(c, window=4, ridge=0.36)
        c[:, 13:] *= 500.0
        b = self.mod.fit(c, window=4, ridge=0.36)
        for p, q in zip(a, b):
            np.testing.assert_allclose(p[:13], q[:13], rtol=1e-11, atol=1e-11)
        pred = self.mod.Innovation(*a)
        for i in range(20):
            pred.step(i, [0.1, 0.0, 0.0])
        with self.assertRaises(ValueError):
            pred.step(20, [0.0, 0.0, 0.0])

    def test_no_surprise_padding_or_rank(self):
        np = self.np
        c = np.zeros((3, 7, 3))
        for a, b in ((0, 0.32), (3, -1.0), (2, np.nan), (True, 0.33)):
            with self.assertRaises(ValueError):
                self.mod.fit(c, window=a, ridge=b)
        with self.assertRaises(ValueError):
            self.mod.fit(c[:1], window=2, ridge=0.36)
        with self.assertRaises(ValueError):
            self.mod.Innovation(np.zeros((2, 3)), np.zeros((2, 5, 3)))

    def test_preload_hold_gate(self):
        np = self.np
        v = self.mod.match_excess
        bank = np.ones((5, 80, 3))
        bank[2] *= -1
        self.assertAlmostEqual(v(-np.ones((80, 3)), bank, 0.28), 0)
        # Static estimate capped at 0.40 dps. Score is per-axis excess RMS.
        self.assertAlmostEqual(v(np.full((80, 3), 1.5), bank, 0.8), 0.3)
        for x in [np.zeros((79, 3)), np.full((80, 3), np.nan)]:
            with self.assertRaises(ValueError):
                v(x, bank, 0.2)


if __name__ == "__main__":
    unittest.main()

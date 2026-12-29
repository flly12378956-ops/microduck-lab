"""Causality, linear cross-check and a solver failure that still returned finite numbers."""

from importlib.util import find_spec
from unittest.mock import patch
import unittest


@unittest.skipUnless(find_spec("numpy") is not None, "install numpy")
class SensorRegression(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("sim.phase_kernel"), "nonlinear phase estimator missing"
        )
        import numpy as np
        from sim import phase_kernel as pk

        self.np = np
        self.pk = pk
        self.x = np.random.default_rng(211951).normal(size=(16, 28, 3))

    def test_equivalent_to_separate_linear_fit(self):
        from sim.innovation import fit, Innovation

        np = self.np
        m = Innovation(*fit(self.x, window=7, ridge=0.31))
        k = self.pk.train(self.x, window=7, ridge=0.31, quadratic=0).observer()
        for t, v in enumerate(self.x[3]):
            a = m.step(t, v)
            b = k.step(t, v)
            if t % 2 == 0:
                np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
            else:
                self.assertIsNone(b)

    def test_every_prediction_ignores_current_and_future(self):
        np = self.np
        bank = self.pk.train(self.x, window=5, ridge=0.27, quadratic=0.25)
        p, q = bank.observer(), bank.observer()
        for i in range(22):
            v = self.x[5, i]
            a = p.step(i, v)
            b = q.step(i, v + (1.0 if i >= 20 else 0.0))
            if i % 2 == 0 and i <= 20:
                np.testing.assert_array_equal(a, b)
        self.assertGreater(
            np.linalg.norm(p.step(22, [0.0] * 3) - q.step(22, [0.0] * 3)), 0.001
        )
        with self.assertRaises(ValueError):
            q.step(22, [0.0] * 3)
        with self.assertRaises(ValueError):
            q.step(23, [np.inf, 0.0, 0.0])

    def test_finite_but_wrong_solve_rejected(self):
        import numpy as np

        with patch.object(
            np.linalg, "solve", side_effect=lambda x, y: np.zeros_like(y)
        ):
            with self.assertRaisesRegex(RuntimeError, "residual"):
                self.pk.train(self.x, window=4, ridge=0.38, quadratic=0.25)

    def test_invalid_calibrations(self):
        for p in (
            (1, 0.0, 0.0),
            (6, 0.1, -0.1),
            (6, 1.0, self.np.nan),
            (True, 0.2, 0.0),
        ):
            with self.assertRaises(ValueError):
                self.pk.train(self.x, window=p[0], ridge=p[1], quadratic=p[2])
        with self.assertRaises(ValueError):
            self.pk.train(self.x[:, :-1], window=6, ridge=0.3, quadratic=0.7)
        with self.assertRaises(ValueError):
            self.pk.train(self.x, window=6, ridge=0.3, quadratic=0.7, device="fp16")


if __name__ == "__main__":
    unittest.main()

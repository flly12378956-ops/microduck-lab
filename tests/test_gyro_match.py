"""Logic checks with synthetic gyro traces only. No hardware or stored data."""

from importlib.util import find_spec
import json
import unittest

AVAILABLE = all(find_spec(name) is not None for name in ("mujoco", "numpy"))
if AVAILABLE:
    import numpy as np
    from sim import plant
    from tools import gyro_match as trial


@unittest.skipUnless(AVAILABLE, "optional numpy and mujoco required")
class GyroMatch(unittest.TestCase):
    def test_protocol(self):
        rows = trial.cases()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(trial.library_conditions()), 153)
        self.assertEqual(len({json.dumps(x, sort_keys=True) for x in rows}), 48)
        for i in range(0, len(rows), 3):
            block = rows[i : i + 3]
            self.assertEqual({r["terrain"] for r in block}, {"level", "pulse", "strip"})
            self.assertEqual(len({r["seed"] for r in block}), 1)
        self.assertTrue(
            {r["seed"] for r in rows}.isdisjoint(
                {r["seed"] for r in trial.frozen.holdout()}
            )
        )

    def test_observe_after_prediction_not_before(self):
        bank = np.zeros((2, plant.SAMPLES, 3))
        bank[1] = 4
        c = trial.CausalMatcher(bank)
        with self.assertRaises(ValueError):
            c.observe(np.ones(3))
        np.testing.assert_array_equal(c.expected(), [0, 0, 0])
        with self.assertRaises(ValueError):
            c.expected()
        c.observe(np.ones(3) * 4)
        self.assertGreater(c.expected().min(), 3.99)

    def test_no_future_and_weights_lock(self):
        models = np.zeros((2, plant.SAMPLES, 3))
        models[1] = 2
        other = models.copy()
        other[:, trial.LOCK + 1 :] = 200
        a, b = trial.CausalMatcher(models), trial.CausalMatcher(other)
        for i in range(trial.LOCK + 1):
            np.testing.assert_array_equal(a.expected(), b.expected())
            a.observe(np.ones(3))
            b.observe(np.ones(3))
        weights = a.weights.copy()
        for _ in range(100):
            a.expected()
            a.observe(np.zeros(3))
        np.testing.assert_array_equal(weights, a.weights)

    def test_threshold_dwell_and_deadlines(self):
        bank = np.zeros((2, plant.SAMPLES, 3))
        for k, expected in ((433, 2), (434, 3), (521, 3), (522, 4)):
            p = trial.GyroGuard(plant.model(), bank, np.zeros(3), True)
            for i in range(k):
                p.tick(i, [1.2 if i < k - 4 else 1.21, 0, 0], None)
            self.assertIsNone(p.status()["trigger_ms"])
            p.tick(k, [1.21, 0, 0], None)
            self.assertEqual(p.status()["trigger_ms"], k * 10)
            self.assertEqual(p.status()["planned_steps"], expected)

    def test_development_noise_matches_fixed_seed(self):
        row = trial.frozen.holdout()[0]
        estimated, trace = trial.signals(row)
        np.testing.assert_array_equal(estimated, np.zeros(3))
        expected = np.random.default_rng(row["seed"]).normal(
            0, row["noise_dps"], (plant.SAMPLES, 3)
        )
        np.testing.assert_array_equal(trace, expected)
        row = trial.cases()[0]
        same = dict(row, drift=[0.5, 0, 0])
        est1, tr1 = trial.signals(row)
        est2, tr2 = trial.signals(same)
        np.testing.assert_array_equal(est1, est2)
        self.assertFalse(np.array_equal(tr1, tr2))

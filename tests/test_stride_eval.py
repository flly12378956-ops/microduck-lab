"""Offline evaluator wiring. Long integration checks are run separately."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch
from types import SimpleNamespace


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class EvalTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.stride_eval"), "missing stride evaluator")
        from sim import stride_eval

        self.ev = stride_eval

    def test_half_tick_sensor_only_and_limits_counted(self):
        import numpy as np

        half = np.full((1400, 3), [0.1, 0.2, 0.3])
        sample = []
        sen = SimpleNamespace(sensordata=np.array([np.pi, 0.0, -np.pi, 100.0]))

        def limit(m, d, g, k):
            self.assertIs(d, sen)
            return k in (10, 11, 33)

        cb = self.ev.Telemetry(
            SimpleNamespace(force_limit=limit), half, lambda i, v: sample.append((i, v))
        )
        for k in range(40):
            if k == 22:
                sen.sensordata[0] = 0.0
            self.assertEqual(cb(None, sen, None), k in (10, 11, 33))
        self.assertEqual(cb.first_sat_ms, 5.0)
        self.assertEqual(cb.saturated, 3)
        self.assertEqual([k for k, y in sample], [0, 1])
        np.testing.assert_allclose(sample[0][1], [180.1, 0.2, -179.7])
        np.testing.assert_allclose(sample[1][1], [0.1, 0.2, -179.7])

    def test_strict_inputs_and_restoring_engine(self):
        import numpy as np
        from sim import plant
        from sim.stride_cases import inputs

        with self.assertRaises(ValueError):
            self.ev.Telemetry(None, np.zeros((1399, 3)), None)
        r = next(inputs("past"))
        prev = (plant.model, plant.measure, plant.force_limit)
        with patch.object(plant, "run", side_effect=RuntimeError("interrupt test")):
            with self.assertRaisesRegex(RuntimeError, "interrupt test"):
                self.ev.rollout(
                    r, None, np.zeros((1400, 3)), np.zeros((1400, 3)), "legacy"
                )
        self.assertEqual(prev, (plant.model, plant.measure, plant.force_limit))

    def test_unknown_bank_never_run(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "shaped.npy"
            f.write_bytes(b"abc")
            with self.assertRaises(ValueError):
                self.ev.h_bank(f)

    def test_supply_is_a_stress_not_control_hint(self):
        import numpy as np
        from sim.stride_cases import inputs

        e = self.ev
        trace = np.zeros((1400, 3))
        even = np.zeros((1400, 3))
        h = np.ones_like(even)
        run = next(inputs("supply"))
        from sim import plant

        def inspect(**p):
            self.assertEqual(set(p), {"feedback", "gyro_trace", "delay_ms", "terrain"})
            self.assertIs(p["gyro_trace"], trace)
            self.assertIs(p["feedback"], even)
            raise RuntimeError("interface verified")

        with patch.object(plant, "run", side_effect=inspect):
            with self.assertRaisesRegex(RuntimeError, "interface verified"):
                e.rollout(run, even, trace, h, "legacy")


if __name__ == "__main__":
    unittest.main()

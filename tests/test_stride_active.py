"""Fixed M18 count changes and the unmodified gyro-only decision path."""

from importlib.util import find_spec
import inspect
import unittest
from unittest.mock import patch

FROZEN = {
    2: "df460073fc04be6263d57f4661357a12fcccf543db3f57153aa3f5b92bbf7d28",
    3: "09c73f3597214a721b66db7d32b5e9aab4f18c3030a7612664f6fb936f259589",
    6: "c5f67d87cdef4cb6058a92bfd4279a749c08d3a8c837caf1371b4a35cc4be509",
    8: "acd98847603c255635b7ece853e1fd44c608e0298e59884018321b11f349cb5d",
    10: "b4680f60959e62c58b76a8372ea370b74260575afd33de14710cd917c6fe3052",
    11: "2bbb9f131c984878d344ebce31dd452187eb6f7df53e6e12028520ed2b040898",
    12: "18798fbce711636e222e5ec3a4ab055e4fce8b95f4383bd26ea7f87983fe61b2",
}


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class ActiveRelief(unittest.TestCase):
    def test_offsets_are_integer_and_limited_to_the_declared_paths(self):
        import numpy as np
        from sim import plant, stride_routes as routes, stride_plans as plans

        for n, stamp in FROZEN.items():
            old = routes.plan("m17b", n)
            w = routes.plan("m18", n)
            self.assertFalse(w.flags.writeable)
            self.assertEqual(plans.digest(w), stamp)
            self.assertEqual(plans.first(w, old), (3630, 3630))
            d = (w - old) / plant.TICK
            np.testing.assert_allclose(d, np.rint(d), rtol=0, atol=1e-12)
            self.assertLessEqual(np.max(abs(d)), 1.0 + 1e-12)
            np.testing.assert_allclose(d[513:519, 3], int(n == 3), atol=1e-12)
            self.assertEqual(round(d[679, 5]), int(n == 6))
            self.assertEqual(round(d[684, 6]), -int(n == 6))
            self.assertEqual(round(d[976, 5]), -int(n >= 11))
            self.assertEqual(round(d[1072, 7]), -int(n == 12))
            self.assertEqual(round(d[1078, 7]), -int(n == 12))

    def test_preserves_source_and_calibration_identity(self):
        from tools import stream_trial as trial

        old = trial.manifest("m17b", ["frames"], 1, 1, mixed_drive=True)
        new = trial.manifest("m18", ["frames"], 1, 1, mixed_drive=True)
        self.assertEqual(old["input_sha"], new["input_sha"])
        self.assertEqual(new["reference"], FROZEN[12])
        self.assertNotEqual(old["reference"], new["reference"])
        self.assertNotIn("sim/stride_active.py", old["sources"])
        self.assertIn("sim/stride_active.py", new["sources"])
        self.assertIn("sim/stride_margin.py", new["sources"])
        for name in ("primary", "secondary"):
            self.assertNotEqual(old[name], new[name])
            self.assertEqual(len(new[name]), 64)
        self.assertFalse(new["hardware_output"] or new["authorizes_motion"])

    def test_same_guard_selects_six_step_return_after_delivered_evidence(self):
        import numpy as np
        from sim import stride_dispatch as dispatch, stride_stream as stream
        from sim import stride_controller as ctrl, stride_assist as assist
        from sim import stride_local as local, stride_margin, stride_active
        from sim import stride_routes as routes
        from tools import stream_trial as trial

        self.assertIs(stride_active.M18.ingest, stride_margin.M17B.ingest)
        self.assertIs(stride_active.M18.decide, stride_margin.M17B.decide)
        self.assertEqual(
            tuple(inspect.signature(stride_active.M18).parameters),
            ("fit", "stats", "second", "assessor", "prior", "forward", "prefix"),
        )
        x = np.zeros((2, 2800, 3))
        fit = ctrl.library(x, window=3)
        assessor = assist.fit(x[:, : assist.N], np.zeros((2, 2)))
        prior = local.templates(x)
        forward = local.fit_forward(x[:, : local.FORWARD_N], np.zeros(2))
        stats = stream.Stationary((0, 0, 0), 0.0, 0.0, 1)
        with (
            patch.object(trial, "learn", return_value=(fit, fit.fitted, None)),
            patch.object(trial, "assessor", return_value=assessor),
            patch.object(trial, "local_prior", return_value=(prior, forward)),
        ):
            guard = trial.controller("m18", "primary", "secondary", stats)
        self.assertIsInstance(guard, stride_active.M18)
        transport = dispatch.Queue(guard, stream.Channel(receive_ms=5))
        observed = []
        for k in range(1400):
            gyro = (3, 0, 0) if 530 <= k <= 534 else (0, 0, 0)
            observed.append(transport.tick(k, gyro, None))
            transport.observe_half(k, (0, 0, 0))
            if k == 534:
                self.assertIsNone(transport.status()["trigger_ms"])
        transport.finish()
        state = transport.status()
        self.assertEqual(state["evidence_ms"], 5340)
        self.assertEqual(state["trigger_ms"], 5350)
        self.assertEqual(state["fork_ms"], 6260)
        self.assertEqual(state["planned_steps"], 6)
        np.testing.assert_array_equal(observed, routes.plan("m18", 6))


if __name__ == "__main__":
    unittest.main()

"""Alert-driven, offline opening return. Both torque scales use one policy."""

from importlib.util import find_spec
import inspect
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class EarlyReturn(unittest.TestCase):
    def test_all_command_prefixes_and_both_sides_of_window(self):
        import numpy as np
        from sim import plant, stride_opening as opening
        from sim import stride_routes as routes, stride_plans as plans

        ref = routes.plan("m18", 12)
        old = routes.plan("m18", 2)
        early = opening.early_return()
        self.assertFalse(early.flags.writeable)
        self.assertEqual(
            plans.digest(early),
            "595bf1f5b74170260411a2efeae50253af80cb2bcc595f7cd5711e7c94163ee3",
        )
        expected = old.copy()
        expected[376:381, 2] += plant.TICK * np.array([1, 2, 3, 2, 1])
        np.testing.assert_array_equal(early, expected)
        self.assertEqual(plans.first(early, ref), (3760, 3760))
        for k in range(1400):
            n, w = opening.choice(k)
            baseline, normal = routes.choose("m18", k)
            self.assertEqual(n, baseline)
            if 251 <= k <= 374:
                self.assertEqual(n, 2)
                self.assertIs(w, early)
                self.assertLessEqual(10 * k + 20, 3760)
            else:
                self.assertIs(w, normal)
        for k in (-1, True, 1400):
            with self.assertRaises(ValueError):
                opening.choice(k)

    def test_same_calibration_distinct_source(self):
        from tools import stream_trial as trial

        self.assertEqual(trial.profile("m19"), "m18")
        for paired in (False, True):
            old = trial.manifest("m18", ["frames"], 1, 1, mixed_drive=paired)
            new = trial.manifest("m19", ["frames"], 1, 1, mixed_drive=paired)
            for key in ("reference", "input_sha", "primary", "secondary", "expected"):
                self.assertEqual(old[key], new[key])
            self.assertEqual(
                set(new["sources"]) - set(old["sources"]), {"sim/stride_opening.py"}
            )
            self.assertFalse(new["hardware_output"] or new["authorizes_motion"])

    def test_one_packet_delay_decides_early_or_regular_return(self):
        import numpy as np
        from sim import stride_dispatch as dispatch, stride_stream as stream
        from sim import stride_controller as ctrl, stride_assist as assist
        from sim import stride_local as local, stride_active, stride_opening as opening
        from tools import stream_trial as trial

        self.assertIs(opening.M19.ingest, stride_active.M18.ingest)
        self.assertIs(opening.M19.decide, stride_active.M18.decide)
        self.assertEqual(tuple(inspect.signature(opening.choice).parameters), ("sample",))
        x = np.zeros((2, 2800, 3))
        fit = ctrl.library(x, window=3)
        assessor = assist.fit(x[:, : assist.N], np.zeros((2, 2)))
        prior = local.templates(x)
        forward = local.fit_forward(x[:, : local.FORWARD_N], np.zeros(2))
        stats = stream.Stationary((0, 0, 0), 0.0, 0.0, 1)
        for lag, alert, fork in ((0, 3740, 3760), (5, 3750, 4350)):
            with (
                patch.object(trial, "learn", return_value=(fit, fit.fitted, None)),
                patch.object(trial, "assessor", return_value=assessor),
                patch.object(trial, "local_prior", return_value=(prior, forward)),
            ):
                guard = trial.controller("m19", "primary", "secondary", stats)
            self.assertIsInstance(guard, opening.M19)
            queue = dispatch.Queue(guard, stream.Channel(receive_ms=lag))
            commands = []
            for k in range(1400):
                gyro = (3, 0, 0) if 370 <= k <= 374 else (0, 0, 0)
                commands.append(queue.tick(k, gyro, None))
                queue.observe_half(k, (0, 0, 0))
                if k * 10 < alert:
                    self.assertIsNone(queue.status()["trigger_ms"])
            queue.finish()
            state = queue.status()
            self.assertEqual(state["evidence_ms"], 3740)
            self.assertEqual(state["trigger_ms"], alert)
            self.assertEqual(state["planned_steps"], 2)
            self.assertEqual(state["fork_ms"], fork)
            self.assertEqual(state["tick_fork_ms"], fork)
            np.testing.assert_array_equal(commands, opening.choice(alert // 10)[1])


if __name__ == "__main__":
    unittest.main()

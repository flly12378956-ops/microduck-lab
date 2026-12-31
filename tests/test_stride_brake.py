"""M20 is an R2 offline return. Same decisions, one earlier four-landing ending."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class FourLandingReturn(unittest.TestCase):
    def test_boundaries_and_all_prefixes(self):
        from sim import stride_opening as old, stride_brake as new
        from sim import stride_routes as routes, stride_plans as plans
        import numpy as np

        full = routes.plan("m18", 12)
        four = new.early_four()
        self.assertFalse(four.flags.writeable)
        self.assertEqual(
            plans.digest(four),
            "5da83ada73af8aa0e5678b5b5e4409e3fea2d3a25ec7be10a07fc28f3ef6e28a",
        )
        np.testing.assert_array_equal(four[:567], full[:567])
        self.assertEqual(plans.first(four, full), (5670, 5670))
        for k in range(1400):
            a, w = old.choice(k)
            b, u = new.choice(k)
            if 494 <= k <= 565:
                self.assertEqual((a, b), (6, 4))
                self.assertIs(u, four)
                self.assertLessEqual(10 * k + 20, 5670)
            else:
                self.assertEqual(a, b)
                self.assertIs(u, w)
        for k in (-1, True, 1400, 500.0, None):
            with self.assertRaises(ValueError):
                new.choice(k)

    def test_same_inputs_and_independent_code_stamp(self):
        from tools import stream_trial as t
        from sim import stride_opening as old, stride_brake as new

        for method in ("ingest", "decide", "_gates"):
            self.assertIs(getattr(old.M19, method), getattr(new.M20, method))
        self.assertEqual(t.profile("m20"), "m18")
        oldh, newh = (
            t.manifest(p, ["fresh"], 1, 1, mixed_drive=True) for p in ("m19", "m20")
        )
        for key in ("reference", "input_sha", "primary", "secondary", "expected"):
            self.assertEqual(oldh[key], newh[key])
        self.assertEqual(
            set(newh["sources"]) - set(oldh["sources"]), {"sim/stride_brake.py"}
        )
        self.assertFalse(newh["hardware_output"] or newh["authorizes_motion"])

    def test_only_packet_availability_chooses_the_return(self):
        import numpy as np
        from sim import stride_controller as ctrl, stride_assist as assist
        from sim import stride_dispatch as dispatch, stride_local as local
        from sim import stride_stream as stream, stride_brake as brake
        from tools import stream_trial as t

        x = np.zeros((2, 2800, 3))
        fit = ctrl.library(x, window=3)
        assessor = assist.fit(x[:, : assist.N], np.zeros((2, 2)))
        prior = local.templates(x)
        forward = local.fit_forward(x[:, : local.FORWARD_N], np.zeros(2))
        stats = stream.Stationary((0, 0, 0), 0.0, 0.0, 1)
        for event, lag, alert, n in [
            (493, 0, 493, 3),
            (493, 5, 494, 4),
            (540, 0, 540, 4),
            (565, 0, 565, 4),
            (565, 5, 566, 6),
        ]:
            with (
                patch.object(t, "learn", return_value=(fit, fit.fitted, None)),
                patch.object(t, "assessor", return_value=assessor),
                patch.object(t, "local_prior", return_value=(prior, forward)),
            ):
                guard = t.controller("m20", "primary", "secondary", stats)
            self.assertIsInstance(guard, brake.M20)
            q = dispatch.Queue(guard, stream.Channel(receive_ms=lag))
            output = []
            for k in range(1400):
                reading = (3, 0, 0) if event - 4 <= k <= event else (0, 0, 0)
                output.append(q.tick(k, reading, None))
                q.observe_half(k, (0, 0, 0))
                if k < alert:
                    self.assertIsNone(q.status()["trigger_ms"])
            q.finish()
            sw = q.status()
            self.assertEqual(
                (sw["evidence_ms"], sw["trigger_ms"], sw["planned_steps"]),
                (event * 10, alert * 10, n),
            )
            np.testing.assert_array_equal(output, brake.choice(alert)[1])


if __name__ == "__main__":
    unittest.main()

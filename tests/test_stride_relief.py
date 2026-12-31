"""M21. The fitted prediction and the executed reference are deliberately separate."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class Relief(unittest.TestCase):
    def test_calibration_and_motion_are_separate(self):
        from tools import stream_trial as trial
        from sim import stride_plans as p, stride_brake, stride_relief as r
        import numpy as np

        old = trial.manifest("m20", ["frames"], 1, 1)
        for name in ("m20f", "m21", "m21f"):
            a = trial.manifest(name, ["frames"], 1, 1)
            self.assertEqual(trial.profile(name), "m18")
            for key in ("input_sha", "primary", "secondary", "expected"):
                self.assertEqual(a[key], old[key])
            self.assertEqual(a["reference"] == old["reference"], name == "m20f")
            self.assertEqual(a["reference"], p.digest(trial.reference(name)))
            self.assertEqual("sim/stride_fusion.py" in a["sources"], name.endswith("f"))
            self.assertEqual(
                "sim/stride_relief.py" in a["sources"], name.startswith("m21")
            )
            self.assertFalse(a["hardware_output"] or a["authorizes_motion"])
        y = trial.reference("m21")
        self.assertIs(y, r.motion(12))
        self.assertFalse(y.flags.writeable)
        w = trial.reference("m20")
        np.testing.assert_array_equal(y[:574], w[:574])
        np.testing.assert_array_equal(y[592:], w[592:])
        self.assertEqual(p.first(y, w), (5740, 5740))
        self.assertIs(r.M21.ingest, stride_brake.M20.ingest)
        self.assertIs(r.M21._combine, stride_brake.M20._combine)
        for n in (True, 6.0, 0, 5, 7, 9, 4):
            with self.assertRaises(ValueError):
                r.motion(n)

    def test_all_returns_keep_their_notice_and_request(self):
        from sim import stride_brake as b, stride_relief as r, stride_plans as p
        from tools import stream_trial as t

        for k in range(1400):
            n, w = b.choice(k)
            m, y = r.choice(k)
            self.assertEqual(n, m)
            if n < 6 or w is None:
                self.assertIs(y, w)
            if y is not None:
                fork, sent = p.first(y, t.reference("m21"))
                self.assertEqual((fork, sent), p.first(w, t.reference("m20")))
                self.assertGreaterEqual(fork, k * 10 + 20)

    def test_correct_motion_comparison_for_no_alert(self):
        from sim import stride_relief as r, stride_score as score
        from tools import stream_trial as t
        import numpy as np
        from unittest.mock import patch

        # Use a real projected reference with mock physical summaries.
        ref = r.motion(12)

        def observe(plan):
            class Trial:
                audit = {"landing_exact_mm": [21.0] * 12, "slip_exact_mm": 1.0}

                class sim:
                    controls = ref
                    stop_time = None

            class Control:
                def status(self):
                    return dict(planned_steps=12, trigger_ms=None)

            with (
                patch.object(score, "motion", return_value=dict(duration_reasons=[])),
                patch.object(t, "timing", return_value=([], None, None)),
            ):
                return t.measure(Trial(), Control(), np.zeros(1400), True, plan)[0]

        self.assertIsNone(observe("m21")["first_changed_goal_ms"])
        self.assertEqual(observe("m18")["first_changed_goal_ms"], 5740)

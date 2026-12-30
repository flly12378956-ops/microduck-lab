"""Opt-in accelerated simulator must agree with the original Python model."""

from importlib.util import find_spec
import os
import sys
import shutil
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("mujoco", "numpy")), "install lab dependencies"
)
class FastTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.stride_fast"))
        from sim import stride_fast as f

        self.f = f

    def test_timing_does_not_interpolate_or_apply_future_targets(self):
        import numpy as np

        for d in (0, 1, 5, 8, 18, 100):
            actual = self.f.schedule(d)
            ref = np.maximum(0, (np.arange(28000) - 2 * d) // 20 + 1)
            np.testing.assert_array_equal(actual, ref)
        a = 10 * np.arange(1400) + 3
        a[1] = 17
        v = self.f.schedule(3, a)
        np.testing.assert_array_equal(v[:46], np.repeat([0, 1, 2], [6, 28, 12]))
        for ix, bad in [(10, 99), (10, 113), (9, 1000)]:
            z = a.copy()
            z[ix] = bad
            with self.assertRaises(ValueError):
                self.f.schedule(3, z)
        for bad in (a[:-1], a.astype(float), None):
            with self.assertRaises(ValueError):
                self.f.schedule(-1 if bad is None else 2, bad)

    def test_finite_gyro_and_source(self):
        import numpy as np

        f = self.f
        x = np.zeros((1400, 3))
        for a in (x[:1399], x.T, np.full_like(x, np.inf)):
            with self.assertRaises(ValueError):
                f.check_trace(a)
        from sim import stride_cases as cases

        for key in ("pulse_mu", "mu", "pulse_shift_ms", "terrain"):
            with self.assertRaises(ValueError):
                f.options(
                    cases.Run(
                        "a",
                        1,
                        {
                            **dict(terrain="pulse", delay_ms=4),
                            key: {"terrain": "hidden", "pulse_shift_ms": 1.5}.get(
                                key, float("nan")
                            ),
                        },
                    )
                )

    @unittest.skipUnless(
        sys.platform.startswith("linux")
        and shutil.which("cc")
        and os.environ.get("MICRODUCK_NATIVE_PARITY") == "1",
        "opt in with MICRODUCK_NATIVE_PARITY=1 on Linux",
    )
    def test_all_arrays_match_including_force_derating(self):
        from sim import stride_cases as cases, stride_eval, stride_score, stride_plans
        from sim.drive_margin import DriveMargin
        import numpy as np
        from dataclasses import replace

        f = self.f
        profiles = [
            ("past", 0, "e3", "r2"),
            ("past", 1, "s1", "r2"),
            ("past", 2, "e3", "r2"),
            ("past", 689, "e3", "r2"),
            ("past", 710, "s1", "legacy"),
            ("supply", 15, "e3", "r2_high"),
            ("outside", 25, "s1", "r2_low"),
        ]
        for suite, index, plan, version in profiles:
            run = list(cases.inputs(suite))[index]
            if suite == "supply":
                run = replace(run, drive=DriveMargin(0.82, 0.91, 3100, 5500))
            _, _, x, z = cases.noise(run)

            def ctl():
                return stride_score.Fixed(stride_plans.reference(plan))

            orig = stride_eval.rollout(run, ctl(), x, z, version)
            fast = f.rollout(run, ctl(), x, z, version)
            for key in ("qpos", "controls", "loads", "tilt", "com", "gyro", "torque"):
                np.testing.assert_array_equal(
                    getattr(orig.sim, key), getattr(fast.sim, key), err_msg=key
                )
            for key in ("warnings", "saturated", "stop_time", "mass", "footprint"):
                self.assertEqual(getattr(orig.sim, key), getattr(fast.sim, key))
            self.assertEqual(orig.extra(), fast.extra())
            self.assertEqual(orig.audit, {k: fast.audit[k] for k in orig.audit})
            self.assertEqual(
                stride_score.motion(orig, 12), stride_score.motion(fast, 12)
            )


if __name__ == "__main__":
    unittest.main()

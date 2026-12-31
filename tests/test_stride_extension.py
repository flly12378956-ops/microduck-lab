"""M23 is only a late-recovery extension of M22."""

from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Late(unittest.TestCase):
    def test_no_change_to_earlier_and_missed_alarms(self):
        from sim import stride_extension as ex, stride_relief as old, stride_plans as p

        self.assertIs(ex.M23._gates, old.M21._gates)
        for i in range(1400):
            n, t = ex.choice(i)
            m, u = old.choice(i)
            if 1044 <= i <= 1067:
                self.assertIsNone(u)
                self.assertEqual(n, 11)
                self.assertIs(t, ex.recovery())
                self.assertFalse(t.flags.writeable)
            else:
                self.assertEqual(n, m)
                self.assertIs(t, u)
        self.assertEqual(p.first(ex.recovery(), old.motion(12)), (10690, 10690))
        for v in [1044.0, True, -1, 1400, None]:
            with self.assertRaises(ValueError):
                ex.choice(v)

    def test_frozen_reference_includes_the_recovery_code(self):
        from tools import stream_trial as t

        before, after = (
            t.manifest(v, ["frames"], 1, 1, mixed_drive=True) for v in ("m22", "m23")
        )
        self.assertEqual(after["policy"], "m23")
        self.assertEqual(t.profile("m23"), "m21")
        self.assertEqual(
            set(after["sources"]) - set(before["sources"]), {"sim/stride_extension.py"}
        )
        for k in before:
            if k not in ("sources", "policy"):
                self.assertEqual(before[k], after[k])

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "opt in to native solver"
    )
    def test_response_on_legacy_both_drives(self):
        from tools import stream_trial as t
        from sim import stride_extension as ex, stride_stream as s
        import numpy as np

        group = t.select(["frames"], None, mixed_drive=True)
        pair = [
            j
            for j in group
            if j.variant == "legacy" and j.run.case["terrain"] == "level"
        ]
        self.assertEqual(len(pair), 2)
        for job in pair:
            gyro = np.zeros((1400, 3))
            e = t.engine.rollout(
                job.run,
                t.score.Fixed(ex.recovery()),
                gyro,
                gyro,
                job.variant,
                arrivals=s.delivery(job),
            )
            result = t.score.motion(e, 11)
            self.assertEqual(result["duration_reasons"], [])
            self.assertEqual(len(e.audit["landing_exact_mm"]), 11)
            self.assertGreaterEqual(min(e.audit["landing_exact_mm"]), 20)
            self.assertLessEqual(e.audit["slip_exact_mm"], 2)

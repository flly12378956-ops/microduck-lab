"""M25 retains all 1400 recovery times and fixes two disjoint regressions."""

from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Trim(unittest.TestCase):
    def test_sparse_whole_ticks_on_unchanged_deadlines(self):
        from sim import stride_trim as m, stride_extension as ref, stride_plans as p
        from sim import plant, stride_relief, stride_aug
        import numpy as np

        full = m.full()
        base = stride_relief.motion(12)
        self.assertIs(m.M25._gates, ref.M23._gates)
        self.assertIs(full, stride_aug.reference("m25"))
        self.assertFalse(full.flags.writeable)
        self.assertEqual(
            p.digest(full),
            "14610085ba7c06810adb0505dbabadf00bf9e7fb9de09eccd287591724c7efc3",
        )
        self.assertEqual(np.count_nonzero(full - base), 16)
        delta = np.rint((full - base) / plant.TICK)
        np.testing.assert_allclose(full - base, delta * plant.TICK, rtol=0, atol=2e-16)
        self.assertEqual(np.abs(delta).max(), 2)
        seen = set()
        for k in range(1400):
            a, x = ref.choice(k)
            n, y = m.choice(k)
            self.assertEqual(a, n)
            if n == 12:
                self.assertIsNone(y)
            elif n == 0:
                self.assertIs(y, x)
            elif id(x) not in seen:
                seen.add(id(x))
                f, g = p.first(y, full)
                self.assertEqual((f, g), p.first(x, base))
                np.testing.assert_array_equal(y[: f // 10], full[: f // 10])
                self.assertFalse(y.flags.writeable)
                if n == 6:
                    self.assertEqual(
                        p.digest(y),
                        "cf19a5d911160c5e8da561831c58ad7c2c1e9d670d7993f40a9e8e124a46f584",
                    )
                else:
                    np.testing.assert_array_equal(y[g // 10 :], x[g // 10 :])
        self.assertEqual(len(seen), 9)
        for bad in (-1, True, None, 1400, 566.0):
            with self.assertRaises(ValueError):
                m.choice(bad)

    def test_cache_eviction(self):
        from sim import stride_brake as b, stride_trim as m

        w = m.choice(520)
        b.early_four.cache_clear()
        self.assertIs(m.choice(520)[1], w[1])

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "opt in to physical replay"
    )
    def test_reproduce_and_remove_prior_saturation_and_twist(self):
        from tools import stream_trial as t
        from sim import (
            stride_stream as stream,
            stride_trim as m,
            stride_posture,
            stride_relief,
        )
        import numpy as np

        rows = t.select(["confirm", "stress"], None, mixed_drive=True)
        zeros = np.zeros((1400, 3))
        for i, base, reason in (
            (38, stride_relief.motion(12), "saturation"),
            (364, stride_posture.full(), "twist"),
        ):
            j = rows[i]
            for w, errors in ((base, [reason]), (m.full(), [])):
                e = t.engine.rollout(
                    j.run,
                    t.score.Fixed(w),
                    zeros,
                    zeros,
                    j.variant,
                    arrivals=stream.delivery(j),
                )
                v = t.score.motion(e, 12)
                self.assertEqual(v["duration_reasons"], errors)
                self.assertGreaterEqual(min(e.audit["landing_exact_mm"]), 20)
                self.assertLessEqual(e.audit["slip_exact_mm"], 2)

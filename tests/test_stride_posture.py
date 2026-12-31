"""Guard the timing, calibration identity and physical prefix of M24."""

import unittest
from importlib.util import find_spec
import os


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Posture(unittest.TestCase):
    def setUp(self):
        from sim import stride_posture as m, stride_extension as ref, stride_plans as p

        self.m, self.ref, self.p = m, ref, p

    def test_posture_targets_are_shared_and_bounded(self):
        import numpy as np
        from sim import plant, stride_relief

        m, p = self.m, self.p
        self.assertIs(m.M24._gates, self.ref.M23._gates)
        self.assertEqual(
            p.digest(m.full()),
            "591905c82a5806725a2033e5eaa729af4488e0df0cc93bb869d0ea8ddfae8140",
        )
        w = stride_relief.motion(12)
        delta = np.rint((m.full() - w) / plant.TICK).astype(np.int64)
        self.assertTrue(np.all(np.delete(delta, (2, 7), axis=1) == 0))
        self.assertTrue(np.array_equal(delta[:, 2], delta[:, 7]))
        self.assertEqual(set(delta[:, 2]), set(range(6)))
        self.assertEqual(list(np.flatnonzero(delta[:, 2])[[0, -1]]), [286, 1206])
        seen = set()
        for i in range(1400):
            old_n, x = self.ref.choice(i)
            n, y = m.choice(i)
            self.assertEqual(n, old_n)
            if n == 12:
                self.assertIsNone(y)
            elif n == 0:
                self.assertIs(y, x)
            elif id(x) not in seen:
                seen.add(id(x))
                self.assertFalse(y.flags.writeable)
                np.testing.assert_array_equal(y, x + delta * plant.TICK)
                self.assertEqual(p.first(y, m.full()), p.first(x, w))
        self.assertEqual(len(seen), 9)
        for bad in (-1, True, None, 1400, 566.0):
            with self.assertRaises(ValueError):
                m.choice(bad)

    def test_earlier_motion_cache_eviction_preserves_selection(self):
        from sim import stride_brake as b

        self.m.choice(520)
        prior = self.m.choice(520)
        b.early_four.cache_clear()
        self.assertIs(self.m.choice(520)[1], prior[1])

    def test_calibration_has_own_profile(self):
        from sim import stride_aug as aug

        self.assertIs(aug.reference("m24"), self.m.full())
        self.assertNotEqual(
            self.p.digest(aug.reference("m24")), self.p.digest(aug.reference("m21"))
        )

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "opt in to physical replay"
    )
    def test_prior_ninety_percent_saturation_reproduced_and_removed(self):
        from tools import stream_trial as t
        from sim import stride_stream as stream, stride_relief
        import numpy as np

        j = t.select(["confirm", "stress"], None, mixed_drive=True)[38]
        self.assertEqual(j.run.drive.torque_scale, 0.90)
        zeros = np.zeros((1400, 3))
        for old, plan in enumerate((self.m.full(), stride_relief.motion(12))):
            e = t.engine.rollout(
                j.run,
                t.score.Fixed(plan),
                zeros,
                zeros,
                j.variant,
                arrivals=stream.delivery(j),
            )
            v = t.score.motion(e, 12)
            self.assertEqual(v["saturation_substeps"], old)
            self.assertEqual(v["duration_reasons"], ["saturation"] if old else [])
            self.assertGreaterEqual(min(e.audit["landing_exact_mm"]), 20)
            self.assertLessEqual(e.audit["slip_exact_mm"], 2)

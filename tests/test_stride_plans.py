"""Keep signed pulses, joint order, forks and exact delivered simulation goals frozen."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class MotionTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("sim.stride_plans"), "missing offline joint plans"
        )
        from sim import stride_plans as sp

        self.sp = sp

    def test_reproduce_fixed_motion(self):
        sp = self.sp
        for phase, digest in [
            ("h", "3f95a99c6900df09e0701f77ae75b4d55a872b787e76cec44953e5b8bee787c2"),
            (
                "ease",
                "b899d8e9e1b1dd7df52ac4a3e069b912447b55a75f21d6bbc32ab782e5323d4e",
            ),
            ("s1", "97655569a0fe6280d9f2a17553ad14fb712ac6442be9795ce5ae30a9093d4bbd"),
            ("c3", "5a10b95ca1f60a709817be14bf8405ff43b7956e217db3b1c27b235a7c8faef7"),
        ]:
            x = sp.reference(phase)
            self.assertEqual(sp.digest(x), digest)
            self.assertFalse(x.flags.writeable)
            sp.check(x)
        with self.assertRaises(ValueError):
            sp.reference("not_trained")

    def test_calibration_follows_original_slow_start(self):
        import numpy as np

        a, b, c = (self.sp.reference(k) for k in ("h", "s1", "c3"))
        np.testing.assert_array_equal(a[:310], b[:310])
        np.testing.assert_array_equal(b[:495], c[:495])
        self.assertGreater(np.max(abs(b - c)), 0.01)

    def test_simulation_limits(self):
        import numpy as np

        sp = self.sp
        for value in [np.nan, np.inf, 4 * sp.plant.TICK, 0.1]:
            p = np.zeros((1400, 10))
            p[145, 1] = value
            with self.assertRaises(ValueError):
                sp.check(p)
        with self.assertRaises(ValueError):
            sp.check(np.zeros((5, 10)))

    def test_two_and_early_holds(self):
        sp = self.sp
        for k in ("s1", "c3"):
            w = sp.reference(k)
            a = sp.short(w)
            self.assertEqual(
                sp.digest(a),
                "5647a484a6eaf41ccd0b158c64ca184c2eed11eda6a54f5738b42ea0272decb7",
            )
            for slot in (52, 252):
                b = sp.hold(w, slot)
                self.assertEqual(sp.first(b, w), (slot * 10, slot * 10))
                self.assertTrue((b[slot:] == w[slot - 1]).all())
        with self.assertRaises(ValueError):
            sp.hold(w, 433)


if __name__ == "__main__":
    unittest.main()

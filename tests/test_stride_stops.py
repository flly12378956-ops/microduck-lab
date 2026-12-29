"""Fork and rate invariants for measured-time branching."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class StopTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("sim.stride_stops"), "missing transition profiles"
        )
        from sim import stride_stops as ss
        from sim import stride_plans as p

        self.ss, self.p = ss, p

    def test_phase_rates_and_hash(self):
        p = self.p
        w = p.reference("s1")
        for k, t, golden in [
            (
                523,
                525,
                "be1d46bf587023f394af29a0b9dce7acae8a7b4fb252f1a2d8218230cd08f54c",
            ),
            (
                539,
                539,
                "5e5236eb12c371ee69067ab3b9b82faacb03bf2c61d01abcf0fd6107272ed37f",
            ),
            (
                542,
                542,
                "05f96270e7fa7304319527a737f9b9887ce3212323566d614f0ac6780a6cb2d5",
            ),
        ]:
            v = self.ss.settle(k)
            self.assertEqual(p.first(v, w), (10 * k, 10 * t))
            self.assertEqual(p.digest(v), golden)
            p.check(v)

    def test_extra_steps_keep_increments_and_do_not_rewind(self):
        p = self.p
        w = p.reference("e2")
        self.assertEqual(
            p.digest(w),
            "a817973027e029aa584b84723c4b07f3195f3634c59f1a5f6dcedf3cc8239d12",
        )
        for n in [4, 6, 8, 10, 12]:
            v = p.length(n)
            if n < 12:
                d = 495 + (n - 4) * 131 // 2
                self.assertEqual(p.first(v, w), (10 * d, 10 * (d + 4)))
            p.check(v)
        with self.assertRaises(ValueError):
            p.length(14)

    def test_lead_is_measured_against_first_float_difference(self):
        for name, targets in [
            (
                "s1",
                [
                    (50, 0, 52),
                    (250, 0, 252),
                    (433, 2, 435),
                    (521, 3, 523),
                    (537, 3, 539),
                    (540, 3, 542),
                ],
            ),
            (
                "e2",
                [
                    (50, 0, 52),
                    (250, 0, 252),
                    (433, 2, 435),
                    (493, 4, 495),
                    (624, 6, 626),
                    (755, 8, 757),
                    (886, 10, 888),
                ],
            ),
        ]:
            w = self.p.reference(name)
            for deadline, count, fork in targets:
                n, v = self.ss.choose(name, deadline)
                self.assertEqual(n, count)
                self.assertEqual(self.p.first(v, w)[0], fork * 10)
                self.assertFalse(v.flags.writeable)
                if deadline not in (50, 250):
                    z, b = self.ss.choose(name, deadline + 1)
                    if b is not None:
                        self.assertGreaterEqual(
                            self.p.first(b, w)[0], (deadline + 3) * 10
                        )
            self.assertIsNone(self.ss.choose(name, targets[-1][0] + 1)[1])
        for bad in (-1, True, 1400):
            with self.assertRaises(ValueError):
                self.ss.choose("s1", bad)

    def test_e3_first_roll_forks(self):
        p = self.p
        v = p.reference("e3")
        self.assertEqual(
            p.digest(v),
            "9309d84ee30008118df033f6a9d49af7eaf5e2d8d1a5ae404211ba4983371b4e",
        )
        for k, n, changed in (
            (493, 4, 4990),
            (624, 6, 6300),
            (755, 8, 7610),
            (886, 10, 8920),
        ):
            count, brake = self.ss.choose("e3", k)
            self.assertEqual(count, n)
            self.assertEqual(p.first(brake, v), ((k + 2) * 10, changed))
            self.assertFalse(brake.flags.writeable)
        self.assertEqual(self.ss.choose("e3", 887), (12, None))


if __name__ == "__main__":
    unittest.main()

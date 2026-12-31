"""All new finite forks must share their prefix and keep the old rate envelope."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class Forks(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.stride_routes"))
        from sim import stride_routes

        self.r = stride_routes

    def test_small_patch_does_not_move_the_preparation(self):
        r = self.r
        for n in [6, 8, 10, 11, 12]:
            a, b = (r.plan(k, n) for k in ("e3", "p16"))
            self.assertEqual(r.plans.first(a, b), (5170, 5170))
            self.assertEqual(int((a != b).sum()), 17)
            self.assertFalse(b.flags.writeable)
        self.assertEqual(
            r.plans.digest(r.plan("p16", 12)),
            "95a0a26d4e41f4a49bf8ba54581805891f5bdf6b50d92fcf7f6ef90057f24cb8",
        )
        self.assertEqual(
            r.plans.digest(r.plan("e3", 11)),
            "073737505032129473ae12ce88bdb2e722d1557114608aa66813884622ae8825",
        )
        for name in ("e3", "p16"):
            for n in (0, 1, 4, 5, 9, 13):
                with self.assertRaises(ValueError):
                    r.plan(name, n)

    def test_s40_preserves_integer_order_and_prefixes(self):
        r = self.r
        import numpy as np

        targets = {
            6: "4f6cd54795b25739b0f5ec2aab792a76f238808f9ec248804cfa474e7460a54d",
            8: "69a678c232754989929ab9655f93f0048090bd0bf0e5a77d6071d4b57f2ca1b0",
            10: "3488ce6b845f09dfb5f825f97647e112d497e73bb3051c89773615bbeb1bfba2",
            12: "4e43b5815e337433eee6cdba3ae2293f45606fe25d9e55e0d288ee74019f31d1",
        }
        for n, expected in targets.items():
            a, b = r.plan("s40", n), r.plan("e3", n)
            self.assertFalse(a.flags.writeable)
            np.testing.assert_array_equal(a[:517], b[:517])
            np.testing.assert_array_equal(a[600:], b[600:])
            self.assertEqual(expected, r.plans.digest(a))
            self.assertLessEqual(np.max(np.abs(np.rint((a - b) / r.plant.TICK))), 3.0)
        self.assertEqual(
            r.plans.digest(r.plan("s38", 12)),
            "35a5e41cf1803d49bc3339930d2cdf995b5a16cf3154de24797ac7301e891df4",
        )

    def test_s41_has_an_independent_six_step_tail(self):
        r = self.r
        import numpy as np

        w = r.plan("s41", 12)
        self.assertEqual(
            r.plans.digest(w),
            "df5923c1b8a1246be0e3251126d130b6fb3d8eeda4ec3f2f2a0e313a200d2962",
        )
        early = r.plan("s41", 6)
        np.testing.assert_array_equal(early[:626], w[:626])
        np.testing.assert_array_equal(early[626:], r.plan("e3", 6)[626:])
        for n in (8, 10, 11):
            np.testing.assert_array_equal(r.plan("s41", n)[:703], w[:703])
        for n in (2, 3):
            np.testing.assert_array_equal(r.plan("s41", n), r.plan("e3", n))

    def test_s42_only_changes_the_return_after_the_fork(self):
        r = self.r
        import numpy as np

        expected = {
            2: "573347d2d5ee2fde823fd035a22fa7b2b6b84e06eb99d49c89e86797f1a29899",
            3: "4587a8f9d738b9a16954b5e20e17dd742b17c1c823e1ff29bd4a05db7e14dffc",
            6: "a90e6aa229787c31a5cedf966d08b3dec524d5b8a0d8d4452feec6f54ec80212",
            11: "3779c28c2067ac7586384db10ed6bbc103965afbaf26810475cf03ea458a55f9",
        }
        for n, at in ((2, 440), (3, 536), (6, 719), (11, 1088)):
            a, b = r.plan("s42", n), r.plan("s41", n)
            self.assertEqual(expected[n], r.plans.digest(a))
            self.assertEqual(r.plans.first(a, b), (10 * at, 10 * at))
            self.assertLessEqual(np.abs((a - b) / r.plant.TICK).max(), 1 + 1e-11)
        for n in (8, 10, 12):
            np.testing.assert_array_equal(r.plan("s42", n), r.plan("s41", n))

    def test_s43_timing_repairs_leave_original_s42_and_prefix_untouched(self):
        from numpy.testing import assert_array_equal

        r = self.r
        expected = {
            6: "d5d68088ad45a2efbc6c3d9d734fa28b0f533c687da822c437961db23c832c70",
            8: "a34e35a3914255eec35d958d21ba6be6ba86dff5e3815fa96ba1a30743e38e6f",
            10: "2fce683fe5014f8adad43b6c4f19ed50aa72a70501a48ef57c96a70345c8d235",
            11: "79bf69e2721c39f8e1aa3df2dc3f52a0d960ad0af269e1cea7be4b1613492f35",
            12: "11a70d8da9e3a12ab42c978444c48692667a0ac93a271051922d1f80701666ea",
        }
        for n in (2, 3):
            assert_array_equal(r.plan("s43", n), r.plan("s42", n))
        for n, digest in expected.items():
            w = r.plan("s43", n)
            self.assertEqual(r.plans.digest(w), digest)
            self.assertEqual(r.plans.first(r.plan("s42", n), w), (5600, 5600))

    def test_no_earlier_delivery_promised_after_deadline(self):
        r = self.r
        for name in r.PROFILES:
            base = r.plan(name, 12)
            expected = [
                (50, 0, 520, 520),
                (250, 0, 2520, 2520),
                (433, 2, 4350, 4350),
                (493, 3, 4950, 4990),
                (624, 6, 6260, 6260 if name == "m18" else 6300),
                (755, 8, 7570, 7610),
                (886, 10, 8880, 8920),
                (1043, 11, 10450, 10450),
            ]
            start = 0
            for end, n, float_ms, goal in expected:
                for t in (start, end):
                    length, x = r.choose(name, t)
                    self.assertEqual(n, length)
                    self.assertGreaterEqual(float_ms, 10 * t + 20)
                    self.assertEqual(r.plans.first(x, base), (float_ms, goal))
                    self.assertFalse(x.flags.writeable)
                    self.assertTrue((x[: t + 2] == base[: t + 2]).all())
                start = end + 1
            self.assertEqual(r.choose(name, 1044), (12, None))
        for args in (("p16", -1), ("p16", 1400), ("p16", True), ("hidden", 0)):
            with self.assertRaises(ValueError):
                r.choose(*args)

    def test_exact_distances_have_separate_gate(self):
        r = self.r
        check = r.exact_errors
        self.assertEqual(check([20.0] * 3, 2.0, 3), [])
        self.assertIn("step_length", check([19.9999999], 1.99, 1))
        self.assertIn("slip", check([20.0], 2.0000001, 1))
        self.assertEqual(check([], 1.0, 0), [])
        self.assertTrue(check([float("nan")], None, 1))


if __name__ == "__main__":
    unittest.main()

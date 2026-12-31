"""Fixed-clock E8 references, independent of sensors and the simulator state."""

import unittest
import numpy as np

from sim import plant, stride_effort_full as e8, stride_plans as plans, stride_routes


class EffortFull(unittest.TestCase):
    def test_reference(self):
        x = e8.reference()
        self.assertIs(plans.check(x), x)
        self.assertEqual(
            plans.digest(x),
            "01251324729017fe39beaaad3497fc2a9a5e835e4a6630fb40ff5b516cbc28c1",
        )
        original = stride_routes.plan("m18", 12)
        np.testing.assert_array_equal(x[:265], original[:265])
        np.testing.assert_array_equal(x[1124:], original[1124:])
        np.testing.assert_allclose(
            (x - original) / plant.TICK,
            np.rint((x - original) / plant.TICK),
            atol=1e-12,
            rtol=0,
        )

    def test_fork_integrity(self):
        x = e8.reference()
        previous = -1
        for end, steps in e8.DEADLINES:
            self.assertGreater(end, previous)
            for k in (previous + 1, end):
                n, table = e8.choice(k)
                self.assertEqual(n, steps)
                self.assertIs(plans.check(table), table)
                self.assertFalse(table.flags.writeable)
                self.assertEqual(plans.first(table, x)[0], (end + 2) * 10)
                self.assertGreaterEqual(plans.first(table, x)[1], (k + 2) * 10)
                np.testing.assert_array_equal(table[: end + 2], x[: end + 2])
                if not steps:
                    np.testing.assert_array_equal(table, plans.hold(x, end + 2))
            previous = end
        self.assertEqual(e8.choice(previous + 1), (12, None))
        self.assertEqual(e8.choice(1399), (12, None))
        for k in (False, 1.0, -1, 1400):
            with self.assertRaises(ValueError):
                e8.choice(k)

    def test_return_digests(self):
        expected = (
            (
                50,
                0,
                52,
                "1b8b62a69b64da1adcd112c9dc7a61602b9ea96f50618938e6aab297c6b5b62d",
            ),
            (
                250,
                0,
                252,
                "f8ac6516607d7f277b66f914aac8cf36e256cc6ce160e809d030d5855a87e32e",
            ),
            (
                374,
                2,
                376,
                "498ee3a874a964bf055ba77ed39554c9df3e58243077ea3e89d1006e68683657",
            ),
            (
                433,
                2,
                435,
                "e8dc3aa7a6bf283b1674bc8cb4d03a1ca95d8bc31bd39f4f1d02430559efa12e",
            ),
            (
                493,
                3,
                499,
                "e44276575300606e4a8de27621b2dd09cb2359b170316ce86d855d36c6439363",
            ),
            (
                565,
                4,
                567,
                "74c79e7d0f06fd9575e2fe3ac06ebcb2b108d663a40e9ebba77871b46a6ffab3",
            ),
            (
                624,
                6,
                626,
                "7066759a637ceb60581e7670ba3813d25abf5b2920802812b2ce51eb03b8dbea",
            ),
            (
                755,
                8,
                761,
                "3d819b7695d20bed4d6535deaa09f07af9003ff66fddfccafd5b745f211c1f65",
            ),
            (
                886,
                10,
                892,
                "0ff823ebe449d3876c302c821637d1924654b010d03559b6b8601c76e1f6f4e7",
            ),
            (
                1043,
                11,
                1045,
                "8275676f4c9b41f167a8b413c69a65bba7f34c4db4a54ac5686c4e1e583e1460",
            ),
            (
                1067,
                11,
                1069,
                "881a2036687c26e6bd5b3668f2371a6928fb07d75f87b653145425151072af3a",
            ),
        )
        self.assertEqual(e8.DEADLINES, tuple((k, n) for k, n, _, _ in expected))
        for k, n, sent, digest in expected:
            table = e8.choice(k)[1]
            self.assertEqual(plans.digest(table), digest)
            self.assertEqual(plans.first(table, e8.reference())[1], 10 * sent)

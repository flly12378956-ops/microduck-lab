"""Offline checks for the fixed combined-drive experiments."""

import unittest

import numpy as np

from sim import plant, stride_effort_mild as mild, stride_plans as plans
from tools import effort_scan


class CombinedReferences(unittest.TestCase):
    def test_direct_h8_h9_overlay(self):
        overlay = effort_scan.reference("h89", 12)
        self.assertEqual(
            plans.digest(overlay),
            "529fffee6243359296de36a38e4e000ed01e732cfcc3ee8b3459aff7e0eb1427",
        )
        expected = mild.reference("h8").copy()
        expected[517:520, 1] -= plant.TICK
        np.testing.assert_array_equal(overlay, expected)
        expected = mild.reference("h9").copy()
        expected[513:518, 6] -= plant.TICK
        np.testing.assert_array_equal(overlay, expected)

    def test_reconstructed_tables_and_support(self):
        original = mild.reference("h9")
        expected = {
            "j1": "89f0156ed9a5cb6b08ef75aee35399dabf49ec00c16f19d86b093e8b512093da",
            "j2": "e3d1d7a9d38e298df23206f6321fe0cd8bfa7c910f41e8bab6da2ee1e7e26c19",
        }
        for name, digest in expected.items():
            with self.subTest(name=name):
                table = effort_scan.reference(name, 12)
                self.assertEqual(plans.digest(table), digest)
                self.assertIs(table, plans.check(table))
                self.assertFalse(table.flags.writeable)
                changes = np.flatnonzero(np.any(table != original, axis=1))
                self.assertEqual((changes[0], changes[-1]), (334, 1107))
                ticks = (table - original) / plant.TICK
                np.testing.assert_allclose(ticks, np.rint(ticks), rtol=0, atol=1e-12)
                self.assertLessEqual(np.max(np.abs(ticks)), 6.0000001)
                for n, alert in ((0, None), (6, None), (11, 1067), (12, 433)):
                    with self.assertRaises(ValueError):
                        effort_scan.reference(name, n, alert)
        self.assertEqual(
            plans.digest(original),
            "7cc16820f650fe749aff71d29d4d6122209cd380f13b203f72d702bb70e1f958",
        )

    def test_repeated_two_step_corrections(self):
        delta = (mild.reference("j1") - mild.reference("h9")) / plant.TICK
        for t, axis, amount in ((700, 8, -3), (725, 3, -5)):
            for cycle in range(3):
                start = t + 131 * cycle
                self.assertAlmostEqual(delta[start + 4, axis], amount)
                self.assertEqual(delta[start, axis], 0.0)
                self.assertEqual(delta[start + 8, axis], 0.0)

    def test_j2_is_limited_to_three_extra_pulses(self):
        delta = (mild.reference("j2") - mild.reference("j1")) / plant.TICK
        expected = np.zeros_like(delta)
        expected[467:471, 0] = 2
        expected[470:483, 1] = (0, 0, 2, 3, 3, 3, 3, 3, 3, 3, 2, 0, 0)
        expected[967:973, 8] = 2
        np.testing.assert_allclose(delta, expected, rtol=0, atol=1e-12)

    def test_j3_mixes_both_hip_corrections(self):
        table = effort_scan.reference("j3", 12)
        self.assertEqual(
            plans.digest(table),
            "d28f8d5d654b40b8ec6500de99c3e80ba677f118be5699295a5813aebe09802b",
        )
        self.assertIs(plans.check(table), table)
        self.assertFalse(table.flags.writeable)
        expected = np.zeros_like(table)
        expected[513:518, 6] = -1
        expected[697:700, 6] = (1, 2, 1)
        counts = (table - mild.reference("j2")) / plant.TICK
        np.testing.assert_allclose(counts, expected, rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            effort_scan.reference("j3", 12, 1067)

    def test_j4_only_changes_the_right_knee(self):
        reference = mild.reference("j3")
        table = effort_scan.reference("j4", 12)
        self.assertEqual(
            plans.digest(table),
            "2519ea788330b8678df008896262a2304e77b95214f6384573f523ba58429214",
        )
        self.assertIs(plans.check(table), table)
        self.assertFalse(table.flags.writeable)
        expected = np.zeros_like(table)
        expected[972:977, 8] = 2
        expected[1093:1098, 8] = (-2, -3, -3, -3, -2)
        counts = (table - reference) / plant.TICK
        np.testing.assert_allclose(counts, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(table[:972], reference[:972])
        with self.assertRaises(ValueError):
            effort_scan.reference("j4", 11, 1067)

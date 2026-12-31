"""Deterministic offline tables. No device access."""

import unittest

import numpy as np

from sim import (
    plant,
    stride_effort as effort,
    stride_plans as plans,
    stride_routes as routes,
)


class MotionTables(unittest.TestCase):
    def test_frozen_l6(self):
        base = routes.plan("m18", 12)
        table = effort.plan("l6", 12)
        self.assertEqual(
            plans.digest(table),
            "117d294ed477fdbd5a83dd4f3ea37402782d850cf19c0e47de1f886912f0e590",
        )
        np.testing.assert_array_equal(
            np.flatnonzero((table != base).any(axis=1)), np.r_[271:659, 712:715]
        )
        self.assertFalse(table.flags.writeable)
        self.assertIs(plans.check(table), table)
        grids = (table - base) / plant.TICK
        np.testing.assert_allclose(grids, np.rint(grids), atol=1e-12, rtol=0)

    def test_validated_prefixes(self):
        whole = effort.plan("l6", 12)
        for n in (2, 3, 6, 8, 10, 11):
            old = routes.plan("m18", n)
            new = effort.plan("l6", n)
            mark = plans.first(old, routes.plan("m18", 12))
            self.assertEqual(plans.first(new, whole), mark)
            np.testing.assert_array_equal(new[: mark[0] // 10], whole[: mark[0] // 10])
            self.assertIs(plans.check(new), new)
        for bad in (0, 4, 7, 13, False, 2.0):
            with self.assertRaises(ValueError):
                effort.plan("l6", bad)
        with self.assertRaises(ValueError):
            effort.plan("unknown", 12)


if __name__ == "__main__":
    unittest.main()

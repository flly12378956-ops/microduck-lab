"""Synthetic fixtures only. Do not scan the user's hardware or print folder."""

import math
from pathlib import Path
import tempfile
import unittest

from tools import check_stock_mounts as stock


class StockInput(unittest.TestCase):
    def test_unit_vectors_include_axes_and_no_duplicate_poles(self):
        rays = list(stock.directions())
        rounded = {tuple(round(t, 9) for t in vec) for vec in rays}
        self.assertEqual(len(rays), 266)
        self.assertEqual(len(rounded), 266)
        for vec in rays:
            self.assertAlmostEqual(math.hypot(*vec), 1.0)
        for sign in (-1, 1):
            for i in range(3):
                self.assertIn(tuple(sign if j == i else 0 for j in range(3)), rounded)

    def test_directory_must_have_unique_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                stock.discover(root)
            for part in stock.STOCK:
                (root / f"PA6-CF__1件__{part}_test.stl").touch()
            self.assertEqual(set(stock.discover(root)), set(stock.STOCK))
            (root / "U08_second_copy.STL").touch()
            with self.assertRaisesRegex(ValueError, "U08"):
                stock.discover(root)

    def test_rejects_incomplete_binary_before_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "bad.stl"
            raw.write_bytes(bytes(80) + (100).to_bytes(4, "little") + bytes(50))
            with self.assertRaisesRegex(ValueError, "complete binary"):
                stock.load_stl(raw)

    def test_collision_labels_if_geometry_dependencies_installed(self):
        try:
            import numpy as np
            import manifold3d as mf
        except ImportError:
            self.skipTest("Optional mesh dependencies are absent")
        from unittest.mock import patch
        with patch.object(stock, "np", np, create=True), patch.object(stock, "mf", mf, create=True):
            box = mf.Manifold.cube([10, 10, 10], center=True)
            core = mf.Manifold.cube([2, 2, 2], center=True)
            self.assertEqual(stock.directions_screen(box, core, [2])["status"], "SEAT_INTERFERENCE")
            wall = box - mf.Manifold.cube([2.2, 2.2, 2.2], center=True)
            hit = stock.directions_screen(wall, core, [1.0])
            self.assertEqual((hit["directions"], hit["blocked"]), (266, 266))
            self.assertEqual(hit["status"], "ALL_TESTED_BLOCKED")
            far = stock.directions_screen(box.translate([15, 0, 0]), core, [1.0])
            self.assertEqual((far["blocked"], far["status"]), (0, "INSPECT_CANDIDATE"))
            self.assertEqual(stock.tilt_screen(box, [0, 0, 0])["status"], "SEAT_INTERFERENCE")
            origin = [2., -1., 3.]
            pocket = (box - stock.nut(2.4, 30, True)).translate(origin)
            trapped = stock.tilt_screen(pocket, origin)
            self.assertEqual(trapped, {"status": "NO_GRID_EXIT", "tested": 13, "accepted": 1})
            limited = stock.tilt_screen(pocket, origin, budget=1)
            self.assertEqual(limited["status"], "BUDGET_LIMIT")


if __name__ == "__main__":
    unittest.main()

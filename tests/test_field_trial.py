"""Field trial input rejection, pairing, and one real MuJoCo replay with virtual input."""

import argparse
import csv
from importlib.util import find_spec
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import field_trial as ft

NUMPY = find_spec("numpy") is not None
SIM = NUMPY and find_spec("mujoco") is not None


class FieldTrial(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        patch_root = patch.object(ft, "ROOT", self.root)
        patch_root.start()
        self.addCleanup(patch_root.stop)
        self.private = self.root / "private"
        self.private.mkdir()
        self.out = self.private / "field01"
        self.example = self.root / "runs" / "example01"
        self.mass = self.private / "mass01.csv"

    def sheet(self, vals=(2600, 2601, 2600)):
        layout = ft.weigh_in.template("single")
        for row in layout[2:-2]:
            row[1] = "确认"
        layout[-2][1] = "1"
        layout[-1][1:4] = map(str, vals)
        with self.mass.open("w", encoding="utf8", newline="") as out:
            csv.writer(out).writerows(layout)

    def test_mode_axis_and_output_guards(self):
        ft.locations(None, None, self.example, True)
        ft.locations(self.private, "-y,x,z", self.out, False)
        for root, axes, out, demo in (
            (None, None, self.out, True),
            (self.private, "x,y,z", self.example, True),
            (None, "x,y,z", self.example, True),
            (self.private, None, self.out, False),
            (self.private, "x,y,z", self.example, False),
            (self.private, "x,y,z", self.mass, False),
            (None, None, self.root / "runs" / ".." / "private" / "fake", True),
        ):
            with self.subTest(root=root, out=out), self.assertRaises(ValueError):
                ft.locations(root, axes, out, demo)
        for axes in ("x,x,z", "x,y,-z", "-z,x,y"):
            with self.assertRaises(argparse.ArgumentTypeError):
                ft.locations(self.private, axes, self.out, False)
        self.out.mkdir()
        with self.assertRaises(ValueError):
            ft.locations(self.private, "x,y,z", self.out, False)

    def test_only_named_output_tree_for_weekend(self):
        for demo in (True, False):
            parent = self.example.parent if demo else self.private / "reports"
            first = "trial" if demo else "combine"
            target = parent / (first + "_20261120_122522_234567")
            target.mkdir(parents=True, exist_ok=False)
            args = (None, None) if demo else (self.private, "x,y,z")
            ft.locations(*args, target / "joint", demo)
            for bad in (
                target / "other",
                parent / "arbitrary" / "joint",
                target / "joint" / "extra",
            ):
                with self.assertRaises(ValueError):
                    ft.locations(*args, bad, demo)
            (target / "joint").mkdir()
            with self.assertRaises(ValueError):
                ft.locations(*args, target / "joint", demo)

    def test_linked_output(self):
        try:
            self.example.parent.symlink_to(self.private, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(ValueError):
            ft.locations(None, None, self.example, True)

    def test_bad_mass_missing_or_repeated_inputs(self):
        with self.assertRaises(ValueError):
            ft.source_hashes(self.private)
        for vals in (
            (2600, 2603, 2600),
            (4100, 4100, 4100),
            (1750, 1750, 1750),
            (2600, "", 2600),
        ):
            self.sheet(vals)
            with self.assertRaises(ValueError):
                ft.mass_input(self.mass)
        self.sheet()
        self.assertEqual(ft.mass_input(self.mass)["status"], "RECORDED")
        for name in ft.NAMES[1:]:
            (self.private / name).write_bytes(b"duplicate")
        with self.assertRaisesRegex(ValueError, "完全相同"):
            ft.source_hashes(self.private)

    def test_fixture_renamed_as_capture_is_blocked(self):
        from test_duck import fixture

        self.sheet()
        f, _ = fixture(self.root / "demo")
        dst = self.private / "imu01.zip"
        dst.write_bytes(f.read_bytes())
        before = dst.read_bytes()
        with self.assertRaises(ft.duck.Stop):
            ft.capture(
                dst,
                self.root / "recheck",
                ft.back.axes("x,y,z"),
                ft.mass_input(self.mass),
            )
        self.assertEqual(before, dst.read_bytes())
        self.assertFalse((self.root / "recheck").exists())

    def test_pair_review_warnings_always_block(self):
        self.sheet()
        for name in ft.NAMES[1:]:
            (self.private / name).write_bytes(name.encode())
        with (
            patch.object(ft, "capture", return_value=(None, {}, None)),
            patch.object(
                ft.compare_imu, "compare", return_value=([], ["时钟疑点"])
            ) as compare,
        ):
            with self.assertRaisesRegex(ValueError, "时钟疑点"):
                ft.prepare(self.private, self.root, "x,y,z", False)
            compare.assert_called_once()

    @unittest.skipUnless(NUMPY, "optional NumPy")
    def test_demo_clock_sources_axes_and_no_device(self):
        from test_duck import fixture

        with patch.object(ft.duck, "Adapter", side_effect=AssertionError("no device")):
            weight, traces, evidence = ft.prepare(None, self.root, None, True)
            self.assertEqual(weight["status"], "DEMO_ONLY")
            for name in "AB":
                self.assertEqual(traces[name].shape, (1400, 3))
                self.assertEqual(
                    evidence["residuals"][name]["capture_source"], "fixture"
                )
            self.assertTrue((traces["A"] != traces["B"]).any())
            wrong, _ = fixture(self.root / "wrong")
            with self.assertRaisesRegex(ValueError, "gravity"):
                ft.gyro_study.extract(wrong, ft.back.axes("x,-y,-z"), True)

    @unittest.skipUnless(SIM, "optional MuJoCo/NumPy")
    def test_matrix_keeps_one_reference_all_18_cells(self):
        import numpy as np

        a, b = np.ones((1400, 3)), np.zeros((1400, 3))
        with patch.object(ft, "simulate", side_effect=lambda job: job):
            report = ft.matrix({"mean_g": 2801}, {"A": a, "B": b}, 1)
        rows = report["rows"]
        self.assertEqual(len(rows), 18)
        self.assertEqual(
            {(j[0], j[2], j[4]) for j in rows},
            set(itertools.product(("stock", "input"), ("none", "A", "B"), ft.LABELS)),
        )
        for name, mass, label, trace, terrain, reference in rows:
            self.assertIs(reference, rows[0][-1])
            self.assertIs(trace, {"none": None, "A": a, "B": b}[label])
            self.assertEqual(mass, report["stock_mass_g"] if name == "stock" else 2801)
        self.assertFalse(report["motion_permitted"])
        self.assertFalse(report["hardware_output"])

    @unittest.skipUnless(SIM, "optional MuJoCo/NumPy")
    def test_joint_mass_and_residual_real_solver(self):
        from sim import plant
        from tools import check_loaded_f00 as loaded

        weight, traces, _ = ft.prepare(None, self.root, None, True)
        row = ft.simulate(
            ("input", weight["mean_g"], "A", traces["A"], "level", loaded.stock_gyro())
        )
        self.assertIs(plant.model, loaded.BASE_MODEL)
        self.assertAlmostEqual(row["mass_g"], 2850 + 1 / 3)
        self.assertEqual(row["guard"]["branch"], "strip")
        self.assertFalse(row["checks_pass"])
        self.assertIn("no_saturation", row["failed"])
        self.assertEqual(row["sides"], "RL")
        self.assertTrue(row["rest_tail"]["quiet_diagnostic"])


if __name__ == "__main__":
    unittest.main()

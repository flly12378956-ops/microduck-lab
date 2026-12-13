import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim.controller import BranchGuard
from sim.plant import model, targets, run, TERRAINS
from sim.study import compare_archive, summary


class Dynamics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()
        cls.flat = run()

    def test_scope(self):
        self.assertAlmostEqual(self.flat.mass, 2.824214718267, places=8)
        self.assertEqual(self.m.nmesh, 8)
        self.assertEqual(self.m.nu, 10)
        self.assertTrue(
            all(
                g.startswith(("L05_", "R05_", "floor"))
                for g in [self.m.geom(i).name for i in range(self.m.ngeom) if self.m.geom_contype[i]]
            )
        )
        self.assertFalse(self.flat.warnings)
        self.assertEqual(self.flat.qpos.shape, (1400, 17))

    def test_full_archives(self):
        expected = {
            "level": (4, 0.462636, None),
            "strip": (2, 0.411286, None),
            "pulse": (4, 0.768257, 5123),
        }
        for name in TERRAINS:
            with self.subTest(name=name):
                r = self.flat if name == "level" else run(name, name)
                ref = compare_archive(r, name)
                self.assertTrue(ref["match"], ref)
                metrics = summary(r)
                n, twist, over = expected[name]
                self.assertEqual(n, len(metrics["landings"]))
                self.assertEqual(over, metrics["first_twist_over_ms"])
                self.assertAlmostEqual(metrics["peak_twist_deg"], twist, places=4)
                self.assertEqual(metrics["warnings"], 0)
                self.assertIsNone(metrics["stop_s"])

    def test_no_oracle(self):
        guard = BranchGuard(self.m, self.flat.gyro)
        ref = targets(self.m, "level")
        for i in range(len(ref)):
            result = guard.tick(i, self.flat.gyro[i], ref[i].copy())
            np.testing.assert_array_equal(result, ref[i])
        self.assertIsNone(guard.branch)

    def test_timestamp_and_invalid_gyro(self):
        guard = BranchGuard(self.m, self.flat.gyro)
        with self.assertRaises(ValueError):
            guard.tick(1, self.flat.gyro[1], self.flat.controls[1])
        with self.assertRaises(ValueError):
            guard.tick(0, np.full(3, np.nan), self.flat.controls[0])

    def test_shared_prefix(self):
        g = BranchGuard(self.m, self.flat.gyro, trim=True)
        x = targets(self.m, "level")
        for name, (k, alt) in g.branches.items():
            self.assertTrue(k > 0, name)
            np.testing.assert_array_equal(x[:k], alt[:k])
            self.assertFalse(np.array_equal(x[k], alt[k]))

    def test_guard_sees_strip(self):
        g = BranchGuard(self.m, self.flat.gyro)
        r = run("strip", feedback=g)
        self.assertEqual(g.branch, "strip")
        self.assertLess(g.trigger, g.branches[g.branch][0])
        self.assertTrue(compare_archive(r, "strip")["match"])

    def test_bad_experiment(self):
        for kwargs in (
            {"delay_ms": 2.3},
            {"mu": float("nan")},
            {"terrain": "unknown"},
            {"gyro_trace": np.ones((5, 3))},
            {"noise_dps": float("inf")},
        ):
            with self.assertRaises(ValueError):
                run(**kwargs)

    def test_virtual_import(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s6"))
        try:
            import back
            import duck
            import gyro_study
            from test_duck import fixture

            with tempfile.TemporaryDirectory() as tmp:
                f, _ = fixture(Path(tmp))
                with self.assertRaises(duck.Stop):
                    gyro_study.extract(f, back.axes("x,y,z"), False)
                with self.assertRaises(ValueError):
                    gyro_study.extract(f, back.axes("x,-y,-z"), True)
                gyro, report = gyro_study.extract(f, back.axes("x,y,z"), True)
                self.assertEqual(gyro.shape, (1400, 3))
                self.assertEqual(report["capture_source"], "fixture")
                self.assertFalse(report["hardware_output"])
                self.assertTrue(np.isfinite(gyro).all())
        finally:
            sys.path.pop(0)

    def test_trim_demands_length_and_timing(self):
        g = BranchGuard(self.m, self.flat.gyro, trim=True)
        r = run("pulse", feedback=g)
        result = summary(r)
        self.assertEqual(g.branch, "trim")
        self.assertLess(g.trigger, g.branches["trim"][0])
        self.assertTrue(result["all_listed_checks"], result)
        self.assertGreaterEqual(min(v["length_mm"] for v in result["landings"]), 20)
        self.assertAlmostEqual(result["peak_twist_deg"], 0.459646, places=4)

    def test_guard_is_not_a_four_step_pass(self):
        g = BranchGuard(self.m, self.flat.gyro, trim=True)
        r = run("strip", feedback=g)
        result = summary(r)
        self.assertEqual(result["twist_screen"], "within")
        self.assertEqual(len(result["landings"]), 2)
        self.assertFalse(result["all_listed_checks"])

    def test_late_residual_never_rewinds(self):
        g = BranchGuard(self.m, self.flat.gyro, trim=True)
        for i in range(680):
            gyro = self.flat.gyro[i] + (8 if i >= 620 else 0)
            np.testing.assert_array_equal(
                g.tick(i, gyro, self.flat.controls[i]), self.flat.controls[i]
            )
        self.assertIsNone(g.branch)
        self.assertTrue(g.status()["too_late"])

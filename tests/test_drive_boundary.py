"""First clipping of an unchanged offline F00 reference."""

from importlib.util import find_spec
import os
import shutil
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("sim.drive_boundary"), "missing offline boundary"
        )
        from sim import drive_boundary
        import numpy as np

        self.b = drive_boundary
        self.d = np.zeros((3, 10))
        self.v = np.zeros_like(self.d)

    def test_fast_motoring_can_bind_before_the_largest_absolute_demand(self):
        # Axis 1 needs 50% of the cap. Axis 8 needs 20% of the intercept
        # at 75% of free speed, giving 80% torque retention or 95% supply.
        self.d[0, 1] = 0.719125
        self.d[1, 8] = -0.8085
        self.v[1, 8] = -0.75 * 6.5633333333
        self.d[2, 2] = 0.9
        result = self.b.limits(self.d, self.v)["unclipped"]
        for key, expected in (("torque_scale", 0.8), ("voltage_scale", 0.95)):
            k = result[key]
            self.assertAlmostEqual(k["required_scale"], expected)
            self.assertAlmostEqual(k["drop_fraction"], 1 - expected)
            self.assertEqual((k["axis"], k["time_ms"], k["binding"]), (8, 0.5, "speed"))
            self.assertEqual(k["demand_Nm"], -0.8085)
            self.assertEqual(k["velocity_rad_s"], self.v[1, 8])

    def test_braking_at_overspeed_uses_flat_cap_and_ties_choose_earliest(self):
        self.d[0, 9] = -0.719125
        self.v[0, 9] = 20
        self.d[1, 2] = 0.719125
        self.v[2, 3] = -20  # zero demand must not constrain the speed
        v = self.b.limits(self.d, self.v)
        for k in ("torque_scale", "voltage_scale"):
            a = v["unclipped"][k]
            self.assertEqual((a["axis"], a["time_ms"], a["binding"]), (9, 0, "cap"))
            self.assertAlmostEqual(a["required_scale"], 0.5)
            self.assertAlmostEqual(v["counted"][k]["required_scale"], 0.499999304710586)
        self.assertEqual(v["max_abs_velocity_rad_s"], 20)

    def test_saturation_tolerance_is_applied_before_the_speed_constraint(self):
        self.d[0, 3] = 0.0000005
        self.v[0, 3] = 6
        a = self.b.limits(self.d, self.v)
        self.assertGreater(a["unclipped"]["voltage_scale"]["required_scale"], 0.91)
        self.assertEqual(a["counted"]["voltage_scale"]["required_scale"], 0)
        self.assertIsNone(a["counted"]["voltage_scale"]["axis"])

    def test_rejects_clipped_nominal_samples_even_below_counter_tolerance(self):
        for demand, speed in ((1.4382505, 0), (-0.2, -7), (0.6, 6.1)):
            self.d[0, 0], self.v[0, 0] = demand, speed
            with self.subTest(demand=demand), self.assertRaises(ValueError):
                self.b.limits(self.d, self.v)

    def test_invalid_substep_arrays(self):
        for bad in (
            self.d[:, :-1],
            self.d[:0],
            self.d[0],
            self.d.astype(bool),
            self.d.astype(str),
            self.d * float("nan"),
            self.d.astype(complex),
        ):
            with self.assertRaises(ValueError):
                self.b.limits(bad, self.v)
            with self.assertRaises(ValueError):
                self.b.limits(self.d, bad)
        with self.assertRaises(ValueError):
            self.b.limits(self.d[:-1], self.v)

    def test_rails_contains_only_one_nominal_drive_per_background_and_floor(self):
        self.assertTrue(hasattr(self.b, "rails"))
        jobs = self.b.rails()
        self.assertEqual(len(jobs), 12)
        self.assertEqual(
            {(j.run.case["cluster"], j.run.case["terrain"]) for j in jobs},
            {(i, t) for i in range(4) for t in ("level", "pulse", "strip")},
        )
        for job in jobs:
            self.assertEqual(job.run.drive, self.b.DriveMargin())

    def test_never_derate_the_reference_or_ignore_an_unknown_profile(self):
        self.assertTrue(hasattr(self.b, "analyze"))
        from dataclasses import replace

        first = self.b.rails()[0]
        changed = replace(first.run, drive=self.b.DriveMargin(0.98))
        with self.assertRaises(ValueError):
            self.b.analyze(replace(first, run=changed), "e3")
        with self.assertRaises(ValueError):
            self.b.analyze(first, "custom")

    def test_all_substeps_and_original_screen_retained_on_e3(self):
        self.assertTrue(hasattr(self.b, "analyze"))
        first = self.b.rails()[0]
        result = self.b.analyze(first, "e3")
        a = result["limits"]
        self.assertEqual(a["substeps"], 28000)
        self.assertFalse(result["hardware_output"])
        self.assertEqual(result["nominal"]["saturation_substeps"], 0)
        self.assertEqual(result["nominal"]["duration_reasons"], [])
        peak = a["unclipped"]["torque_scale"]
        self.assertEqual(peak["axis"], 8)
        self.assertTrue(4200 <= peak["time_ms"] < 4210)
        self.assertAlmostEqual(abs(peak["demand_Nm"]), 1.2767892130, places=7)
        self.assertGreater(
            peak["required_scale"], a["counted"]["torque_scale"]["required_scale"]
        )

    @unittest.skipUnless(
        shutil.which("cc") and os.environ.get("MICRODUCK_NATIVE_PARITY") == "1",
        "opt in to the native F00 parity test",
    )
    def test_native_s40_first_saturation_is_bracketed_on_both_axes_of_the_sweep(self):
        self.assertTrue(hasattr(self.b, "analyze"))
        result = self.b.analyze(self.b.rails()[2], "s40", native=True)
        for key in ("torque_scale", "voltage_scale"):
            check = result["native"][key]
            self.assertGreater(check["below"]["saturation_substeps"], 0)
            self.assertEqual(
                check["below"]["first_sat_ms"], check["predicted_first_ms"]
            )
            self.assertEqual(check["above"]["saturation_substeps"], 0)
            self.assertTrue(check["above"]["same_states"])
            self.assertFalse(check["below"]["same_states"])

    def test_cli_rejects_non_nominal_and_duplicate_rows_before_any_simulation(self):
        self.assertTrue(hasattr(self.b, "main"))
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        for args in (
            ["--rows", "4"],
            ["--rows", "1", "1"],
            ["--rows", "1", "--native-rows", "3"],
        ):
            with self.subTest(args=args), redirect_stdout(StringIO()) as out:
                with (
                    redirect_stderr(StringIO()),
                    self.assertRaises(SystemExit) as exit_code,
                ):
                    self.b.main(args)
                self.assertEqual(exit_code.exception.code, 2)
                self.assertEqual(out.getvalue(), "")

    def test_model_limiter_brackets_the_speed_limited_counter_threshold(self):
        import mujoco as mj

        self.d[0, 3] = 0.8085
        self.v[0, 3] = 0.75 * 6.5633333333
        m = self.b.plant.model()
        data = mj.MjData(m)
        data.qvel[6:] = self.v[0]
        goal = (self.d[0] + 0.6 * self.v[0]) / 40
        for name, peak in self.b.limits(self.d, self.v)["counted"].items():
            for delta, expected in ((-1e-7, True), (1e-7, False)):
                drive = self.b.DriveMargin(**{name: peak["required_scale"] + delta})
                self.assertIs(drive.force_limit(m, data, goal, 0), expected)

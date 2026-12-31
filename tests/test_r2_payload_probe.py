"""Physical and timing checks for the fixed M34 payload comparison."""

from importlib.util import find_spec
import json
import shutil
import sys
import unittest

READY = all(find_spec(key) for key in ("mujoco", "numpy"))
if READY:
    import numpy as np
    from tools import r2_payload_probe as probe


@unittest.skipUnless(READY, "install the optional simulation dependencies")
class Payload(unittest.TestCase):
    def test_same_mass_different_center_in_both_frames(self):
        # Hand budget in the neutral CAD frame. The default model has a
        # 3.5 mm floor offset and a 200 mm trunk origin in that frame.
        for name, whole, local in [
            (
                "fresh",
                [16.967588, -1.480055, 168.113446],
                [26.692905, -2.538313, 16.116419],
            ),
            (
                "point",
                [18.158397, -1.744801, 167.356357],
                [28.741940, -2.993864, 14.813689],
            ),
        ]:
            with self.subTest(name=name):
                model = probe.model(name)
                data = probe.properties(model)
                self.assertAlmostEqual(data["whole_mass_g"], 2886.55331705)
                self.assertAlmostEqual(data["trunk_mass_g"], 1677.53737318)
                self.assertAlmostEqual(model.body_subtreemass[1] * 1000, 2886.55331705)
                np.testing.assert_allclose(
                    data["whole_cad_mm"], whole, atol=1e-6, rtol=0
                )
                np.testing.assert_allclose(
                    data["trunk_local_mm"], local, atol=1e-6, rtol=0
                )
                np.testing.assert_allclose(
                    data["trunk_cad_mm"], np.add(local, [0, 0, 200]), atol=1e-6, rtol=0
                )

    def test_tensor_rotated_back_to_trunk_axes_and_independent_controls(self):
        # Include off-diagonal terms to catch a sign error in the axis shift.
        reference = probe.model("fresh")
        point = probe.model("point")
        props = probe.properties
        expected = [
            [0.0080702674, -0.0001746391, -0.0012322240],
            [-0.0001746391, 0.0125041118, 0.0003976861],
            [-0.0012322240, 0.0003976861, 0.0098887112],
        ]
        np.testing.assert_allclose(
            props(point)["trunk_tensor_kg_m2"], expected, atol=5e-9, rtol=0
        )
        for kind, center, inertia in [
            ("com_only", point, reference),
            ("inertia_only", reference, point),
        ]:
            trial = probe.model(kind)
            np.testing.assert_allclose(
                trial.body_ipos, center.body_ipos, rtol=0, atol=1e-14
            )
            np.testing.assert_allclose(
                props(trial)["trunk_tensor_kg_m2"],
                props(inertia)["trunk_tensor_kg_m2"],
                rtol=0,
                atol=1e-14,
            )
        for field in ("body_iquat", "body_inertia", "body_ipos"):
            np.testing.assert_array_equal(
                getattr(point, field)[2:], getattr(reference, field)[2:]
            )
        for field in ("body_mass", "key_ctrl", "geom_friction", "actuator_gainprm"):
            np.testing.assert_array_equal(
                getattr(point, field), getattr(reference, field)
            )
        with self.assertRaises(ValueError):
            probe.model("unknown")


@unittest.skipUnless(
    READY and sys.platform == "linux" and shutil.which("cc"), "Linux simulation with cc"
)
class FixedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(json.dumps(probe.report(), allow_nan=False))

    def test_original_requests_and_delivered_references(self):
        report = self.report
        for flag in (
            "policy_replayed",
            "real_motion_data",
            "authorizes_motion",
            "hardware_output",
        ):
            self.assertIs(report[flag], False)
        self.assertEqual(report["point_cad_mm"], [107, 0, 171.5])
        self.assertAlmostEqual(report["added_g"], 57.66785)
        self.assertAlmostEqual(report["models"]["r2"]["whole_mass_g"], 2828.88546705)
        self.assertEqual([row["fresh_row"] for row in report["rows"]], [529, 530, 533])
        self.assertEqual([row["planned"] for row in report["rows"]], [12, 2, 6])
        self.assertEqual(
            [row["trigger_ms"] for row in report["rows"]], [None, 4330, 5980]
        )
        self.assertEqual(
            [row["applied_ms"] for row in report["rows"]], [None, 4357, 6267]
        )
        self.assertEqual(
            [row["terrain"] for row in report["rows"]], ["level", "level", "strip"]
        )
        for row in report["rows"]:
            for result in row["variants"].values():
                self.assertIsNone(result["stop_s"])
                self.assertEqual(result["warnings"], 0)
                self.assertEqual(len(result["steps_mm"]), row["planned"])
                self.assertEqual(len(result["intervals_ms"]), row["planned"] - 1)
        full = report["rows"][0]
        self.assertEqual(full["variants"]["fresh"]["errors"], [])
        self.assertAlmostEqual(
            full["variants"]["fresh"]["twist_deg"], 0.432800, places=5
        )
        self.assertAlmostEqual(
            full["variants"]["point"]["twist_deg"], 0.498262, places=5
        )

    def test_clipping_is_distinct_from_requested_torque(self):
        # Expected values from independent 0.5 ms Python replays.
        two = self.report["rows"][1]
        old = two["variants"]["fresh"]
        self.assertEqual(old["errors"], ["saturation"])
        self.assertEqual(old["peak_axis"], "left_knee")
        self.assertAlmostEqual(old["peak_demand_Nm"], 1.284469859, places=8)
        self.assertAlmostEqual(old["peak_applied_Nm"], 1.28435725, places=8)
        self.assertAlmostEqual(old["slip_mm"], 0.764958, places=5)
        for name, count, first in [
            ("fresh", 1, 3847.0),
            ("com_only", 222, 3543.5),
            ("inertia_only", 0, None),
            ("point", 213, 3543.5),
        ]:
            result = two["variants"][name]
            self.assertEqual(result["saturation_substeps"], count)
            self.assertEqual(result["first_sat_ms"], first)

    def test_support_screens_can_disagree_on_the_same_trajectory(self):
        two, six = self.report["rows"][1:]
        six_old = six["variants"]["fresh"]
        self.assertEqual(six_old["first_over_ms"], 6480)
        self.assertEqual(six_old["errors"], ["twist"])
        self.assertEqual(six_old["saturation_substeps"], 0)
        self.assertAlmostEqual(six_old["twist_deg"], 0.567129, places=5)
        self.assertAlmostEqual(
            six["variants"]["point"]["twist_deg"], 0.557780, places=5
        )
        self.assertIn("twist_by_screen_deg", six_old)
        self.assertLess(six_old["twist_by_screen_deg"]["filled"], 0.5)
        self.assertGreater(six_old["twist_by_screen_deg"]["raw"], 0.5)
        self.assertEqual(six_old["landing_ms"][4], 6494)
        self.assertEqual(six["variants"]["point"]["first_over_ms"], 5184)
        isolated = two["variants"]["com_only"]
        self.assertIsNone(isolated["first_over_ms"])
        self.assertGreater(isolated["twist_by_screen_deg"]["filled"], 0.5)
        self.assertLess(isolated["twist_by_screen_deg"]["raw"], 0.5)
        self.assertEqual(isolated["errors"], ["saturation", "twist"])

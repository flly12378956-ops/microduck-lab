"""Synthetic dimensions only. No mesh, devices or movement."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tools import r2_hip_budget as budget


def nominal(**extra):
    row = dict(
        head_diameter_mm="5.70",
        head_top_mm="2.15",
        washer_diameter_mm="7.00",
        washer_top_mm="0.50",
        xy_error_mm=0,
        z_error_mm=0,
        frame_error_mm=0,
        index_error_deg=0,
    )
    return dict(row, **extra)


class BudgetTests(unittest.TestCase):
    def test_missing_or_unknown_side_never_uses_default_dimensions(self):
        blank = budget.evaluate(budget.template())
        self.assertEqual(len(blank["left"]["missing"]), 8)
        row = nominal(frame_error_mm=None)
        result = budget.evaluate({"left": row})
        self.assertEqual(result["left"]["missing"], ["frame_error_mm"])
        for side in ("left", "right"):
            self.assertEqual(result[side]["status"], "unknown")
            self.assertNotIn("head", result[side])
        self.assertFalse(result["hardware_output"])
        self.assertFalse(result["authorizes_motion"])

    def test_nominal_uses_conservative_cylinder_bounds(self):
        value = budget.evaluate({"left": nominal(), "right": nominal()})
        for side in ("left", "right"):
            row = value[side]
            self.assertEqual(row["status"], "model_gap_only")
            self.assertEqual(row["head"]["margin_mm"], "0.336651")
            self.assertEqual(row["washer"]["margin_mm"], "0.999999")
        small = nominal(head_diameter_mm="5", head_top_mm="2")
        self.assertEqual(budget.evaluate({"left": small})["left"], value["left"])

    def test_rounds_index_error_up_and_rejects_an_uncovered_angle(self):
        cases = [
            ("0", "0.336651"), ("0.000001", "0.336247"), ("1", "0.336247"),
            ("1.0001", "0.335261"), ("3.0001", "0.334021"), ("7.5", "0.326353"),
        ]
        for angle, mm in cases:
            actual = budget.evaluate({"left": nominal(index_error_deg=angle)})["left"]
            self.assertEqual(actual["head"]["margin_mm"], mm)
        outside = budget.evaluate({"right": nominal(index_error_deg="7.500001")})["right"]
        self.assertEqual(outside["status"], "uncovered_angle")
        self.assertNotIn("head", outside)

    def test_cross_axis_norm_and_frame_are_separate(self):
        row = nominal(head_diameter_mm="5.78", head_top_mm="2.200",
                      xy_error_mm="0.020", z_error_mm="0.030", frame_error_mm="0.010")
        head = budget.evaluate({"left": row})["left"]["head"]
        self.assertEqual(head["radial_mm"], "0.060000")
        self.assertEqual(head["axial_mm"], "0.080000")
        self.assertEqual(head["margin_mm"], "0.226651")

    def test_projection_budget_also_accounts_for_washer(self):
        row = nominal(washer_diameter_mm="9.2", frame_error_mm="0.05")
        result = budget.evaluate({"left": row})["left"]
        self.assertEqual(result["status"], "model_gap_only")
        self.assertGreater(float(result["washer"]["margin_mm"]), 0.28)
        row.update(washer_diameter_mm="10.4")
        result = budget.evaluate({"right": row})["right"]
        self.assertEqual(result["status"], "bound_exhausted")
        self.assertLess(float(result["washer"]["margin_mm"]), 0)

    def test_more_angular_uncertainty_cannot_turn_exhausted_into_positive(self):
        one = nominal(index_error_deg="1", z_error_mm="0.349772")
        three = nominal(index_error_deg="3", z_error_mm="0.349772")
        result = budget.evaluate({"left": one, "right": three})
        self.assertEqual(result["left"]["status"], "bound_exhausted")
        self.assertEqual(result["right"]["status"], "bound_exhausted")

    def test_strictly_positive_only_and_no_rounding_down_of_half_diameter(self):
        left = nominal(frame_error_mm="0.336651")
        right = nominal(head_diameter_mm="5.700001")
        result = budget.evaluate({"left": left, "right": right})
        self.assertEqual(result["left"]["head"]["margin_mm"], "0.000000")
        self.assertEqual(result["left"]["status"], "bound_exhausted")
        self.assertEqual(result["right"]["head"]["radial_mm"], "0.000001")
        self.assertEqual(result["right"]["head"]["margin_mm"], "0.336650")
        self.assertFalse(result["authorizes_motion"])

    def test_malformed_units_and_duplicates_fail_closed(self):
        for bad in (False, -1, "0.0000001", "NaN", "1.5mm", "1e-3", [], {}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                budget.evaluate({"left": nominal(z_error_mm=bad)})
        for row in (nominal(typo=2), nominal(head_top_mm="0.3"), nominal(head_diameter_mm="0")):
            with self.assertRaises(ValueError):
                budget.evaluate({"right": row})
        for raw in ('{"left": {}, "left": {}}', '{"left": {"z_error_mm": NaN}}', '{"other": {}}'):
            with self.assertRaises(ValueError):
                budget.evaluate(budget.loads(raw))

    def test_stdin_is_structured_and_never_authorizes_motion(self):
        raw = json.dumps({"left": nominal(), "right": nominal()}).replace('"5.70"', "5.70")
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO(raw)), redirect_stdout(output):
            self.assertEqual(budget.main(["--stdin"]), 0)
        record = json.loads(output.getvalue())
        self.assertFalse(record["authorizes_motion"])
        self.assertFalse(record["hardware_output"])
        self.assertEqual(record["left"]["head"]["margin_mm"], "0.336651")

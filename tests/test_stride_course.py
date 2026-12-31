"""Do not let a short return or damping get printed as completion."""

from importlib.util import find_spec
import unittest
import os


class Course(unittest.TestCase):
    def row(self):
        return dict(
            arm="m29",
            dist=[21.2] * 2,
            intervals=[655],
            errors=[],
            req=4330,
            reason="joint_forward_warning",
            twist=0.3,
            slip=0.82,
            sat=0,
            first_sat=None,
            hardware_output=False,
            planned=2,
            outcome="short",
            physical=dict(dx_mm=41.0, dy_mm=1.0),
        )

    def test_no_invented_success(self):
        from tools import stride_course as c

        r = self.row()
        self.assertEqual(c.guard_line("demo", "level", 0.9, r)["outcome"], "short")
        with self.assertRaises(ValueError):
            c.guard_line("demo", "level", 0.9, dict(r, outcome="complete"))
        with self.assertRaises(ValueError):
            c.guard_line("demo", "level", 0.9, dict(r, hardware_output=True))

    def test_saturated_finish_is_failed(self):
        from tools import stride_course as c

        r = dict(
            self.row(),
            planned=12,
            dist=[22.0] * 12,
            intervals=[655] * 11,
            sat=3,
            first_sat=3651.0,
            errors=["saturation"],
            outcome="failed",
        )
        item = c.guard_line("demo", "pulse", 0.90, r)
        self.assertEqual(item["saturation_substeps"], 3)
        self.assertEqual(item["outcome"], "failed")
        self.assertIn("3651", c.describe(item))
        with self.assertRaises(ValueError):
            c.guard_line(
                "demo", "pulse", 0.90, dict(r, outcome="complete", errors=[], req=None)
            )

    def test_denied_inputs(self):
        from tools import stride_course as c

        for key in ("real", "launch", "", "tty", "motor"):
            with self.assertRaises(ValueError):
                list(c.examples(key, None))

    def test_unhandled_alarm_never_displays_a_pass(self):
        from tools import stride_course as c

        r = dict(
            self.row(),
            planned=12,
            dist=[22.0] * 12,
            intervals=[650] * 11,
            req=11600,
            errors=[],
            outcome="failed",
        )
        item = c.guard_line("demo", "level", 1.0, r)
        self.assertIn("unhandled_alarm", item["failures"])
        self.assertEqual(r["errors"], [])

    @unittest.skipUnless(
        all(find_spec(k) for k in ("numpy", "mujoco"))
        and os.getenv("MICRODUCK_NATIVE_PARITY") == "1",
        "opt-in native integration",
    )
    def test_fixed_profiles_have_no_protective_return(self):
        from tools import stride_course as c

        pair = c.examples("light", None)
        old, new = next(pair), next(pair)
        self.assertFalse(new["protective_return"])
        self.assertEqual(old["failures"], ["twist"])
        self.assertEqual(new["outcome"], "complete")
        self.assertLess(new["twist_deg"], 0.45)

    @unittest.skipUnless(
        all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies"
    )
    def test_blind_corner_is_a_counterexample(self):
        from tools import stride_course as c

        item = next(c.examples("coverage", None))
        self.assertEqual(item["outcome"], "failed")
        self.assertIn("漏检", c.describe(item))
        self.assertTrue(item["detail"]["unchanged"])
        self.assertEqual(item["detail"]["joint_veto"], "floor_close")
        self.assertIn("floor_close", c.describe(item))

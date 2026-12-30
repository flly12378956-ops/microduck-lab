"""Exercise import and cross-validation of offline stationary sessions."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(k) for k in ("mujoco", "numpy")), "lab packages")
class Field(unittest.TestCase):
    def setUp(self):
        from tools import stream_field as sf

        self.sf = sf

    def test_mass_bounds_do_not_overstate_scale_resolution(self):
        f = self.sf
        report = f.field.weigh_in.measure(
            "single", [1], [(2850,), (2851,), (2850,)], demo=True
        )
        a = f.masses(report, 2)
        self.assertAlmostEqual(a["model"], 2828.885467, 4)
        self.assertAlmostEqual(a["mean"], 2850 + 1 / 3)
        self.assertEqual((a["min"], a["max"]), (2847.5, 2853.5))
        b = dict(report, mode="four")
        self.assertEqual(f.masses(b, 2)["max"], 2861)
        for err in (None, 0, False, float("nan"), float("inf"), -1, 501):
            with self.assertRaises(ValueError):
                f.masses(b, err)
        for bad in (
            dict(report, mean_g=2850),
            dict(report, notes=["fail"]),
            dict(report, mode="other"),
            dict(report, rounds_g=[3155] * 3, mean_g=3155),
        ):
            with self.assertRaises(ValueError):
                f.masses(bad, 1)

    def test_stationary_cross_validation_preserves_order_and_never_uses_current_stream_calibration(
        self,
    ):
        f = self.sf
        a = f.np.arange(7200 * 3, dtype=float).reshape(-1, 3) * 1e-5
        b = f.np.ascontiguousarray(a[::-1] * 2)
        pairs = f.cross({"A": a, "B": b})
        self.assertEqual(set(pairs), {"A_to_B", "B_to_A"})
        for ks, x, y in (("A_to_B", a, b), ("B_to_A", b, a)):
            sig = pairs[ks]
            f.np.testing.assert_array_equal(sig.even, y[:2800:2])
            f.np.testing.assert_array_equal(sig.odd, y[1:2800:2])
            f.np.testing.assert_allclose(sig.stats.bias, x[:7000].mean(0))
            self.assertFalse(sig.even.flags.writeable)
            self.assertEqual(sig.stats.lag_ticks, 1)
        for wrong in (
            {"A": a},
            {"A": a, "B": a.copy()},
            {"A": a, "B": a[:6999]},
            {"A": a, "B": a.copy() + float("nan")},
        ):
            with self.assertRaises(ValueError):
                f.cross(wrong)

    def test_synthetic_both_paths_record_timing_fault(self):
        f = self.sf
        with TemporaryDirectory() as d:
            folder = Path(d)
            weight, data, details = f.inputs(None, folder, None, True)
        self.assertEqual(weight["source"], "synthetic_demo")
        self.assertEqual(len(data), 2)
        self.assertEqual(len(f.cross(data)), 2)
        self.assertFalse(f.permitted(details, False))
        self.assertTrue(f.permitted(details, True))
        for info in details["timeline"].values():
            self.assertEqual(info["status"], "RECHECK")
            self.assertEqual(info["fault"]["reason"], "receive_delay")
            self.assertFalse(info["hardware_output"])
            self.assertEqual(info["planner_clock"], "synthetic_100_hz")

    def test_no_real_data_when_clock_is_invalid_or_synthetic_or_duplicate(self):
        f = self.sf
        ok = dict(
            status="OBSERVED",
            fault=None,
            planner_clock="recorded_wake",
            hardware_output=False,
            authorizes_motion=False,
            samples=9000,
            ticks=4500,
        )
        x = dict(source="stationary_archives", timeline=dict(A=ok, B=ok))
        self.assertTrue(f.permitted(x, False))
        self.assertFalse(f.permitted(x, True))
        for row in (
            dict(ok, planner_clock="synthetic_100_hz"),
            dict(ok, samples=600),
            dict(ok, authorizes_motion=True),
            dict(ok, status="RECHECK"),
            dict(ok, fault={"reason": "noise"}),
        ):
            self.assertFalse(f.permitted(dict(x, timeline=dict(A=ok, B=row)), False))
        self.assertFalse(f.permitted(dict(x, timeline=dict(A=ok)), False))

    def test_task_count_excludes_safety_claims(self):
        f = self.sf
        jobs = f.grid()
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(len(jobs), 72)
        self.assertEqual({k[2] for k in jobs}, {0, 4, 8})
        self.assertEqual({k[3] for k in jobs}, {"level", "pulse", "strip"})
        with (
            TemporaryDirectory() as d,
            patch.object(f.field, "ROOT", Path(d).resolve()),
        ):
            with self.assertRaises(ValueError):
                f.field.locations(None, None, Path(d) / "public", True)


if __name__ == "__main__":
    unittest.main()

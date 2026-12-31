"""Offline M22 refit. Verify a new sensor bank, no changes to its input grid."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class Refit(unittest.TestCase):
    def test_policy_changes_only_bank(self):
        from tools import stream_trial as trial
        from sim import stride_relief as r

        for a, b in [("m21", "m22"), ("m21f", "m22f")]:
            old = trial.manifest(a, ["bench"], 1, 1)
            new = trial.manifest(b, ["bench"], 1, 1)
            self.assertEqual(trial.profile(a), "m18")
            self.assertEqual(trial.profile(b), "m21")
            for key in ("primary", "secondary"):
                self.assertNotEqual(old[key], new[key])
            for key in ("input_sha", "sources", "expected", "reference"):
                self.assertEqual(old[key], new[key])
            self.assertIs(trial.reference(b), r.motion(12))

    def test_exact_motion_and_calibration_sets(self):
        import numpy as np
        from sim import stride_aug as aug, stride_relief as relief, stride_routes as rr

        self.assertIs(aug.reference("m21"), relief.motion(12))
        self.assertIs(aug.reference("m18"), rr.plan("m18", 12))
        for flag, total in ((True, 702), (False, 1296)):
            grid = list(aug.grid(first=flag))
            self.assertEqual(len(grid), total)
            self.assertTrue(
                all(row.name == ("fit" if flag else "augment") for row in grid)
            )
            self.assertTrue(all("seed" not in row.case for row in grid))
            x = np.zeros((2, 2800, 3))
            ids = np.array([1, 2])
            self.assertNotEqual(
                aug.stamp_for("m18", ids, x, flag), aug.stamp_for("m21", ids, x, flag)
            )

    def test_one_rejected_fixture_is_not_part_of_training(self):
        from sim import stride_aug as aug
        from unittest.mock import patch
        from types import SimpleNamespace
        import numpy as np

        with (
            patch.object(
                aug.fast,
                "rollout",
                return_value=SimpleNamespace(
                    readings=lambda: self.fail("used rejected trace"),
                    audit=dict(
                        landing_exact_mm=[21.0] * 11 + [19.99999], slip_exact_mm=1.0
                    ),
                    extra=lambda: {},
                ),
            ) as m,
            patch.object(aug.score, "motion", return_value=dict(duration_reasons=[])),
        ):
            row, trace = aug.single(next(aug.grid()), plan="m21")
        self.assertFalse(row["accepted"])
        self.assertIsNone(trace)
        self.assertEqual(row["exact_errors"], ["step_length"])
        np.testing.assert_array_equal(m.call_args.args[1].walk, aug.reference("m21"))

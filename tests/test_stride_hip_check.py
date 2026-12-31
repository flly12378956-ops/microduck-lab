"""Offline R2 posterior hip check. No CAD or machine connections."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy") and find_spec("mujoco"), "lab dependencies")
class HipGridTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        from tools import stride_hip_check

        self.probe = stride_hip_check
        self.poses = np.zeros((28001, 17), dtype=float)
        self.poses[:, 3] = 1.0

    def test_closed_domain_and_wrong_axis(self):
        q = self.poses
        q[0, 7], q[-1, 12] = -0.125, 0.125
        q[18, 13] = 0.35
        record = self.probe.summarize_poses(q)
        self.assertFalse(record["authorizes_motion"])
        self.assertFalse(record["hardware_output"])
        self.assertEqual(record["left"]["range_rad"], [-0.125, 0.0])
        self.assertEqual(record["right"]["range_rad"], [0.0, 0.125])
        for side in ("left", "right"):
            item = record[side]
            self.assertTrue(item["covered"])
            # Ceiling of (9.852 mm x 0.00005 + 0.000002 mm) in nm.
            self.assertEqual(item["grid_floor_nm"] - item["lower_nm"], 495)
            self.assertGreater(item["lower_nm"], 330000)

    def test_between_logged_poses_is_not_ignored(self):
        q = self.poses
        q[2, 12] = -0.1250001
        q[27999, 7] = 0.1250001
        result = self.probe.summarize_poses(q)
        for side in ("left", "right"):
            self.assertFalse(result[side]["covered"])
            self.assertIsNone(result[side]["lower_nm"])

    def test_wrong_inputs_are_rejected(self):
        q = self.poses
        for bad in (q[1::20], q[:, 7:], q[:-1], q * 0):
            with self.assertRaises(ValueError):
                self.probe.summarize_poses(bad)
        q[200, 1] = float("nan")
        with self.assertRaises(ValueError):
            self.probe.summarize_poses(q)

    def test_route_and_ground_validation(self):
        for route, terrain in (("13", "strip"), ("12", "other"), ("hold", "level")):
            with self.assertRaises(ValueError):
                self.probe.replay(route, terrain)

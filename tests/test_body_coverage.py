"""Static blind spots must remain visible in the offline comparison."""

import unittest

import numpy as np

from sim.body_sensor import Sensor
from sim.sightline import Box
from vision.body_ranges import analyze


class BlindSpots(unittest.TestCase):
    def test_opaque_corner_inside_lane_is_indistinguishable_from_clear(self):
        from tools.body_coverage import corner

        result = corner()
        self.assertLess(result["ray_side_limit_mm"], 84)
        self.assertAlmostEqual(result["front_gap_mm"], 40)
        self.assertTrue(result["unchanged"])
        self.assertEqual(result["joint_veto"], "floor_close")
        self.assertIsNone(result["rigid_veto"])

    def test_rigid_mount_can_confuse_flat_top_with_floor_height(self):
        q = np.r_[0, 0, 0.2, 1.0, 0, 0, 0]
        raised = q.copy()
        raised[2] += 0.020
        plateau = Box(0.105, 0.5, 1.0, 0.020, 0.7)
        sensor = Sensor(6, 0)
        clear = sensor.sample(0, q)
        self.assertEqual(sensor.sample(0, raised, (plateau,)), clear)
        self.assertIsNone(analyze(clear, 6).fault)

    def test_grazing_hits_must_not_be_explained_by_incompatible_planes(self):
        rng = np.random.default_rng(31122026)
        for j in range(425):
            a = rng.uniform(-0.15, 0.15)
            x, y = rng.uniform([0.160, -0.100], [0.460, 0.100])
            if j not in (10, 90, 424):
                continue
            q = (0, 0, 0.2, np.cos(a / 2), 0, 0, np.sin(a / 2))
            u, v = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
            s = Sensor(6, 33122 + j)
            box = Box(u - 0.015, v + 0.015, 0.030, 0.020)
            self.assertIsNone(analyze(s.sample(20 * j, q), 6).fault)
            hit = analyze(s.sample(20 * j, q, (box,)), 6)
            self.assertEqual(hit.fault, "body_mismatch", j)

    def test_a_single_plane_within_the_range_bounds_stays_possible(self):
        from vision.body_ranges import directions, plane_conflict

        rng = np.random.default_rng(9975)
        for pitch in range(13):
            for _ in range(12):
                n = np.r_[rng.uniform(-0.07, 0.07, 2), 1.0]
                n /= np.linalg.norm(n)
                floor = -rng.uniform(107.0, 130.0) / (directions(pitch) @ n)
                # Simultaneous extreme errors in either direction must be allowed.
                noisy = floor + rng.choice((-3.0, 3.0), size=165)
                self.assertFalse(plane_conflict(noisy))

    def test_extra_geometries_have_empty_controls_and_paired_observations(self):
        from tools.body_coverage import coverage

        paired = coverage(24, varied=True)
        self.assertEqual(paired["rigid_clear_vetoes"], 0)
        for i in range(3):
            self.assertLessEqual(paired["identical_to_clear"][i], paired["compatible"][i])
            self.assertLessEqual(paired["compatible"][i], paired["rigid_misses"][i])

    def test_same_footprints_as_previous_experiment(self):
        from tools.body_coverage import coverage
        from tools.floor_replay import coverage as previous

        results = coverage(16)
        old = previous(16)
        for key in ("per_height", "heights_mm", "floor_misses", "clear_vetoes"):
            self.assertEqual(results[key], old[key])
        self.assertEqual(results["rigid_clear_vetoes"], 0)
        for equal, missed in zip(results["identical_to_clear"], results["rigid_misses"]):
            self.assertLessEqual(equal, missed)


if __name__ == "__main__":
    unittest.main()

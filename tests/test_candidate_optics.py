"""Pure geometry exercises. No credentials, photos or instruments."""

import unittest

import numpy as np

from sim.sightline import Box, Camera, FOCAL
from tools import candidate_optics as optics


class OpticsTest(unittest.TestCase):
    def setUp(self):
        self.pose = np.array([0.0, 0.0, 0.20, 1.0, 0.0, 0.0, 0.0])
        self.box = Box(0.580, 0.05, 0.10, 0.04)

    def test_zero_pitch_matches_the_existing_camera(self):
        pts = Box(0.580, 0.05, 0.10, 0.04).points()
        vec = optics.local(self.pose[None], pts[None])
        for portrait in (False, True):
            expected = Camera(portrait).project(self.pose, pts)
            seen = optics.project(vec, 0, portrait)[0]
            np.testing.assert_allclose(seen, expected[:, :2], atol=1e-9)

    def test_tilt_moves_unchanged_target_upward(self):
        vec = np.array([[[1.0, 0, 0], [1.0, 0, -np.tan(np.deg2rad(20))]]])
        pts = optics.project(vec, 20, False)[0]
        np.testing.assert_allclose(pts[1], [479.5, 269.5])
        self.assertAlmostEqual(pts[0, 1], 269.5 - FOCAL * np.tan(np.deg2rad(20)))

    def test_late_box_is_hidden_but_exact_crossing_remains_possible(self):
        p = self.pose.copy()
        p[0] = 0.22
        vec = optics.local(p[None], Box(0.580, 0.05, 0.10, 0.04).points()[None])
        for portrait in (False, True):
            self.assertLess(optics.box_room(vec, 0, portrait)[0], 0)
            self.assertGreater(optics.box_room(vec, 30, portrait)[0], 0)
        self.assertGreater(optics.box_room(vec, 15, True)[0], 0)
        self.assertLess(optics.box_room(vec, 15, False)[0], 0)

    def test_wrong_half_space_and_side_clip_are_not_visibility(self):
        with self.assertRaises(ValueError):
            optics.project(np.array([[[-0.01, 0, 0]]]), 0, False)
        with self.assertRaises(ValueError):
            optics.box_room(np.array([[[0.1, 1.0, -0.2]]]), 0, False)

    def test_lower_emitter_uses_body_rotation_and_opaque_box(self):
        box = Box(0.580, 0.05, 0.10, 0.04)
        p = self.pose.copy()
        p[0] = 0.22
        d = np.array([[1.0, 0.0, -0.35]])
        d /= np.linalg.norm(d)
        self.assertGreater(optics.near_return(p, box, d)[0], 20)
        p[3:7] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
        self.assertEqual(optics.near_return(p, box, d)[0], 0.0)
        self.assertEqual(optics.near_return(self.pose, None, d)[0], 0.0)

    def test_uncertainty_claim_requires_a_robust_first_return(self):
        p = self.pose.copy()
        p[0] = 0.22
        rays = optics.fan()
        nominal = optics.near_return(p, self.box, rays)
        margin = optics.certified_margin(p, self.box, rays)
        self.assertEqual(len(margin), 165)
        self.assertGreater((margin > 0).sum(), 0)
        self.assertTrue((nominal >= margin).all())
        self.assertTrue((optics.certified_margin(p, None, rays) == 0).all())
        thin = Box(0.580, 0.05, 0.10, 0.005)
        self.assertTrue((optics.certified_margin(p, thin, rays) == 0).all())

    def test_occlusion_does_not_disappear_when_pitched(self):
        square = np.array([[[100.0, 100.0], [200, 100], [200, 200], [100, 200]]])
        self.assertEqual(optics.overlap(square, square, False), 1)
        self.assertEqual(optics.overlap(square, square + 150, False), 0)

    def test_published_late_frame_is_a_counterfactual(self):
        from sim.candidate_scene import case

        src = case("late_box", 71524322)
        poses = np.tile(self.pose, (1400, 1))
        poses[:, 0] = 0.22
        record = optics.inspect(src, poses)
        w = record["views"]
        self.assertEqual(w["landscape"]["tilts"][0]["box_any"], 0)
        self.assertEqual(w["portrait"]["tilts"][15]["both"], 67)
        self.assertEqual(record["echo"]["sampled_ms"], 10660)
        self.assertAlmostEqual(
            record["center_mm"][0], (src.start_x - 0.22 - 0.1522) * 1000
        )
        self.assertLess(record["center_mm"][20], record["center_mm"][0])
        self.assertNotIn("command", record)

    def test_portrait_bands_are_raw_unclipped_projection_coordinates(self):
        from sim.candidate_scene import case

        src = case("late_box", 71524322)
        q = np.tile(self.pose, (1400, 1))
        q[:, 0] = 0.22
        wide = optics.portrait_bands(src, q, 15)
        half = optics.portrait_bands(src, q, 15, half=True)
        self.assertEqual(wide.shape, (280, 5))
        self.assertEqual(wide[213, 0], 10650)
        self.assertTrue(np.isnan(wide[:213, 3:]).all())
        self.assertTrue((wide[213:, 3] > wide[213:, 2]).all())
        np.testing.assert_allclose(half[:, 1:], wide[:, 1:] / 2 - 0.25)
        self.assertEqual(half[213, 0], 10650)
        with self.assertRaises(ValueError):
            optics.portrait_bands(src, q[1:], 15)


if __name__ == "__main__":
    unittest.main()

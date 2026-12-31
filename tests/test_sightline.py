"""Synthetic geometry, independent sector observations and delayed pixels."""

from importlib.util import find_spec
import math
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "cv2")), "install lab dependencies"
)
class Projection(unittest.TestCase):
    def setUp(self):
        from sim import sightline as s

        self.s = s
        self.pose = (0, 0, 0.2, 1, 0, 0, 0)

    def test_diagonal_fov_principal_point_and_rotation(self):
        import numpy as np

        s = self.s
        self.assertAlmostEqual(s.FOCAL, 495.876631, places=5)
        for portrait in (False, True):
            cam = s.Camera(portrait)
            centre = np.asarray(s.OFFSET) + [0.0, 0.0, 0.2]
            pts = centre + np.array([[1, 0, 0], [1, 0.1, 0], [1, 0, 0.1]])
            a = cam.project(self.pose, pts)
            np.testing.assert_allclose(a[0], [(cam.w - 1) / 2, (cam.h - 1) / 2, 1])
            self.assertLess(a[1, 0], a[0, 0])
            self.assertLess(a[2, 1], a[0, 1])
            rot = (0.1, 0.1, 0.2, math.sqrt(0.5), 0, 0, math.sqrt(0.5))
            p = cam.project(
                rot, [[0.1 - s.OFFSET[1], 1.1 + s.OFFSET[0], 0.2 + s.OFFSET[2]]]
            )
            np.testing.assert_allclose(p[0], a[0], atol=1e-10)

    def test_actual_marker_decoder_not_geometry_as_range(self):
        s = self.s
        for portrait in (False, True):
            cam = s.Camera(portrait)
            scene = s.Scene("approach", 22)
            image = cam.expose(self.pose, scene, 0)
            self.assertEqual(image.shape, (cam.h, cam.w))
            obs = cam.read(10, image, scene.target)
            self.assertEqual(obs.target, "tag:12")
            self.assertAlmostEqual(obs.z, scene.tag(0)[0] - s.OFFSET[0], delta=0.025)
            self.assertIsNone(cam.read(10, image, 7).target)
            self.assertIsNone(cam.read(10, image * 0, scene.target).target)

    def test_box_below_image_and_in_swept_corridor(self):
        import numpy as np

        s = self.s
        visible = s.Scene("approach", 331)
        hidden = s.Scene("low_box", 331)
        for portrait in (False, True):
            cam = s.Camera(portrait)
            np.testing.assert_array_equal(
                cam.expose(self.pose, visible, 0), cam.expose(self.pose, hidden, 0)
            )
            self.assertFalse(cam.in_image(self.pose, hidden.obstacle(0)))
            scan = hidden.scan(100, self.pose, 0)
            self.assertLessEqual(min(scan.distances) - scan.error, 0.14 + 1e-9)
            self.assertLess(
                min(scan.distances), min(visible.scan(100, self.pose, 0).distances)
            )
            self.assertLessEqual(scan.error, 0.035)

    def test_profile_validation_and_no_invisible_positive_returns(self):
        s = self.s
        with self.assertRaises(ValueError):
            s.Scene("unknown", 7)
        with self.assertRaises(ValueError):
            s.Camera(False).project((0, 0, 0, 0, 0, 0, 0), [[1, 0, 0.3]])
        with self.assertRaises(ValueError):
            s.Camera(False).project(self.pose, [[1, 0, float("nan")]])
        c = s.Camera(True)
        for case in ("lost", "duplicate", "substitution"):
            a = s.Scene(case, 77)
            im = c.expose(self.pose, a, 6000)
            self.assertIsNone(c.read(6040, im, a.target).target)
        a = s.Scene("crossing", 50)
        self.assertIsNone(a.obstacle(5000))
        self.assertLess(min(a.scan(5400, self.pose, 5400).distances), 0.30)
        self.assertIsNone(a.obstacle(7000))


if __name__ == "__main__":
    unittest.main()

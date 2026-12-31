"""Sensor-only alignment. The observer never sees poses or future angular rates."""

from importlib.util import find_spec
from dataclasses import replace
import math
import unittest


@unittest.skipUnless(
    all(find_spec(n) for n in ("cv2", "numpy")), "install pixel dependencies"
)
class InertialView(unittest.TestCase):
    def setUp(self):
        from vision import tag_watch as w, inertial_view as v

        self.v, self.w = v, w
        self.cal = dict(
            resolution_px=[540, 960],
            K=[[500, 0, 269.5], [0, 500, 479.5], [0, 0, 1]],
            dist=[0.0] * 5,
        )
        self.f = w.Frame(250, "tag:7", 0.04, 1.0, 0.035, 0.0)
        self.bias = (0.3, -0.2, -0.65)

    def viewer(self):
        return self.v.Alignment(self.cal, (0.15, 0, 0.13), self.bias)

    def armed(self):
        a = self.viewer()
        for t in (150, 200, 250):
            frame = replace(self.f, captured=t)
            self.assertIs(a.apply(frame, t + 40), frame)
        a.lock()
        return a

    def test_locked_only_once_and_initial_frames_are_unmodified(self):
        a = self.armed()
        with self.assertRaises(ValueError):
            a.lock()
        f = replace(self.f, captured=300)
        g = a.apply(f, 340)
        self.assertAlmostEqual(g.x, -0.5 / 270, places=10)
        self.assertEqual(replace(g, x=f.x), f)
        with self.assertRaises(ValueError):
            a.apply(f, 350)
        for i in range(10):
            a.push(i, 5 * i + 5, 90, self.bias)
        y = a.apply(replace(f, captured=350, x=0.30), 390)
        self.assertGreater(abs(y.x), 0.10)
        self.assertEqual(a.used, 10)

    def test_body_yaw_and_camera_offset_cancel_with_constant_bias(self):
        import numpy as np
        import cv2

        a = self.armed()
        for i in range(20):
            a.push(i, 5 * i + 5, 140, np.add(self.bias, [0, 0, 72]))
        # Static target in a fixed test fixture, sensor origin 15 cm forward.
        point = np.array([1.15, -(0.04 * 270 + 0.5) / 500, 0.13 - 0.5 / 500])
        p = cv2.Rodrigues(np.array([0.0, 0.0, -math.radians(7.2)]))[0] @ point - [
            0.15,
            0,
            0.13,
        ]
        f = replace(
            self.f,
            captured=400,
            z=float(p[0]),
            x=float((-500 * p[1] / p[0] - 0.5) / 270),
            y=float((-500 * p[2] / p[0] - 0.5) / 480),
        )
        self.assertGreater(abs(f.x), 0.1)
        g = a.apply(f, 440)
        self.assertAlmostEqual(g.x, -0.5 / 270, places=9)
        self.assertEqual(replace(g, x=f.x), f)

    def test_stale_missing_and_future_inputs_do_not_pass(self):
        for args in (
            (1, 5, 10, self.bias),
            (0, 10, 9, self.bias),
            (0, 11, 20, self.bias),
            (0, 0, 9, (0, 0, float("inf"))),
        ):
            with self.assertRaises(ValueError):
                self.armed().push(*args)
        for capture, now in [(400, 440), (300, 299), (300, 422)]:
            with self.assertRaises(ValueError):
                self.armed().apply(replace(self.f, captured=capture), now)
        a = self.armed()
        a.push(0, 4, 5, self.bias)
        with self.assertRaises(ValueError):
            a.apply(replace(self.f, captured=300), 340)
        a = self.armed()
        for i in range(20):
            a.push(i, 5 * i + 5, 140, (0, 0, 200))
        with self.assertRaises(ValueError):
            a.apply(replace(self.f, captured=400), 440)

    def test_invalid_range_is_never_filled_in(self):
        a = self.armed()
        f = replace(self.f, captured=300, z=None, error=None)
        self.assertIs(a.apply(f, 340), f)
        with self.assertRaises(ValueError):
            self.viewer().lock()

    def test_pixel_center_is_opt_in(self):
        import cv2
        from vision.marker import read_tag, DICTIONARY

        image = cv2.copyMakeBorder(
            cv2.aruco.generateImageMarker(DICTIONARY, 7, 120),
            140,
            40,
            220,
            60,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        original = read_tag(image, 7)
        center = read_tag(image, 7, include_y=True)
        self.assertNotIn("y", original)
        self.assertAlmostEqual(center.pop("y"), 2 * 199.5 / 300 - 1, places=3)
        self.assertEqual(center, original)

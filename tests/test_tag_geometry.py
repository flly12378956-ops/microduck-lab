"""Synthetic optics and the real stationary inspection gate. No camera or actuator."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None

from edge.task_control import TaskController


def project(x, yaw, tag=7):
    # x is the independently specified projection of the physical centre.
    width, height, z = 960, 540, 0.365
    k = np.array([[665.0, 0, 479.5], [0, 665.0, 269.5], [0, 0, 1.0]])
    tx = ((1 + x) * width / 2 - k[0, 2]) * z / k[0, 0]
    square = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.04
    r = np.array([0.0, np.deg2rad(yaw), 0.0])
    pts = cv2.projectPoints(square, r, np.array([tx, 0.0, z]), k, None)[0]
    source = np.float32([[-0.5, -0.5], [299.5, -0.5], [299.5, 299.5], [-0.5, 299.5]])
    transform = cv2.getPerspectiveTransform(source, pts.reshape(4, 2).astype("float32"))
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tile = cv2.aruco.generateImageMarker(d, tag, 300)
    return cv2.warpPerspective(tile, transform, (width, height), borderValue=245)


@unittest.skipIf(cv2 is None, "requires the optional OpenCV and NumPy environment")
class TagGeometry(unittest.TestCase):
    def test_projected_centre_drives_inspection_on_both_sides(self):
        from vision.marker import read_tag

        for side in (-1, 1):
            for x, yaw, should_confirm in [(0.080, -40, False), (0.070, 40, True)]:
                with self.subTest(x=x * side, yaw=yaw * side):
                    image = project(x * side, yaw * side)
                    sensor = TaskController().start("inspect_tag", "tag:7")
                    for i in range(8):
                        image[0, 0] = i
                        seen = read_tag(image, 7)
                        self.assertIsNotNone(seen)
                        stamp = i / 10
                        sensor.tick(
                            stamp + 0.01,
                            dict(
                                seen,
                                t=stamp,
                                imu_t=stamp,
                                head_t=stamp,
                                gait_t=stamp,
                                head_yaw_deg=0.0,
                                tilt_deg=0.0,
                                gait_state="idle",
                                support="double",
                                motion_ok=False,
                            ),
                        )
                    self.assertEqual(sensor.captured, should_confirm)
                    self.assertAlmostEqual(seen["x"], side * x, delta=0.002)

    def test_invalid_camera_matrix_never_yields_metric_range(self):
        from vision.marker import read_tag

        image = project(0.0, 0.0)
        calibration = dict(
            K=[[665.0, 0.0, 479.5], [0.0, 665.0, 269.5], [0.0, 0.0, 1.0]],
            resolution_px=[960, 540],
            dist=[0.0] * 5,
            tag_black_width_m=0.08,
            validated_z_interval_m=[0.35, 1.4],
            validated_error_m=0.025,
        )
        self.assertAlmostEqual(read_tag(image, 7, calibration)["range_m"], 0.365, delta=0.025)
        for row, col, value in [(2, 2, 0), (2, 2, 2), (2, 1, 1), (0, 1, 10), (1, 0, 10)]:
            with self.subTest(row=row, col=col, value=value):
                k = np.array(calibration["K"])
                k[row, col] = value
                seen = read_tag(image, 7, dict(calibration, K=k))
                self.assertEqual(seen["target_id"], "tag:7")
                self.assertIsNone(seen["range_m"])
                self.assertIsNone(seen["range_error_m"])

    def test_small_tag_does_not_calibrate_blur_against_the_same_blurred_edge(self):
        from vision.marker import read_tag

        image = np.full((240, 320), 238, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image[102:138, 142:178] = cv2.aruco.generateImageMarker(dictionary, 12, 36)
        calibration = dict(
            K=[[215.0, 0.0, 159.5], [0.0, 215.0, 119.5], [0.0, 0.0, 1.0]],
            resolution_px=[320, 240],
            dist=[0.0] * 5,
            tag_black_width_m=0.08,
            validated_z_interval_m=[0.35, 1.4],
            validated_error_m=0.025,
        )
        clear = read_tag(image, 12, calibration)
        self.assertAlmostEqual(clear["range_m"], 215 * 0.08 / 36, delta=0.025)
        for kernel in (np.ones((1, 7)), np.eye(5)):
            with self.subTest(kernel=kernel.shape):
                observed = read_tag(cv2.filter2D(image, -1, kernel / kernel.sum()), 12, calibration)
                self.assertEqual(observed["target_id"], "tag:12")
                self.assertIsNone(observed["range_m"])

    def test_motion_blur_keeps_the_id_but_invalidates_range(self):
        from vision.marker import read_tag

        image = np.full((540, 960), 245, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image[230:310, 440:520] = cv2.aruco.generateImageMarker(dictionary, 7, 80)
        calibration = dict(
            K=[[665.0, 0.0, 479.5], [0.0, 665.0, 269.5], [0.0, 0.0, 1.0]],
            resolution_px=[960, 540],
            dist=[0.0] * 5,
            tag_black_width_m=0.08,
            validated_z_interval_m=[0.35, 1.4],
            validated_error_m=0.025,
        )
        # 665 px focal length * 80 mm black square / 80 px projected edge.
        self.assertAlmostEqual(read_tag(image, 7, calibration)["range_m"], 0.665, delta=0.025)
        for kernel in (np.ones((1, 11)), np.ones((11, 1)), np.eye(11)):
            blurred = cv2.filter2D(image, -1, kernel / kernel.sum())
            with self.subTest(kernel=kernel.shape):
                seen = read_tag(blurred, 7, calibration)
                self.assertEqual(seen["target_id"], "tag:7")
                self.assertIsNone(seen["range_m"])
                self.assertIsNone(seen["range_error_m"])


if __name__ == "__main__":
    unittest.main()

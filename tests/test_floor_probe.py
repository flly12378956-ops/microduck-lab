"""Finite rays, low boxes, separate clocks and difficult counterexamples."""

from importlib.util import find_spec
import math
import unittest

from vision.floor_watch import FloorWatch, Echo, check


class _Clock:
    @staticmethod
    def ready(i):
        return 5 * i + 5


@unittest.skipUnless(all(find_spec(p) for p in ("numpy", "cv2")), "lab environment")
class FloorProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        from sim import floor_probe as p

        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        cls.p = p
        cls.pose = np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])
        cls.poses = np.tile(cls.pose, (1400, 1))

    def test_low_box_is_invisible_but_blocks_some_downward_rays(self):
        p = self.p
        p0 = self.pose
        for h in (0.020, 0.040, 0.100):
            b = p.Box(0.300, 0.065, 0.130, h)
            for portrait in (False, True):
                self.assertFalse(p.Camera(portrait).in_image(p0, b))
            reading = p.echo(100, p0, b)
            self.assertEqual(check(reading), "floor_close")
            front = p.triple(100, p0, b)
            self.assertEqual(min(front.distances) <= 0.300, h == 0.100)
        self.assertIsNone(check(p.echo(100, p0, None)))

    def test_three_extra_rows_reveal_an_intrusion_inside_the_nose(self):
        p = self.p
        pose = self.pose.copy()
        pose[0] = 0.207
        block = p.Box(0.290, 0.065, 0.130, 0.040)
        before = p.echo(10700, pose, None)
        after = p.echo(10700, pose, block)
        self.assertEqual(before.ranges_mm[:1739], after.ranges_mm[:1739])
        self.assertIsNone(check(before))
        self.assertEqual(check(after), "floor_close")

    def test_box_below_near_plane_preserves_the_frame(self):
        import numpy as np

        p = self.p
        item = p.Case("under", p.Box(0.290, 0.065, 0.13, 0.04))
        scene = p.Source("approach", 33122, item)
        pose = self.pose.copy()
        pose[0] = 0.207
        for portrait in (False, True):
            camera = p.NearCamera(portrait)
            empty = p.Scene("approach", 33122)
            np.testing.assert_array_equal(
                camera.expose(pose, scene, 10400), camera.expose(pose, empty, 10400)
            )
            # Replacing an actually visible obstacle by the empty frame is unsafe.
            high = p.Case("visible", p.Box(0.700, 0.065, 0.13, 0.30))
            actual = p.Source("approach", 33122, high)
            expected = p.Camera(portrait).expose(self.pose, actual, 0)
            np.testing.assert_array_equal(camera.expose(self.pose, actual, 0), expected)
            self.assertFalse(
                np.array_equal(expected, camera.expose(self.pose, empty, 0))
            )

    def test_margin_covers_tangent_contacts_all_sides(self):
        p = self.p
        for x in (0.130, 0.460):
            for y in (-0.200, 0.230):
                box = p.Box(x, y, 0.030, 0.020)
                self.assertIsNotNone(check(p.echo(0, self.pose, box)))

    def test_random_headings_and_grid_phases_positive_background(self):
        import numpy as np

        p = self.p
        rng = np.random.default_rng(24719)
        for i in range(128):
            a = rng.uniform(-math.pi, math.pi)
            q = self.pose.copy()
            q[3], q[6] = math.cos(a / 2), math.sin(a / 2)
            c, s = math.cos(a), math.sin(a)
            x, y = rng.uniform([0.160, -0.200], [0.460, 0.200])
            x, y = c * x - s * y, s * x + c * y
            b = p.Box(x - 0.015, y + 0.015, 0.030, 0.020)
            self.assertIsNone(check(p.echo(i * 20, q, None)))
            self.assertIsNotNone(check(p.echo(i * 20, q, b)))

    def test_separate_packet_clocks_and_no_motion_grant(self):
        p = self.p
        trip = p.Case("floor", p.Box(0.300, 0.065, 0.13, 0.04), 120, 40)
        r = p.observe(trip, self.pose, self.poses[:28], False)
        self.assertEqual(r["ideal"]["request_ms"], 160)
        self.assertIsNone(r["three"]["fault"])
        self.assertEqual(r["joint"]["request_ms"], 160)
        self.assertEqual(r["joint"]["fault"], "floor_close")
        self.assertFalse(r["hardware_output"] or r["authorizes_motion"])

    def test_does_not_replace_a_missing_sensor_or_original_veto(self):
        p = self.p
        for item, why in [
            (p.Case("no_ranges", drop="three"), "preflight"),
            (p.Case("no_camera", drop="image"), "preflight"),
            (p.Case("legacy", p.Box(0.300, 0.065, 0.13, 0.1)), "clearance"),
        ]:
            r = p.observe(item, self.pose, self.poses[:3], True)
            self.assertEqual(r["three"]["fault"], why)
            self.assertEqual(r["joint"]["fault"], why)
            self.assertFalse(r["joint"]["started"])

    def test_gyro_can_align_the_camera_but_cannot_clear_the_floor(self):
        import numpy as np

        p = self.p
        motion = self.poses[:18].copy()
        motion[5:, 3] = np.cos(0.056)
        motion[5:, 6] = np.sin(0.056)
        gyro = np.zeros((40, 3))
        gyro[:10, 2] = math.degrees(0.112) / 0.05
        item = p.Case("aligned", p.Box(0.300, 0.065, 0.13, 0.04), 100)
        data = gyro, _Clock(), (0.0, 0.0, 0.0)
        r = p.observe(item, self.pose, motion, False, inertial=data)
        self.assertEqual(r["raw"]["fault"], "off_axis")
        self.assertEqual(r["joint"]["fault"], "floor_close")
        self.assertEqual(r["joint"]["request_ms"], 120)
        self.assertIsNone(r["three"]["fault"])

    def test_unavailable_gyro_data_latch_even_with_a_positive_floor(self):
        p = self.p
        data = [], _Clock(), (0.0, 0.0, 0.0)
        a = p.observe(p.Case("empty"), self.pose, self.poses[:12], False, inertial=data)
        self.assertEqual(a["joint"]["fault"], "alignment")
        self.assertEqual(a["joint"]["request_ms"], 90)
        self.assertEqual(a["joint"], a["timed"])

    def test_immutable_failure_and_unknown_echo(self):
        p = self.p
        item = p.Case("missing_floor", onset=60, drop="floor")
        r = p.observe(item, self.pose, self.poses[:20], False)
        self.assertEqual(r["joint"]["fault"], "floor_timeout")
        self.assertEqual(r["joint"]["request_ms"], 100)
        self.assertIsNone(r["three"]["fault"])
        g = FloorWatch()
        g.tick(0)
        self.assertEqual(g.tick(10, Echo(0, ())), "floor_invalid")
        self.assertEqual(g.tick(20, p.echo(0, self.pose, None)), "floor_invalid")

    def test_latest_delivery_crosses_last_recall_boundary(self):
        p = self.p
        for delay, request in ((30, 10430), (40, 10440)):
            item = p.Case("last", p.Box(0.390, 0.04, 0.08, 0.04), 10400, delay)
            r = p.observe(item, self.pose, self.poses[:1048], True)
            self.assertEqual(r["joint"]["request_ms"], request)
            self.assertEqual(r["joint"]["fault"], "floor_close")
            self.assertEqual(r["timed"]["request_ms"], 10430)
            self.assertEqual(
                r["timed"]["fault"], "deadline" if delay == 40 else "floor_close"
            )

    @unittest.skipUnless(find_spec("mujoco"), "repository motion dependencies")
    def test_ideal_stream_matches_the_original_inertial_replay(self):
        import numpy as np
        from sim import stride_look, sightline
        from vision import floor_watch

        p = self.p
        self.assertEqual(1000 * sightline.FRONT, floor_watch.FRONT_MM)
        self.assertEqual(1000 * sightline.HALF_WIDTH, floor_watch.HALF_MM)
        item = p.Case("appear", p.Box(0.440, 0.040, 0.08, 0.04), 160, 30)
        q = self.poses[:30]
        data = np.zeros((60, 3)), _Clock(), (0.0, 0.0, 0.0)
        actual = p.observe(item, self.pose, q, True, inertial=data)["ideal"]
        original = stride_look.inspect(
            p.Source("approach", 33122, item),
            p.Camera(True),
            self.pose,
            q,
            scan_delay=29,
            inertial=data,
        )
        self.assertEqual(
            (actual["started"], actual["fault"], actual["request_ms"]),
            (original["start"], original["veto"], original["request_ms"]),
        )

    def test_initial_box_rejection_unchanged_by_a_later_pose(self):
        p = self.p
        item = p.Case("low", p.Box(0.300, 0.065, 0.13, 0.04))
        a = p.observe(item, self.pose, self.poses[:12], False)
        changed = self.poses[:12].copy()
        changed[3:, 0] = 0.25
        b = p.observe(item, self.pose, changed, False)
        self.assertEqual(a["joint"], b["joint"])
        self.assertEqual(b["timed"], a["joint"])
        self.assertFalse(a["joint"]["started"])

    def test_untrusted_positive_far_echo_is_an_explicit_limitation(self):
        p = self.p
        item = p.Case("glass", p.Box(0.300, 0.065, 0.13, 0.04), drop="transparent")
        r = p.observe(item, self.pose, self.poses[:6], False)
        self.assertEqual(r["ideal"]["fault"], "clearance")
        self.assertIsNone(r["joint"]["fault"])
        self.assertTrue(r["joint"]["started"])

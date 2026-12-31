"""The receiver must never regain an anonymous track after a veto."""

from dataclasses import replace
from importlib.util import find_spec
import unittest
from unittest.mock import patch


class Clock:
    def ready(self, i):
        return 5 * i + 5


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "cv2")), "vision dependencies")
class Watch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        from sim import candidate_scene as scene
        from vision import candidate_watch as observer

        cv2.ocl.setUseOpenCL(False)
        cv2.setNumThreads(1)
        cls.np, cls.scene, cls.w = np, scene, observer
        cls.pose = np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])

    def trace(self, name="follow", edit=None, **kwargs):
        s, w = self.scene, self.w
        p = s.case(name, 16)
        src = replace(p, onset=min(p.onset, 100), **kwargs)
        model = w.CandidateWatch(src.target, True, s.CALIBRATION, s.OFFSET, (0.0,) * 3)
        with patch.object(s.floor_probe.Source, "scan", side_effect=AssertionError):
            for t, batch in s.delivered(
                src,
                self.pose,
                self.np.tile(self.pose, (45, 1)),
                self.np.zeros((90, 3)),
                Clock(),
            ):
                if edit:
                    edit(t, batch)
                model.tick(t, **batch)
        return model

    def test_stationary_uses_only_three_or_more_distinct_observations(self):
        for name in ("follow", "parcel"):
            model = self.trace(name)
            self.assertTrue(model.started)
            self.assertIsNone(model.fault)
            self.assertGreater(model.paired, 3)
            self.assertFalse(model.hardware_output or model.authorizes_motion)
            self.assertLessEqual(model.view.used, model.received_gyro)
            if model.static:
                self.assertIsNone(model.static.ticket)
                self.assertTrue(model.static.locked)

    def test_one_camera_one_range_same_capture_both_orders(self):
        for i, d in ((10, 40), (40, 10)):
            w = self.trace(image_ms=i, depth_ms=d)
            self.assertIsNone(w.fault)
            self.assertTrue(all(b - a == 40 for a, b, *_ in w.samples))

    def test_a_single_again_after_a_crossing_stays_rejected(self):
        for name in ("occlusion", "crossing", "replacement"):
            w = self.trace(name)
            self.assertTrue(w.started)
            self.assertIn(w.fault, ("ambiguous", "lost", "changed"))
            self.assertLessEqual(w.when, 440)
            self.assertEqual(w.tick(750), w.fault)

    def test_early_rejections(self):
        for name in ("two_start", "dark"):
            w = self.trace(name)
            self.assertFalse(w.started)
            self.assertLess(w.when, self.w.PREVIEW)

    def test_independent_deadlines(self):
        for name in (
            "image_gap",
            "depth_gap",
            "scan_gap",
            "floor_gap",
            "wrong_pair",
            "frozen",
            "bad_depth",
        ):
            w = self.trace(name)
            self.assertTrue(w.started)
            self.assertIsNotNone(w.fault, name)
            self.assertLessEqual(w.when, 520)

    def test_future_packet_rejected_before_assignment(self):
        def bad_image(t, b):
            if t > 400 and "picture" in b:
                b["picture"] = replace(b["picture"], captured=t + 10)

        def bad_gyro(t, b):
            if t > 400 and "gyro" in b:
                v = b["gyro"]
                b["gyro"] = (replace(v[0], ready_ms=t + 1),) + v[1:]

        self.assertEqual(self.trace(edit=bad_image).fault, "image_clock")
        self.assertEqual(self.trace(edit=bad_gyro).fault, "gyro_invalid")

    def test_missed_echo_is_not_open_floor(self):
        def silent(t, b):
            if t >= 400:
                b.pop("floor", None)

        self.assertEqual(self.trace(edit=silent).fault, "floor_timeout")

    def test_relative_motion_margin_not_available_before_history(self):
        a = self.w.CandidateWatch
        src = self.scene.case("follow", 9)
        outcomes = []
        for trend in (False, True):
            model = a(
                src.target,
                True,
                self.scene.CALIBRATION,
                self.scene.OFFSET,
                (0.0,) * 3,
                trend=trend,
            )
            for now, batch in self.scene.delivered(
                src,
                self.pose,
                self.np.tile(self.pose, (375, 1)),
                self.np.zeros((750, 3)),
                Clock(),
            ):
                if "depth" in batch:
                    p = batch["depth"]
                    # Change only delivered range values. Do not expose a target velocity.
                    depth = p.data.copy()
                    # Exclude the existing pre-step closing veto at 510..2500 ms.
                    d = round(0.17 * max(0, p.captured - self.w.PREVIEW - 2600))
                    depth[depth > 0] -= d
                    batch["depth"] = replace(p, data=depth)
                if model.tick(now, **batch):
                    break
            outcomes.append(model.fault)
            if model.fault:
                self.assertGreaterEqual(len(model.frames), 17)
        self.assertEqual(outcomes, [None, "fast_close"])

    def test_follow_margin_is_an_additional_veto_only(self):
        def approach(t, b):
            if "depth" in b:
                p = b["depth"]
                grid = p.data.copy()
                distance = max(
                    760, 1000 - round(0.06 * max(0, p.captured - self.w.PREVIEW - 2600))
                )
                grid[grid > 0] = distance
                b["depth"] = replace(p, data=grid)

        # Use the same synthetic depth stream after preview for both classes.
        for kind in ("follow", "parcel"):
            src = self.scene.case(kind, 16)
            model = self.w.CandidateWatch(
                src.target, True, self.scene.CALIBRATION, self.scene.OFFSET, (0.0,) * 3
            )
            for t, b in self.scene.delivered(
                src,
                self.pose,
                self.np.tile(self.pose, (720, 1)),
                self.np.zeros((1440, 3)),
                Clock(),
            ):
                approach(t, b)
                if model.tick(t, **b):
                    break
            self.assertEqual(model.fault, "follow_margin" if kind == "follow" else None)

    def test_depth_stencil_rejects_one_missing_beam(self):
        a = self.np.full((45, 80), 900, self.np.uint16)
        self.assertAlmostEqual(self.w.sample_depth(a, 0.0, 0.0), 0.9)
        a[22, 40] = 0
        with self.assertRaises(ValueError):
            self.w.sample_depth(a, 0.0, 0.0)

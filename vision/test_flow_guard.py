"""Synthetic sensor replay. No detector weights, device I/O or movement backend."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "edge")]
from edge.decision_replay import TAG, PERSON, frame
from edge.task_control import TaskController
from edge.safety_guard import MotionGuard
import observe
import station


def replay(*changes):
    control = TaskController(allow_bursts=True).start("approach_tag", TAG)
    events = []
    for i, change in enumerate(changes):
        t = 1 + i / 20
        events.append(control.tick(t, {**frame(t), **change}))
    return events


class GrayFrame:
    """A synthetic grayscale test card using the image methods needed by Session."""
    size = (320, 240)

    def convert(self, mode):
        assert mode == "L"
        return self

    def resize(self, size):
        return np.tile(np.linspace(24, 220, size[0]), (size[1], 1))


def box(x=120, score=0.95):
    return dict(label="person", confidence=score, xyxy=[x, 40, x + 60, 185])


class AssociationTests(unittest.TestCase):
    def test_weak_second_box_still_makes_a_crossing_ambiguous(self):
        for score in [0.55, 0.65, 0.69999, 0.70, 0.98]:
            with self.subTest(score=score):
                follow = observe.Session()
                for k in range(4):
                    self.assertIsNotNone(follow.process(GrayFrame(), k / 20, [box()])["target"])
                crossing = follow.process(GrayFrame(), 0.2, [box(120, score), box(152)])
                self.assertIsNone(crossing["target"])
                self.assertTrue(crossing["needs_reselect"])
                after = follow.process(GrayFrame(), 0.25, [box(155)])
                self.assertIsNone(after["target"])
                self.assertTrue(after["needs_reselect"])

    def test_ambiguous_first_frame_requires_explicit_reselection(self):
        follow = observe.Session()
        both = follow.process(GrayFrame(), 0, [box(40), box(165)])
        self.assertTrue(both["needs_reselect"])
        self.assertIsNone(follow.process(GrayFrame(), 0.1, [box(40)])["target"])

    def test_invalid_person_box_cannot_replace_a_track(self):
        for change in (
            {"confidence": True}, {"confidence": 1.1},
            {"xyxy": [140, 40, 110, 185]}, {"xyxy": [120, -10, 180, 185]},
            {"xyxy": [120, 40, 180, 40]}, {"xyxy": [120, 40, float("nan"), 185]},
        ):
            with self.subTest(change=change):
                follow = observe.Session()
                follow.process(GrayFrame(), 0, [box()])
                bad = follow.process(GrayFrame(), 0.05, [{**box(), **change}])
                self.assertIsNone(bad["target"])
                self.assertTrue(bad["needs_reselect"])

    def test_invalid_clocks_require_selection_again(self):
        for stamp in (True, -1, float("nan"), float("inf"), 10**400, None, 0.1, 0.09):
            with self.subTest(stamp=stamp):
                follow = observe.Session()
                follow.process(GrayFrame(), 0.1, [box()])
                with self.assertRaises(ValueError):
                    follow.process(GrayFrame(), stamp, [box()])
                self.assertTrue(follow.process(GrayFrame(), 0.2, [box()])["needs_reselect"])

    def test_station_latches_repeated_observation_without_an_uncaught_error(self):
        from unittest.mock import patch
        from types import SimpleNamespace

        adapter = SimpleNamespace(Image=SimpleNamespace(fromarray=lambda array: GrayFrame()))
        detector = SimpleNamespace(detect=lambda image: [box()])
        with patch.dict(sys.modules, PIL=adapter):
            control = TaskController().start("frame_person", PERSON)
            guard = MotionGuard()
            session = observe.Session()
            events = []
            for k, stamp in enumerate([1, 1.05, 1.1, 1.1, 1.2]):
                now = 1 + k / 20
                result = station.process(
                    "frame_person", control, stamp, now, np.zeros((8, 8, 3), dtype=np.uint8),
                    7, None, frame(now), detector=detector, session=session, guard=guard,
                )
                events.append(result["intent"])
        self.assertEqual([r["action"] for r in events[-2:]], ["stop", "stop"])

    def test_extreme_clock_fields_cannot_crash_the_observer(self):
        blank = np.full((240, 320, 3), 230, dtype=np.uint8)
        for key in ("imu_t", "head_t", "gait_t"):
            with self.subTest(key=key):
                control = TaskController().start("inspect_tag", TAG)
                guard = MotionGuard()
                station.process("inspect_tag", control, 1, 1, blank, 7, None, frame(1), guard=guard)
                bad = frame(1.05, **{key: 10**400})
                row = station.process("inspect_tag", control, 1.05, 1.05, blank, 7, None, bad, guard=guard)
                self.assertEqual(row["intent"]["action"], "stop")

    def test_blank_camera_cannot_inherit_an_old_visual_target_from_telemetry(self):
        control = TaskController().start("inspect_tag", TAG)
        guard = MotionGuard()
        blank = np.full((240, 320, 3), 240, dtype=np.uint8)
        for i in range(14):
            t = 1 + i / 20
            row = station.process("inspect_tag", control, t, t, blank, 7, None, frame(t), guard=guard)
            self.assertIsNone(row["observations"]["marker"])
            self.assertNotIn(row["intent"]["action"], ("capture", "head_yaw"))

    def test_station_forwards_reselection_even_before_a_lock(self):
        class Source:
            def detect(self, image):
                return [box(40), box(160)]

        class Selection:
            def process(self, image, stamp, detections):
                return dict(target=None, quality_ok=True, needs_reselect=True)

        from unittest.mock import patch
        from types import SimpleNamespace

        adapter = SimpleNamespace(Image=SimpleNamespace(fromarray=lambda array: array))
        with patch.dict(sys.modules, PIL=adapter):
            control = TaskController().start("frame_person", PERSON)
            obs = frame(1)
            for key in ("target_id", "confidence", "x"):
                del obs[key]
            row = station.process(
                "frame_person", control, 1, 1, np.zeros((8, 8, 3), dtype=np.uint8),
                7, None, obs, detector=Source(), session=Selection(), guard=MotionGuard(),
            )
        self.assertEqual(row["intent"]["action"], "stop")
        self.assertEqual(row["intent"]["reason"], "person_reselection_required")


class EvidenceTests(unittest.TestCase):
    def test_frozen_clearance_does_not_vote_three_times(self):
        events = replay({}, {}, {}, dict(clear_t=1.1), dict(clear_t=1.1), {}, {}, {})
        proposals = [i for i, event in enumerate(events) if event["action"] == "forward4"]
        self.assertEqual(proposals, [7])

    def test_clearance_clock_regression_during_acquisition_latches(self):
        events = replay({}, {}, dict(clear_t=1.01), {}, {}, {})
        self.assertEqual([e["action"] for e in events[2:]], ["stop"] * 4)

    def test_no_frame_clock_reset_when_an_unconfirmed_target_is_missing(self):
        events = replay({}, dict(target_id=None), dict(t=1.025), {}, {}, {}, {}, {})
        self.assertEqual([e["action"] for e in events[2:]], ["stop"] * 6)

    def test_missing_interlock_does_not_hide_a_later_clock_regression(self):
        for key in ("t", "clear_t"):
            with self.subTest(clock=key):
                control = TaskController(allow_bursts=True).start("approach_tag", TAG)
                events = []
                for i in range(8):
                    t = 1 + i / 20
                    obs = frame(t)
                    if i == 1:
                        del obs["fault"]
                    if i == 2:
                        obs[key] = 1.025
                    events.append(control.tick(t, obs))
                self.assertEqual([e["action"] for e in events[2:]], ["stop"] * 6)

    def test_repeated_capture_with_new_visual_content_is_a_conflict(self):
        for key, value in (("x", 0.06), ("range_m", 0.89), ("confidence", 0.9)):
            with self.subTest(key=key):
                events = replay({}, {}, {}, {"t": 1.1, key: value}, {}, {}, {}, {})
                self.assertTrue(all(e["action"] == "stop" for e in events[3:]))

    def test_tag_cannot_override_explicit_quality_or_identity_veto(self):
        for bad in (dict(needs_reselect=True), dict(quality_ok=False)):
            events = replay({}, {}, {}, {}, bad, {}, {})
            self.assertEqual([e["action"] for e in events[4:]], ["stop"] * 3)

    def test_new_ticket_cannot_be_acknowledged_with_preexisting_feedback(self):
        busy = dict(gait_state="busy", gait_ticket=1, support="swing")
        for issued, stamp in ((1.16, 1.18), (1.20, 1.20)):
            with self.subTest(issued=issued, stamp=stamp):
                events = replay({}, {}, {}, {}, dict(gait_t=issued), dict(busy, gait_t=stamp), {})
                self.assertEqual(events[4]["action"], "forward4")
                self.assertEqual([e["action"] for e in events[5:]], ["stop", "stop"])

    def test_standing_ack_needs_a_newer_measurement_than_busy(self):
        busy = dict(gait_state="busy", gait_ticket=1, support="swing")
        events = replay(*([{}] * 5), busy, dict(gait_ticket=1, gait_t=1.25), {})
        self.assertEqual(events[5]["action"], "monitor")
        self.assertEqual([e["action"] for e in events[6:]], ["stop", "stop"])


if __name__ == "__main__":
    unittest.main()

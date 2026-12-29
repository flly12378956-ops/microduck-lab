"""Offline task-controller boundary and mixed-sequence checks."""

import unittest

if __package__:
    from .decision_replay import PERSON, TAG, frame, replay
    from .task_control import TaskController
else:
    from decision_replay import PERSON, TAG, frame, replay
    from task_control import TaskController


def play(patches, *, person=False, enabled=True, stamps=None):
    mode, target = ("frame_person", PERSON) if person else ("approach_tag", TAG)
    ctl = TaskController(allow_bursts=enabled).start(mode, target)
    results = []
    for i, patch in enumerate(patches):
        now = stamps[i] if stamps else round(1 + 0.05 * i, 3)
        obs = frame(now, target, head_t=now, gait_t=now, estop=False, fault=False)
        results.append(ctl.tick(now, {**obs, **patch}))
    return results


class DecisionChecks(unittest.TestCase):
    def test_stop_wins_over_bad_frame_and_stays_latched(self):
        for flag in ("estop", "fault"):
            for bad in (True, None, 0):
                with self.subTest(flag=flag, value=bad):
                    patch = {flag: bad, "t": 0, "target_id": None, "path_clear": False}
                    out = play([{}] * 4 + [patch, {}, {}])
                    self.assertEqual([v["reason"] for v in out[4:]], [flag] * 3)
                    self.assertTrue(all(v["action"] == "stop" for v in out[4:]))
                    self.assertFalse(any("ticket" in v for v in out))

    def test_expired_or_regressed_feedback_cannot_request_a_burst(self):
        for key in ("head_t", "gait_t", "imu_t", "clear_t"):
            for stamp in (None, 0.01, 1.12, 1.21, float("nan")):
                with self.subTest(key=key, stamp=stamp):
                    out = play([{}] * 4 + [{key: stamp}, {}])
                    self.assertEqual([x["action"] for x in out[4:]], ["stop", "stop"])

    def test_missing_interlocks_and_invalid_clocks(self):
        for key in ("estop", "fault", "gait_t", "head_t"):
            ctl = TaskController(allow_bursts=True).start("approach_tag", TAG)
            for i in range(5):
                now = i * 0.05
                obs = frame(now)
                if i == 4:
                    del obs[key]
                decision = ctl.tick(now, obs)
            self.assertEqual(decision["action"], "stop")
        for bad in (-1, 10**400, float("inf"), True):
            ctl = TaskController().start("frame_person", PERSON)
            self.assertEqual(ctl.tick(bad, frame(0))["reason"], "invalid_monotonic_clock")

    def test_unapproved_observations_do_not_count_as_clearance(self):
        out = play([dict(motion_ok=False, path_clear=None)] * 4 + [{}] * 3)
        self.assertEqual([i for i, v in enumerate(out) if v["action"] == "forward4"], [6])
        self.assertTrue(all(v["intent_only"] is True for v in out))
        disabled = play([{}] * 8, enabled=False)
        self.assertTrue(all(v["action"] == "hold" for v in disabled))

    def test_all_three_error_intervals_must_support_approach(self):
        for values, error in [((0.61, 0.649, 0.645), 0.025), ((0.64, 0.67, 0.66), 0.003)]:
            rows = [dict(range_m=v, range_error_m=error) for v in values]
            out = play([{}, {}, *rows])
            self.assertEqual(out[-1]["reason"], "confirm_metric_range")
        old = play([{}] * 5, stamps=[1.0, 1.05, 1.10, 1.25, 1.40])
        self.assertEqual(old[-1]["reason"], "confirm_metric_range")

    def test_unrepresentable_distance_bounds(self):
        for depth, error in ((1e300, 0.025), (0.85, 1e-30)):
            out = play([dict(range_m=depth, range_error_m=error)] * 5)
            self.assertEqual(out[-1]["reason"], "metric_range_or_error_missing")
            self.assertFalse(any("ticket" in r for r in out))

    def test_pending_and_completed_ticket_checks(self):
        for bad in (True, 1.0, "1", None):
            busy = dict(gait_state="busy", gait_ticket=1, support="swing")
            wrong = play([{}] * 5 + [dict(busy, gait_ticket=bad)])
            self.assertEqual(wrong[-1]["reason"], "wrong_gait_ticket")
            wrong = play([{}] * 5 + [busy, dict(gait_ticket=bad)])
            self.assertEqual(wrong[-1]["reason"], "missing_settled_gait_ack")
        for patch in (dict(range_m=0.49), dict(support="swing")):
            out = play([{}] * 5 + [patch, {}])
            self.assertEqual([r["action"] for r in out[-2:]], ["stop", "stop"])

    def test_progress_smaller_than_combined_range_uncertainty(self):
        ack = [dict(gait_state="busy", gait_ticket=1), dict(gait_ticket=1)]
        out = play([{}] * 5 + ack + [dict(range_m=0.82)] * 6)
        self.assertEqual(out[-1]["reason"], "implausible_or_insufficient_progress")
        self.assertEqual(sum(c["action"] == "forward4" for c in out), 1)

    def test_tentative_progress_does_not_survive_an_inconclusive_window(self):
        ack = [dict(gait_state="busy", gait_ticket=1), dict(gait_ticket=1)]
        before = [dict(range_m=0.72)] * 5
        borderline = [dict(range_m=z) for z in (0.645, 0.645, 0.61, 0.649, 0.645)]
        out = play(before + ack + borderline + before)
        self.assertEqual(out[11]["reason"], "confirm_metric_range")
        self.assertEqual(out[-1]["reason"], "implausible_or_insufficient_progress")
        self.assertEqual(sum(c["action"] == "forward4" for c in out), 1)

    def test_person_track_ambiguity_and_switch(self):
        for event in (
            dict(needs_reselect=True), dict(quality_ok=False), dict(confidence=0.68),
            dict(target_id="person:2"), dict(target_id=None), dict(x=-0.5),
        ):
            out = play([dict(x=0.45)] * 4 + [event, dict(x=0.45)], person=True)
            self.assertIn("head_yaw", [r["action"] for r in out[:4]])
            self.assertEqual([r["action"] for r in out[4:]], ["stop", "stop"])
            self.assertFalse(any("ticket" in r for r in out))

    def test_same_label_and_smooth_positions_do_not_prove_identity(self):
        # A swap behind the detector can leave exactly the same public track.
        # Even when the replay enables tag bursts, framing must stay stationary.
        out = play([dict(x=0.20 + 0.02 * i) for i in range(10)], person=True)
        self.assertEqual(out[-1]["action"], "head_yaw")
        self.assertTrue(all(v["action"] in ("hold", "head_yaw") for v in out))

    def test_mixed_replay(self):
        report = replay()
        self.assertTrue(report["all_checks"])
        self.assertFalse(report["hardware_output"] or report["authorizes_motion"])
        requests = [
            row
            for case in report["results"]
            for row in case["trace"]
            if row["action"] == "forward4"
        ]
        self.assertEqual(len(requests), 7)
        self.assertTrue(all(r["ms"] == 200 and r["guard"] == "stop" for r in requests))
        self.assertEqual(report, replay())


if __name__ == "__main__":
    unittest.main()

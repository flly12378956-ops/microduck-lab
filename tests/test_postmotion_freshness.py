"""Synthetic observations arriving after a completed approach ticket."""

import unittest

from edge.decision_replay import TAG, frame
from edge.task_control import TaskController


class PostMotionFreshness(unittest.TestCase):
    def complete_first(self, camera_ms=150, clear_ms=150):
        """At 4.125 s the controller accepts a settled report sampled 10 ms earlier."""
        ctl = TaskController(allow_bursts=True).start("approach_tag", TAG)
        for ms in range(1000, 4126, 25):
            obs = frame(ms / 1000, gait_t=(ms - 10) / 1000)
            obs.update(t=(ms - camera_ms) / 1000, clear_t=(ms - clear_ms) / 1000)
            if 1125 <= ms < 4125:
                obs.update(gait_state="busy", support="swing", gait_ticket=1)
            elif ms == 4125:
                obs.update(gait_ticket=1)
            result = ctl.tick(ms / 1000, obs)
            if ms == 1100:
                self.assertEqual((result["action"], result["ticket"]), ("forward4", 1))
            elif 1125 <= ms < 4125:
                self.assertEqual(result["reason"], "executing")
        self.assertEqual(result["reason"], "burst_complete_reobserve")
        return ctl

    @staticmethod
    def observe(ctl, elapsed_ms, camera_ms=150, clear_ms=150, **changes):
        ms = 4125 + elapsed_ms
        obs = frame(ms / 1000, range_m=0.75)
        obs.update(t=(ms - camera_ms) / 1000, clear_t=(ms - clear_ms) / 1000)
        return ctl.tick(ms / 1000, {**obs, **changes})

    def test_reacquire_only_after_both_sources_cross_the_confirmation_time(self):
        # At 25 ms per frame, five usable pairs cover acquisition and three ranges.
        # With 150 ms lag the first five post-ack arrivals all predate completion.
        for camera, clear, next_ms in (
            (0, 0, 125),
            (150, 0, 275),
            (0, 150, 275),
            (150, 150, 275),
            (125, 0, 250),  # fifth exposure exactly at confirmation
            (0, 125, 250),  # fifth clearance exactly at confirmation
            (130, 130, 250),  # captured between settled sample and local confirmation
        ):
            with self.subTest(camera_ms=camera, clear_ms=clear):
                ctl = self.complete_first(camera, clear)
                for ms in range(25, next_ms, 25):
                    reply = self.observe(ctl, ms, camera, clear)
                    self.assertEqual(reply["action"], "hold", (ms, reply))
                reply = self.observe(ctl, next_ms, camera, clear)
                self.assertEqual((reply["action"], reply["ticket"]), ("forward4", 2))
                self.assertIs(reply["intent_only"], True)

    def test_old_apparent_progress_cannot_hide_fresh_no_progress(self):
        ctl = self.complete_first()
        for ms in range(25, 151, 25):
            self.assertEqual(self.observe(ctl, ms)["action"], "hold")
        for ms in range(175, 276, 25):
            result = self.observe(ctl, ms, range_m=0.85)
        self.assertEqual(result["reason"], "implausible_or_insufficient_progress")
        self.assertEqual(self.observe(ctl, 300)["action"], "stop")

    def test_waiting_for_new_observations_does_not_mask_faults(self):
        for changes, reason in (
            (dict(estop=True), "estop"),
            (dict(path_clear=False), "path_blocked_or_unknown"),
            (dict(clear_t=None), "path_blocked_or_unknown"),
            (dict(range_m=0.46), "target_inside_minimum_range"),
        ):
            with self.subTest(changes=changes):
                ctl = self.complete_first()
                result = self.observe(ctl, 25, **changes)
                self.assertEqual((result["action"], result["reason"]), ("stop", reason))
                self.assertEqual(self.observe(ctl, 50)["action"], "stop")


if __name__ == "__main__":
    unittest.main()

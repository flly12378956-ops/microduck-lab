"""Range-only checks on synthetic observations. No instruments or motion I/O."""

import inspect
import unittest

import numpy as np

from vision import body_ranges as obs
from vision.floor_watch import Echo


class RangeTest(unittest.TestCase):
    def packet(self, pitch=8, *, height=118, slope=(0.0, 0.0), seed=0, t=0):
        normal = np.array([*slope, 1.0])
        normal /= np.linalg.norm(normal)
        truth = -height / (obs.directions(pitch) @ normal)
        measured = np.rint(truth + np.random.default_rng(seed).uniform(-2.5, 2.5, 165))
        return Echo(t, tuple(map(int, measured)))

    def test_input_is_only_time_and_received_echo(self):
        self.assertEqual(
            tuple(inspect.signature(obs.BodyWatch.tick).parameters),
            ("self", "now", "packet"),
        )
        w = obs.BodyWatch(8)
        self.assertFalse(w.authorizes_motion or w.hardware_output)
        self.assertIsNone(w.tick(0))
        self.assertIsNone(w.tick(10, self.packet()))
        self.assertFalse(w.last.full_coverage)
        self.assertLess(w.last.tiles, 1880)
        self.assertGreater(w.last.tiles, 0)

    def test_unknown_flat_plane_can_roll_and_pitch(self):
        for slope in ((0.04, 0.08), (-0.03, 0.11), (-0.04, -0.10), (0.02, 0.0)):
            for seed in range(6):
                packet = self.packet(slope=slope, seed=seed)
                m = obs.analyze(packet, 8)
                self.assertIsNone(m.fault, m)
                self.assertLessEqual(m.min_height, 118.0)
                self.assertGreaterEqual(m.max_height, 118.0)
                self.assertLess(abs(m.height - 118.0), 3.0)

    def test_single_obstruction_does_not_get_averaged_away(self):
        packet = self.packet()
        for j in (0, 5, 86, 154, 164):
            a = list(packet.ranges_mm)
            a[j] -= 70
            m = obs.analyze(Echo(0, tuple(a)), 8)
            self.assertIn(m.fault, ("body_close", "body_mismatch"), m)
            self.assertGreater(m.suspects, 0)

    def test_no_clipped_or_partial_frame_is_admitted(self):
        sample = self.packet().ranges_mm
        for bad in (False, True, 0, -1, 39, 601, float("nan"), 107.0):
            self.assertEqual(
                obs.analyze(Echo(0, (bad, *sample[1:])), 8).fault,
                "body_invalid",
            )
        for values in (sample[:-1], sample + (91,), list(sample), None):
            self.assertEqual(obs.analyze(Echo(0, values), 8).fault, "body_invalid")
        self.assertEqual(obs.analyze(Echo(0, (150,) * 165), 8).fault, "body_frozen")

    def test_clock_rejects_late_early_missing_and_repeated_values(self):
        for t in (10, -20, 0.0, True, 20):
            w = obs.BodyWatch(8)
            self.assertIsNone(w.tick(0))
            self.assertEqual(w.tick(10, self.packet(t=t)), "body_clock")
        w = obs.BodyWatch(8)
        self.assertEqual(w.tick(0, self.packet()), "body_clock")
        w = obs.BodyWatch(8)
        for now in range(0, 40, 10):
            self.assertIsNone(w.tick(now))
        self.assertEqual(w.tick(40), "body_timeout")
        self.assertEqual(w.tick(50, self.packet()), "body_timeout")
        self.assertEqual(w.when, 40)
        w = obs.BodyWatch(8)
        for t in range(0, 40, 10):
            self.assertIsNone(w.tick(t))
        self.assertIsNone(w.tick(40, self.packet()))
        self.assertEqual(w.tick(50, self.packet(t=20)), "body_frozen")

    def test_separate_receiver_never_claims_full_array_equivalence(self):
        w = obs.BodyWatch(8, require_full=True)
        self.assertIsNone(w.tick(0))
        self.assertEqual(w.tick(10, self.packet()), "body_coverage")
        self.assertFalse(w.authorizes_motion)
        self.assertLess(w.last.tiles, 1880)


class EnvironmentTest(unittest.TestCase):
    def setUp(self):
        from sim.body_sensor import Sensor
        from sim.sightline import Box

        self.pose = np.array([0.22, 0, 0.200, 1.0, 0, 0, 0])
        self.sensor = Sensor(8, 42)
        self.level = Sensor(8, 42, level=True)
        self.box = Box(0.580, 0.050, 0.100, 0.040)

    def test_box_and_plane_are_sensed_through_the_same_mount(self):
        empty = self.sensor.sample(10960, self.pose)
        hit = self.sensor.sample(10960, self.pose, (self.box,))
        self.assertIsNone(obs.analyze(empty, 8).fault)
        self.assertEqual(obs.analyze(hit, 8).fault, "body_close")
        self.assertEqual(hit, self.sensor.sample(10960, self.pose, (self.box,)))
        self.assertTrue(all(a <= b for a, b in zip(hit.ranges_mm, empty.ranges_mm)))

    def test_real_body_axes_disagree_with_levelled_assumption(self):
        angle = np.deg2rad(5.0 / 2)
        turned = self.pose.copy()
        turned[3:7] = (np.cos(angle), np.sin(angle), 0, 0)
        self.assertEqual(self.level.sample(0, self.pose), self.level.sample(0, turned))
        upright = self.sensor.sample(0, self.pose)
        tilted = self.sensor.sample(0, turned)
        self.assertNotEqual(upright, tilted)
        estimate = obs.analyze(tilted, 8)
        self.assertIsNone(estimate.fault)
        self.assertAlmostEqual(estimate.tilt_deg, 5.0, delta=1.0)

    def test_out_of_range_never_becomes_a_fake_floor(self):
        from sim.body_sensor import Sensor

        raised = self.pose.copy()
        raised[2] = 0.220
        sample = Sensor(0, 1).sample(0, raised)
        self.assertIn(0, sample.ranges_mm)
        self.assertEqual(obs.analyze(sample, 0).fault, "body_invalid")


class DeliveryTest(unittest.TestCase):
    def stream(self, mode="rigid6", delay=40):
        from sim.body_sensor import Stream

        pose = np.r_[0.22, 0, 0.20, 1.0, 0, 0, 0, np.zeros(10)]
        return Stream(pose, np.tile(pose, (1400, 1)), mode, 33123, delay)

    def test_no_early_access_and_no_transparent_echo(self):
        from sim.sightline import Box

        stream = self.stream()
        block = Box(0.58, 0.05, 0.1, 0.04)
        for now in range(0, 300 + 10700, 10):
            self.assertEqual(
                stream.at(now, 10650, block, None), stream.at(now, 10650, None, None)
            )
        self.assertNotEqual(
            stream.at(11000, 10650, block, None),
            stream.at(11000, 10650, None, None),
        )
        self.assertEqual(stream.at(11000, 10650, block, None).captured, 10960)
        self.assertEqual(
            stream.at(11000, 10650, block, "transparent"),
            stream.at(11000, 10650, None, None),
        )

    def test_bad_input_latches_and_does_not_select_a_new_scan(self):
        for behavior, reason in (
            ("drop", "body_timeout"),
            ("repeat", "body_clock"),
            ("future", "body_clock"),
            ("frozen", "body_frozen"),
            ("zero", "body_invalid"),
            ("partial", "body_invalid"),
            ("short", "body_close"),
        ):
            stream, watcher = self.stream(), obs.BodyWatch(6)
            for t in range(0, 460, 10):
                watcher.tick(t, stream.at(t, 100, None, behavior))
            self.assertEqual((watcher.when, watcher.fault), (440, reason), behavior)

    def test_fixed_and_hypothetical_level_returns_use_same_clock(self):
        for mode, count in (
            ("rigid6", 165), ("rigid0", 165), ("level165", 165), ("level1880", 1880)
        ):
            stream = self.stream(mode, delay=30)
            self.assertIsNone(stream.at(20, 10, None, None))
            packet = stream.at(30, 10, None, None)
            self.assertEqual((packet.captured, len(packet.ranges_mm)), (0, count))


class ReplayTest(unittest.TestCase):
    def test_receiver_only_merges_by_first_veto(self):
        from tools.body_ranging import earliest

        ok = {"at": None, "reason": None}
        x = {"at": 10520, "reason": "body_close"}
        y = {"at": 10510, "reason": "floor_invalid"}
        self.assertEqual(earliest(ok, ok), ok)
        self.assertEqual(earliest(x, ok), x)
        self.assertEqual(earliest(ok, x), x)
        self.assertEqual(earliest(x, y), y)

    def test_delivery_can_reach_both_deadlines_without_reading_world_labels(self):
        from tools.body_ranging import CASES, observe
        from sim.body_sensor import Stream

        q = np.r_[0.22, 0, 0.2, 1.0, 0, 0, 0, np.zeros(10)]
        for delay in (10, 40):
            source = Stream(q, np.tile(q, (1400, 1)), "rigid6", 33123, delay)
            sense = observe(source, CASES["late_box"])
            self.assertEqual(sense["at"], 10660 + delay)
            self.assertEqual(sense["reason"], "body_close")
            self.assertLess(sense["max_tiles"], 1880)
            self.assertFalse(sense["full_coverage"])


class JointTest(unittest.TestCase):
    def streams(self):
        from sim.body_sensor import Stream

        q = np.r_[0.0, 0, 0.20, 1.0, 0, 0, 0, np.zeros(10)]
        return [
            Stream(q, np.tile(q, (1400, 1)), mode, 73, lag)
            for mode, lag in (("level1880", 10), ("rigid6", 20))
        ]

    def test_mandatory_channel_cannot_be_omitted_by_supplement(self):
        _, body = self.streams()
        w = obs.JointWatch()
        for t in range(0, 50, 10):
            w.tick(t, None, body.at(t, 0, None, None))
        self.assertEqual((w.fault, w.when), ("floor_timeout", 40))
        self.assertFalse(w.authorizes_motion or w.hardware_output)

    def test_restamping_frozen_primary_is_caught_even_if_body_channel_changes(self):
        old, body = self.streams()
        w = obs.JointWatch()
        for t in range(0, 310, 10):
            self.assertIsNone(w.tick(t, old.at(t, 0, None, None), body.at(t, 0, None, None)))
        self.assertEqual(
            w.tick(310, old.at(310, 0, None, "frozen"), None), "floor_frozen"
        )
        self.assertEqual(w.when, 310)
        self.assertEqual(w.tick(320), "floor_frozen")

    def test_secondary_malformed_does_not_wait_for_next_primary(self):
        old, body = self.streams()
        w = obs.JointWatch()
        for t in range(0, 330, 10):
            w.tick(t, old.at(t, 0, None, None), body.at(t, 0, None, "partial"))
        self.assertEqual((w.fault, w.when), ("body_invalid", 320))


if __name__ == "__main__":
    unittest.main()

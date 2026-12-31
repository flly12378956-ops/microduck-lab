"""A timed simulation target is fixed before transmission and never retimed."""

from dataclasses import replace
from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class ClockTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import stride_playout as clock, stride_distance as d
        from tools import distance_trial as t

        self.np = np
        self.clock = clock
        self.d = d
        self.t = t

    def test_first_arrival_anchor_and_strict_packet_order(self):
        clock = self.clock
        for phase in range(11):
            r = clock.Receiver()
            for k, lag in enumerate([phase, 10, 1, 0, 2, 8, 4, 3, 2, 8, 9]):
                arrived = 10 * k + lag - 20
                due = r.receive(k, arrived)
                self.assertEqual(due, 10 * k + phase)
                self.assertGreaterEqual(due - arrived, 10)
            self.assertLessEqual(r.peak, clock.DEPTH)
            r.finish(11)
            with self.assertRaises(ValueError):
                r.receive(11, 94)
        for bad in ((2, -6), (0, -6), (1, -17), (1, 5), (1, -6.0), (True, -6)):
            r = clock.Receiver()
            r.receive(0, -16)
            with self.assertRaises(ValueError):
                r.receive(*bad)
            with self.assertRaises(ValueError):
                r.receive(1, -6)
        short = clock.Receiver()
        with self.assertRaises(ValueError):
            short.finish(1)
        with self.assertRaises(ValueError):
            short.receive(0, 0)
        with self.assertRaises(ValueError):
            clock.Receiver("unknown")

    def test_future_arrivals_cannot_revise_the_prefix(self):
        np, clock = self.np, self.clock
        slots = np.arange(100) * 10
        raw = slots + 4
        other = raw.copy()
        other[41::2] -= 2
        other[42::2] += 2
        for kind in clock.KINDS:
            first, _ = clock.timeline(clock._order(raw).astype(np.int32), kind)
            second, _ = clock.timeline(clock._order(other).astype(np.int32), kind)
            np.testing.assert_array_equal(first[:41], second[:41])
            if kind == "residual1":
                self.assertEqual(second[41], raw[41] - 1)
                self.assertEqual(second[42], raw[42] + 1)
            else:
                np.testing.assert_array_equal(first, second)
        invalid = clock._order(raw).astype(np.int32)
        invalid[8] = 0  # half-millisecond receipt is outside this protocol
        with self.assertRaises(ValueError):
            clock.timeline(invalid, "anchored")

    def test_every_half_millisecond_matches_the_intended_plant_input(self):
        d, t, np, clock = self.d, self.t, self.np, self.clock
        n = d.length(84)
        frame = t.jobs("demo")[0]
        for lag, jitter in ((0, 0), (1, 1), (2, 2), (8, 2), (10, 0)):
            run = replace(frame.run, case=dict(frame.run.case, delay_ms=lag))
            raw = replace(frame, run=run, jitter=jitter)
            for kind in clock.KINDS:
                plant, stamp = clock.plant_input(raw, n, kind)
                phase = 4 if kind == "common4" else lag
                delta = min(jitter, 1) if kind == "residual1" else 0
                self.assertEqual(plant.run.case["delay_ms"], phase)
                self.assertEqual(plant.jitter, delta)
                self.assertEqual(plant.channel, raw.channel)
                self.assertEqual(plant.run.drive, raw.run.drive)
                self.assertEqual(stamp["target_count"], n)
                self.assertEqual(stamp["released_before_end"], n - int(phase == 10))
                self.assertLessEqual(stamp["peak_pending"], clock.DEPTH)
                direct = d.schedule(raw, n)
                if lag == phase and delta == jitter:
                    np.testing.assert_array_equal(d.schedule(plant, n), direct)
                    self.assertEqual(stamp["changed_targets"], 0)
                else:
                    self.assertGreater(stamp["changed_targets"], 0)

    def test_all_possible_feedback_commands_have_sufficient_notice(self):
        d, t, clock = self.d, self.t, self.clock
        for profile in d.PROFILES:
            for gain in (1, 2, 3):
                actions = [
                    dict(tick=t.h.START + t.h.CYCLE * i, gain=gain)
                    for i in range(t.h.cycles(84))
                ]
                margin = clock.command_margin(84, profile, actions)
                self.assertGreaterEqual(margin, 580)

    def test_distinct_source_stamp_and_unchanged_calibration(self):
        from tools import distance_sync as sync

        for profile in self.d.PROFILES:
            old = self.t.manifest("demo", 84, profile, 2)
            new = sync.manifest("demo", 84, profile, 2, "anchored")
            for k in ("input_sha", "steps", "expected", "calibration", "env"):
                self.assertEqual(old[k], new[k])
            self.assertFalse(new["hardware_output"] or new["authorizes_motion"])
            self.assertFalse(new["protective_return"])
            self.assertEqual(
                set(new["sources"]) - set(old["sources"]),
                {"sim/stride_playout.py", "tools/distance_sync.py"},
            )
        for family in ("unknown", None):
            with self.assertRaises(ValueError):
                sync.manifest(family, 84, "corrected", 2, "anchored")

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt-in"
    )
    def test_same_dynamics_when_no_transport_jitter_and_no_retiming(self):
        d, t, clock = self.d, self.t, self.clock
        job = t.jobs("demo")[0]
        plant, info = clock.plant_input(job, d.length(12), "anchored")
        self.assertEqual(info["changed_targets"], 0)
        states = []
        for actual in (job, plant):
            trace = d.simulate(
                actual,
                12,
                controller=t.h.Heading(12),
                noise=d.errors(job, 12),
            )
            states.append(trace)
        for key in ("commands", "history", "gyro", "loads"):
            self.np.testing.assert_array_equal(
                getattr(states[0], key), getattr(states[1], key)
            )


if __name__ == "__main__":
    unittest.main()

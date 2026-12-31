"""Continuous experiment, including the 10 s kernel boundary. No devices."""

from dataclasses import replace
from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class DistanceTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import stride_distance as d

        self.np = np
        self.d = d
        self.job = next(iter(d.stream.select("frames")))

    def test_reference_repetition_and_future_only_change(self):
        np, d = self.np, self.d
        ref = d.routes.plan("s42", 12)
        np.testing.assert_array_equal(d.reference(12), ref)
        long = d.reference(84)
        self.assertEqual(long.shape, (6116, 10))
        np.testing.assert_array_equal(long[:888], ref[:888])
        np.testing.assert_array_equal(long[-512:], ref[-512:])
        orig = long.copy()
        d.adjust(long, 757, 3)
        np.testing.assert_array_equal(long[:818], orig[:818])
        self.assertAlmostEqual(long[847, 5] - orig[847, 5], 3 * d.plant.TICK, 14)
        for gain in [0, 4, 2.0, True]:
            with self.assertRaises(ValueError):
                d.adjust(long, 757, gain)
        self.assertTrue(d.within_limits(long))
        long[1234, 3] += 100 * d.plant.TICK
        self.assertFalse(d.within_limits(long))

    def test_schedule_continues_through_boundaries_and_has_no_lookahead(self):
        d, np = self.d, self.np
        job = replace(self.job, jitter=2)
        schedule = d.schedule(job, 6116)
        base = d.engine.schedule(4, d.stream.delivery(job))
        np.testing.assert_array_equal(schedule[:28000], base)
        self.assertTrue((schedule <= np.arange(len(schedule)) // 20 + 1).all())
        self.assertTrue((schedule >= np.arange(len(schedule)) // 20).all())
        self.assertFalse(np.array_equal(schedule[28000:56000] - 1400, base))
        c = dict(job.run.case, delay_ms=9)
        with self.assertRaises(ValueError):
            d.schedule(replace(job, run=replace(job.run, case=c)), 6116)

    def test_drive_window_full_duration_or_original_local_pulse(self):
        from sim.drive_margin import DriveMargin

        d = self.d
        full = DriveMargin(0.9)
        pulse = DriveMargin(1, 0.85, 3100, 4100)
        self.assertEqual(
            d.options(replace(self.job.run, drive=full), 6116, 2000)[8], 41160
        )
        self.assertEqual(
            d.options(replace(self.job.run, drive=pulse), 6116, 2000)[8], -15900
        )
        special = replace(self.job.run, case=dict(self.job.run.case, terrain="pulse"))
        self.assertEqual(d.options(special, 6116, 1000)[0], 0)
        self.assertEqual(d.options(special, 6116, 0)[0], 1)

    def test_same_criteria_and_no_rounding_through_the_screen(self):
        d = self.d
        z = dict(
            samples=6116,
            stop_s=None,
            warnings=0,
            saturation=0,
            limits=True,
            sides="RL" * 42,
            land=[2100 + 700 * i for i in range(84)],
            dist=[20.0] * 84,
            slip=[2.0, 1.9],
            twist=[0.5, 0.5, 0.5],
            first_over_ms=None,
            within=True,
            tail={"quiet": True},
        )
        self.assertFalse(d.reasons(z, 84))
        for key, val, error in (
            ("samples", 6115, "incomplete"),
            ("stop_s", 60, "incomplete"),
            ("warnings", 1, "incomplete"),
            ("saturation", 1, "saturation"),
            ("limits", False, "command"),
            ("sides", "LR" * 42, "support_order"),
            ("land", z["land"][:-1] + [60201], "interval"),
            ("land", [3900 + 700 * i for i in range(84)], "interval"),
            ("dist", [19.999999999] + [20.0] * 83, "step_length"),
            ("twist", [0.5, 0.5, 0.50000001], "twist"),
            ("first_over_ms", 43, "twist"),
            ("slip", [2.0000000001, 0.2], "slip"),
            ("within", False, "missing_support"),
            ("tail", None, "tail"),
        ):
            self.assertIn(error, d.reasons(dict(z, **{key: val}), 84))

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt-in"
    )
    def test_exact_legacy_14_second_dynamics_and_sensor_timestamps(self):
        from sim import stride_score as score

        d, np = self.d, self.np
        old = d.routes.plan("s42", 12)
        zero = np.zeros((1400, 3))
        for job in list(d.stream.select("frames"))[:3]:
            job = replace(job, jitter=2)
            new = d.simulate(job, 12)
            ref = d.engine.rollout(
                job.run,
                score.Fixed(old),
                zero,
                zero,
                "r2",
                arrivals=d.stream.delivery(job),
            )
            np.testing.assert_array_equal(new.history[:, :17], ref.sim.qpos)
            np.testing.assert_array_equal(new.gyro[::2], ref.sim.gyro)
            np.testing.assert_array_equal(new.loads, ref.sim.loads)
            self.assertEqual(
                new.audit["landing_exact_mm"], ref.audit["landing_exact_mm"]
            )
            self.assertEqual(new.fp, ref.sim.footprint)
            self.assertEqual(new.saturation, ref.sim.saturated)
            self.assertEqual(
                d.summarize(new, 12)["tail"]["quiet"],
                score.motion(ref, 12)["rest_tail"]["quiet_diagnostic"],
            )

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt-in"
    )
    def test_feedback_replays_using_only_logged_gyro_and_past_actions(self):
        d, np = self.d, self.np
        job = self.job
        noise = d.errors(job, 12)
        actual = d.simulate(job, 12, controller=d.heading.Heading(12), noise=noise)
        gains = [a.gain for a in actual.actions]
        self.assertEqual(len(gains), 2)
        replay = d.simulate(job, 12, gains=gains)
        np.testing.assert_array_equal(actual.history, replay.history)
        np.testing.assert_array_equal(actual.gyro, replay.gyro)
        self.assertEqual(d.summarize(actual, 12)["errors"], [])
        altered = noise.copy()
        altered[1513:] += 1.2
        different = d.simulate(job, 12, controller=d.heading.Heading(12), noise=altered)
        self.assertEqual(actual.actions[0], different.actions[0])
        np.testing.assert_array_equal(actual.history[:948], different.history[:948])

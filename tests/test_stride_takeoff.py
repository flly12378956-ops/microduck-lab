"""Causal high-load takeoff profile. Offline only."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Takeoff(unittest.TestCase):
    def test_historical_imu_is_distinct_from_a_native_stream(self):
        from tools import takeoff_trial as t
        from dataclasses import replace

        rows = t.panel("edge")
        self.assertEqual(len(rows), 360)
        self.assertEqual(
            t.reserve.signature(rows),
            "ef2b73508c1407702db8dc6509238acdd0955355c78bdbbdc593ab213597dabc",
        )
        for family, expected in (("load", 2), ("supply", 2), ("rails", 1)):
            job = next(x for x in rows if x.family == family)
            data = t.stream.signals(job)
            self.assertEqual(data.stats.lag_ticks, expected)
            t.base.check_grid(job, data)
            invalid = replace(data, stats=replace(data.stats, lag_ticks=3 - expected))
            with self.assertRaises(ValueError):
                t.base.check_grid(job, invalid)

    def test_new_challenge_and_early_shape_fingerprints(self):
        from tools import takeoff_trial as t
        from sim import stride_stream as s, stride_sealed

        rows = t.panel("fresh")
        self.assertEqual(len(rows), 648)
        self.assertEqual(len(set(map(s.identity, rows))), 648)
        old = stride_sealed.jobs() + t.base.challenge()
        self.assertFalse(
            {j.run.case["seed"] for j in old} & {j.run.case["seed"] for j in rows}
        )
        self.assertEqual(t.reserve.signature(rows), t.FRESH)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(
                (a.run.case, a.channel, a.jitter), (b.run.case, b.channel, b.jitter)
            )
            self.assertNotEqual(a.run.drive, b.run.drive)
            self.assertLessEqual(a.channel.ready(863), 4330)
        self.assertEqual(len(t.panel("examples")), 4)
        with self.assertRaises(ValueError):
            t.panel("typo")

    def test_read_policy_does_not_accept_impostor(self):
        from tools import unload_trial as t

        with self.assertRaises(ValueError):
            t.init_policy("m29", None, None, None)

    def test_calibration_selection_not_scoring_cases(self):
        from tools import takeoff_fit as fit

        a, b = fit.grid("basic"), fit.grid("broad")
        self.assertEqual((len(a), len(b)), (702, 1296))
        self.assertEqual({j.name for j in a + b}, {"fit", "augment"})
        self.assertFalse(any("seed" in j.case for j in a + b))
        with self.assertRaises(ValueError):
            fit.grid("reserve")

    def test_all_1400_forks_and_limits(self):
        from sim import (
            stride_takeoff as new,
            stride_caution as old,
            stride_focus as m26,
            stride_plans as plans,
        )
        import numpy as np

        self.assertEqual(plans.first(new.full(), m26.full()), (3630, 3630))
        self.assertEqual(
            np.argwhere(new.full() != m26.full()).tolist(),
            [[i, 3] for i in range(363, 367)],
        )
        self.assertFalse(new.full().flags.writeable)
        for k in range(1400):
            n, a = old.choice(k)
            m, b = new.choice(k)
            self.assertEqual(n, m)
            if a is None:
                self.assertIsNone(b)
                continue
            if not n:
                self.assertIs(a, b)
            self.assertEqual(plans.first(a, m26.full()), plans.first(b, new.full()))
            self.assertIs(plans.check(b), b)
        for k in (-1, True, 1400, 251.0):
            with self.assertRaises(ValueError):
                new.choice(k)

    def test_old_alarm_first(self):
        from sim import stride_takeoff as new, stride_caution as old

        v = object.__new__(new.M29)
        v.estimated = (44.0, 0.0)
        v.longitudinal = 0.41
        for flag in ("history", "streak", "opening", old.SIDE, old.FRONT):
            with patch.object(old.M27, "_gates", return_value=flag):
                self.assertEqual(v._gates(433), flag)
        with patch.object(old.M27, "_gates", return_value=None):
            self.assertIsNone(v._gates(432))
            self.assertEqual(v._gates(433), new.RETURN)
            v.longitudinal = -0.9
            self.assertIsNone(v._gates(433))

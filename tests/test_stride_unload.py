"""For the optional empirically selected M28 action. No robot connection."""

from importlib.util import find_spec
from unittest.mock import patch
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Unload(unittest.TestCase):
    def test_parent_can_preload_unmodified_routes(self):
        from sim import stride_unload as u

        with patch.object(
            u.safe.M27, "__init__", lambda self: self._choice(0) and None
        ):
            self.assertFalse(u.M28().relieved)

    def test_challenge_fingerprint(self):
        from tools import unload_trial as t

        self.assertEqual(
            t.reserve.signature(t.challenge()),
            "4954f4f0c4c1ca00136f5b7c3f57dd284a903d1041ba6aedbe62367e38fa6a1d",
        )

    def test_alarms_still_choose_the_same_fork(self):
        from sim import (
            stride_caution as old,
            stride_unload as new,
            stride_plans as plans,
            stride_focus,
        )
        import numpy as np

        self.assertEqual(plans.first(new.active(), stride_focus.full()), (4960, 4960))
        self.assertEqual(np.count_nonzero(new.active() - stride_focus.full()), 2)
        self.assertFalse(new.active().flags.writeable)
        for k in range(434, 1400):
            n, a = old.choice(k)
            size, b = new.option(k)
            self.assertEqual(n, size)
            if a is None:
                self.assertIsNone(b)
            else:
                self.assertEqual(
                    plans.first(a, stride_focus.full()),
                    plans.first(b, new.reference(k * 10)),
                )
                self.assertIs(plans.check(b), b)
                if n <= 3:
                    self.assertIs(a, b)
        for k in (0, 433, False, 1121.1, 1400):
            with self.assertRaises(ValueError):
                new.option(k)

    def test_override_before_the_new_target_is_committed(self):
        from sim import stride_unload as u, stride_focus as f, stride_plans as p

        for k in (434, 492, 493, 494, 495, 497):
            v = object.__new__(u.M28)
            v.mode = "pair"
            v.walk = v.selected = u.active()
            v.relieved = True
            v._trip(k, "streak")
            if k <= 493:
                self.assertIs(v.walk, f.full())
                self.assertEqual((v.fork, v.sent), (4950, 4990))
            else:
                self.assertIs(v.walk, u.active())
                self.assertEqual((v.fork, v.sent), (5670, 5670))
            self.assertEqual(p.first(v.selected, v.walk), (v.fork, v.sent))

    def test_already_latched_veto_is_never_replaced(self):
        from sim import stride_caution as old, stride_unload as new, stride_focus

        v = object.__new__(new.M28)
        v.walk = v.selected = stride_focus.full()
        v.relieved = False
        for reason in (
            "history",
            "longitudinal_fit",
            "lateral_envelope",
            "support_fit",
            "opening",
        ):
            with patch.object(old.M27, "_gates", return_value=reason):
                self.assertEqual(v._gates(433), reason)
                self.assertFalse(v.relieved)
                self.assertIs(v.selected, stride_focus.full())
        with patch.object(old.M27, "_gates", return_value=old.FRONT):
            self.assertIsNone(v._gates(433))
            self.assertTrue(v.relieved)
            self.assertIs(v.selected, new.active())
            with self.assertRaises(ValueError):
                v._gates(433)

    def test_independent_challenge_is_matched(self):
        from tools import unload_trial as t
        from sim import stride_stream as s, stride_sealed

        a = t.challenge()
        self.assertEqual(len(a), 324)
        self.assertEqual(len(set(map(s.identity, a))), 324)
        self.assertFalse(
            {j.run.case["seed"] for j in a}
            & {j.run.case["seed"] for j in stride_sealed.jobs()}
        )
        for j, k in zip(a[::2], a[1::2], strict=True):
            self.assertEqual(j.run.case, k.run.case)
            self.assertEqual(
                {j.run.drive.torque_scale, k.run.drive.torque_scale}, {1.0, 0.9}
            )
            self.assertGreaterEqual(j.run.case["delta_g"], 32)
            self.assertGreaterEqual(j.run.case["trunk_shift_mm"][0], 0.40)
            self.assertEqual(j.jitter, 0)

    def test_a_late_alarm_is_never_a_clean_success(self):
        from tools import unload_trial as t

        self.assertEqual(t.outcome(12, [], None), "complete")
        self.assertEqual(t.outcome(12, [], 11220), "failed")
        self.assertEqual(t.outcome(0, [], 2500), "hold")
        self.assertEqual(t.outcome(2, [], 4330), "short")
        self.assertEqual(t.outcome(2, ["saturation"], 4330), "failed")

"""Absolute reaction times, unmodified thresholds, no actuator access."""

from importlib.util import find_spec
import unittest
from vision.tag_watch import Watch, PREVIEW, Frame, Scan


class Closing(unittest.TestCase):
    def trial(self, step, enabled):
        w = Watch(12, closing=enabled)
        for tick in range(0, 3050, 10):
            f = None
            if tick % 50 == 40:
                t = tick - 40
                f = Frame(
                    t, "tag:12", 0.0, 1.0 - step * max(0, t - PREVIEW) / 1000, 0.035
                )
            scan = Scan(tick, (1.0, 1.0, 1.0), 0.02)
            if w.tick(tick, f, scan):
                break
        return w

    def test_first_observations_and_confidence(self):
        for speed in (0, 0.01, -0.04):
            self.assertIsNone(self.trial(speed, True).fault)
        a = self.trial(0.04, True)
        self.assertEqual(a.fault, "closing")
        self.assertGreaterEqual(a.when - PREVIEW, 1850)
        self.assertLessEqual(a.when - PREVIEW, 2500)
        self.assertIsNone(self.trial(0.04, False).fault)
        with self.assertRaises(ValueError):
            Watch(12, closing=1)


@unittest.skipUnless(
    all(find_spec(n) for n in ("numpy", "mujoco", "cv2")), "install lab dependencies"
)
class ReturnTable(unittest.TestCase):
    def test_all_ticks_and_deadlines(self):
        from sim import stride_interrupt as s, stride_plans as p, stride_brake as b

        table = {}
        for option in (False, True):
            for k in range(1400):
                n, w = s.choice(k, rear=option)
                n0, v = b.choice(k)
                self.assertLessEqual(n, n0)
                if w is None:
                    self.assertGreater(k, 1064)
                    self.assertEqual(n, 12)
                    continue
                self.assertFalse(w.flags.writeable)
                if id(w) not in table:
                    table[id(w)] = p.first(w, s.full())
                fork, sent = table[id(w)]
                self.assertGreaterEqual(fork, k * 10 + 20)
                self.assertGreaterEqual(sent, fork)
                if 51 <= k <= 250 and option:
                    self.assertIsNot(w, v)
                if k <= 50 or (k <= 250 and not option):
                    self.assertIs(w, v)
        for k, n in [
            (250, 0),
            (251, 2),
            (493, 3),
            (494, 4),
            (565, 4),
            (566, 5),
            (671, 5),
            (672, 6),
            (696, 6),
            (697, 7),
            (802, 7),
            (803, 8),
            (827, 8),
            (828, 9),
            (933, 9),
            (934, 10),
            (958, 10),
            (959, 11),
            (1064, 11),
        ]:
            self.assertEqual(s.choice(k)[0], n, k)
        for bad in (-1, 1400, 5.0, False):
            with self.assertRaises(ValueError):
                s.choice(bad)

    def test_earlier_imu_alert_stays_on_original_table(self):
        from sim import (
            stride_look as sl,
            stride_brake as original,
            stride_interrupt as adv,
        )

        obj = object.__new__(sl.Reactive)
        obj.rear = True
        obj.reason = "streak"
        for k in range(1400):
            self.assertIs(obj._choice(k)[1], original.choice(k)[1])
        obj.reason = "visual_stop"
        for k in range(1400):
            self.assertIs(obj._choice(k)[1], adv.choice(k, rear=True)[1])

    def test_extended_uses_reference_only_before_trigger(self):
        from sim import stride_interrupt as s, stride_plans as p, plant
        import numpy as np

        for k, n in (
            (566, 5),
            (672, 6),
            (697, 7),
            (803, 8),
            (828, 9),
            (934, 10),
            (1044, 11),
        ):
            y = s.choice(k)[1]
            self.assertEqual(p.first(y, s.full())[0], s.FORK[n] * 10)
            np.testing.assert_array_equal(y[: k + 2], s.full()[: k + 2])
        np.testing.assert_array_equal(s.choice(240, rear=True)[1][:252], s.full()[:252])
        v = s.choice(240, rear=True)[1]
        np.testing.assert_array_equal(
            np.rint((v[-1] - v[251]) / plant.TICK), [0, 0, -8, 63, 115] * 2
        )

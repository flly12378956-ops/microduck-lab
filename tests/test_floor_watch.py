"""The optional floor check only sees timestamped positive returns."""

import inspect
import math
import unittest

from vision import floor_watch as f


def floor():
    return tuple(round(t * 120 / 105) for t in f.AIM_MM)


class FloorWatchTests(unittest.TestCase):
    def test_cover_is_strict_at_farthest_and_closest_points(self):
        self.assertEqual(len(f.AIM_MM), 40 * 47)
        self.assertEqual((min(f.X), max(f.X)), (100, 490))
        self.assertEqual((min(f.Y), max(f.Y)), (-230, 230))
        offset = 1 + 2 * math.sin(math.radians(0.25 / 2)) * max(f.AIM_MM)
        self.assertLess(offset + math.hypot(5, 5), 15)
        self.assertTrue(0 < 15 - offset < 15 + offset < 20)
        self.assertTrue(all(t + 3 < a < b for t, (a, b) in zip(f.AIM_MM, f.BANDS)))

    def test_only_time_and_packet_no_bypass(self):
        g = f.FloorWatch()
        self.assertFalse(g.authorizes_motion or g.hardware_output)
        self.assertEqual(list(inspect.signature(g.tick).parameters), ["now", "packet"])
        for now in range(0, 401, 10):
            arriving = now >= 40 and now % 20 == 0
            sample = f.Echo(now - 40, floor()) if arriving else None
            self.assertIsNone(g.tick(now, sample))
        self.assertEqual(g.when, None)
        self.assertEqual(
            g.tick(410, f.Echo(380, (None,) + floor()[1:])), "floor_invalid"
        )
        self.assertEqual(g.tick(420, f.Echo(400, floor())), "floor_invalid")
        self.assertEqual(g.when, 410)

    def test_one_bad_ray_is_enough_even_at_last_edge(self):
        for index in (0, 1, len(f.AIM_MM) // 2, len(f.AIM_MM) - 1):
            for value, fault in [
                (math.floor(f.AIM_MM[index] + 3), "floor_close"),
                (math.ceil(f.BANDS[index][1]) + 1, "floor_mismatch"),
                (False, "floor_invalid"),
                (math.nan, "floor_invalid"),
                (math.inf, "floor_invalid"),
                (None, "floor_invalid"),
                (0, "floor_invalid"),
                ("200", "floor_invalid"),
                (10**300, "floor_invalid"),
            ]:
                g = f.FloorWatch()
                g.tick(0)
                sample = list(floor())
                sample[index] = value
                self.assertEqual(g.tick(10, f.Echo(0, tuple(sample))), fault)

    def test_unknown_and_direct_hit_have_priority_over_minor_disagreement(self):
        samples = list(floor())
        samples[0] = math.ceil(f.BANDS[0][1]) + 1
        samples[-1] = 55
        self.assertEqual(f.check(f.Echo(0, tuple(samples))), "floor_close")
        samples[4] = None
        self.assertEqual(f.check(f.Echo(0, tuple(samples))), "floor_invalid")

    def test_unknown_reordered_missing_replayed_and_future_never_clear(self):
        for value in [[], object(), f.Echo(0, floor()[:-1]), f.Echo(0, list(floor()))]:
            g = f.FloorWatch()
            g.tick(0)
            self.assertEqual(g.tick(10, value), "floor_invalid")
        for captured in (0, -10, 19, True, 30, 40, 1000):
            g = f.FloorWatch()
            g.tick(0)
            g.tick(10, f.Echo(0, floor()))
            g.tick(20)
            self.assertEqual(g.tick(30, f.Echo(captured, floor())), "floor_clock")
        for t in (0.0, True, -10, 10):
            self.assertEqual(f.FloorWatch().tick(t), "floor_clock")
        for initial, deadline in ((False, 40), (True, 60)):
            g = f.FloorWatch()
            for now in range(0, deadline, 10):
                r = f.Echo(0, floor()) if initial and now == 10 else None
                self.assertIsNone(g.tick(now, r))
            self.assertEqual(g.tick(deadline), "floor_timeout")
            self.assertEqual(
                g.tick(deadline + 10, f.Echo(20, floor())), "floor_timeout"
            )

"""Offline decisions never authorize hardware and never consume simulated state."""

import inspect
import math
import unittest
from dataclasses import replace

from vision.tag_watch import Frame, Scan, Watch


def image(ms, **kw):
    return replace(Frame(ms, "tag:7", 0.0, 1.0, 0.035), **kw)


def scan(ms, **kw):
    return replace(Scan(ms, (0.8, 0.8, 0.8), 0.02), **kw)


def ready():
    w = Watch(7)
    for t in range(0, 310, 10):
        fresh = t % 50 == 0
        w.tick(t, image(t) if fresh else None, scan(t) if fresh else None)
    return w


class TagWatch(unittest.TestCase):
    def test_stable_unique_history_and_no_motion_grant(self):
        w = ready()
        self.assertIsNone(w.fault)
        self.assertTrue(w.observing)
        self.assertEqual(
            list(inspect.signature(w.tick).parameters), ["now", "frame", "scan"]
        )
        self.assertFalse(w.hardware_output)
        self.assertIsNone(w.tick(310))
        with self.assertRaises(ValueError):
            Watch(True)

    def test_cannot_start_without_both_sources_or_three_views(self):
        for nf, ns in [(1, 7), (7, 1), (2, 2), (0, 0), (0, 7), (7, 0)]:
            w = Watch(7)
            for k in range(31):
                t = k * 10
                w.tick(
                    t,
                    image(t) if k % 5 == 0 and k // 5 >= 7 - nf else None,
                    scan(t) if k % 5 == 0 and k // 5 >= 7 - ns else None,
                )
            self.assertEqual(w.fault, "preflight")
            self.assertFalse(w.observing)

    def test_stop_does_not_reset_when_an_obstacle_disappears(self):
        for lane in range(3):
            w = ready()
            a = [1.0] * 3
            a[lane] = 0.311
            self.assertEqual(
                w.tick(310, None, scan(310, distances=tuple(a))), "clearance"
            )
            self.assertEqual(w.tick(320, image(320), scan(320)), "clearance")
            self.assertEqual(w.when, 310)
            self.assertFalse(w.observing)

    def test_future_repeat_and_malformed_inputs_close(self):
        for f, s in [
            (image(300), None),
            (image(311), None),
            (None, scan(301, distances=(0.9,))),
            (None, scan(311)),
            (None, scan(300)),
            (image(310, target="tag:9"), None),
            (image(310, x=0.101), None),
            (image(310, z=0.629), None),
            (image(310, error=0), None),
            (image(310, z=None), None),
        ]:
            self.assertIsNotNone(ready().tick(310, f, s))
        for x in (True, False, None, math.nan, math.inf, -math.inf, "1"):
            for f, s in [
                (image(310, z=x), None),
                (image(310, error=x), None),
                (image(310, x=x), None),
                (None, scan(310, error=x)),
                (None, scan(310, distances=(1.0, x, 1.0))),
            ]:
                self.assertIsNotNone(ready().tick(310, f, s))
        for n in (300, 305, 320, False, 310.0):
            self.assertEqual(ready().tick(n), "clock")

    def test_fresh_vision_cannot_substitute_for_range_and_vice_versa(self):
        for camera, last, kind in [
            (True, 420, "frame_stale"),
            (False, 400, "scan_stale"),
        ]:
            w = ready()
            for t in range(310, last + 1, 10):
                self.assertIsNone(
                    w.tick(t, None if camera else image(t), scan(t) if camera else None)
                )
            self.assertEqual(w.tick(last + 10), kind)

    def test_sudden_depth_jump_unknown_foreground_and_too_near(self):
        self.assertEqual(ready().tick(310, image(310, z=0.65)), "depth_jump")
        self.assertEqual(ready().tick(310, image(310, z=0.625)), "near")
        self.assertEqual(
            ready().tick(310, Frame(310, None, None, None, None)), "identity"
        )
        for vals in [(0.7, 0.7, 0.7), (0.9, 1.1, 1.0)]:
            w = Watch(7)
            for k in range(31):
                fresh = k % 5 == 0
                w.tick(
                    10 * k,
                    image(10 * k, z=vals[k // 5 % 3]) if fresh else None,
                    scan(10 * k) if fresh else None,
                )
            self.assertFalse(w.observing)
            self.assertIsNotNone(w.fault)


if __name__ == "__main__":
    unittest.main()

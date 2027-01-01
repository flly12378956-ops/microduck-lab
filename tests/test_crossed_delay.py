"""Behavioral checks on paired input generation. No physics or live device."""

from dataclasses import replace
from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("numpy", "mujoco"))
if READY:
    import numpy as np


@unittest.skipUnless(READY, "offline numerical stack")
class Attribution(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.crossed_delay"), "missing crossed inputs")
        from sim import crossed_delay as x

        self.x = x
        self.rows = x.panel()

    def test_no_confounding_across_delays(self):
        self.assertEqual(len(self.rows), 96)
        different = set()
        for start in range(0, 96, 12):
            part = self.rows[start : start + 12]
            first = part[0].job
            different.add(self.x.noise(first))
            self.assertEqual({a.block for a in part}, {1 + start // 48})
            self.assertEqual(
                [(a.job.run.case["delay_ms"], a.name) for a in part],
                [(d, k) for d in (4, 5, 6) for k in ("base", "host", "link", "mixed")],
            )
            for a in part:
                cfg = dict(a.job.run.case, delay_ms=4)
                self.assertEqual(cfg, first.run.case)
                self.assertEqual(a.job.run.drive, first.run.drive)
                self.assertEqual(a.job.channel, first.channel)
                self.assertEqual(self.x.noise(a.job), self.x.noise(first))
            self.assertEqual(
                len(
                    {
                        self.x.clocks(a).proof["link_sha"]
                        for a in part
                        if a.name == "link"
                    }
                ),
                3,
            )
        self.assertEqual(len(different), 8)

    def test_single_disturbance_reallocated_not_replaced(self):
        for start in range(0, 96, 12):
            for k in range(start, start + 12, 4):
                base, host, link, mixed = map(self.x.clocks, self.rows[k : k + 4])
                np.testing.assert_array_equal(host.direct, link.direct)
                np.testing.assert_array_equal(mixed.direct, host.direct)
                np.testing.assert_array_equal(host.host, base.direct)
                np.testing.assert_array_equal(link.host, link.direct)
                self.assertFalse(np.array_equal(mixed.host, link.direct))
                self.assertFalse(np.array_equal(mixed.host, host.host))
                self.assertTrue(np.isin(host.direct - base.direct, (-1, 0, 1)).all())
                self.assertTrue(
                    ((mixed.host == link.direct) | (mixed.host == base.direct)).all()
                )
                self.assertEqual(host.proof["direct_send_p99_ms"], 12)
                self.assertEqual(link.proof["direct_send_p99_ms"], 10)
                self.assertEqual(link.proof["host_arrival_p99_ms"], 12)
                if k > start:
                    np.testing.assert_array_equal(
                        host.direct,
                        self.x.clocks(self.rows[start + 1]).direct + (k - start) // 4,
                    )

    def test_undefined_condition_not_silently_treated_as_no_jitter(self):
        with self.assertRaises(ValueError):
            self.x.clocks(replace(self.rows[0], name="other"))

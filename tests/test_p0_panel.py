from importlib.util import find_spec
from dataclasses import replace
import unittest

READY = all(find_spec(m) for m in ("numpy", "mujoco"))
if READY:
    from sim import p0_panel as p
    from sim import stride_stream as stream, stride_relay as relay
    import numpy as np


@unittest.skipUnless(READY, "offline simulator")
class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = p.panel()

    def test_regression_controls_and_two_fresh_blocks(self):
        self.assertEqual(len(self.rows), 96)
        self.assertEqual(
            [sum(r.block == b for r in self.rows) for b in range(3)], [24, 36, 36]
        )
        ids = [stream.identity(v.job) for v in self.rows]
        self.assertEqual(len(set(ids)), 96)
        self.assertEqual(sum(v.source == "fresh" for v in self.rows), 12)
        self.assertEqual(len({v.job.run.case["seed"] for v in self.rows if v.block}), 6)

    def test_unattributed_archives_stay_downstream(self):
        for r in self.rows[:24]:
            t = p.clocks(r)
            raw = stream.delivery(r.job)
            self.assertTrue(np.array_equal(raw, t.direct))
            self.assertTrue(np.array_equal(raw, t.host))
            self.assertTrue(
                np.array_equal(t.anchored, relay.timeline(raw, "anchored")[0])
            )
            self.assertEqual(t.proof["host_moves"], 0)

    def test_unobservable_link_stays_out_of_the_controller(self):
        for start in range(24, 96, 12):
            a = {r.name: p.clocks(r) for r in self.rows[start : start + 12]}
            self.assertTrue(np.array_equal(a["host"].direct, a["link"].direct))
            self.assertTrue(np.array_equal(a["link"].direct, a["link"].host))
            self.assertFalse(np.array_equal(a["host"].host, a["link"].host))
            self.assertTrue(np.all(np.diff(a["host"].host) == 10))
            self.assertEqual(
                a["host"].proof["host_send_sha"], a["mixed"].proof["host_send_sha"]
            )
            self.assertEqual(
                a["host"].proof["host_send_sha"], a["link"].proof["host_send_sha"]
            )
            self.assertTrue(np.any(np.diff(a["mixed"].host) != 10))
            self.assertTrue(np.any(np.diff(a["wake"].host) != 10))
            self.assertEqual(a["host"].proof["direct_period_err_ms"] > 0, True)
            self.assertGreater(a["host"].proof["host_moves"], 0)
            self.assertEqual(a["host"].proof["host_period_err_ms"], 0)

    def test_channel_ignores_terrain_and_has_its_own_visible_boundary(self):
        a = {x.name: x for x in self.rows[24:36]}
        self.assertEqual(p.clocks(a["strip"]).proof, p.clocks(a["host"]).proof)
        self.assertEqual(p.clocks(a["pulse"]).proof, p.clocks(a["host"]).proof)
        self.assertNotEqual(
            p.clocks(a["slow"]).proof["publication_sha"],
            p.clocks(a["host"]).proof["publication_sha"],
        )
        for r in a.values():
            t = p.clocks(r)
            for i in [0, 1, 73, 1795, 2799]:
                self.assertEqual(t.channel.ready(i), r.job.channel.ready(i))
            self.assertTrue(np.all(t.host >= np.arange(1400) * 10))
            self.assertFalse(t.host.flags.writeable)
            self.assertLessEqual(t.proof["max_age_ms"], 10)
            self.assertLessEqual(t.proof["queue_peak"], 4)
            self.assertEqual(
                t.proof["consumed_at_decisions"], t.proof["last_visible"] + 1
            )

    def test_unknown_panel_or_mode_not_guessed(self):
        r = self.rows[24]
        with self.assertRaises(ValueError):
            p.clocks(replace(r, name="new_third_candidate"))
        with self.assertRaises(ValueError):
            p.clocks(r).channel.ready(-1)

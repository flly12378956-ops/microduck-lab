"""Recheck derived, matched comparisons without reading any device."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class CheckMatched(unittest.TestCase):
    def test_clusters_are_not_counted_as_independent_steps(self):
        from tools import pitch_review as audit

        data = []
        for k, (a, b) in enumerate(
            [
                ("complete", "short"),
                ("failed", "short"),
                ("complete", "failed"),
                ("short", "complete"),
            ]
        ):
            for _ in range(6):
                data.append(
                    dict(
                        profile="set",
                        cluster=k,
                        arms=dict(m29=dict(outcome=a), m30=dict(outcome=b)),
                    )
                )
        s = audit.transitions(data)
        self.assertEqual((s["rows"], s["backgrounds"]), (24, 4))
        self.assertEqual(s["delta_pp"]["complete"]["mean"], -25)
        self.assertEqual(s["delta_pp"]["failed"]["mean"], 0)
        self.assertEqual(s["new_failures"], list(range(13, 19)))
        self.assertEqual(s["resolved_to_short"], list(range(7, 13)))
        self.assertEqual(s["resolved_to_complete"], [])
        self.assertEqual(s, audit.transitions(data))
        with self.assertRaises(ValueError):
            audit.transitions(data[:-1])
        with self.assertRaises(ValueError):
            audit.transitions([])

    def test_guard_timing_cannot_be_credited_early(self):
        from tools import pitch_review as audit, pitch_trial as t

        job = t.panel("saturation")[0]
        first = job.channel.ready(980)
        audit.available(job.channel, 4900, first)
        for stamp, when in [
            (4900, first - 1),
            (4901, first),
            (None, first),
            (-5, first),
            (4900, None),
        ]:
            with self.assertRaises(ValueError):
                audit.available(job.channel, stamp, when)

    def test_different_plans_cannot_share_a_completion_trace(self):
        from tools import pitch_review as audit
        from sim import stride_takeoff as old, stride_plans

        expected = stride_plans.digest(old.full())
        row = dict(
            req=None,
            planned=12,
            arm_sha=expected,
            physical=dict(samples=1400),
            switch=dict(switched=False, fork_ms=None, tick_fork_ms=None),
        )
        audit.command("m29", row)
        for wrong in ("m30", "m31"):
            with self.assertRaises(ValueError):
                audit.command(wrong, row)
        with self.assertRaises(ValueError):
            audit.command("m29", dict(row, req=4330))
        with self.assertRaises(ValueError):
            audit.command("m29", dict(row, planned=4))

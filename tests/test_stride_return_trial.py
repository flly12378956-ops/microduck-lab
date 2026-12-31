"""Frozen independent M32/M33 trial before observing its outcomes."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class ReturnPanel(unittest.TestCase):
    def test_clean_holdout(self):
        from sim import (
            stride_return_cases as f,
            stride_hold_cases as old,
            stride_stream,
        )
        from tools import stride_reserve
        import collections

        x = f.jobs()
        self.assertEqual(len(x), 648)
        self.assertEqual(stride_reserve.signature(x), f.FINGERPRINT)
        self.assertEqual(len({stride_stream.identity(v) for v in x}), 648)
        self.assertEqual(
            collections.Counter(v.family for v in x),
            dict(center=108, front=108, jitter=108, combined=108, voltage=216),
        )
        self.assertTrue(
            {v.run.case["seed"] for v in old.jobs()}.isdisjoint(
                {v.run.case["seed"] for v in x}
            )
        )
        self.assertEqual(len({v.run.case["seed"] for v in x}), 108)
        self.assertEqual(len({v.run.case["cluster"] for v in x}), 54)
        for v, w in zip(x[::2], x[1::2], strict=True):
            self.assertEqual(v.run.case, w.run.case)
            self.assertEqual(v.channel, w.channel)
            self.assertNotEqual(v.run.drive, w.run.drive)
            self.assertNotEqual(v.run.case["seed"], f.SEED)

    def test_screen_includes_all_nine_and_original_17(self):
        from tools import hold_trial as h, return_trial as r
        from sim.stride_stream import identity

        expected = list(h.panel("screen"))
        for name, ids in [
            ("unseen", (607, 610, 611)),
            ("development", (53, 54, 167, 168)),
            ("blind", (186,)),
            ("reserve", (738,)),
        ]:
            a = h.panel(name)
            expected.extend(a[i - 1] for i in ids)
        self.assertEqual(
            list(map(identity, r.panel("priority"))), list(map(identity, expected))
        )
        with self.assertRaises(ValueError):
            r.panel("undefined")

    def test_checked_route_only_after_a_causal_prefix(self):
        from tools import return_trial as r
        from sim import stride_return_trim as tr

        def path(req, reason, s=0.22):
            return dict(
                req=req,
                reason=reason,
                planned=2,
                switch=dict(
                    support_estimate=[1.0, 0.0],
                    history_checks=[dict(source="support", at=250, dps=s)],
                    evidence_ms=2500,
                    qualification=None,
                ),
            )

        a = path(4330, "history")
        b = path(2510, tr.REASON)
        self.assertEqual(r.consistency(a, b), "early")
        for k in [
            dict(b, planned=12),
            path(2520, tr.REASON),
            path(2510, tr.REASON, 0.2),
            dict(b, switch={**b["switch"], "evidence_ms": 2530}),
        ]:
            with self.assertRaises(ValueError):
                r.consistency(a, k)
        with self.assertRaises(ValueError):
            r.consistency(path(2500, "support_fit"), b)

    def test_reference_wire_format_and_real_change(self):
        from tools import return_trial as r
        import json

        raw = dict(
            arm="m33",
            switch=dict(
                support_estimate=(30.0, 0.0),
                history_checks=[dict(source="support", at=250, dps=0.08)],
            ),
            req=None,
            reason=None,
            planned=12,
            dist=[21.0] * 12,
        )
        archived = json.loads(json.dumps(dict(raw, arm="m32")))
        self.assertEqual(r.consistency(archived, raw), "unchanged")
        archived["switch"]["support_estimate"][0] = 30.00001
        with self.assertRaises(ValueError):
            r.consistency(archived, raw)
        archived["switch"]["support_estimate"][0] = 30.0
        archived["dist"][1] = 20.0
        with self.assertRaises(ValueError):
            r.consistency(archived, raw)

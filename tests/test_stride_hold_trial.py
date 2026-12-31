"""Cross-check that the branch comparison cannot invent equivalent outcomes."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class HoldTrial(unittest.TestCase):
    def test_earlier_failures_stay_viewable(self):
        from tools import hold_trial as tr
        from sim import stride_stream as st

        panel = tr.panel("screen")
        self.assertEqual(len(panel), 36)
        self.assertEqual(len(set(map(st.identity, panel))), 36)
        self.assertEqual(st.identity(panel[0]), st.identity(tr.panel("edge")[182]))
        self.assertEqual(st.identity(panel[16]), st.identity(tr.panel("challenge")[58]))
        self.assertEqual(len(tr.panel("unseen")), 648)
        with self.assertRaises(ValueError):
            tr.panel("typo")

    def test_comparison_rejects_impossible_alerts(self):
        import copy
        from sim import (
            stride_stream as st,
            stride_route_check as alt,
            stride_takeoff as adv,
        )
        from tools import hold_trial as tr

        link = st.Channel(5, 1, 1)
        prior = [
            dict(at=250, dps=0.16, source="support"),
            dict(at=433, dps=0.15, source="prior_80"),
        ]
        rec = alt.qualification(adv.RETURN, [39.0, 0.0], 0.45, prior)
        sw = dict(
            support_estimate=[39.0, 0.0],
            longitudinal_mm=0.45,
            history_checks=prior,
            reason=adv.RETURN,
            trigger_ms=4330,
        )
        p = dict(planned=2, reason=adv.RETURN, req=4330, switch=sw)
        q = dict(
            planned=12,
            reason=None,
            req=None,
            switch=dict(sw, reason=None, trigger_ms=None, qualification=rec),
        )
        tr.comparable(p, q, link)
        for key, value in [
            ("approved", False),
            ("decision_ms", 4350),
            ("reason", "streak"),
            ("prior", 0.2),
        ]:
            r = copy.deepcopy(q)
            r["switch"]["qualification"][key] = value
            with self.assertRaises(ValueError):
                tr.comparable(p, r, link)
        with self.assertRaises(ValueError):
            tr.comparable(dict(p, reason="history"), q, link)
        with self.assertRaises(ValueError):
            tr.comparable(p, dict(q, req=4310), link)

    def test_unselected_route_must_remain_identical(self):
        from sim import stride_stream as st
        from tools import hold_trial as tr

        link = st.Channel()
        p = dict(arm="m31", req=None, reason=None, planned=12, switch={}, sat=0)
        q = dict(p, arm="m32", switch=dict(qualification=None))
        tr.comparable(p, q, link)
        with self.assertRaises(ValueError):
            tr.comparable(p, dict(q, sat=7), link)
        with self.assertRaises(ValueError):
            tr.comparable(p, dict(q, switch={}), link)

    def test_frozen_motion_cannot_be_rerouted(self):
        from tools import hold_trial as t
        from sim import stride_pitch_hold as hold, stride_plans

        row = dict(
            planned=12,
            req=None,
            physical=dict(samples=1400),
            arm_sha=stride_plans.digest(hold.full()),
            switch=dict(switched=False, fork_ms=None, tick_fork_ms=None),
        )
        t.command(row)
        for data in (
            dict(row, planned=4),
            dict(row, req=4330),
            dict(row, arm_sha="bad"),
        ):
            with self.assertRaises(ValueError):
                t.command(data)

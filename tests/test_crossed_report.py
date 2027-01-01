"""Protect the denominators, event times and observation boundary."""

import unittest
from importlib.util import find_spec


class Disclosure(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("tools.crossed_report"))
        from tools import crossed_report

        self.report = crossed_report

    def test_failed_only_in_gap_filling_is_visible_even_without_an_event(self):
        v = dict(
            twist=0.5076,
            errors=["twist"],
            physical=dict(
                peak_twist_deg=0.47,
                joined_twist_deg=0.47,
                first_over_ms=None,
                filled=dict(
                    twist_deg=0.5076,
                    intervals=[dict(twist_deg=0.5076, max_yaw_ms=12584, side="R")],
                ),
            ),
        )
        self.assertEqual(self.report.yaw(v), (True, None, "R", 12584))
        v["twist"] = 0.47
        with self.assertRaises(ValueError):
            self.report.yaw(v)

    def test_torque_and_twist_have_different_clocks(self):
        def events(t, y):
            return dict(first_sat=t, physical=dict(first_over_ms=y))

        self.assertEqual(
            self.report.earlier(events(None, 6480), events(None, 5861)),
            {"torque_ms": None, "yaw_ms": 619},
        )
        self.assertEqual(
            self.report.earlier(events(3427.5, None), events(3437, None)),
            {"torque_ms": 0, "yaw_ms": None},
        )

    def test_no_missing_return_or_fixed_arm_in_denominator(self):
        def item(i, arm, outcome):
            return dict(stage="motion", index=i, arm=arm, outcome=outcome)

        a = [
            item(1, "A", "complete"),
            item(1, "K", "failed"),
            item(1, "T", "complete"),
            item(2, "A", "short"),
            item(2, "T", "failed"),
            item(25, "A", "complete"),
        ]
        self.assertEqual(
            self.report.pairs(a, "T"), {"complete->complete": 1, "short->failed": 1}
        )
        self.assertEqual(self.report.pairs(a[4:5] + a[3:4], "T"), {"short->failed": 1})
        with self.assertRaises(ValueError):
            self.report.pairs(a, "K")
        with self.assertRaises(ValueError):
            self.report.pairs(a + [a[1]], "T")
        with self.assertRaises(ValueError):
            self.report.pairs(a[2:], "T")

    def test_plan_end_only_yields_proven_delivery_slack(self):
        self.assertIsNone(self.report.slack(None, None))
        self.assertIsNone(self.report.slack(1110, None))
        self.assertAlmostEqual(self.report.slack(4357, 4330000000), 27)
        with self.assertRaises(ValueError):
            self.report.slack(4330, 4330000001)

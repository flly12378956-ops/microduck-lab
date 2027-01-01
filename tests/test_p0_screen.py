"""Software-only screening rules, intentionally no development integrations."""

import unittest
from importlib.util import find_spec

READY = all(find_spec(m) for m in ("numpy", "mujoco"))
if READY:
    from tools import p0_screen as s


def item(outcome="complete", sat=0, errors=(), first=None):
    return dict(outcome=outcome, sat=sat, errors=list(errors), first_sat=first)


@unittest.skipUnless(READY, "offline simulator")
class Decisions(unittest.TestCase):
    def test_hold_and_short_are_not_success_or_new_hard_failures(self):
        self.assertEqual(s.regressions(item(), item("short")), [])
        self.assertEqual(s.regressions(item(), item("hold")), [])
        self.assertIn("new_failure", s.regressions(item("hold"), item("failed")))
        self.assertIn(
            "more_saturation",
            s.regressions(item("failed", 1, first=4), item("failed", 2, first=4)),
        )
        self.assertIn(
            "earlier_saturation",
            s.regressions(item("failed", 1, first=4), item("failed", 1, first=3)),
        )
        self.assertIn(
            "unhandled_request",
            s.regressions(
                item("failed"), item("failed", errors=("unhandled_request",))
            ),
        )
        self.assertEqual(
            s.regressions(item("failed", 1, first=4), item("failed", 1, first=4)), []
        )

    def test_new_failure_immediately_wins_over_gain(self):
        self.assertEqual(s.checkpoint(35, 36, 0, 1), False)
        self.assertTrue(s.checkpoint(0, 1, 0, 0))
        self.assertFalse(s.checkpoint(20, 20, 1, 1))
        self.assertTrue(s.checkpoint(20, 20, 2, 1))

    def test_receipt_delay_is_not_a_host_confirmation(self):
        case = s.p.panel()[7]
        self.assertEqual(case.row, 530)
        times = s.p.clocks(case)
        v = {"req": 4330, "switch": {"fork_ms": 4350, "evidence_ms": 4320}}
        n = s.evidence(case, times, v, "host")
        self.assertEqual(n["nominal_lead_ms"], 20)
        self.assertEqual(n["first_effect_ns"], 4_357_000_000)
        self.assertEqual(n["host_queue_ns"], 4_330_000_000)
        self.assertIsNone(n["ack_ns"])
        self.assertIsNone(n["position_ns"])
        v["switch"]["evidence_ms"] = 4330
        with self.assertRaises(ValueError):
            s.evidence(case, times, v, "host")

    def test_budget_and_unfinished_runs_are_never_certified(self):
        self.assertEqual(s.remaining(96, 0), 0)
        self.assertEqual(s.remaining(10, 901), 0)
        self.assertGreater(s.remaining(95, 895), 0)
        for n in (-1, 97):
            with self.assertRaises(ValueError):
                s.remaining(n, 1)
        self.assertFalse(s.summary([])["expand"])
        self.assertFalse(s.summary([])["authorizes_motion"])

    def test_pre_frozen_manifest_cannot_be_replaced(self):
        rows = s.p.panel()
        m = s.manifest(rows, 3)
        self.assertEqual(m["expected"], 96)
        self.assertFalse(m["hardware_output"])
        self.assertFalse(m["real_motion_data"])
        with self.assertRaises(ValueError):
            s.manifest(rows[::-1], 3)
        with self.assertRaises(ValueError):
            s.manifest(rows, 5)

    def test_reordered_or_truncated_ledger_cannot_gain_credit(self):
        with self.assertRaises(ValueError):
            s.verify_row(0, s.p.panel()[0], {})
        with self.assertRaises(ValueError):
            s.verify_row(0, s.p.panel()[0], {"index": 2})

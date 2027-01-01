"""Budget, cross-input identity and promotion tests using no physical rollouts."""

from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("numpy", "mujoco"))


@unittest.skipUnless(READY, "offline simulator")
class Gates(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("tools.crossed_screen"), "missing gated comparison"
        )
        from tools import crossed_screen as c

        self.c = c

    def test_gain_must_hold_in_each_batch(self):
        a = dict(complete=2, short=24, hold=21, failed=1)
        b = dict(complete=3, short=23, hold=21, failed=1)
        gate = self.c.gate
        self.assertTrue(gate(a, b, 48))
        self.assertFalse(gate(a, a, 48))
        self.assertFalse(gate(a, b, 49))
        self.assertFalse(gate(a, dict(b, short=22, hold=22), 48))
        self.assertTrue(gate(a, dict(a, short=25, failed=0), 48))
        self.assertFalse(gate(a, dict(a, complete=1, short=26, failed=0), 48))

    def test_incomplete_or_effort_overrun_cannot_be_accepted(self):
        self.assertEqual(self.c.time_left(286, 2, 899.5), 0.5)
        self.assertEqual(self.c.time_left(287, 2, 3.0), 0)
        self.assertEqual(self.c.time_left(0, 1, 900), 0)
        with self.assertRaises(ValueError):
            self.c.time_left(0, 1, float("nan"))
        with self.assertRaises(ValueError):
            self.c.time_left(-1, 3, 0)

    def test_a_change_after_same_arrival_is_not_an_improvement(self):
        def row(n, a, b, h, g):
            return dict(
                index=n,
                timing=dict(
                    direct_arrival_sha=h, host_arrival_sha=g, noise_sha="observation"
                ),
                arms=dict(
                    direct=dict(result=dict(planned=a)),
                    host=dict(result=dict(planned=b)),
                ),
            )

        quartet = [
            row(1, 12, 12, "clean", "clean"),
            row(2, 2, 12, "jitter", "clean"),
            row(3, 2, 2, "jitter", "jitter"),
            row(4, 2, 4, "jitter", "partial"),
        ]
        self.c.check_siblings(quartet)
        for bad in (
            row(4, 12, 4, "jitter", "partial"),
            row(4, 2, 4, "other", "partial"),
            row(3, 2, 12, "jitter", "jitter"),
            row(2, 2, 2, "jitter", "clean"),
        ):
            group = quartet.copy()
            group[bad["index"] - 1] = bad
            with self.assertRaises(ValueError):
                self.c.check_siblings(group)

    def test_cutoff_clips_future_fork_not_evidence(self):
        trial = dict(
            physical=dict(stop_s=4.354),
            switch=dict(fork_ms=4350, evidence_ms=4315),
            req=4330,
        )
        from sim import crossed_delay as x

        case = x.panel()[0]
        ev = self.c.evidence(case, x.clocks(case), trial, "direct")
        self.assertEqual(ev["nominal_lead_ms"], 20)
        self.assertIsNone(ev["first_effect_ns"])
        self.assertIsNone(ev["lead_after_plan_ns"])
        self.assertIsNone(ev["ack_ns"])

"""Post-alarm responses have their own category and compulsory physical gates."""

from importlib.util import find_spec
import unittest


def switch(m=1.0, y=0.0, x=0.0, res=0.1, alarm=None):
    return dict(
        trigger_ms=alarm,
        reason="streak" if alarm is not None else None,
        support_estimate=[m, y],
        longitudinal_mm=x,
        history_checks=[dict(at=250, source="support", dps=res)],
    )


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Review(unittest.TestCase):
    def test_legacy_delay_is_not_a_relay(self):
        from tools import caution_trial as c
        import numpy as np

        raw = np.arange(1400, dtype=np.int64) * 10 + 12
        times, proof = c.schedule(raw, None)
        np.testing.assert_array_equal(times, raw)
        self.assertIsNone(proof)
        for k in ("direct", "anchored"):
            with self.assertRaises(ValueError):
                c.schedule(raw, k)
        self.assertEqual(c.schedule(raw - 7, "direct")[1]["slots"], 1400)

    def test_added_positive_mass_boundary(self):
        from tools import caution_trial as c

        self.assertEqual(
            c.change(switch(58.0, -0.47, None, 0.12, 4330)), (2500, "lateral_envelope")
        )
        self.assertIsNone(c.change(switch(50.0, -0.47, None, 0.12, 4330)))
        self.assertIsNone(c.change(switch(51.0, 0, None, 0, 4330)))
        self.assertIsNone(c.change(switch(-58.0, -0.47, None, 0.12, 4330)))

    def test_existing_earlier_alarm_has_precedence(self):
        from tools import caution_trial as c

        self.assertEqual(
            c.change(switch(46, 0.81, 0.76, 0.2)), (2500, "lateral_envelope")
        )
        self.assertEqual(c.change(switch(46, 0, 0.76, 0.2)), (4330, "forward_envelope"))
        self.assertIsNone(c.change(switch(46, 0.81, 0.76, 0.2, 2500)))
        self.assertIsNone(c.change(switch(46, 0.2, None, 0.2, 4330)))
        self.assertIsNone(c.change(switch()))
        self.assertIsNone(c.change(switch(alarm=11090)))
        self.assertEqual(c.change(switch(alarm=11220)), (11220, "streak"))
        self.assertIsNone(c.change(switch(alarm=11250)))
        self.assertEqual(
            c.change(switch(46, 0.2, 0.76, 0.2, 11220)), (4330, "forward_envelope")
        )

    def test_preserve_late_failure_or_report_separately(self):
        from tools import caution_trial as c

        raw = dict(
            outcome="complete",
            errors=[],
            planned=12,
            after=0,
            req=11220,
            move=4.5,
            applied=11261,
        )
        prior = dict(req=11220, move=5.4)
        self.assertEqual(c.damping_verdict(prior, raw, 3.0)["outcome"], "damped")
        for x, load, why in [
            (dict(after=1), 2, "late_landing"),
            (dict(move=5.41), 2, "more_travel"),
            ({}, 1.0, "contact_loss"),
            ({}, None, "contact_loss"),
            ({}, float("nan"), "contact_loss"),
            (dict(outcome="failed", errors=["twist"]), 2, "twist"),
        ]:
            verdict = c.damping_verdict(prior, dict(raw, **x), load)
            self.assertEqual(verdict["outcome"], "failed")
            self.assertIn(why, verdict["errors"])
        self.assertEqual(raw["outcome"], "complete")
        self.assertEqual(raw["errors"], [])
        with self.assertRaises(ValueError):
            c.damping_verdict(prior, dict(raw, req=11190), 3.0)

    def test_reuse_requires_equal_observations_and_inputs(self):
        from tools import caution_trial as c
        from sim import stride_caution as m

        a = switch(45, 0.1, 0.63, 0.20)
        b = dict(a, trigger_ms=4330, reason=m.FRONT, evidence_ms=4320)
        c.same_prefix(a, b)
        with self.assertRaises(ValueError):
            c.same_prefix(a, dict(b, longitudinal_mm=0.65))
        with self.assertRaises(ValueError):
            c.same_prefix(a, dict(b, evidence_ms=4330))
        with self.assertRaises(ValueError):
            c.same_prefix(a, dict(b, trigger_ms=4340))

    def test_original_stream_cannot_silently_accept_extra_veto(self):
        from tools import stream_review as review
        from sim import stride_caution as c

        sw = dict(
            switch(49, 0.19, 0.69), trigger_ms=4330, reason=c.FRONT, evidence_ms=4320
        )
        with self.assertRaises(ValueError):
            review.forward_check(sw, 1400, policy="m26")
        review.forward_check(sw, 1400, policy="m26", caution=True)
        with self.assertRaises(ValueError):
            review.forward_check(sw, 1400, policy="m23", caution=True)

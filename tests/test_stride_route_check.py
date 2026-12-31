"""Check the sustained correction and the conditional alternative in isolation."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(n) for n in ("numpy", "mujoco")), "lab dependencies")
class RouteQualification(unittest.TestCase):
    def test_empirical_route_needs_the_inner_fit_and_history(self):
        from sim import stride_route_check as check

        args = dict(mass=48.0, x=0.6, y=0.32, support=0.18, prior=0.19)
        self.assertTrue(check.permit(**args))
        for key, value in (
            ("support", 0.201),
            ("prior", 0.201),
            ("mass", 51),
            ("x", 0.73),
            ("y", -0.61),
            ("y", 0.61),
            ("mass", -43),
            ("x", -0.5),
            ("x", 0.25),
        ):
            self.assertFalse(check.permit(**{**args, key: value}))
        for key in args:
            for v in (None, True, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    check.permit(**{**args, key: v})
        for k in ["support", "prior"]:
            with self.assertRaises(ValueError):
                check.permit(**{**args, k: -0.1})

    def test_exclusion_and_a_recorded_route(self):
        from sim import (
            stride_route_check as check,
            stride_pitch_hold as parent,
            stride_caution as bound,
            stride_takeoff as load,
        )

        def dummy():
            d = object.__new__(check.M32)
            d.qualification = None
            d.selected = d.walk = parent.full()
            d.estimated = [40.0, 0.0]
            d.longitudinal = 0.6
            d.audit = [
                dict(at=250, source="support", dps=0.19),
                dict(at=433, source="prior_80", dps=0.15),
            ]
            d.seen = 865
            return d

        for reason in (
            "opening",
            "history",
            "support_fit",
            "streak",
            "longitudinal_fit",
            bound.SIDE,
            None,
        ):
            d = dummy()
            with patch.object(parent.M31, "_gates", return_value=reason):
                self.assertEqual(d._gates(433), reason)
                self.assertIsNone(d.qualification)
        for reason, x in [(bound.FRONT, 0.6), (load.RETURN, 0.5)]:
            with patch.object(parent.M31, "_gates", return_value=reason):
                d = dummy()
                d.longitudinal = x
                self.assertIsNone(d._gates(433))
                self.assertEqual(d.qualification["reason"], reason)
                self.assertTrue(d.qualification["approved"])
                self.assertEqual(d.qualification["evidence_ms"], 4320)
                with self.assertRaises(ValueError):
                    d._gates(433)
                d = dummy()
                d.longitudinal = x
                d.audit[1]["dps"] = 0.23
                self.assertEqual(d._gates(433), reason)
                self.assertFalse(d.qualification["approved"])
                d = dummy()
                d.longitudinal = x
                d.audit.pop()
                self.assertEqual(d._gates(433), reason)
                self.assertFalse(d.qualification["approved"])
                for bad in ("wrong_tick", "duplicate", "premature", "wrong_motion"):
                    d = dummy()
                    d.longitudinal = x
                    if bad == "premature":
                        d.seen = 864
                    elif bad == "duplicate":
                        d.audit.append(d.audit[-1])
                    elif bad == "wrong_motion":
                        d.selected = None
                    with self.assertRaises(ValueError):
                        d._gates(434 if bad == "wrong_tick" else 433)
        for attr in ("ingest", "decide", "_trip", "finish", "_choice", "_combine"):
            self.assertIs(getattr(check.M32, attr), getattr(parent.M31, attr))

    def test_opaque_matched_inputs(self):
        from sim import stride_hold_cases as sample, stride_stream as st, stride_cases
        from tools import stride_reserve as fp, pitch_trial as known

        def seeds(rows):
            return {i for job in rows for i in stride_cases.seeds(job.run.case["seed"])}

        xs = sample.jobs()
        self.assertEqual(len(xs), 648)
        self.assertEqual(len({st.identity(j) for j in xs}), 648)
        self.assertEqual(len(seeds(xs)), 324)
        for tag in ("blind", "development", "reserve", "challenge", "edge"):
            self.assertFalse(seeds(xs) & seeds(known.panel(tag)))
        self.assertEqual(fp.signature(xs), sample.FINGERPRINT)
        for a, b in zip(xs[::2], xs[1::2], strict=True):
            self.assertNotEqual(a.run.drive, b.run.drive)
            self.assertEqual(
                (a.run.case, a.channel, a.jitter), (b.run.case, b.channel, b.jitter)
            )
            self.assertLessEqual(a.channel.ready(864), 4330)

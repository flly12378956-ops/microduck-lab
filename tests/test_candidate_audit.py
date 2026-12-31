"""Detect inconsistent raw timing even after an aggregate hash is recomputed."""

from copy import deepcopy
from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "cv2", "mujoco")), "offline lab"
)
class Audit(unittest.TestCase):
    def sample(self):
        from sim import stride_interrupt as cuts, stride_plans as plans

        n, w = cuts.choice(519, rear=False)
        self.assertEqual(n, 4)
        return dict(
            motion=dict(
                table_sha=plans.digest(w),
                planned=n,
                first_change_ms=5670,
                first_integer_ms=5670,
                effective_ms=5674,
                pose_sha="c" * 64,
                duration_ms=14000,
                saturation=0,
                errors=[],
                quiet=True,
                steps_mm=[21.0] * 4,
                intervals_ms=[655] * 3,
                landings_ms=[3890, 4545, 5200, 5855],
                twist_deg=0.49,
                slip_mm=1.90,
            ),
            sense=dict(
                started=True, veto_ms=5190, request_ms=5190, observed_sha="d" * 64
            ),
            controller=dict(
                table_sha=plans.digest(w),
                outcome="short",
                matches=True,
                reason="visual_stop",
                errors=[],
            ),
            post=dict(
                more_landings=2,
                last_landing_delay_ms=665,
                wait_ms=484,
                max_planar_mm=29.6,
                peak_at_ms=8500,
                max_forward_mm=20.8,
                end_planar_mm=21.9,
            ),
            distances=dict(
                minimum_mm=780.0,
                final_mm=790.0,
                start_mm=1010.0,
                depth_error_mm=5.0,
                front_gap_mm=100.0,
            ),
            issues=[],
            response="short",
            authorizes_motion=False,
            hardware_output=False,
        )

    def test_timing_pose_and_decision_agree(self):
        from tools import candidate_audit as audit

        row = self.sample()
        audit.check(row)
        with self.assertRaises(ValueError):
            audit.check(dict(row, post={}))
        for a, b, y in [
            ("post", "more_landings", 1),
            ("post", "wait_ms", 475),
            ("post", "peak_at_ms", 2000),
            ("post", "last_landing_delay_ms", 664),
            ("post", "max_planar_mm", 20),
            ("motion", "effective_ms", 5670),
            ("motion", "table_sha", "4" * 64),
            ("motion", "planned", 5),
            ("motion", "steps_mm", [19.999] * 4),
            ("motion", "landings_ms", [3891, 4545, 5200, 5855]),
            ("motion", "quiet", False),
            ("motion", "twist_deg", 0.500001),
            ("motion", "slip_mm", 2.1),
            ("motion", "saturation", 1),
            ("controller", "matches", False),
            ("controller", "table_sha", "a" * 64),
            ("controller", "outcome", "complete"),
            ("distances", "minimum_mm", 440),
            ("distances", "front_gap_mm", 0),
            ("distances", "depth_error_mm", 20.01),
            ("distances", "depth_error_mm", -0.01),
            ("sense", "request_ms", 5180),
        ]:
            with self.subTest(field=(a, b)), self.assertRaises(ValueError):
                alt = deepcopy(row)
                alt[a][b] = y
                audit.check(alt)

    def test_negative_results_still_required(self):
        from tools import candidate_audit as audit

        row = self.sample()
        row["distances"]["minimum_mm"] = 423
        row["issues"] = ["standoff"]
        audit.check(row)
        row["distances"]["front_gap_mm"] = -0.1
        with self.assertRaises(ValueError):
            audit.check(row)
        row["issues"].insert(0, "front_screen")
        audit.check(row)
        with self.assertRaises(ValueError):
            audit.check(dict(row, response="complete"))
        with self.assertRaises(ValueError):
            audit.check(dict(row, authorizes_motion=True))

    def test_no_decision_after_rejection(self):
        from tools import candidate_audit as audit

        r = dict(
            sense=dict(
                started=False, veto_ms=-50, request_ms=None, observed_sha="f" * 64
            ),
            response="denied",
            post=None,
            controller=None,
            motion=None,
            distances=None,
            event=None,
            issues=[],
            hardware_output=False,
            authorizes_motion=False,
        )
        audit.check(r)
        with self.assertRaises(ValueError):
            audit.check(dict(r, motion=self.sample()["motion"]))

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "opt in to native replay"
    )
    def test_recreate_a_synthetic_run(self):
        from tools import candidate_replay as c, candidate_audit as a
        import tempfile
        from pathlib import Path
        import contextlib
        import io
        from types import SimpleNamespace

        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            p = Path(tmp) / "go"
            c.run(
                SimpleNamespace(
                    bank=None, augment=None, out=p, suite="demo", case="crossing"
                )
            )
            s = a.inspect(p, replay=True)
            self.assertTrue(s["recomputed"])
            self.assertEqual(s["rows"], 3)
            self.assertEqual(s["methods"]["trend"]["met"], 1)
            self.assertFalse(s["hardware_output"])

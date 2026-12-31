"""The audit must preserve stops, paired regression IDs and forecast provenance."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class HoldReview(unittest.TestCase):
    @staticmethod
    def rows():
        result = []
        for k, (a, b, c) in enumerate(
            [
                ("complete", "short", "short"),
                ("failed", "failed", "complete"),
                ("complete", "complete", "failed"),
                ("hold", "hold", "hold"),
            ]
        ):
            result.append(
                dict(
                    profile="demo",
                    cluster=k,
                    arms={
                        name: dict(outcome=out)
                        for name, out in zip(("m30", "m31", "m32"), [a, b, c])
                    },
                )
            )
        return result

    def test_matched_repeats_not_twelve_independent_bodies(self):
        from tools import hold_review as rev

        rows = [r for r in self.rows() for i in range(12)]
        part = rev.compare(rows, "m30", "m32", True)
        self.assertEqual(part["backgrounds"], 4)
        self.assertEqual(part["delta_pp"]["complete"]["mean"], -25.0)
        self.assertEqual(part["delta_pp"]["failed"]["mean"], 0)
        self.assertEqual(
            part["lost_completions"], list(range(1, 13)) + list(range(25, 37))
        )
        self.assertEqual(part["new_failures"], list(range(25, 37)))
        self.assertEqual(part["resolved_to_complete"], list(range(13, 25)))
        self.assertNotIn("delta_pp", rev.compare(rows, "m30", "m32", False))
        for labels in [("m30", "m30"), ("m31", "m30"), ("m30", "unknown")]:
            with self.assertRaises(ValueError):
                rev.compare(rows, *labels, True)
        with self.assertRaises(ValueError):
            rev.compare(rows[:-1], "m31", "m32", True)

    def test_characterize_complete_and_early_loss(self):
        from tools import hold_review as rev

        a = dict(
            outcome="complete",
            dist=[20.1] * 12,
            intervals=[684] * 11,
            twist=0.493,
            slip=1.86,
            sat=0,
            torque=1.234,
            first_sat=None,
            req=None,
            reason=None,
            physical=dict(dx_mm=255, dy_mm=-8, peak_tilt_deg=2.6),
        )
        b = dict(
            a,
            outcome="failed",
            reason="history",
            first_sat=3440.5,
            req=4330,
            dist=[14],
            slip=3.5,
            sat=44,
        )
        v = rev.describe([a, b])
        self.assertEqual(v["bounds"]["min_mm"], 20.1)
        self.assertEqual(v["bounds"]["max_ms"], 684)
        self.assertEqual(v["bounds"]["max_abs_dy_mm"], 8)
        self.assertEqual(v["first_sat_before_or_without_alarm"], [2])
        self.assertEqual(v["failures"], [2])
        self.assertIsNone(rev.describe([b])["bounds"])
        self.assertEqual(
            rev.describe([dict(b, req=3130)])["first_sat_before_or_without_alarm"], []
        )

    def test_reference_cannot_come_from_different_input(self):
        from tools import hold_review as rev

        x = dict(id="a", relay={"slots": 1400}, arms=dict(m30={"planned": 12}))
        self.assertEqual(rev.reference([x], [x]), 1)
        for r in [
            dict(x, id="b"),
            dict(x, relay={}),
            dict(x, arms=dict(m30={"planned": 0})),
        ]:
            with self.assertRaises(ValueError):
                rev.reference([x], [r])
        with self.assertRaises(ValueError):
            rev.reference([x], [])

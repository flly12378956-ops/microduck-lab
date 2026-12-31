"""Check the receiver's provenance and keep failed timing distinct from success."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Reports(unittest.TestCase):
    def test_check_raw_clock_before_accepting_command_timestamps(self):
        from tools import stream_review as s, relay_trial as rt
        from sim import stride_stream as st, stride_relay as clock
        from copy import deepcopy
        import numpy as np

        j = list(st.select("timing"))[-1]
        expected, proof = clock.timeline(st.delivery(j), "anchored")
        tx = {"delivery_sha": proof["released_sha"], "relay": proof}
        np.testing.assert_array_equal(s.releases(j, tx, "anchored"), expected)
        self.assertNotIn("past", rt.FAMILIES)
        with self.assertRaises(ValueError):
            s.releases(j, tx, None)
        with self.assertRaises(ValueError):
            s.releases(j, tx, "common4")
        for key in (
            "lead_ms",
            "phase_ms",
            "max_wait_ms",
            "min_wait_ms",
            "received_sha",
            "released_sha",
            "sent_sha",
            "peak_pending",
            "slots",
        ):
            changed = deepcopy(tx)
            changed["relay"][key] = None
            with self.assertRaises(ValueError):
                s.releases(j, changed, "anchored")

    def test_invalid_campaign_and_unpaired_result(self):
        from tools import relay_trial as rt

        a = rt.manifest("m23", ["timing"], 1, 1, "anchored", True)
        for kind in ("common4", "residual1", "direct"):
            b = rt.manifest("m23", ["timing"], 1, 1, kind, True)
            self.assertEqual(b["input_sha"], a["input_sha"])
            self.assertFalse(b["authorizes_motion"])
            self.assertNotEqual(a["relay"], b["relay"])
            self.assertEqual(a["reference"], b["reference"])
            self.assertEqual(b["expected"], 6)
        for c in (
            ("m22", ["past"], "anchored"),
            ("m23", ["frames"], "ideal"),
            ("open", ["timing"], "direct"),
            ("m23", ["bench"], "anchored"),
        ):
            with self.assertRaises(ValueError):
                rt.manifest(c[0], c[1], 1, 1, c[2], True)

    def test_motion_results_cannot_hide_a_deadline_violation(self):
        from tools import relay_trial as rt

        row = dict(req=4500, planned=4, outcome="short", applied=4524)
        m = dict(first_changed_goal_ms=4520)
        expected = rt.reserve(row, m, "anchored")
        self.assertEqual(expected["decision_to_send_ms"], 10)
        self.assertEqual(expected["decision_to_release_ms"], 24)
        m["first_changed_goal_ms"] = 4510
        with self.assertRaises(ValueError):
            rt.reserve(row, m, "anchored")
        row.update(outcome="failed", applied=None)
        m["first_changed_goal_ms"] = None
        self.assertIsNone(rt.reserve(row, m, "anchored")["decision_to_release_ms"])

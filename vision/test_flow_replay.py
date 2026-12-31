"""End-to-end synthetic vision, task and lease replay invariants."""
from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_replay as flow


class FlowReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = flow.replay()
        cls.events = {case["name"]: case for case in cls.report["results"]}

    def test_repeated_run_and_no_motion(self):
        self.assertEqual(self.report, flow.replay())
        self.assertTrue(self.report["all_checks"])
        self.assertFalse(self.report["hardware_output"] or self.report["authorizes_motion"])
        json.dumps(self.report, allow_nan=False)
        for case in self.events.values():
            stopped = False
            for e in case["trace"]:
                self.assertIn(e["receiver"], {"head_yaw", "capture", "hold", "stop"})
                if e["task"] == "forward4":
                    self.assertEqual(e["guard"], "stop")
                    self.assertEqual(e["receiver"], "stop")
                if stopped:
                    self.assertEqual(e["receiver"], "stop")
                stopped |= e["receiver"] == "stop"

    def test_two_indistinguishable_people_and_a_visible_crossing(self):
        clean = self.events["framing"]["trace"]
        self.assertTrue(any(e["receiver"] == "head_yaw" for e in clean))
        self.assertEqual(clean, self.events["hidden_swap"]["trace"])
        crossing = self.events["crossing"]["trace"]
        self.assertEqual(crossing[4]["boxes"], 2)
        self.assertTrue(all(e["receiver"] == "stop" for e in crossing[4:]))
        self.assertTrue(all(e["receiver"] == "stop" for e in self.events["ambiguous_start"]["trace"]))

    def test_inventory_cannot_grant_approach(self):
        objects = self.events["unmarked_object"]["trace"]
        self.assertEqual(objects[2]["inventory"], {"object": 1})
        self.assertTrue(all(e["task"] == "hold" for e in objects))
        self.assertEqual(sum(e["receiver"] == "capture" for e in self.events["inspect"]["trace"]), 1)
        self.assertTrue(all(e["task"] != "forward4" for e in self.events["default"]["trace"]))
        trace = self.events["obstacle_busy"]["trace"]
        self.assertEqual(trace[4]["task"], "forward4")
        self.assertAlmostEqual(trace[4]["range_m"], 0.80, delta=0.025)
        self.assertEqual(trace[5]["reason"], "path_blocked_or_unknown")

    def test_independent_obstacle_range_uses_the_full_error_interval(self):
        self.assertIs(flow.clearance(1.2, 0.03), True)
        self.assertIs(flow.clearance(0.36, 0.03), False)
        for pair in [(None, 0.02), (1.1, None), (True, 0.01), (0.7, 0.04), (float("nan"), 0.03)]:
            with self.subTest(pair=pair):
                self.assertIsNone(flow.clearance(*pair))
        trial = self.events["corridor_uncertain"]["trace"]
        self.assertEqual(trial[4]["task"], "stop")
        self.assertIsNone(trial[4]["clear"])
        self.assertFalse(any(e["task"] == "forward4" for e in trial))

    def test_repeatable_nuisance_variation(self):
        first = flow.replay("framing", seed=11)
        self.assertEqual(first, flow.replay("framing", seed=11))
        base = self.events["framing"]["event"]
        changed = first["results"][0]["event"]
        self.assertNotEqual(base["x"], changed["x"])
        self.assertTrue(flow.replay("inspect", seed=11)["all_checks"])
        self.assertTrue(flow.replay("crossing", seed=11)["all_checks"])

    def test_missing_repeated_regressed_and_frozen(self):
        frames = self.events["dropped"]["trace"]
        self.assertEqual(frames[6]["receiver_reason"], "lease_expired")
        self.assertEqual(frames[6]["task"], None)
        frozen = self.events["frozen_clearance"]["trace"]
        self.assertEqual([e["ms"] for e in frozen if e["task"] == "forward4"], [350])
        repeated = self.events["repeated_frame"]["trace"]
        self.assertEqual([e["ms"] for e in repeated if e["task"] == "forward4"], [300])
        for case in ("frame_clock", "clearance_clock", "stale", "conflicting_frame"):
            self.assertFalse(any(e["task"] == "forward4" for e in self.events[case]["trace"]))
            self.assertEqual(self.events[case]["trace"][-1]["task"], "stop")


if __name__ == "__main__":
    unittest.main()

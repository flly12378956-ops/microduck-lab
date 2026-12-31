"""A stopped trial, a duplicate background and a missing row cannot buy a pass."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class ClockDecision(unittest.TestCase):
    def test_repeated_inputs_within_one_body_count_as_one_cluster(self):
        from tools.r2_decision import paired

        block = [
            dict(
                index=i + 1,
                cluster=i // 12,
                direct={"outcome": "hold"},
                anchored={"outcome": "complete" if i < 12 else "short"},
            )
            for i in range(24)
        ]
        result = paired(block)
        self.assertEqual(result["gain"], 12)
        self.assertEqual(result["positive_clusters"], 1)
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["gain_ci_pp"], [0, 100])
        with self.assertRaises(ValueError):
            paired(block[:-1])
        with self.assertRaises(ValueError):
            paired([*block[:-1], block[0]])

    def test_keep_failures_even_when_totals_improve(self):
        from tools.r2_decision import paired, decision

        block = [
            dict(
                index=i + 1,
                cluster=2,
                direct={"outcome": "hold"},
                anchored={"outcome": "complete"},
            )
            for i in range(12)
        ]
        a = paired(block)
        rows = {"fresh": a, "clock-a": a, "clock-b": a}
        self.assertTrue(decision(rows)["pilot_only"])
        self.assertFalse(decision(rows)["authorizes_motion"])
        b = paired([dict(row, anchored={"outcome": "short"}) for row in block])
        self.assertFalse(decision({**rows, "clock-b": b})["pilot_only"])
        block[-1]["anchored"]["outcome"] = "failed"
        candidate = paired(block)
        self.assertEqual(candidate["new_failures"], [12])
        for s in rows:
            self.assertFalse(decision({**rows, s: candidate})["pilot_only"])
        with self.assertRaises(ValueError):
            decision({"clock-a": a})

    def test_unknown_outcome_cannot_get_counted_as_an_abstention(self):
        from tools.r2_decision import paired

        with self.assertRaises(ValueError):
            paired(
                [
                    dict(
                        index=i + 1,
                        cluster=1,
                        direct={"outcome": "hold"},
                        anchored={"outcome": "unknown"},
                    )
                    for i in range(12)
                ]
            )

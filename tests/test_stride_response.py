"""Causal 200 Hz observations and admissible 84-step plan updates."""

from importlib.util import find_spec
import os
from pathlib import Path
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class ResponseTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import stride_response as response
        from tools import distance_response as tool

        self.np, self.r, self.tool = np, response, tool

    def new(self):
        r = self.r
        return r.Response({
            key: r.Estimate(0.0, self.np.zeros(size))
            for key, size in zip(r.MOVES, r.SIZES, strict=True)
        })

    def test_post_run_contact_timing_preserves_all_definitions(self):
        from sim import stride_contact_events as contacts

        np = self.np
        for n in (40, 80):
            raw = np.zeros((200, 28))
            raw[:, 0] = 10.0
            raw[n:n+5, 0] = 0.0
            rotations = raw[:, 2:20].reshape(-1, 2, 3, 3)
            rotations[:] = np.eye(3)
            a = np.deg2rad(0.6)
            rotations[n+5:, 0] = (
                (np.cos(a), -np.sin(a), 0),
                (np.sin(a), np.cos(a), 0),
                (0, 0, 1),
            )
            info = contacts.measure(raw)
            cross = info["crossings"]
            self.assertNotIn("raw_twist", cross)
            self.assertEqual("merged_twist" in cross, n > 60)
            self.assertEqual(cross["filled_twist"]["ms"], n + 5)
            self.assertEqual(cross["filled_twist"]["foot"], "L")
            v = dict(sat_ms=None, land=[170], sides="R", dist=[19.0])
            self.assertEqual(contacts.earliest(v, info)["ms"], n + 5)
            v["sat_ms"] = 10.5
            self.assertEqual(contacts.earliest(v, info)["kind"], "saturation")

    def test_model_source_must_match_the_calibration(self):
        with self.assertRaises(ValueError):
            self.r.estimates(Path(__file__))
        with self.assertRaises(ValueError):
            self.r.Response({})

    def test_invalid_stream_cannot_resume(self):
        for bad in (
            (0, [0, 0, 0], 11),
            (0, [0, 1], 1),
            (0, [0, 0, float("nan")], 2),
            (5, [0, 0, 0], 6),
            (0, [0, 0, 2100], 5),
            (False, [0, 0, 0], 4),
        ):
            sensor = self.new()
            with self.assertRaises(ValueError):
                sensor.push(*bad)
            with self.assertRaises(ValueError):
                sensor.push(0, [0, 0, 0], 5)
        sensor = self.new()
        sensor.push(0, [0, 0, 0], 10)
        with self.assertRaises(ValueError):
            sensor.push(5, [0, 0, 0], 10)

    def test_decisions_are_from_the_prefix_only(self):
        r, np = self.r, self.np
        signals = np.random.default_rng(7031).normal(0, 1, (r.FINISH, 3))
        a, b = self.new(), self.new()
        frozen = None
        for j, vector in enumerate(signals):
            t = 5 * j
            previous = (5.5,) * r.YAW_WINDOW if j + 1 == r.MIDDLE else ()
            now = a.push(t, vector, t + 5, previous)
            shifted = vector if j < r.STARTUP else vector * 55.0
            other = b.push(t, shifted, t + 5, previous)
            if j + 1 == r.STARTUP:
                self.assertEqual(now, other)
                frozen = dict(now)
            if j + 1 not in r.SIGNALS:
                self.assertIsNone(now)
            else:
                self.assertEqual(now["decision_ms"], t + 10)
                self.assertLessEqual(now["ready_ms"], t + 10)
        self.assertEqual(frozen, a.decisions[0])
        self.assertEqual(frozen, b.decisions[0])
        self.assertEqual([x["decision_ms"] for x in a.decisions], [3005, 20670, 56040])
        self.assertNotEqual(a.decisions[-1]["values"], b.decisions[-1]["values"])

    def test_constant_residual_bias_does_not_change_features(self):
        r, np = self.r, self.np
        rng = np.random.default_rng(4172)
        for transform, n in (
            (r.opening, r.STARTUP),
            (r.landing, r.heading.WINDOW * r.LATE_PAIRS),
            (r.balance, r.heading.WINDOW * r.CYCLES),
        ):
            x = rng.standard_normal((n, 3))
            np.testing.assert_allclose(
                transform(x), transform(x + [0.3, -0.8, 0.1]), atol=1e-11, rtol=0
            )

    def test_first_changed_target_not_sent_yet(self):
        from sim import stride_distance as d
        from sim import stride_playout as clock

        r, np = self.r, self.np
        for name in r.COMMANDS:
            stage = {
                "launch": "launch",
                "balance_left": "balance",
                "balance_right": "balance",
            }.get(name, "landing")
            n = r.SIGNALS[r.MOVES.index(stage)]
            original = d.reference(84)
            plan = original.copy()
            r.apply(plan, None)
            np.testing.assert_array_equal(plan, original)
            r.apply(plan, name)
            self.assertTrue(d.within_limits(plan))
            first = int(np.flatnonzero((plan != original).any(axis=1))[0])
            self.assertGreater(first * clock.PERIOD - clock.LEAD, 5 * (n - 1) + r.WAIT)
            for gain in (1, 2, 3):
                combo = plan.copy()
                for tick in range(r.heading.START, r.LAST + 1, r.heading.CYCLE):
                    d.adjust(combo, tick, gain)
                self.assertTrue(d.within_limits(combo))
        with self.assertRaises(ValueError):
            r.apply(original, "unknown")

    def test_choice_does_not_combine_incompatible_pulses(self):
        r = self.r

        def select(stage, score, previous=()):
            return r.choice(stage, [], {stage: lambda _: score}, previous, 5.5)[1]

        self.assertEqual(select("launch", 0.47), "launch")
        self.assertIsNone(select("launch", 0.31))
        self.assertEqual(select("landing", 19.6), "right")
        self.assertIsNone(select("landing", 19.6, ("launch",)))
        self.assertEqual(select("landing", 22.5, ("launch",)), "left")
        self.assertIsNone(select("landing", 19.6, ("balance_right",)))
        self.assertIsNone(select("landing", 22.5, ("launch", "balance_left")))
        self.assertEqual(select("balance", 19.5), "balance_right")
        self.assertEqual(select("balance", 19.5, ("launch",)), "balance_left")
        self.assertIsNone(select("balance", 8.0))
        self.assertIsNone(select("landing", -10.0))
        with self.assertRaises(ValueError):
            select("balance", float("nan"))

    def test_previous_heading_window_has_no_future_actions(self):
        r = self.r
        with self.assertRaises(ValueError):
            r.yaw_mean((5.0,) * (r.YAW_WINDOW - 1))
        with self.assertRaises(ValueError):
            r.yaw_mean((float("inf"),) * r.YAW_WINDOW)
        simple = {"balance": lambda _: 21.0}
        lo = r.choice("balance", [], simple, (), 5.5)
        hi = r.choice("balance", [], simple, (), 6.3)
        self.assertIsNone(lo[1])
        self.assertEqual(hi[1], "balance_right")
        self.assertLess(hi[0], lo[0])

    def test_receiver_rejects_revision_after_send_deadline(self):
        from sim import stride_distance as d

        plan = d.reference(84)
        late = {"command": "launch", "decision_ms": 3500}
        with self.assertRaises(ValueError):
            self.r.commit(late, plan)
        self.np.testing.assert_array_equal(plan, d.reference(84))

    def test_response_cannot_change_protocol_or_trajectory_length(self):
        from sim import stride_distance as d

        first = self.tool.jobs("demo")[0]
        with self.assertRaises(ValueError):
            d.simulate(first, 12, response=self.new())
        with self.assertRaises(ValueError):
            d.simulate(first, 84, response=object())
        with self.assertRaises(ValueError):
            self.tool.jobs("unknown")

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1"
        and os.getenv("MICRODUCK_D1_FIT")
        and os.getenv("MICRODUCK_RESPONSE_FIT"),
        "opt in with the D1 and gyro calibrations",
    )
    def test_integrated_receiver_and_decision_replay(self):
        from copy import deepcopy

        tool = self.tool
        model = tool.t.training.load(Path(os.environ["MICRODUCK_D1_FIT"]))
        weights = self.r.estimates(Path(os.environ["MICRODUCK_RESPONSE_FIT"]))
        for j, expected in (
            (tool.jobs("demo")[0], []),
            (tool.jobs("range")[0], ["launch", "left"]),
            (tool.jobs("range")[78], ["right"]),
            (tool.jobs("clock18")[72], ["launch", "balance_left"]),
            (tool.jobs("probe6")[60], ["balance_right"]),
        ):
            row = tool.compare(j, model, weights)
            self.assertEqual(tool.check_response(row, j, weights), expected)
            self.assertEqual(row["arms"]["response"]["metrics"]["errors"], [])
            broken = deepcopy(row)
            broken["changes"][0]["decision_ms"] -= 5
            with self.assertRaises(ValueError):
                tool.check_response(broken, j, weights)
            broken = deepcopy(row)
            broken["changes"][1]["prior_yaw_deg"] += 1.0
            with self.assertRaises(ValueError):
                tool.check_response(broken, j, weights)
            broken = deepcopy(row)
            broken["changes"][1]["score"] += 1.0
            with self.assertRaises(ValueError):
                tool.check_response(broken, j, weights)
            broken = deepcopy(row)
            broken["arms"]["response"]["support"]["peaks"]["raw_twist"] += 0.1
            with self.assertRaises(ValueError):
                tool.check_response(broken, j, weights)
            broken = deepcopy(row)
            broken["arms"]["response"]["commands_sha"] = "0" * 64
            with self.assertRaises(ValueError):
                tool.check_response(broken, j, weights)


if __name__ == "__main__":
    unittest.main()

"""The optional terminal decision can only keep the original 84-step plan."""

from copy import deepcopy
from importlib.util import find_spec
import os
from pathlib import Path
import unittest


@unittest.skipUnless(
    all(find_spec(name) for name in ("mujoco", "numpy")), "install lab dependencies"
)
class SelectiveTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from tools import distance_selective as tool

        self.np, self.s, self.r = np, tool, tool.gyro

    def prior(self, first=0.33, left=20.8):
        return [
            dict(stage="launch", command=None, score=first),
            dict(stage="balance", command=None, score=left),
        ]

    def test_veto_is_only_for_a_weak_right_command(self):
        keep = self.r.keep_terminal
        for other in (None, "left", "balance_left", "balance_right", "launch"):
            self.assertFalse(keep(other, 20.0, []))
        self.assertFalse(keep("right", 19.49, self.prior()))
        self.assertTrue(keep("right", 19.50, self.prior()))
        self.assertFalse(keep("right", 20.50, self.prior()))
        self.assertFalse(keep("right", 20.0, self.prior(left=21.0)))
        self.assertTrue(keep("right", 20.0, self.prior(left=20.99)))
        self.assertTrue(keep("right", 20.0, self.prior(first=0.36, left=21.0)))
        self.assertFalse(keep("right", 20.0, self.prior(first=0.30, left=21.0)))

    def test_missing_or_conflicting_history_fails_closed(self):
        bad = self.prior()
        bad[0]["command"] = "launch"
        for prior in (
            [],
            bad,
            self.prior()[::-1],
            self.prior(left=float("nan")),
            self.prior(first=float("inf")),
        ):
            with self.assertRaises(ValueError):
                self.r.keep_terminal("right", 19.8, prior)
        with self.assertRaises(ValueError):
            self.r.Response({}, selective=1)

    def test_terminal_filter_has_no_earlier_effect(self):
        r, np = self.r, self.np
        weights = {
            key: r.Estimate(pred, np.zeros(n))
            for key, n, pred in zip(r.MOVES, r.SIZES, (0.35, 20.8, 20.1))
        }
        normal, revised = r.Response(weights), r.Response(weights, selective=True)
        for j in range(r.FINISH):
            params = (
                5 * j, (1.0, 2.0, 3.0), 5 * j + 8,
                (5.5,) * r.YAW_WINDOW if j + 1 == r.MIDDLE else (),
            )
            before = normal.push(*params)
            after = revised.push(*params)
            if j + 1 < r.FINISH:
                self.assertEqual(before, after)
        self.assertEqual(before["command"], "right")
        self.assertIsNone(after["command"])
        self.assertEqual(before["decision_ms"], 56040)
        self.assertEqual(dict(before, command=None), after)

    def test_pair_generator_has_matching_observations_and_timings(self):
        hi, lo = [self.s.jobs(key) for key in self.s.EXTRA]
        self.assertEqual(len(hi), 216)
        self.assertEqual(len(lo), len(hi))
        for a, b in zip(hi, lo, strict=True):
            self.assertEqual(a.run.case, b.run.case)
            self.assertEqual(a.channel, b.channel)
            self.assertEqual(a.jitter, b.jitter)
            self.assertEqual(a.run.drive.torque_scale, 1)
            self.assertEqual(b.run.drive.torque_scale, 0.9)

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1"
        and os.getenv("MICRODUCK_D1_FIT")
        and os.getenv("MICRODUCK_RESPONSE_FIT"),
        "opt in to full offline integration",
    )
    def test_two_known_errors_and_a_recovered_short_step(self):
        tool = self.s
        model = tool.t.training.load(Path(os.environ["MICRODUCK_D1_FIT"]))
        weights = tool.gyro.estimates(os.environ["MICRODUCK_RESPONSE_FIT"])
        for family, index, changed, old_errors in (
            ("mirror24", 24, True, ["twist"]),
            ("mirror24low", 37, True, ["saturation"]),
            ("range", 79, False, []),
        ):
            job = tool.jobs(family)[index - 1]
            witness = tool.compare((job, None), model, weights)
            selected = tool.check(witness, job, weights, False)
            self.assertEqual(witness["kept_reference"], changed)
            self.assertEqual(selected["metrics"]["errors"], [])
            self.assertEqual(selected["metrics"]["samples"], 6116)
            self.assertEqual(
                witness["original"]["arms"]["response"]["metrics"]["errors"],
                old_errors,
            )
            for key, value in (
                ("kept_reference", not changed),
                ("result_sha", "0" * 64),
                ("integrated", False),
            ):
                tampered = deepcopy(witness)
                tampered[key] = value
                with self.assertRaises(ValueError):
                    tool.check(tampered, job, weights, False)


if __name__ == "__main__":
    unittest.main()

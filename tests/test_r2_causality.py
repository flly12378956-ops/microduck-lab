"""Causal timing, controlled interventions and unchanged physical scores."""

import unittest
from collections import Counter
from importlib.util import find_spec
from dataclasses import replace
import os


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class InterventionTest(unittest.TestCase):
    def test_clock_order_including_absent_message(self):
        from tools.r2_causality import timing

        self.assertEqual(timing(None, None, None), "clear")
        self.assertEqual(timing(3847.0, 4330, 4357), "before_request")
        self.assertEqual(timing(3847.0, None, None), "no_request")
        self.assertEqual(timing(4350, 4330, 4357), "in_transit")
        self.assertEqual(timing(4357, 4330, 4357), "at_or_after_effect")
        self.assertEqual(timing(4350, 4330, None), "not_applied")
        for x in [
            (-1, 0, 1),
            (0, None, 1),
            (0, 5, 4),
            (1, False, 2),
            (float("nan"), 5, 9),
        ]:
            with self.assertRaises(ValueError):
                timing(*x)

    def test_same_inputs_except_for_drive_factors(self):
        from tools.r2_causality import sample
        from sim.stride_landing_cases import jobs

        a = sample("fault")
        old = jobs()
        self.assertEqual(len(a), 12)
        for i, ref in enumerate([528, 531, 532]):
            controlled = a[4 * i : 4 * i + 4]
            self.assertEqual(controlled[0], old[ref])
            self.assertEqual(
                [
                    (j.run.drive.torque_scale, j.run.drive.voltage_scale)
                    for j in controlled
                ],
                [(1, 1), (0.95, 1), (1, 0.94), (0.95, 0.94)],
            )
            for j in controlled:
                self.assertEqual(
                    replace(j, run=replace(j.run, drive=old[ref].run.drive)), old[ref]
                )
            self.assertEqual(
                (controlled[-1].run.drive.start_ms, controlled[-1].run.drive.end_ms),
                (3300, 5400),
            )

    def test_trial_design_never_reuses_physical_cluster_or_noise_seed(self):
        from tools.r2_causality import sample
        from sim import stride_stream as stream
        from sim.stride_relay import timeline
        import numpy as np

        seen, draws = set(), set()
        for label in ("fresh", "clock-a", "clock-b"):
            a = sample(label)
            self.assertEqual(a, sample(label))
            self.assertEqual(len(a), 648 if label == "fresh" else 96)
            ids = {stream.identity(j) for j in a}
            self.assertEqual(len(ids), len(a))
            seeds = {j.run.case["seed"] for j in a}
            mass = {j.run.case["delta_g"] for j in a}
            self.assertFalse(draws & seeds or seen & mass)
            seen.update(mass)
            draws.update(seeds)
            self.assertEqual(
                set(Counter(j.run.case["cluster"] for j in a).values()), {12}
            )
            if label != "fresh":
                for j in a:
                    raw = stream.delivery(j)
                    timed, proof = timeline(raw, "anchored")
                    self.assertGreater(proof["changed"], 0)
                    self.assertEqual(timed[0], raw[0])
                    self.assertTrue((np.diff(timed) == 10).all())
        with self.assertRaises(ValueError):
            sample("unknown")

    def test_fixed_trace_never_becomes_controller_success(self):
        from tools.r2_causality import aggregate

        a = dict(
            outcome="hold",
            errors=[],
            reason="opening",
            first_sat=None,
            req=500,
            applied=527,
        )
        b = dict(
            outcome="failed",
            errors=["saturation"],
            reason="history",
            first_sat=3847,
            req=4330,
            applied=4357,
        )
        f = dict(errors=[])
        r = [dict(index=1, direct=a, anchored=b, fixed=f, cluster=7)]
        s = aggregate(r)
        self.assertEqual(s["direct"], {"hold": 1})
        self.assertEqual(s["fixed_physics_only"], {"hold": {"clean": 1}})
        self.assertEqual(s["new_failures"], [1])
        self.assertEqual(s["clock_transitions"], {"hold->failed": 1})
        self.assertEqual(s["anchored_saturation"], {"before_request": 1})
        self.assertFalse(s["authorizes_motion"])
        with self.assertRaises(ValueError):
            aggregate([*r, *r])

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "Linux physics"
    )
    def test_shared_path_hits_the_original_limit(self):
        from tools.r2_causality import sample, fixed

        a = sample("fault")
        normal, low = fixed(a[0]), fixed(a[3])
        self.assertEqual(normal["errors"], [])
        self.assertIn("saturation", low["errors"])
        self.assertEqual(low["first_sat"], 3847)
        self.assertFalse(low["hardware_output"])
        self.assertEqual(len(normal["dist"]), 12)

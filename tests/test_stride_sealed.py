"""Separate validation inputs for an inertial-only response."""

from dataclasses import replace
from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Sealed(unittest.TestCase):
    def test_reserved_fingerprint(self):
        from tools import stride_reserve as reserve

        jobs = reserve.sealed.jobs()
        sha = "5ffa34d0f88fa77cb8d24cddbbfdf9d87fbf4fdf411d68873b04cec2a5e9dbe8"
        for clock in ("direct", "anchored"):
            h = reserve.metadata(jobs, 2, clock)
            self.assertEqual(h["input_sha"], sha)
            self.assertEqual(h["relay"], clock)
            self.assertFalse(h["hardware_output"] or h["authorizes_motion"])
            self.assertIn("sim/stride_sealed.py", h["sources"])
        self.assertNotEqual(reserve.signature(jobs[::-1]), sha)

    def test_no_reuse_of_replicas_or_calibration_seeds(self):
        from sim import stride_sealed as s, stride_panel, stride_cases

        jobs = s.jobs()
        self.assertEqual(len(jobs), 756)
        seeds = {v.run.case["seed"] for v in jobs}
        self.assertEqual(len(seeds), 126)
        known = {
            v.run.case["seed"]
            for tag in stride_panel.SETS
            for v in stride_panel.inputs(tag)
        }
        self.assertFalse(
            {i for seed in seeds for i in stride_cases.seeds(seed)}
            & {i for seed in known for i in stride_cases.seeds(seed)}
        )
        self.assertEqual(jobs, s.jobs())
        self.assertEqual(set(v.family for v in jobs), {"reserve", "drift", "corner"})
        self.assertEqual(len({(v.family, v.run.case["cluster"]) for v in jobs}), 63)

    def test_matched_drives_and_noise_replicates(self):
        from sim import stride_sealed as s
        from sim.stride_stream import identity, delivery

        jobs = s.jobs()
        self.assertEqual(len({identity(j) for j in jobs}), len(jobs))
        for a, b in zip(jobs[::2], jobs[1::2], strict=True):
            self.assertEqual(
                {a.run.drive.torque_scale, b.run.drive.torque_scale}, {1.0, 0.90}
            )
            self.assertEqual(replace(a, run=replace(a.run, drive=b.run.drive)), b)
            self.assertTrue((delivery(a) == delivery(b)).all())
            self.assertEqual(
                a.jitter == 0, a.family != "drift" or a.run.case["delay_ms"] == 0
            )
        for i in range(0, len(jobs), 12):
            group = jobs[i : i + 12]
            self.assertEqual(len({j.run.case["seed"] for j in group}), 2)
            for key in ["delay_ms", "delta_g", "trunk_shift_mm", "mu", "cluster"]:
                self.assertTrue(
                    all(j.run.case[key] == group[0].run.case[key] for j in group)
                )
            self.assertEqual(
                {j.run.case["terrain"] for j in group}, {"pulse", "level", "strip"}
            )
            if group[0].family == "corner":
                self.assertGreaterEqual(group[0].run.case["delta_g"], 32)
                self.assertGreaterEqual(group[0].run.case["trunk_shift_mm"][0], 0.40)

"""Counterfactual branch coverage cannot be used to select the live route."""

from importlib.util import find_spec
import unittest
import os
import shutil
from dataclasses import replace


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Catalog(unittest.TestCase):
    def setUp(self):
        from tools import route_scan as scan

        self.api = scan
        self.job = list(scan.stream.select("bench"))[2]

    def test_no_noise_or_camera_inputs_in_fixed_dynamics(self):
        a = self.api
        jobs = list(a.stream.select("blind"))[:9]
        same = [jobs[i] for i in (0, 3, 6)]
        self.assertEqual(len(a.collapse(jobs)), 3)
        # Pure receive latency and sensor noise have no effect on an unguarded table.
        variant = replace(same[0], channel=a.stream.Channel(8, 2, 0))
        self.assertEqual(a.key(variant), a.key(same[0]))
        self.assertNotEqual(a.key(replace(self.job, jitter=1)), a.key(self.job))
        for name in (
            "delta_g",
            "mu",
            "delay_ms",
            "trunk_shift_mm",
            "pulse_shift_ms",
            "extra_unknown",
        ):
            val = {
                "delta_g": 2,
                "trunk_shift_mm": [0, 0, 1],
                "delay_ms": 5,
                "mu": 0.62,
            }.get(name, 4)
            job = replace(
                self.job,
                run=replace(self.job.run, case=dict(self.job.run.case, **{name: val})),
            )
            self.assertNotEqual(a.key(self.job), a.key(job), name)
        self.assertNotEqual(a.key(replace(self.job, variant="legacy")), a.key(self.job))
        self.assertNotEqual(
            a.key(self.job),
            a.key(
                replace(
                    self.job,
                    run=replace(self.job.run, drive=type(self.job.run.drive)(0.8)),
                )
            ),
        )

    def test_both_holds_and_all_returns_are_distinct(self):
        a = self.api
        rows = a.select("s40", ["frames"], 1, list(a.TABLE))
        self.assertEqual(len(rows), 27)
        self.assertEqual(
            len({a.plans.digest(a.table("s40", r[0])[1]) for r in rows}), 9
        )
        with self.assertRaises(ValueError):
            a.select("s40", ["frames"], 1, ["8", "8"])
        with self.assertRaises(ValueError):
            a.select("s40", ["frames"], 1, ["4"])

    def test_recheck_must_preserve_physical_errors(self):
        a = self.api
        self.assertEqual(a.verdict(0, [], 0.9), ["hold_load"])
        self.assertEqual(a.verdict(0, [], 1.00001), [])
        self.assertEqual(
            a.verdict(6, ["twist", "interval", "interval"], None), ["interval", "twist"]
        )
        with self.assertRaises(ValueError):
            a.verdict(6, [], 2)
        self.assertEqual(a.verdict(0, [], float("nan")), ["hold_load"])

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1" and shutil.which("cc"),
        "native lab",
    )
    def test_holdout_six_step_failure_and_reference_do_not_count_as_full(self):
        from copy import deepcopy

        a = self.api
        job = list(a.stream.select("blind"))[245]
        for name in ("early", "6", "12"):
            entry = (name, [job])
            v = a.single(entry, profile="s40")
            self.assertEqual(v["outcome"], "failed" if name == "6" else "reference")
            self.assertEqual(v["errors"], ["twist"] if name == "6" else [])
            self.assertIs(v["hardware_output"], False)
            a.checked(entry, "s40", v)
            for k, x in (
                ("outcome", "complete"),
                ("id", "mismatch"),
                ("commands_sha", "mismatch"),
                ("hardware_output", True),
            ):
                with self.assertRaises(ValueError):
                    a.checked(entry, "s40", dict(v, **{k: x}))
            bad = deepcopy(v)
            bad["metrics"]["saturation_substeps"] = 10
            with self.assertRaises(ValueError):
                a.checked(entry, "s40", bad)


if __name__ == "__main__":
    unittest.main()

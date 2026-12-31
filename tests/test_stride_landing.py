"""Offline checks for a change confined to the four-step return."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Landing(unittest.TestCase):
    def test_prefix_and_envelope(self):
        import numpy as np
        from sim import (
            plant,
            stride_plans as p,
            stride_pitch_hold as base,
            stride_return_trim as b,
            stride_landing as a,
        )

        for i in range(1400):
            n, x = b.choice(i)
            m, y = a.choice(i)
            self.assertEqual(n, m)
            if n != 4:
                self.assertIs(x, y)
            else:
                self.assertIs(y, a.choice(540)[1])
                self.assertLessEqual(10 * i + 20, 5670)
        y = a.choice(540)[1]
        parent = base.choice(540)[1]
        self.assertIs(p.check(y), y)
        self.assertFalse(y.flags.writeable)
        self.assertEqual(p.first(y, base.full()), (5670, 5670))
        self.assertEqual(p.first(y, b.choice(540)[1]), (5690, 5690))
        expected = parent.copy()
        expected[569:586, 5] += plant.TICK * np.array([-1] * 3 + [-2] * 11 + [-1] * 3)
        np.testing.assert_array_equal(y, expected)
        self.assertTrue(issubclass(a.M34, b.M33))
        for k in (-1, True, None, 1.5, 1400):
            with self.assertRaises(ValueError):
                a.choice(k)

    def test_distinct_new_cases(self):
        from tools import stride_reserve as sig
        from sim import stride_landing_cases as sample, stride_return_cases as old

        a = sample.jobs()
        self.assertEqual(len(a), 648)
        self.assertEqual(sig.signature(a), sample.FINGERPRINT)
        self.assertEqual(len({i.run.case["cluster"] for i in a}), 54)
        for field in ("seed", "delta_g"):
            self.assertFalse(
                set(v.run.case[field] for v in a)
                & set(v.run.case[field] for v in old.jobs())
            )
        for j, k in zip(a[::2], a[1::2], strict=True):
            self.assertEqual(j.run.case, k.run.case)
            self.assertNotEqual(j.run.drive, k.run.drive)

    def test_exact_copy_and_no_new_decisions(self):
        from tools import landing_trial as study

        baseline = dict(
            arm="m33",
            planned=12,
            req=None,
            reason=None,
            arm_sha="A",
            switch=dict(history_checks=[]),
            twist=0.22,
        )
        candidate = dict(baseline, arm="m34")
        study.match(baseline, candidate, False)
        study.match(baseline, candidate, True)
        for changed in [
            dict(candidate, arm_sha="B"),
            dict(candidate, twist=0.22000001),
            dict(candidate, req=2510),
        ]:
            with self.assertRaises(ValueError):
                study.match(baseline, changed, True)
        prior = dict(baseline, planned=4, req=5400, reason="history")
        changed = dict(prior, arm="m34", arm_sha="B")
        study.match(prior, changed, True)
        for bad in [
            dict(changed, planned=6),
            dict(changed, arm_sha="A"),
            dict(changed, switch={}),
            dict(changed, req=5320),
        ]:
            with self.assertRaises(ValueError):
                study.match(prior, bad, True)
        with self.assertRaises(ValueError):
            study.match(prior, changed, False)

    def test_inputs_and_reference_paths(self):
        from tools import landing_trial as study, return_trial
        from sim import stride_landing as landing, stride_plans

        self.assertEqual(len(study.panel("fresh")), 648)
        self.assertEqual(len(study.panel("priority")), 45)
        self.assertEqual(stride_plans.digest(landing.four()), study.FOUR)
        for k in (0, 51, 251, 375, 434, 566, 625, 756, 887, 1044, 1068, 1110, 1125):
            self.assertEqual(
                study._expected(k * 10, 1400), return_trial._expected(k * 10, 1400)
            )
        self.assertNotEqual(
            study._expected(5400, 1400), return_trial._expected(5400, 1400)
        )
        with self.assertRaises(ValueError):
            study._expected(1337, 1400)

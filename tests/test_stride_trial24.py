"""Rebuild the held-out physical sweep and keep training / challenge seeds apart."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Trial24(unittest.TestCase):
    def test_exact_bundle_identity_allows_only_known_line_endings(self):
        from tools import stream_trial as trial, stream_review as review

        lf = "206049e113a8087949f10948e26518f758d982f238402955a4a58c890713db9f"
        crlf = "935a3b316293ddee725e1bdf73b12dc94b52c241799f577eadbc4bd0abe6aeb4"
        f = "tools/check_loaded_f00.py"
        modern = trial.sources("m24")
        first = {**modern, f: lf}
        second = {**modern, f: crlf}
        self.assertTrue(review.same_sources(first, second))
        self.assertTrue(review.same_sources(second, first))
        self.assertTrue(review.same_sources(first, first))
        self.assertFalse(review.same_sources(first, {**second, f: "f" * 64}))
        self.assertFalse(
            review.same_sources(first, {**second, "sim/stride_posture.py": "0" * 64})
        )
        self.assertFalse(review.same_sources(first, trial.sources("m23")))
        self.assertFalse(review.same_sources(first, {**second, "extra": "0" * 64}))
        self.assertFalse(review.same_sources(first, {}))
        self.assertFalse(review.same_sources(first, []))

    def test_registration_and_source_provenance(self):
        from tools import stream_trial as t
        from sim import stride_posture

        self.assertEqual(t.profile("m24"), "m24")
        self.assertIs(t.reference("m24"), stride_posture.full())
        a, b = [
            t.manifest(policy, ["frames"], 1, 2, mixed_drive=True)
            for policy in ("m23", "m24")
        ]
        self.assertEqual(
            set(b["sources"]).difference(a["sources"]), {"sim/stride_posture.py"}
        )
        for k in ("input_sha", "expected", "families"):
            self.assertEqual(a[k], b[k])
        for k in ("primary", "secondary", "reference"):
            self.assertNotEqual(a[k], b[k])

    def test_disjoint_stratified_panels(self):
        from tools import stream_trial as t
        from collections import Counter

        seeds = {j.run.case["seed"] for j in t.select(list(t.stream.NEW_SEED), None)}
        for name, count, bound in [("replica", 63, 48), ("variable", 36, 60)]:
            a = t.select([name], None)
            self.assertEqual(a, t.select([name], None))
            self.assertEqual(len(a), count * 9)
            self.assertEqual(len({t.stream.identity(j) for j in a}), count * 9)
            self.assertEqual(
                Counter(j.run.case["delay_ms"] for j in a), {i: count for i in range(9)}
            )
            self.assertEqual(len({j.run.case["delta_g"] for j in a}), count)
            self.assertEqual(len({j.run.case["seed"] for j in a}), count * 3)
            for j in a:
                self.assertNotIn(j.run.case["seed"], seeds)
                self.assertLessEqual(abs(j.run.case["delta_g"]), bound)
            seeds.update(j.run.case["seed"] for j in a)
            for i in range(0, len(a), 3):
                triple = [j.run.case for j in a[i : i + 3]]
                self.assertEqual(
                    tuple(k["terrain"] for k in triple), tuple(t.stream.cases.SURFACES)
                )
                self.assertEqual(len({k["seed"] for k in triple}), 1)
            p = t.select([name], None, mixed_drive=True)
            self.assertEqual(len(p), count * 18)
            for i, j in enumerate(a):
                left, right = p[2 * i : 2 * i + 2]
                self.assertIn(j, (left, right))
                self.assertEqual(left.run.case, right.run.case)
                self.assertEqual(
                    {k.run.drive.torque_scale for k in (left, right)}, {1.0, 0.9}
                )

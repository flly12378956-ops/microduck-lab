"""Freeze unobserved evaluation, source boundaries and conditional comparisons."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Trial25(unittest.TestCase):
    def test_exact_profile_used_by_both_runners(self):
        from tools import stream_trial as t, relay_trial as relay
        from sim import stride_trim

        self.assertIs(t.reference("m25"), stride_trim.full())
        self.assertEqual(t.profile("m25"), "m25")
        a, b, c = [
            t.manifest(p, ["replica", "variable"], None, 2, mixed_drive=True)
            for p in ("m23", "m24", "m25")
        ]
        r = relay.manifest("m25", ["replica", "variable"], None, 3, "anchored", True)
        self.assertEqual(c["expected"], 1782)
        self.assertEqual(
            c["input_sha"],
            "7dcf918cfb36877c5e7f06030f4e3dcbcfc9854f513ab616a046b811d646ae8b",
        )
        self.assertEqual(set(c["sources"]) - set(a["sources"]), {"sim/stride_trim.py"})
        for key in ("input_sha", "families", "expected"):
            self.assertEqual(len({str(k[key]) for k in (a, b, c, r)}), 1)
        for key in ("primary", "secondary", "reference"):
            self.assertEqual(len({k[key] for k in (a, b, c)}), 3)
            self.assertEqual(c[key], r[key])
        self.assertEqual(
            c["reference"],
            "14610085ba7c06810adb0505dbabadf00bf9e7fb9de09eccd287591724c7efc3",
        )
        self.assertFalse(r["authorizes_motion"])

    def test_family_disambiguates_cluster_number(self):
        from tools import stream_review as s

        rows = [
            dict(id=i, family=f, cluster=k, outcome="short")
            for i, (f, k) in enumerate(
                (("wild", 0), ("stress", 0), ("wild", 1), ("stress", 1))
            )
        ]
        for subset in (
            rows,
            [
                dict(r, family="replica" if r["family"] == "wild" else "variable")
                for r in rows
            ],
        ):
            current = [
                dict(r, outcome="complete") if r["id"] % 2 else r for r in subset
            ]
            stats = s.paired(subset, current)
            self.assertEqual(stats["clusters"], 4)
            self.assertEqual(stats["ci95"], [0, 1])
            self.assertEqual(stats["delta"], 0.5)

    def test_whole_archived_signatures_do_not_authorize_different_profiles(self):
        from tools import stream_sources as old

        key = "9570e4f73453926bd60955124037f2ae293f162ac820090cbad061a6c4612f69"
        self.assertTrue(old.pre_trim("m23", key, relay=True))
        self.assertFalse(old.pre_trim("m25", key, relay=True))
        self.assertFalse(old.pre_trim("m23", key, relay=False))
        self.assertFalse(old.pre_trim("m23", key[:-1] + "0", relay=True))
        self.assertFalse(old.pre_trim("m25", "", relay=False))

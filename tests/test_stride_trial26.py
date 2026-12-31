"""Check separation between the held-out, calibration and development rows."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Trial26(unittest.TestCase):
    def test_two_clocks_agree_on_offline_sources_and_motion(self):
        from tools import stream_trial as t, relay_trial as relay
        from sim import stride_focus, stride_trim

        self.assertIs(t.reference("m26"), stride_focus.full())
        self.assertIs(t.reference("m25"), stride_trim.full())
        self.assertEqual(t.profile("m26"), "m26")
        a, b = [
            t.manifest(p, ["replica", "variable"], None, 2, mixed_drive=True)
            for p in ("m25", "m26")
        ]
        self.assertEqual(set(b["sources"]) - set(a["sources"]), {"sim/stride_focus.py"})
        self.assertEqual(b["expected"], 1782)
        self.assertEqual(
            b["input_sha"],
            "7dcf918cfb36877c5e7f06030f4e3dcbcfc9854f513ab616a046b811d646ae8b",
        )
        for clock in ("direct", "anchored"):
            r = relay.manifest("m26", ["replica", "variable"], None, 3, clock, True)
            for key in ("primary", "secondary", "reference"):
                self.assertNotEqual(a[key], b[key])
                self.assertEqual(r[key], b[key])
            for key in ("expected", "families", "input_sha"):
                self.assertEqual(r[key], a[key])
            self.assertFalse(r["authorizes_motion"])
        self.assertEqual(
            b["reference"],
            "a9fa503dcda0d8c62f31c2df7999aeba7b53fc40e6769e748f5c171f6228f277",
        )

    def test_m25_replays_only_exact_old_archives(self):
        from tools import stream_sources as old

        for key, clock in [
            ("51f50db401e64260cf9d276d2a8c274ae3fdaf7ee8d5e6ac31b3dab2481389c8", False),
            ("24179fafd53b918dee88544432d680138e59cc543e12c41a39d3eed7d593cd96", True),
        ]:
            self.assertTrue(old.pre_trim("m25", key, relay=clock))
            self.assertFalse(old.pre_trim("m26", key, relay=clock))
            self.assertFalse(old.pre_trim("m25", key, relay=not clock))
            self.assertFalse(old.pre_trim("m25", key[:63] + "0", relay=clock))

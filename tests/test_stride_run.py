"""The controller only sees calibration statistics and the observed stream."""

from importlib.util import find_spec
from unittest.mock import patch
import unittest
from pathlib import Path


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class RunTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("tools.stride_run"), "no candidate runner")
        from tools import stride_run

        self.r = stride_run

    def test_no_truth_in_policy_init(self):
        r = self.r
        group = r.protocol.select(["outside"], 1)
        secret = object()
        seen = []

        def make(*args, **kwargs):
            self.assertEqual(kwargs, {})
            self.assertEqual(len(args), 4)
            self.assertEqual(args[:2], ("s1", secret))
            self.assertEqual(args[2].shape, (3,))
            self.assertIsInstance(args[3], float)
            seen.append(args[2].tolist())
            raise RuntimeError("sensor-only")

        with (
            patch.object(r, "learn", return_value=secret),
            patch.object(r.ctrl, "Guard", side_effect=make),
        ):
            for trial in group:
                with self.assertRaisesRegex(RuntimeError, "sensor-only"):
                    r.process(trial, policy="s1", variant="r2_high", bank=Path("test"))
        self.assertEqual(seen[0], seen[-1])

    def test_fixed_diagnostic_cannot_become_a_guard(self):
        f = self.r.Diagnostic("e3")
        self.assertIsNone(f.status()["trigger_ms"])
        self.assertFalse(f.status()["protected"])
        self.assertEqual(f.status()["planned_steps"], 12)
        self.assertFalse(hasattr(f, "observe_half"))
        self.assertFalse(hasattr(f, "enable"))

    def test_only_known_profiles(self):
        self.assertEqual(set(self.r.BANK_STAMP), set(self.r.PROFILES))
        self.assertEqual(
            self.r.BANK_STAMP["e3"],
            "6bac308b9f23f106ab7de388b83f671967b21c44c6fd95ed0cd244f203a6ee43",
        )
        for k in ("h", "four", "backend", "cycle", "e4", ""):
            with self.assertRaises(ValueError):
                self.r.split(k)
        self.assertEqual(self.r.split("e3_fixed"), ("e3", False))
        self.assertEqual(self.r.split("s1"), ("s1", True))

    def test_missing_or_wrong_calibration_is_rejected(self):
        import numpy as np

        q = self.r
        q.learn.cache_clear()
        with patch.object(
            q.stride_bank,
            "read",
            return_value=(np.zeros((2, 2800, 3)), np.asarray([1, 3])),
        ):
            with self.assertRaisesRegex(ValueError, "calibration"):
                q.learn("s1", Path("bogus"))


if __name__ == "__main__":
    unittest.main()

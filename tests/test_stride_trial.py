"""Regression protocol, result integrity and comparison boundaries."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("tools.stride_trial"), "missing trial runner")
        from tools import stride_trial

        self.e = stride_trial

    def test_selection_is_fixed_by_whole_triples(self):
        runs = self.e.select(["past", "supply"], 2)
        self.assertEqual(len(runs), 12)
        self.assertEqual(
            [r.case["terrain"] for r in runs], ["level", "pulse", "strip"] * 4
        )
        self.assertEqual(len(self.e.select(["load"], None)), 72)
        for tags, limit in [
            ([], None),
            (["past", "past"], None),
            (["past"], 0),
            (["load"], 25),
            (["typo"], 1),
        ]:
            with self.assertRaises(ValueError):
                self.e.select(tags, limit)

    def test_different_inputs_have_different_digests(self):
        from dataclasses import replace
        from sim.drive_margin import DriveMargin

        r = self.e.select(["past"], 1)
        hashes = {
            self.e.identity(z) for z in [*r, replace(r[1], drive=DriveMargin(0.97))]
        }
        self.assertEqual(len(hashes), 4)

    def test_never_mix_runs_or_overwrite_existing_logs(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "results"
            with self.assertRaisesRegex(RuntimeError, "broken run"):
                with self.e.Log(folder, {"expected": 1}) as log:
                    log.append({"x": 1})
                    raise RuntimeError("broken run")
            self.assertFalse((folder / "complete.json").exists())
            self.assertTrue((folder / "rows.jsonl").exists())
            with self.assertRaises(FileExistsError):
                with self.e.Log(folder, {"expected": 1}):
                    pass
            with self.assertRaises(ValueError):
                with self.e.Log(Path(d) / "lost", {"expected": 3}) as log:
                    log.append({"x": 2})
            with self.e.Log(Path(d) / "good", {"expected": 1}) as log:
                log.append({"x": 3})
            self.assertTrue((Path(d) / "good" / "complete.json").exists())

    def test_immutable_historical_rows(self):
        r = self.e.select(["past"], 1)[1]
        ref = Path("stand-in")
        with patch.object(
            self.e.ev,
            "historical",
            return_value=({"x": True}, {"four": True}, {"first_sat_ms": None}),
        ):
            y = self.e.process(r, policy="h", variant="r2", bank=ref)
        self.assertEqual(y["id"], self.e.identity(r))
        self.assertEqual(y["case"], r.case)
        self.assertEqual(y["summary"], {"four": True})
        self.assertEqual(y["metrics"], {"x": True})
        self.assertFalse(y["hardware_output"])


if __name__ == "__main__":
    unittest.main()

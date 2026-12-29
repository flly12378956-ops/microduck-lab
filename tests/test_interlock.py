import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tools import interlock as mod


class InterlockTests(unittest.TestCase):
    def test_start_does_not_inherit_permit(self):
        gate = mod.Shadow()
        self.assertEqual(gate.apply(mod.frame(0)).phase, "IDLE")
        self.assertEqual(gate.apply(mod.frame(1, edge=True)).phase, "WATCH")
        gate = mod.Shadow()
        self.assertEqual(gate.apply(mod.frame(2, edge=True)).phase, "IDLE")
        self.assertEqual(gate.apply(mod.frame(3, edge=True)).phase, "IDLE")
        gate.apply(mod.frame(4))
        self.assertEqual(gate.apply(mod.frame(5, edge=True)).phase, "WATCH")

    def test_fault_priority_retention_and_latency(self):
        gate = mod.Shadow()
        for i in range(3):
            gate.apply(mod.frame(i, edge=i == 1))
        y = gate.apply(replace(mod.frame(3), cut=True, imu_seq=-1))
        self.assertEqual(y.reason, "cut")
        for i in range(4, 20):
            y = gate.apply(mod.frame(i, edge=True))
            self.assertEqual(y.reason, "cut")
            self.assertEqual(y.phase, "LOCKED")
            self.assertFalse(y.shadow_cycle)
        self.assertEqual(gate.first, 3)

    def test_inconsistent_and_non_numeric(self):
        for name, v in (
            ("cut", 0),
            ("edge", "yes"),
            ("support", 1),
            ("t", False),
            ("t", float("inf")),
            ("seq", True),
            ("seq", None),
            ("lease", None),
            ("imu_seq", False),
        ):
            with self.subTest(name=name):
                g = mod.Shadow()
                self.assertEqual(
                    g.apply(replace(mod.frame(0), **{name: v})).phase, "LOCKED"
                )
        for val in (None, {}, 0):
            self.assertEqual(mod.Shadow().apply(val).phase, "LOCKED")

    def test_all_faults_and_each_axis(self):
        report = mod.run()
        self.assertTrue(report["all_match"])
        self.assertFalse(report["authorizes_motion"])
        self.assertGreater(len(report["cases"]), 100)
        for key in mod.AXES:
            cases = [c for c in report["cases"] if c["axis"] == key]
            self.assertGreaterEqual(len(cases), 6)
            self.assertTrue(
                all(c["observed"] == 3 and c["phases"][-1] == "LOCKED" for c in cases)
            )
        self.assertEqual(report["cases"][0]["phases"], ["IDLE"] + ["WATCH"] * 7)

    def test_no_live_commands_and_output(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "result"
            self.assertEqual(mod.main(["--out", str(dest)]), 0)
            before = (dest / "report.json").read_bytes()
            data = json.loads(before)
            self.assertEqual(data["device_access"], False)
            self.assertIn("只读演练", (dest / "index.html").read_text(encoding="utf8"))
            self.assertEqual(mod.main(["--out", str(dest)]), 2)
            self.assertEqual(before, (dest / "report.json").read_bytes())

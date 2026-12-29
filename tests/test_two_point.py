"""Two-point screening exercises only. All records are created in temporary storage."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import two_point as two


def fixture(index=0, **values):
    # Artificial fixtures do not constitute field data. This test exercises
    # the LAB-marked branch without importing any device records.
    rec = dict(
        position=two.POSITIONS[index],
        source="LAB",
        mode="DIRECT_SINGLE",
        cpr="4096",
        positive_ref="NZ",
        a_deg="-10.0",
        a_u_deg="0.04",
        a_raw="1000",
        a_repeat="1000",
        b_deg="1.25",
        b_u_deg="0.06",
        b_raw="1128",
        b_repeat="1128",
        count_u="1",
        path="CLEAR",
        proof_a=f"test_a{index}",
        proof_b=f"test_b{index}",
        proof_path=f"test_path{index}",
    )
    rec.update(values)
    return rec


def analyse(**values):
    return two._review([fixture(**values)])["rows"][0]


class TwoPointTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "measurements.csv"
        self.out = self.root / "report"

    def run_cli(self, *parts):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                return two.main(list(map(str, parts)))
            except SystemExit as exc:
                return exc.code

    def save(self, rows, fields=two.FIELDS):
        with self.file.open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    def test_demo_is_not_a_trajectory_or_device_record(self):
        self.assertEqual(self.run_cli("demo", "--out", self.out), 0)
        self.assertEqual(
            {x.name for x in self.out.iterdir()}, {"index.html", "report.json"}
        )
        doc = json.loads((self.out / "report.json").read_text(encoding="utf8"))
        self.assertTrue(doc["all_examples_matched"])
        self.assertEqual(doc["source"], "synthetic")
        self.assertFalse(
            any(
                doc[k]
                for k in ["hardware_access", "writes_axis_table", "authorizes_motion"]
            )
        )
        self.assertEqual((doc["compatible"], doc["hold"], doc["incomplete"]), (2, 9, 1))
        codes = [
            "SAME",
            "OPPOSITE",
            "MODE",
            "BASIS",
            "PATH",
            "REPEAT",
            "WRAP",
            "SIGN",
            "SCALE",
            "WIDE",
            "MISSING",
            "EDGE",
        ]
        self.assertEqual([x["code"] for x in doc["rows"]], codes)
        for row in doc["rows"]:
            self.assertNotIn(row["position"], two.POSITIONS)
            self.assertNotIn("a_raw", row)
        self.assertEqual(self.run_cli("demo", "--out", self.out), 2)

    def test_template_remains_blank_and_no_field_experiment_is_implied(self):
        self.assertEqual(self.run_cli("template", "--out", self.file), 0)
        raw = self.file.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        parsed = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        self.assertEqual(
            [r["position"] for r in parsed],
            [f"L{i}" for i in range(5)]
            + [f"R{i}" for i in range(5)]
            + ["N0", "N1", "H0", "H1", "H2"],
        )
        self.assertFalse(
            any(v for row in parsed for k, v in row.items() if k != "position")
        )
        self.assertEqual(self.run_cli("template", "--out", self.file), 2)
        self.assertEqual(self.run_cli("check", self.file, "--out", self.out), 1)
        doc = json.loads((self.out / "report.json").read_text(encoding="utf8"))
        self.assertEqual(doc["incomplete"], 15)
        self.assertFalse(doc["authorizes_motion"])
        self.assertIsNone(doc["all_examples_matched"])
        self.assertEqual(self.file.read_bytes(), raw)

    def test_sign_and_scale_come_from_observations_not_joint_label(self):
        up = analyse()
        down = analyse(b_raw="872", b_repeat="872")
        swapped = analyse(a_deg="1.25", b_deg="-10")
        self.assertEqual(up["code"], "SAME")
        self.assertEqual(down["code"], "OPPOSITE")
        self.assertEqual(swapped["code"], "OPPOSITE")
        self.assertEqual(analyse(positive_ref="PX")["code"], up["code"])
        lo, hi = down["abs_deg_per_tick"]
        self.assertAlmostEqual(lo, 11.15 / 130, places=9)
        self.assertAlmostEqual(hi, 11.35 / 126, places=9)
        self.assertEqual(down["abs_deg_per_tick"], up["abs_deg_per_tick"])
        self.assertAlmostEqual(up["worst_scale_deviation_pct"], 2.49, places=2)

    def test_uncertainty_quantisation_wrap_and_drift_are_conservative(self):
        conditions = [
            ({"cpr": "8192"}, "MODE"),
            ({"mode": "MULTI"}, "MODE"),
            ({"positive_ref": "unknown"}, "BASIS"),
            ({"path": "DRIFT"}, "PATH"),
            ({"a_repeat": "1001"}, "REPEAT"),
            ({"b_raw": "0", "b_repeat": "0"}, "EDGE"),
            ({"a_deg": "179.98"}, "EDGE"),
            ({"b_raw": "3046", "b_repeat": "3046"}, "WRAP"),
            ({"a_deg": "-90", "b_deg": "89.9"}, "WRAP"),
            ({"b_deg": "-9.9"}, "SIGN"),
            ({"b_raw": "1002", "b_repeat": "1002"}, "SIGN"),
            ({"b_deg": "2.75"}, "SCALE"),
            ({"count_u": "0.49"}, "UNCERTAINTY"),
            ({"a_u_deg": "0"}, "UNCERTAINTY"),
            ({"b_u_deg": "0.60"}, "WIDE"),
            ({"b_deg": "nan"}, "NUMBER"),
            ({"a_u_deg": "inf"}, "NUMBER"),
            ({"count_u": "1e20"}, "NUMBER"),
            ({"b_raw": "4096"}, "NUMBER"),
            ({"a_raw": "-10"}, "NUMBER"),
            ({"source": "DEMO"}, "SOURCE"),
            ({"proof_a": "DEMO_A"}, "PROOF"),
            ({"proof_a": "test_B0"}, "PROOF"),
            ({"proof_path": "=cmd()"}, "PROOF"),
        ]
        for changes, why in conditions:
            with self.subTest(changes=changes):
                one = analyse(**changes)
                self.assertEqual(one["state"], "HOLD")
                self.assertEqual(one["code"], why)

    def test_duplicate_evidence_stops_both_and_is_not_disclosed(self):
        rows = [fixture(i) for i in range(15)]
        rows[8]["proof_a"] = rows[4]["proof_path"].upper()
        self.save(rows)
        self.assertEqual(self.run_cli("check", self.file, "--out", self.out), 1)
        text = (self.out / "report.json").read_text(encoding="utf8")
        doc = json.loads(text)
        self.assertEqual(
            [r["position"] for r in doc["rows"] if r["code"] == "PROOF"], ["L4", "R3"]
        )
        html = (self.out / "index.html").read_text(encoding="utf8")
        self.assertNotIn("<script", html)
        self.assertNotIn("://", html)
        self.assertNotIn("test_path", (text + html).lower())

    def test_all_consistent_remain_unverified(self):
        rows = [fixture(i) for i in reversed(range(15))]
        self.save(rows)
        original = self.file.read_bytes()
        self.assertEqual(self.run_cli("check", self.file, "--out", self.out), 0)
        doc = json.loads((self.out / "report.json").read_text(encoding="utf8"))
        self.assertEqual(doc["source"], "user_entered_unverified")
        self.assertFalse(doc["authorizes_motion"])
        self.assertEqual(doc["compatible"], 15)
        self.assertEqual(self.file.read_bytes(), original)
        self.assertEqual(self.run_cli("check", self.file, "--out", self.out), 2)

    def test_malformed_tables_and_unsafe_options_do_not_create_output(self):
        rows = [fixture(i) for i in range(15)]
        for bad in [rows[:-1], [*rows, rows[0]], [*rows[1:], fixture(position="EX01")]]:
            self.save(bad)
            self.assertEqual(self.run_cli("check", self.file, "--out", self.out), 2)
        self.save(rows, fields=two.FIELDS + ("cpr",))
        self.assertEqual(self.run_cli("check", self.file, "--out", self.out), 2)
        self.assertEqual(self.run_cli("demo", "--device", "none", "--out", self.out), 2)
        self.assertEqual(self.run_cli("template", "--out", self.root / "axes.csv"), 2)
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root / "axes.csv").exists())


if __name__ == "__main__":
    unittest.main()

"""Exercise the same offline entry points the printed guide names."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from tools import weekend as wk


class Weekend(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.private = Path(tmp.name) / "private"
        with contextlib.redirect_stdout(io.StringIO()):
            wk.prep(self.private)

    def test_new_empty_tables_and_no_overwrite(self):
        tables = sorted(p.stem for p in self.private.glob("*.csv"))
        self.assertEqual(
            tables,
            sorted(
                "axes d3 parts terminal gates mass01 com01 feet01 two shift".split()
            ),
        )
        for name, count in {
            "d3": 29,
            "terminal": 19,
            "axes": 16,
            "feet01": 5,
            "two": 16,
        }.items():
            with (self.private / (name + ".csv")).open(
                encoding="utf-8-sig", newline=""
            ) as f:
                rows = list(csv.reader(f))
                self.assertEqual(len(rows), count)
                self.assertEqual(len({len(s) for s in rows}), 1)
        path = self.private / "axes.csv"
        path.write_text("keep")
        wk.prep(self.private)
        self.assertEqual(path.read_text(), "keep")

    def evaluate_table(self, task, attempt="1"):
        root = self.private.parent
        r = wk.Run(task, root / (task + attempt))
        with mock.patch.object(wk, "PRIVATE", self.private):
            wk.evaluate(wk.argparse.Namespace(task=task), r)
        r.finish("unit test", 0)
        self.assertFalse(
            json.loads((r.dest / "run.json").read_text(encoding="utf-8"))[
                "authorizes_motion"
            ]
        )
        return r

    def test_no_implicit_measurement_or_targets(self):
        for name in ["axes", "mass", "com", "load", "steps", "d3", "two", "review"]:
            with self.subTest(name=name), self.assertRaises(wk.Hold):
                self.evaluate_table(name)

    def test_mass_to_record(self):
        p = self.private / "mass01.csv"
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        for k in (2, 3, 4):
            rows[k][1] = "确认"
        rows[5][1] = "1"
        rows[6][1:4] = ["2540", "2541", "2542"]
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaises(wk.Hold):
            self.evaluate_table("mass", "bad-reading")
        rows[6][1:4] = ["2541", "2541", "2541"]
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        run = self.evaluate_table("mass")
        self.assertEqual(wk.file_json(run.dest / "mass.json")["mean_g"], 2541)
        (self.private / "com01.csv").write_bytes(p.read_bytes())
        with self.assertRaises(wk.Hold):
            self.evaluate_table("com")

    def test_dossier_and_desk_from_empty_prep(self):
        from tools import desk_review as desk

        root = self.private.parent
        self.assertEqual(
            set(wk.TASKS), set(desk.LAB) | set(desk.LOCAL) | {"dossier", "desk", "prep"}
        )
        self.assertEqual(wk.LOCAL, set(desk.LOCAL))
        with (
            mock.patch.object(wk, "ROOT", root),
            mock.patch.object(wk, "PRIVATE", self.private),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wk.main(["dossier"]), 1)
                self.assertEqual(wk.main(["desk"]), 0)
                self.assertEqual(wk.main(["desk"]), 0)
        summary = sorted(self.private.glob("desk_*/summary.json"))
        self.assertEqual(len(summary), 2)
        report = wk.file_json(summary[-1])
        self.assertEqual(report["dossier"]["count"], 1)
        self.assertFalse(report["authorizes_motion"])

    def test_no_physical_verb(self):
        for unknown in (
            "--single",
            "--probe",
            "--send",
            "live",
            "enable",
            "write",
            "go",
            "/dev/ttyUSB0",
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                wk.main([unknown])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            wk.main(["noise"])
        for argv in (["trial", "--axes=x,y,z"], ["combine"], ["combine", "--axes=z,x"]):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                wk.main(argv)

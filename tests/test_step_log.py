"""Black-box CLI and conservative interval tests. No images, hardware or third-party packages."""

import contextlib
import csv
from fractions import Fraction
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import step_log as step


def good():
    rows = step.demo_rows()
    for row, k, x, y in zip(
        rows, (120, 200, 280, 360), (0, 44, 44, 88), (22, 22, 66, 66)
    ):
        row.update(frame=str(k), left_mm=str(x), right_mm=str(y))
    return rows


def pts():
    rows = good()
    for row, t in zip(rows, (1000, 1660, 2320, 2980)):
        row.update(frame="", fps="", prev_ms=str(t - 8), time_ms=str(t))
    return rows


class TestStepLog(unittest.TestCase):
    def test_demo_has_a_borderline_and_a_failure(self):
        r = step.score(step.demo_rows())
        self.assertEqual(r["result"], step.OUTSIDE)
        self.assertEqual(r["sides"], "RLRL")
        self.assertIsNone(r["events"][0]["interval_ms"])
        self.assertEqual(r["events"][1]["interval_ms"]["bounds"], [650.33, 683.0])
        self.assertEqual(r["events"][2]["interval_ms"]["bounds"], [683.66, 716.34])
        self.assertEqual(r["events"][2]["interval_ms"]["result"], step.RECHECK)
        self.assertEqual(r["events"][2]["step_mm"]["result"], step.RECHECK)
        self.assertEqual(r["events"][3]["step_mm"]["result"], step.OUTSIDE)
        self.assertEqual(r["events"][3]["step_mm"]["bounds"], [16.9, 19.1])
        self.assertFalse(r["hardware_output"])

    def test_cfr_and_pts_clear(self):
        for src in (good, pts):
            r = step.score(src())
            self.assertEqual(r["result"], step.WITHIN)
            self.assertEqual(len(r["events"]), 4)
            self.assertTrue(r["alternating"])
        self.assertEqual(
            step.score(pts())["events"][1]["interval_ms"]["bounds"], [644, 676]
        )

    def test_first_left_and_negative_origin(self):
        rows = good()
        for row in rows:
            row.update(
                side="左" if row["side"] == "R" else "右",
                left_mm=str(int(row["right_mm"]) - 400),
                right_mm=str(int(row["left_mm"]) - 400),
            )
        self.assertEqual(step.score(rows)["sides"], "LRLR")
        self.assertEqual(step.score(rows)["result"], step.WITHIN)

    def test_step_and_time_uncertainty_boundaries(self):
        rows = good()
        rows[0]["right_mm"] = "20"
        self.assertEqual(step.score(rows)["result"], step.RECHECK)
        for low, high, islength in (
            (20, 21, True),
            (19, 20, True),
            (625, 700, False),
            (700, 810, False),
            (0, 660, False),
        ):
            val = Fraction(low + high, 2)
            self.assertEqual(
                step.metric(val, Fraction(low), Fraction(high), length=islength)[
                    "result"
                ],
                step.RECHECK,
            )
        rows = pts()
        rows[1].update(prev_ms="1740", time_ms="1750")
        self.assertEqual(
            step.score(rows)["events"][1]["interval_ms"]["result"], step.OUTSIDE
        )

    def test_backward_and_non_alternating(self):
        rows = good()
        rows[0]["right_mm"] = "-22"
        self.assertEqual(step.score(rows)["events"][0]["step_mm"]["nominal"], -22)
        self.assertEqual(step.score(rows)["result"], step.OUTSIDE)
        rows = good()
        rows[1].update(side="R", left_mm="22", right_mm="44")
        r = step.score(rows)
        self.assertFalse(r["alternating"])
        self.assertEqual(r["result"], step.OUTSIDE)

    def test_reject_missing_wrong_clock_and_bad_numbers(self):
        for changed in (
            dict(event="1"),
            dict(side="X"),
            dict(fps="60"),
            dict(time_ms="1620"),
            dict(prev_ms="1600", time_ms="1620", fps="", frame=""),
            dict(frame="1.5"),
            dict(frame="120"),
            dict(frame="119"),
            dict(fps=""),
            dict(fps="0"),
            dict(extra_ms="0"),
            dict(extra_ms="-1"),
            dict(scale_error_pct="0"),
            dict(point_error_mm="0"),
            dict(scale_error_pct="100"),
            dict(point_error_mm="inf"),
            dict(right_mm="NaN"),
            dict(left_mm="=1+1"),
            dict(left_mm="1e3"),
        ):
            with self.subTest(changed=changed):
                rows = good()
                rows[1].update(changed)
                with self.assertRaises(ValueError):
                    step.score(rows)
        for changed in (
            dict(prev_ms="900"),
            dict(time_ms="1650"),
            dict(prev_ms="1660"),
        ):
            rows = pts()
            rows[1].update(changed)
            with self.assertRaises(ValueError):
                step.score(rows)
        for n in (0, 2, 3, 5):
            with self.assertRaises(ValueError):
                step.score((good() + good())[:n])

    def test_file_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private" / "feet.csv"
            step.template(path)
            self.assertEqual(len(step.load_rows(path)), 4)
            with self.assertRaises(ValueError):
                step.score(step.load_rows(path))
            with path.open("w", newline="", encoding="utf-8-sig") as fp:
                w = csv.DictWriter(fp, fieldnames=step.COLUMNS)
                w.writeheader()
                w.writerows(pts())
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                step.template(path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                step.main(["--check", str(path), "--json"])
            r = json.loads(out.getvalue())
            self.assertEqual(r["result"], step.WITHIN)
            self.assertEqual(r["source"], "user_csv_unverified")
            self.assertEqual(path.read_bytes(), before)

    def test_bad_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.csv"
            for content in ("bad,header", ",".join(step.COLUMNS) + "\n1,broken\n"):
                path.write_text(content, encoding="utf8")
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as ex,
                ):
                    step.main(["--check", str(path)])
                self.assertEqual(ex.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

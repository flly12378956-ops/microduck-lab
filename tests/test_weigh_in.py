"""Synthetic bench readings. No equipment or personal records are opened."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import weigh_in as w


class WeighTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "values.csv"
        self.out = self.root / "record.json"

    def run_cli(self, code, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = w.main(list(map(str, args)))
        self.assertEqual(status, code, output.getvalue())
        return output.getvalue()

    def write(self, rows):
        with self.path.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)

    def ready(self, mode):
        self.run_cli(0, "--template", mode, "--out", self.path)
        with self.path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        for row in rows[2:]:
            if row[0] == "显示步进_g":
                row[1] = "0.1"
            elif row[0] == "前后距_mm":
                row[1] = "240"
            elif row[0] == "左右距_mm":
                row[1] = "160"
            elif row[0].endswith("_g"):
                row[1:4] = (
                    ["750"] * 3 if mode == "four" else ["3000.1", "3000.2", "3000.1"]
                )
            else:
                row[1] = "确认"
        return rows

    def test_demo_does_not_write(self):
        self.assertEqual(self.run_cli(0, "--demo").count("DEMO_ONLY"), 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_single_mass_only_and_no_overwrite(self):
        rows = self.ready("single")
        self.run_cli(2, self.path)
        self.write(rows)
        self.run_cli(0, self.path, "--out", self.out)
        result = json.loads(self.out.read_text(encoding="utf8"))
        self.assertEqual(result["source"], "unverified_manual")
        self.assertEqual(result["status"], "RECORDED")
        self.assertNotIn("plate", result)
        self.assertAlmostEqual(result["mean_g"], 3000 + 0.4 / 3)
        self.assertAlmostEqual(result["range_g"], 0.1)
        before = self.out.read_bytes()
        self.run_cli(2, self.path, "--out", self.out)
        self.assertEqual(self.out.read_bytes(), before)
        self.run_cli(2, "--template", "single", "--out", self.path)

    def test_balanced_four(self):
        rows = self.ready("four")
        self.write(rows)
        self.run_cli(0, self.path, "--out", self.out)
        result = json.loads(self.out.read_text(encoding="utf8"))
        self.assertEqual(result["plate"]["mean_xy_mm"], [0, 0])
        self.assertEqual(result["mean_g"], 3000)
        self.assertEqual(result["plate"]["max_pair_distance_mm"], 0)

    def test_projected_moments_and_axes(self):
        for row, sign_x, sign_y in (
            ((1500, 500, 500, 500), 1, 1),
            ((500, 1500, 500, 500), 1, -1),
            ((500, 500, 1500, 500), -1, 1),
            ((500, 500, 500, 1500), -1, -1),
        ):
            r = w.measure("four", [1, 240, 180], [row] * 3)
            self.assertEqual(r["plate"]["mean_xy_mm"], [40 * sign_x, 30 * sign_y])
            self.assertEqual(r["status"], "RECORDED")

    def test_load_redistribution_same_moments(self):
        r = w.measure(
            "four",
            [1, 200, 180],
            [(500, 400, 600, 500), (600, 300, 500, 600), (700, 200, 400, 700)],
        )
        self.assertEqual(r["plate"]["mean_xy_mm"], [-10, 9])
        self.assertEqual(r["status"], "RECORDED")
        self.assertEqual(r["plate"]["range_xy_mm"], [0, 0])

    def test_repeat_spread_and_output(self):
        rows = self.ready("single")
        rows[-1][2] = "3100.2"
        self.write(rows)
        self.run_cli(1, self.path, "--out", self.out)
        self.assertEqual(
            json.loads(self.out.read_text(encoding="utf8"))["status"], "RECHECK"
        )
        r = w.measure(
            "four",
            [1, 240, 180],
            [(1500, 500, 500, 500), (500, 500, 500, 1500), (750, 750, 750, 750)],
        )
        self.assertEqual(r["range_g"], 0)
        self.assertEqual(r["plate"]["range_xy_mm"], [80, 60])
        self.assertEqual(r["plate"]["max_pair_distance_mm"], 100)
        self.assertEqual(r["status"], "RECHECK")

    def test_rejects_unconfirmed_and_malformed(self):
        rows = self.ready("four")
        for k, value in (
            (2, ""),
            (3, "未断电"),
            (4, "否"),
            (5, "轮流称"),
            (6, "未找平"),
            (7, "0"),
            (8, "0"),
            (9, "0.2"),
            (10, "-2"),
            (10, "NaN"),
            (13, "0"),
            (13, "1,200"),
            (13, "750.05"),
        ):
            prev = rows[k][1]
            rows[k][1] = value
            self.write(rows)
            self.run_cli(2, self.path, "--out", self.out)
            self.assertFalse(self.out.exists())
            rows[k][1] = prev
        self.write(rows[:-1])
        self.run_cli(2, self.path)
        self.write(rows + [rows[-1]])
        self.run_cli(2, self.path)
        rows[-1], rows[-2] = rows[-2], rows[-1]
        self.write(rows)
        self.run_cli(2, self.path)

    def test_bad_units_or_sample_count(self):
        for read in [
            [[2800], [2800]],
            [[2.8]] * 3,
            [[float("inf")]] * 3,
            [[float("nan")]] * 3,
            [[True]] * 3,
            [[100000]] * 3,
        ]:
            with self.assertRaises(ValueError):
                w.measure("single", [0.1], read)


if __name__ == "__main__":
    unittest.main()

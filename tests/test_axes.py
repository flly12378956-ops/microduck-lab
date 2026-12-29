"""Never infer hardware directions, actual IDs or installed orientations from this fixture."""

from bench.check_axes import check, TABLE
from pathlib import Path
import csv
import tempfile
import unittest


class AxisTable(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "axes.csv"
        with TABLE.open(encoding="utf-8-sig") as f:
            self.rows = list(csv.reader(f))
        for i, row in enumerate(self.rows[1:]):
            name = {
                "STS3250": "STS3250",
                "XL430": "XL430-W250-T",
                "XL330": "XL330-M288-T",
            }[row[2]]
            row[4:14] = list(
                map(
                    str,
                    [
                        i,
                        57600,
                        2000,
                        1,
                        1960,
                        2040,
                        4096,
                        "fixture A",
                        "fixture B",
                        name,
                    ],
                )
            )

    def submit(self):
        with self.path.open("w", encoding="utf8", newline="") as f:
            csv.writer(f).writerows(self.rows)
        return check(self.path)

    def test_empty_template(self):
        self.assertEqual(len(check(TABLE)), 15)

    def test_valid_fixture(self):
        self.assertFalse(self.submit())

    def test_same_bus_duplicate(self):
        self.rows[1][4] = self.rows[2][4]
        self.assertTrue(self.submit())

    def test_cross_bus_duplicate(self):
        self.rows[1][4] = self.rows[11][4]
        self.assertFalse(self.submit())

    def test_invalid_properties(self):
        for idx, val in [
            (7, "0"),
            (8, "2010"),
            (5, "0"),
            (4, "254"),
            (13, "other"),
            (11, "?"),
        ]:
            old = self.rows[3][idx]
            self.rows[3][idx] = val
            self.assertTrue(self.submit())
            self.rows[3][idx] = old

    def test_incomplete_duplicate(self):
        self.rows[1][4] = self.rows[2][4]
        self.rows[1][6] = self.rows[2][6] = ""
        self.assertTrue(any("重号" in s for s in self.submit()))

    def test_single_turn_and_ttl(self):
        for i, col, value in [
            (1, 10, "4000"),
            (3, 8, "-1"),
            (12, 13, "XL430-W250-R"),
            (12, 13, "XL430-W250"),
            (13, 5, "1"),
        ]:
            old = self.rows[i][col]
            self.rows[i][col] = value
            self.assertTrue(self.submit())
            self.rows[i][col] = old

import unittest
from tools.inspect_d3 import inspect, template


class D3Table(unittest.TestCase):
    def setUp(self):
        self.rows = list(template())
        wires = [
            {"N1-B/1", "H0-A/1", "PH0/负"},
            {"N1-B/3", "H0-A/3"},
            {"H0-A/2", "PH0/正"},
        ]
        for row in self.rows[1:]:
            row[2:4] = [
                "通" if any(set(row[:2]) <= group for group in wires) else "断"
            ] * 2

    def test_every_pair(self):
        self.assertEqual(len(self.rows), 29)
        self.assertEqual(sum(r[2] == "通" for r in self.rows), 5)
        self.assertFalse(inspect(self.rows))
        for row in self.rows[1:]:
            for col in (2, 3):
                orig = row[col]
                for candidate in ("", "?", "断" if orig == "通" else "通"):
                    row[col] = candidate
                    self.assertEqual(len(inspect(self.rows)), 1)
                row[col] = orig

    def test_missing(self):
        self.assertEqual(len(inspect(list(template()))), 28)
        with self.assertRaises(ValueError):
            inspect(self.rows[:-1])
        self.rows[1][0] = self.rows[1][1]
        with self.assertRaises(ValueError):
            inspect(self.rows)

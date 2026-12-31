"""Refuse mismatched cells, do not count multiple seeds as independent bodies."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Cross(unittest.TestCase):
    def cell(self, p, k):
        rows = [
            dict(
                id=str(i),
                family="replica",
                cluster=i // 2,
                outcome="hold",
                errors=[],
                drive={"torque_scale": 1.0},
                physical=True,
            )
            for i in range(8)
        ]
        return dict(
            policy=p,
            relay=k,
            input_sha="a",
            families=["replica"],
            groups=None,
            mixed_drive=True,
            expected=len(rows),
            reference=p,
            primary=p,
            secondary=p,
        ), rows

    def test_four_contrasts_keep_comparisons_paired(self):
        from tools import stride_cross as s

        cells = [self.cell(*k) for k in s.CELLS]
        cells[2][1][2].update(outcome="failed", errors=["twist"])
        rows = s.compare(cells)
        self.assertEqual(len(rows["pairs"]), 4)
        r = rows["pairs"]["direct"]["all"]
        self.assertEqual(r["transitions"], {"hold->hold": 7, "hold->failed": 1})
        self.assertEqual(r["failed_ci"]["groups"], 4)
        self.assertEqual(r["failed_ci"]["pp"], 12.5)
        self.assertFalse(rows["hardware_output"])

    def test_invalid_or_reordered_cells_fail(self):
        from tools import stride_cross as s

        for field in (
            "input_sha",
            "expected",
            "mixed_drive",
            "families",
            "relay",
            "primary",
            "reference",
        ):
            cells = [self.cell(*k) for k in s.CELLS]
            cells[2][0][field] = "bad"
            with self.assertRaises(ValueError, msg=field):
                s.compare(cells)
        cells = [self.cell(*k) for k in s.CELLS]
        cells[-1][1].reverse()
        with self.assertRaises(ValueError):
            s.compare(cells)
        with self.assertRaises(ValueError):
            s.compare(cells[:-1])

    def test_uncorrelated_rows_and_unknown_outcome_cannot_be_credited(self):
        from tools import caution_trial as c

        h, a = self.cell("m26", "direct")
        a[0]["cluster"] = None
        self.assertIsNone(c.summarize(a, a)["complete_ci"])
        a[0]["outcome"] = "reference"
        with self.assertRaises(ValueError):
            c.summarize(a, a)
        with self.assertRaises(ValueError):
            c.summarize([], [])

"""Synthetic calibration and scoring have distinct seeds and separate files."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class Calibration(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.stride_aug"))
        from sim import stride_aug

        self.a = stride_aug

    def test_reproducible_calibration_and_separation(self):
        a = self.a
        records = list(a.grid())
        self.assertEqual(records, list(a.grid()))
        self.assertEqual(len(records), 1296)
        self.assertEqual(set(r.case["delay_ms"] for r in records), set(range(9)))
        self.assertFalse(set(a.cases.SEED.values()) & {a.SEED})
        self.assertEqual(
            len(set(a.protocol.pack(r.case) for r in records)), len(records)
        )
        for i, r in enumerate(records):
            self.assertNotIn("seed", r.case)
            self.assertEqual(r.case["terrain"], a.cases.SURFACES[i % 3])
            self.assertEqual(r.row, i + 1)
            self.assertIn(r.name, ("augment",))
        self.assertTrue(
            all(p == q for p, q in zip(a.grid(first=True), a.base.grid(), strict=True))
        )

    def test_cannot_train_on_test_row_or_wrong_basis(self):
        a = self.a
        import numpy as np

        r = next(a.cases.inputs("past"))
        with self.assertRaises(ValueError):
            a.single(r, plan="e3")
        ids = np.array([1, 2], dtype=np.int64)
        small = np.zeros((2, 2800, 3))
        for name in ("s38", "s40"):
            self.assertEqual(
                a.stamp_for(name, ids, small, True),
                a.base.signature(a.routes.plan(name, 12), small, ids),
            )
            self.assertNotEqual(
                a.stamp_for(name, ids, small, True),
                a.stamp_for(name, ids, small, False),
            )
            self.assertNotEqual(
                a.stamp_for(name, ids, small, True), a.stamp_for("e3", ids, small, True)
            )
        stamp = a.signature("e3", ids, small)
        self.assertNotEqual(stamp, a.signature("p16", ids, small))
        for bad in ([2, 1], [1, 1], [1, 1300]):
            with self.assertRaises(ValueError):
                a.signature("e3", np.array(bad), small)
        with self.assertRaises(ValueError):
            a.signature("e3", ids, small[:, :-2])

    def test_grid_and_included_rows_must_match(self):
        a = self.a
        from dataclasses import asdict
        from hashlib import sha256
        import numpy as np

        curves = np.zeros((2, 2800, 3))
        r = list(a.grid())[:3]
        rows = [
            dict(
                **asdict(x),
                accepted=i != 1,
                clean_sha=sha256(curves[0].tobytes()).hexdigest(),
            )
            for i, x in enumerate(r)
        ]
        a.check_rows(r, rows, [1, 3], curves)
        for changed, ids in [
            (rows[::-1], [1, 3]),
            (rows, [2, 3]),
            (rows[:-1], [1, 3]),
            (rows + [rows[0]], [1, 3]),
        ]:
            with self.assertRaises(ValueError):
                a.check_rows(r, changed, ids, curves)
        with self.assertRaises(ValueError):
            a.check_rows(r, rows, [1, 3], curves + 1.0)


if __name__ == "__main__":
    unittest.main()

"""The calibration input is a fixed simulated grid, disjoint from locked trials."""

from importlib.util import find_spec
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class BankTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("sim.stride_bank"), "missing fixed calibration input"
        )
        from sim import stride_bank
        from sim import stride_plans
        import numpy as np

        self.s = stride_bank
        self.w = stride_plans.reference("s1")
        self.np = np

    def test_calibration_has_no_scoring_streams(self):
        s = self.s
        grid = s.grid()
        self.assertEqual(len(grid), 702)
        for run in grid:
            self.assertEqual(run.name, "fit")
            self.assertNotIn("noise_dps", run.case)
            self.assertNotIn("seed", run.case)
            self.assertNotIn("cluster", run.case)

    def test_bank_roundtrip_and_mixed_sources_rejected(self):
        np = self.np
        s = self.s
        data = np.zeros((3, 2800, 3))
        ids = np.array([1, 2, 6], dtype=int)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "curve.npz"
            s.save(p, self.w, data, ids)
            a, i = s.read(p, self.w)
            np.testing.assert_array_equal(a, data)
            np.testing.assert_array_equal(i, ids)
            with self.assertRaises(ValueError):
                s.read(p, self.w + 1e-9)
            with self.assertRaises(FileExistsError):
                s.save(p, self.w, data, ids)
            for names in ([0, 1, 2], [1, 2, 703], [2, 3, 9], [1, 3, 2], [1, 3, 3]):
                with self.assertRaises(ValueError):
                    s.save(p.with_name("x.npz"), self.w, data, np.array(names))
            data[0, 9, 2] = np.nan
            with self.assertRaises(ValueError):
                s.save(p.with_name("z.npz"), self.w, data, ids)

    def test_signature_rejects_tampering(self):
        s = self.s
        np = self.np
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "curve.npz"
            s.save(p, self.w, np.zeros((2, 2800, 3)), np.array([1, 3]))
            with np.load(p) as f:
                x = dict(f)
            x["curves"][0, 0, 0] = 1.0
            np.savez(p, **x)
            with self.assertRaises(ValueError):
                s.read(p, self.w)


if __name__ == "__main__":
    unittest.main()

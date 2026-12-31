"""Cycle data reproducibility, including frame indexing."""

import os
from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab extras")
class Cycles(unittest.TestCase):
    def setUp(self):
        from sim import stride_cycles as c

        self.c = c

    def test_calibration_ranking_and_digest(self):
        import numpy as np

        c = self.c
        jobs = c.design()
        self.assertEqual(len(jobs), 351)
        self.assertEqual(
            c.digest(np.array([j.row for j in jobs], dtype=np.int64)), c.ROW
        )
        moves = np.array([c.sequence(j) for j in jobs])
        self.assertEqual(c.digest(moves), c.MOVES)
        self.assertTrue(((moves >= 1) & (moves <= 3)).all())
        with self.assertRaises(ValueError):
            c.verify(moves, np.empty((351, 16, 10, 3)), np.arange(351))
        with self.assertRaises(ValueError):
            c.sequence(next(iter(c.stream.select("frames"))).run)

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt-in"
    )
    def test_observations_stop_at_decision_cutoff(self):
        import numpy as np

        c = self.c
        job = c.design()[0]
        rec, segment = c.run(job)
        self.assertEqual(len(rec["metrics"]["land"]), 40)
        self.assertEqual(segment.shape, (16, 262, 3))
        self.assertEqual(rec["sensor_sha"], c.digest(segment))
        y = c.d.simulate(c.stream.Job("cal", job), 40, gains=rec["gains"])
        np.testing.assert_array_equal(segment[0], y.gyro[1513:1775])
        np.testing.assert_array_equal(segment[-1, -1], y.gyro[1512 + 262 * 16])

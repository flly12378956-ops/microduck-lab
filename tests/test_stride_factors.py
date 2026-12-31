from dataclasses import asdict
from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Factors(unittest.TestCase):
    def test_hold_everything_except_friction_and_arrival_pattern_fixed(self):
        from tools import distance_factors as f

        levels = list(f.design())
        self.assertEqual(len(levels), 432)
        for i, job in enumerate(f.t.jobs("range")):
            group = levels[4 * i : 4 * i + 4]
            self.assertEqual([w for w, _ in group], list(f.ARMS))
            for arm, j in group:
                orig = asdict(job)
                if arm in ("fixed", "jitter"):
                    orig["run"]["case"]["mu"] = 0.8
                if arm in ("fixed", "friction"):
                    orig["jitter"] = 0
                self.assertEqual(asdict(j), orig)
            self.assertEqual(group[-1][1], job)

    def test_count_physical_pairs_and_regressions(self):
        from tools import distance_factors as f

        r = f.compare([True, True, False, False], [True, False, True, False])
        self.assertEqual(r, dict(both=1, lost=1, recovered=1, neither=1))
        with self.assertRaises(ValueError):
            f.compare([True], [True, False])

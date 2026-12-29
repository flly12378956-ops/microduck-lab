"""The isolated late probe cannot erase a failed detection."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

READY = all(find_spec(n) is not None for n in ("mujoco", "numpy"))
if READY:
    import numpy as np
    from tools import fourth_hold as h


@unittest.skipUnless(READY, "optional numpy and mujoco required")
class FourthProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.walk = h.g.gm.frozen.plans(h.g.plant.model())[0]
        h.g.shape(cls.walk)

    def test_return_prefix_bounds_and_late_goal(self):
        source = self.walk.copy()
        t = h.return_plan(source)
        np.testing.assert_array_equal(source, self.walk)
        np.testing.assert_array_equal(t[:595], source[:595])
        self.assertEqual(h.g.lab.first_difference(t, source, 8), (5950, 5958))
        pos = np.rint(t / h.g.plant.TICK)
        np.testing.assert_array_equal(
            pos[755:], np.repeat(pos[-1:], len(t) - 755, axis=0)
        )
        np.testing.assert_array_equal(pos[-1], np.rint(self.walk[-1] / h.g.plant.TICK))
        for n, bound in [(1, 8), (2, 3)]:
            self.assertLessEqual(abs(np.diff(pos, n=n, axis=0)).max(), bound)
        with self.assertRaises(ValueError):
            h.return_plan(source[:-1])
        source[10] = np.nan
        with self.assertRaises(ValueError):
            h.return_plan(source)

    def test_only_unhandled_alarm_in_slot_and_never_override_early_stop(self):
        stand = np.zeros(10)

        def check(active=False, **kw):
            record = dict(
                too_late=True, trigger_ms=5930, planned_steps=4, switched=False
            )
            record.update(kw)
            inner = SimpleNamespace(
                matched=SimpleNamespace(first=SimpleNamespace(walk=self.walk)),
                status=lambda: record.copy(),
                tick=lambda i, r, n: stand,
            )
            p = h.Probe(inner)
            for i in [592, 593, 594]:
                np.testing.assert_array_equal(p.tick(i, None, None), stand)
            self.assertEqual(p.active, active)
            np.testing.assert_array_equal(
                p.tick(595, None, None), p.plan[595] if active else stand
            )
            self.assertEqual(p.status(), record)

        check(True)
        check(trigger_ms=5920)
        check(trigger_ms=5940)
        check(switched=True)
        check(planned_steps=3)
        check(too_late=False)


if __name__ == "__main__":
    unittest.main()

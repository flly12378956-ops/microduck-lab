"""No actuator backend. Tests use only independent curves or synthetic alarm inputs."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

READY = all(find_spec(n) is not None for n in ("mujoco", "numpy"))
if READY:
    import numpy as np
    from tools import gait_shape as g
    from sim import plant


@unittest.skipUnless(READY, "optional numpy and mujoco required")
class ShapeTests(unittest.TestCase):
    def pair(self):
        bank = np.zeros((2, plant.SAMPLES, 3))
        base = g.gv.Veto(plant.model(), bank, np.zeros(3), 0.0)
        alt = g.alternative(bank, np.zeros(3), 0.0)
        self.assertIs(type(alt), type(base))
        return base, alt

    def test_same_guard_and_original_short_table(self):
        a, b = self.pair()
        for x, y in zip((a.base, a.matched, a.extra), (b.base, b.matched, b.extra)):
            np.testing.assert_array_equal(x.first.short, y.first.short)
            np.testing.assert_array_equal(x.first.walk[:453], y.first.walk[:453])
            self.assertEqual(g.lab.exact_departure(x.first.walk, y.first.walk), 4530)
            self.assertEqual(
                g.lab.first_difference(y.third, y.first.walk, 0), (5250, 5250)
            )
            self.assertEqual(
                g.lab.first_difference(y.first.short, y.first.walk, 0), (4350, 4350)
            )
            np.testing.assert_array_equal(y.first.walk, b.base.first.walk)
            np.testing.assert_array_equal(y.third, b.base.third)

    def test_both_alarms_and_hard_cutoffs_unchanged(self):
        self.assertEqual(g.gv.EXCESS_LIMIT, 0.25)
        self.assertEqual(g.gv.DECISIONS, (433, 521))
        for start, n, alarm in [
            (429, 2, 4330),
            (430, 3, 4340),
            (517, 3, 5210),
            (518, 4, 5220),
        ]:
            old, new = self.pair()
            for i in range(640):
                value = np.zeros(3)
                if start <= i < start + 5:
                    value[1] = 1.21
                left = old.tick(i, value, None)
                right = new.tick(i, value, None)
                if n == 2 or i < 453:
                    np.testing.assert_array_equal(left, right)
            self.assertEqual(old.status(), new.status())
            self.assertEqual(new.status()["planned_steps"], n)
            self.assertEqual(new.status()["trigger_ms"], alarm)
            self.assertEqual(new.status()["too_late"], n == 4)

    def test_final_acknowledgement_boundary_and_latch(self):
        for start, steps, first, used in [
            (429, 2, 4350, False),
            (517, 3, 5250, False),
            (518, 3, 5390, True),
            (533, 3, 5390, True),
            (534, 3, 5420, True),
            (536, 3, 5420, True),
            (537, 4, None, False),
            (550, 4, None, False),
        ]:
            a, b = self.pair()
            wrapped = g.LateRecovery(b)
            walk = b.matched.first.walk
            out = []
            for i in range(625):
                value = np.zeros(3)
                if start <= i < start + 5:
                    value[1] = 1.21
                out.append(wrapped.tick(i, value, None))
                if i < start + 4:
                    self.assertFalse(wrapped.active)
                if i == start + 3:
                    self.assertIsNone(wrapped.status()["trigger_ms"])
            status = wrapped.status()
            self.assertEqual(status["planned_steps"], steps)
            self.assertEqual(status["trigger_ms"], 10 * (start + 4))
            self.assertEqual(status["too_late"], steps == 4)
            self.assertEqual(status.get("late_recovery", False), used)
            self.assertEqual(g.lab.first_difference(np.array(out), walk, 0)[0], first)
            if used:
                np.testing.assert_array_equal(out[: first // 10], walk[: first // 10])
                qt = np.rint(np.array(out) / plant.TICK)
                self.assertLessEqual(np.max(np.abs(np.diff(qt, axis=0))), 8)
                self.assertLessEqual(np.max(np.abs(np.diff(qt, axis=0, n=2))), 3)
                self.assertTrue(status["missed_earlier_window"])
                np.testing.assert_array_equal(
                    np.rint(np.array(out[-6:]) / plant.TICK),
                    np.tile(np.rint(walk[528] / plant.TICK), (6, 1)),
                )

    def test_gyro_reference_is_offline_and_disjoint(self):
        conditions = set(g.gm.library_conditions())
        self.assertEqual(len(conditions), 153)
        rows = g.reserve()
        self.assertEqual(len(rows), 96)

        def physical(r):
            return (
                r.get("delta_g", 0),
                tuple(r.get("trunk_shift_mm", [0, 0, 0])),
                r["delay_ms"],
            )

        held = set(map(physical, rows))
        self.assertEqual(len(held), 32)
        self.assertTrue(held.isdisjoint(conditions))
        self.assertTrue(
            held.isdisjoint(
                set(map(physical, g.fs.challenge() + g.fs.scenarios("original")))
            )
        )
        final = g.fresh()
        self.assertEqual(len(final), 120)
        independent = set(map(physical, final))
        self.assertEqual(len(independent), 40)
        self.assertTrue(
            independent.isdisjoint(
                conditions
                | held
                | set(map(physical, g.fs.challenge() + g.fs.scenarios("original")))
            )
        )
        other = g.final_checks()
        external = set(map(physical, other))
        self.assertEqual(len(other), 144)
        self.assertEqual(len(external), 48)
        self.assertTrue(
            external.isdisjoint(
                independent
                | conditions
                | held
                | set(map(physical, g.fs.challenge() + g.fs.scenarios("original")))
            )
        )
        second = g.final_checks(True)
        self.assertEqual(len(set(map(physical, second))), 48)
        self.assertTrue(
            set(map(physical, second)).isdisjoint(
                conditions
                | held
                | external
                | independent
                | set(map(physical, g.fs.challenge() + g.fs.scenarios("original")))
            )
        )
        rows = rows + final + other + second
        for j in range(0, len(rows), 3):
            a, b, c = rows[j : j + 3]
            for row in (b, c):
                self.assertEqual(physical(a), physical(row))
                np.testing.assert_array_equal(g.fs.inputs(a)[2], g.fs.inputs(row)[2])

    def test_early_stop_does_not_imply_goal_was_applied(self):
        trial = SimpleNamespace(controls=np.zeros((436, 10)), stop_time=4.3505)
        self.assertEqual(g.lab.applied_time(4350, 0, trial), 4350)
        self.assertIsNone(g.lab.applied_time(4350, 1, trial))
        self.assertIsNone(g.lab.applied_time(None, 3, trial))
        trial.stop_time = None
        self.assertEqual(g.lab.applied_time(4350, 9, trial), 4359)
        self.assertIsNone(g.lab.applied_time(4350, 10, trial))

    def test_sensor_trace_invariance_and_real_step(self):
        q = g.gm.library_conditions()[0]
        before = g.gm.make_reference(q)
        after = g.reference(q)
        np.testing.assert_array_equal(before[:454], after[:454])
        self.assertGreater(np.max(abs(after[454:] - before[454:])), 0.2)
        self.assertEqual(len(after), 1400)
        self.assertTrue(np.isfinite(after).all())

    def test_calibration_identity_changes(self):
        a = g.identity()
        self.assertNotEqual(a["plan_sha256"], g.gm.fingerprint()["plan_sha256"])
        self.assertFalse(a["hardware_output"])
        self.assertNotEqual(a["plan_sha256"], g.identity(g.PREVIOUS)["plan_sha256"])
        a, b = (g.gm.frozen.plans(plant.model())[0] for _ in range(2))
        g.shape(a)
        g.shape(b, g.PREVIOUS)
        self.assertTrue(np.array_equal(a[:454], b[:454]))
        self.assertLessEqual(float(np.max(np.abs((a - b) / plant.TICK))), 2.001)


if __name__ == "__main__":
    unittest.main()

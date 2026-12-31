"""A veto is not a physical stop. Keep unsuccessful and late examples."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(p) for p in ("numpy", "cv2")), "lab environment")
class FloorReplay(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from tools import floor_replay as f

        self.f = f
        self.q = np.tile([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], (1400, 1))
        self.bank = [
            (dict(first_ms=8870, last_ms=10430, planned=11, errors=[]), self.q),
            (dict(first_ms=10440, last_ms=13990, planned=12, errors=[]), self.q),
        ]

    def test_missing_window_is_reported_even_without_a_contact(self):
        f = self.f
        scene = f.Case("after")
        r = dict(started=True, fault="floor_close", request_ms=10440)
        self.assertEqual(f.score(scene, r, self.bank)["issues"], ["late"])
        r["request_ms"] = 10430
        self.assertEqual(f.score(scene, r, self.bank)["planned"], 11)
        self.assertEqual(f.score(scene, r, self.bank)["issues"], [])
        r["request_ms"] = 100
        with self.assertRaises(ValueError):
            f.score(scene, r, self.bank)

    def test_denied_is_not_a_short_return(self):
        r = dict(started=False, fault="floor_invalid", request_ms=None)
        got = self.f.score(self.f.Case("blocked"), r, [])
        self.assertEqual(got["outcome"], "denied")
        self.assertIsNone(got["planned"])

    def test_after_veto_below_zero_is_preserved(self):
        f = self.f
        case = f.Case("later", f.Box(0.390, 0.04, 0.08, 0.04), 10400)
        self.q[1060:, 0] = 0.24
        r = dict(started=True, fault="floor_close", request_ms=10430)
        got = f.score(case, r, self.bank)
        self.assertEqual(got["issues"], ["front_screen"])
        self.assertAlmostEqual(got["minimum_mm"], -10)
        self.assertEqual(got["outcome"], "failed")

    @unittest.skipUnless(find_spec("mujoco"), "MuJoCo for the mesh witness")
    def test_foot_sample_uses_only_times_when_the_box_exists(self):
        import mujoco as mj
        import numpy as np
        from sim.r2_inertia import model

        f = self.f
        m = model()
        d = mj.MjData(m)
        d.qpos[:] = m.key_qpos[0]
        mj.mj_forward(m, d)
        g = m.geom("L05_collision_patch_3").id
        center = d.geom_xpos[g]
        box = f.Box(float(center[0] - 0.05), float(center[1] + 0.05), 0.1, 0.1, 0.1)
        q = np.tile(d.qpos.copy(), (2, 1))
        self.assertIsNone(f.foot_witness(q, box, 20))
        point = f.foot_witness(q, box, 10)
        self.assertEqual(point["sample_ms"], 10.5)
        self.assertGreater(point["inside_mm"], 0)
        self.assertTrue(point["patch"].startswith("L05_collision_patch_"))

    def test_time_shift_is_the_only_change_in_each_last_window_pair(self):
        from dataclasses import replace

        by_name = {item.name: item for item in self.f.CASES}
        for a, b, dt in (("last_30", "last_40", 30), ("inside", "inside_late", 20)):
            self.assertEqual(by_name[a], replace(by_name[b], name=a, delay=dt))
            self.assertEqual(by_name[b].onset + by_name[b].delay, 10440)

    def test_floor_coverage_pairs_each_height_with_a_clear_scene(self):
        stats = self.f.coverage(16)
        self.assertEqual(stats["clear_vetoes"], 0)
        self.assertEqual(stats["floor_misses"], [0, 0, 0])
        self.assertEqual(stats["three_misses"][:2], [16, 16])

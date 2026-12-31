"""Independent finite-packet evidence and conservative proximity bounds."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


class Clock:
    def ready(self, i):
        return 5 * i + 5


@unittest.skipUnless(all(find_spec(n) for n in ("cv2", "numpy")), "vision dependencies")
class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        from tools import floor_evidence as e

        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        cls.np, cls.e = np, e

    def packets(self, case, *, x=0.0, ticks=16, perturb=None):
        pose = self.np.array([x, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])
        samples = self.np.zeros((2 * ticks, 3))
        if perturb is not None:
            samples[perturb, 1] = 0.01
        return self.e.packets(
            case, False, pose, self.np.tile(pose, (ticks, 1)), samples, Clock()
        )

    def test_geometry_distinguishes_full_entry_from_a_failed_screen(self):
        e = self.e
        b = e.CASES["inside"].block
        for x, full, margin in (
            (0.207, True, -77),
            (0.14, False, -10),
            (0.05, False, 80),
        ):
            value = e.projection([x, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], b)
            self.assertAlmostEqual(value["front_mm"], margin)
            self.assertEqual(value["contained"], full)

    def test_only_received_opaque_echo_can_trigger_and_deadline_is_inclusive(self):
        e = self.e
        for delay in (20, 40):
            case = e.p.Case("probe", e.CASES["inside"].block, 60, delay)
            with patch.object(e.p.Source, "scan", side_effect=AssertionError):
                result = e.decide(
                    self.packets(case, x=0.100),
                    False,
                    (0.0, 0.0, 0.0),
                    (None, 60 + delay, 50 + delay),
                )
            self.assertEqual(result[None]["request_ms"], 60 + delay)
            self.assertEqual(result[None]["fault"], "floor_close")
            self.assertEqual(result[60 + delay], result[None])
            self.assertEqual(result[50 + delay]["request_ms"], 50 + delay)
        refused = e.decide(
            self.packets(e.CASES["low"]), False, (0.0, 0.0, 0.0), (0, None)
        )
        self.assertFalse(refused[None]["started"])
        self.assertEqual(refused[0], refused[None])

    def test_comparison_checks_images_without_erasing_the_scene(self):
        e = self.e
        clear, missing = e.CASES["clear"], e.CASES["transparent"]
        with patch.object(e.p.Source, "scan", side_effect=AssertionError):
            proof = e.compare(self.packets(clear), self.packets(missing))
        self.assertTrue(proof["identical"])
        channels = proof["channels"]
        self.assertEqual(channels["floor"]["captures"], 23)
        self.assertEqual(channels["floor"]["received"], 22)
        self.assertEqual(channels["image"]["captures"], 10)
        self.assertEqual(channels["image"]["received"], 9)
        self.assertEqual(channels["gyro"]["captures"], 32)
        visible = e.p.Case(
            "visible", e.p.Box(0.80, 0.08, 0.16, 0.30), drop="transparent"
        )
        changed = e.compare(self.packets(clear), self.packets(visible))
        self.assertFalse(changed["identical"])
        self.assertEqual(changed["channels"]["image"]["first_difference_ms"], -300)
        self.assertIsNone(changed["channels"]["floor"]["first_difference_ms"])

    def test_detects_changed_gyro_and_arrival_even_when_values_equal(self):
        e = self.e
        clear = e.CASES["clear"]
        changed = e.compare(self.packets(clear), self.packets(clear, perturb=7))
        self.assertEqual(changed["channels"]["gyro"]["first_difference_ms"], 35)
        slower = e.p.Case("same_values", delay=40)
        delayed = e.compare(self.packets(clear), self.packets(slower))
        self.assertFalse(delayed["identical"])
        self.assertEqual(delayed["channels"]["three"]["first_difference_ms"], -300)
        with self.assertRaises(ValueError):
            e.compare(self.packets(clear, ticks=10), self.packets(clear))

    def test_timer_does_not_consume_a_future_exposure(self):
        e = self.e

        def prefix():
            for t, group in self.packets(e.CASES["clear"]):
                if t > 60:
                    raise AssertionError("receiver advanced beyond its cap")
                yield t, group

        result = e.decide(prefix(), False, (0.0, 0.0, 0.0), (20, 60))
        self.assertEqual([result[k]["request_ms"] for k in (20, 60)], [20, 60])
        self.assertTrue(all(v["fault"] == "deadline" for v in result.values()))

    def test_early_timer_does_not_override_a_same_tick_real_veto(self):
        e = self.e
        c = e.p.Case("silent", onset=20, drop="floor")
        result = e.decide(self.packets(c), False, (0.0, 0.0, 0.0), (50, 60, 80, None))
        self.assertEqual(result[50]["fault"], "deadline")
        self.assertEqual(result[60]["fault"], "floor_timeout")
        self.assertEqual(result[60], result[80])
        self.assertEqual(result[80], result[None])

    def test_moving_box_is_fixed_before_start_but_continues_after_a_cut(self):
        e = self.e
        source = e.incoming(990)
        self.assertAlmostEqual(source.obstacle(-300).near, 0.990)
        self.assertAlmostEqual(source.obstacle(7000).near, 0.640)
        self.assertAlmostEqual(source.obstacle(13990).near, 0.2905)

    def test_receiver_never_releases_a_future_gyro(self):
        e = self.e
        counts = []
        for t, ready in e.release(self.packets(e.CASES["clear"])):
            self.assertTrue(all(x.ready <= t for x in ready))
            if t >= 0:
                counts.append(sum(x.kind == "gyro" for x in ready))
        self.assertEqual(counts[:3], [0, 2, 2])
        with self.assertRaises(ValueError):
            e.decide(iter(()), False, (0.0, 0.0, 0.0))

    def test_receiver_rejects_invalid_and_unreached_caps(self):
        e = self.e
        for n in (1, True, -10, 14000, 200):
            with self.assertRaises(ValueError):
                e.decide(self.packets(e.CASES["clear"]), False, (0.0, 0.0, 0.0), (n,))

    def test_missing_floor_packet_is_a_veto(self):
        e = self.e
        case = e.p.Case("silent", onset=20, drop="floor")
        view = e.decide(self.packets(case), False, (0.0, 0.0, 0.0))[None]
        self.assertEqual(view["request_ms"], 60)
        self.assertEqual(view["fault"], "floor_timeout")

    def test_last_half_millisecond_is_a_separate_check(self):
        e = self.e
        pose = self.np.array([0.13001, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])
        tail = self.np.tile(pose, (20, 1))
        result = e.tail_gap(e.incoming(990), tail)
        self.assertGreater(result["first_mm"], 0)
        self.assertLess(result["last_mm"], 0)
        self.assertEqual(result["first_nonpositive_ms"], 14000)
        with self.assertRaises(ValueError):
            e.tail_gap(e.incoming(990), tail[:-1])

    def test_distant_vertices_do_not_prove_separation(self):
        e, np = self.e, self.np
        box = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        through = np.array([[-1.0, 0.5, 0.5], [2.0, 0.5, 0.5]])
        lower, upper, _ = e.bounds(through, box)
        self.assertEqual(lower, 0.0)
        self.assertEqual(upper, 1.0)
        lower, upper, _ = e.bounds(through - [4.0, 0.0, 0.0], box)
        self.assertEqual((lower, upper), (2.0, 2.0))

    @unittest.skipUnless(find_spec("mujoco"), "physics dependencies")
    def test_first_missed_cap_still_cannot_use_the_sixth_landing(self):
        from sim import floor_return

        schedules = list(floor_return.windows(extended=True))
        self.assertEqual(self.e.CAP_MS, 6960)
        for t, expected in ((6960, 6), (6970, 7), (10640, 11), (10650, 12)):
            self.assertEqual([n for a, b, n, _ in schedules if a <= t <= b], [expected])


if __name__ == "__main__":
    unittest.main()

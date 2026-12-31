"""Whole command history and physical counterexamples, no input shaping in scoring."""

from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Focus(unittest.TestCase):
    def test_decisions_and_ticks(self):
        from sim import (
            stride_focus as m,
            stride_trim as old,
            stride_plans as p,
            plant,
            stride_aug,
        )
        import numpy as np

        self.assertIs(m.M26._gates, old.M25._gates)
        self.assertIs(m.full(), stride_aug.reference("m26"))
        self.assertEqual(
            p.digest(m.full()),
            "a9fa503dcda0d8c62f31c2df7999aeba7b53fc40e6769e748f5c171f6228f277",
        )
        self.assertFalse(m.full().flags.writeable)
        np.testing.assert_array_equal(
            np.argwhere(m.full() != old.full()),
            [[699, 6], [884, 3], [885, 3], [886, 3]],
        )
        np.testing.assert_allclose(
            (m.full() - old.full())[m.full() != old.full()],
            plant.TICK,
            atol=1e-16,
            rtol=0,
        )
        seen = set()
        for k in range(1400):
            n, a = old.choice(k)
            s, b = m.choice(k)
            self.assertEqual(n, s)
            if n <= 4 or a is None:
                self.assertIs(a, b)
            elif id(a) not in seen:
                seen.add(id(a))
                self.assertFalse(b.flags.writeable)
                self.assertEqual(p.first(a, old.full()), p.first(b, m.full()))
                dep, rounded = p.first(b, m.full())
                np.testing.assert_array_equal(b[: dep // 10], m.full()[: dep // 10])
                if n == 6:
                    self.assertEqual(
                        p.digest(b),
                        "d937d3a899e166487420ff23a882e979a7380827e447f8dc66d17bf73f763290",
                    )
                else:
                    np.testing.assert_array_equal(
                        b[rounded // 10 :], a[rounded // 10 :]
                    )
        self.assertEqual(len(seen), 5)
        for bad in (-1, None, True, 10.0, 1400):
            with self.assertRaises(ValueError):
                m.choice(bad)

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "opt in to physical replay"
    )
    def test_nominal_and_low_drive_witnesses(self):
        from tools import stream_trial as t
        from sim import stride_stream as stream, stride_trim as old, stride_focus as m
        import numpy as np

        zero = np.zeros((1400, 3))
        for groups, i, cause in [
            (["confirm", "stress"], 161, "saturation"),
            (["frames", "timing", "bench", "blind", "past"], 320, "twist"),
        ]:
            j = t.select(groups, None, mixed_drive=True)[i]
            for w, errors in ((old.full(), [cause]), (m.full(), [])):
                e = t.engine.rollout(
                    j.run,
                    t.score.Fixed(w),
                    zero,
                    zero,
                    j.variant,
                    arrivals=stream.delivery(j),
                )
                self.assertEqual(t.score.motion(e, 12)["duration_reasons"], errors)
                self.assertGreaterEqual(min(e.audit["landing_exact_mm"]), 20)
                self.assertLessEqual(e.audit["slip_exact_mm"], 2)

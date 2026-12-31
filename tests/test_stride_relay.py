"""Causal timing checks for the independent twelve-step receiver experiment."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class Relay(unittest.TestCase):
    def test_first_packet_clock_and_residual_have_distinct_deadlines(self):
        from sim import stride_relay as r
        import numpy as np

        d = np.array([5, 6, 3, 4, 7, 4])
        t = 10 * np.arange(len(d))
        for kind, answer in [
            ("anchored", t + 5),
            ("common4", t + 4),
            ("residual1", t + [5, 6, 4, 4, 6, 4]),
        ]:
            x, m = r.timeline(t + d, kind)
            np.testing.assert_array_equal(x, answer)
            self.assertEqual(m["lead_ms"], 10)
            self.assertEqual(m["slots"], len(t))
            self.assertGreater(m["min_wait_ms"], 0)
            self.assertLessEqual(m["peak_pending"], 3)
            self.assertEqual(m["first_send_ms"], -10)
            np.testing.assert_array_equal(x[:3], r.timeline((t + d)[:3], kind)[0])
        q, m = r.timeline(t + d, "direct")
        np.testing.assert_array_equal(q, t + d)
        self.assertEqual(m["lead_ms"], 0)
        self.assertEqual(m["min_wait_ms"], 0)

    def test_no_future_headers_deadlines_or_bad_sequence(self):
        from sim import stride_relay as r
        import numpy as np

        for bad in (
            [],
            [0.0, 10.0],
            [-1, 5],
            [0, 9],
            [18, 35],
            [10, 10],
            [0, 20],
            [1, 22],
            [True],
            [[1]],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                r.timeline(np.array(bad), "anchored")
        for bad in ("unknown", 1, None):
            with self.assertRaises(ValueError):
                r.timeline(np.array([0]), bad)
        for call in ((1, 0), (0.0, -9), (0, 1), (-1, -10), (0, -11), (True, 0)):
            rx = r.Receiver("anchored")
            with self.assertRaises(ValueError):
                rx.receive(*call)
            with self.assertRaises(ValueError):
                rx.receive(0, -9)
        a = r.Receiver("common4")
        self.assertEqual(a.receive(0, 0), 4)
        self.assertEqual(a.receive(1, 1), 14)
        with self.assertRaises(ValueError):
            a.receive(2, 1)

    def test_commitment_does_not_see_a_future_observation(self):
        from sim import stride_relay as r, stride_stream as s
        import numpy as np

        class Policy:
            def __init__(self, changed):
                self.walk = self.selected = np.zeros((1400, 10))
                self.changed = changed
                self.g = []

            def ingest(self, i, gyro, ready):
                self.g.append(i)

            def decide(self, k):
                if k == 2:
                    self.selected = self.walk.copy()
                    self.selected[self.changed :, 3] = 0.01
                return self.selected[k]

            def finish(self):
                pass

            def status(self):
                return {}

        # With a 7 ms observation path, tick zero cannot see sample zero.
        p = Policy(4)
        q = r.Committed(p, s.Channel(5, 2))
        x = np.zeros(3)
        v = []
        for k in range(6):
            v.append(q.tick(k, x, None)[3])
            if k == 0:
                self.assertEqual(p.g, [])
            self.assertTrue(all(i * 5 + 7 <= k * 10 for i in p.g))
            q.observe_half(k, x)
        self.assertEqual(v, [0, 0, 0, 0, 0.01, 0.01])
        # A request that tries to rewrite a sent or already prepared packet fails.
        for k in (2, 3):
            q = r.Committed(Policy(k), s.Channel())
            with self.assertRaises(ValueError):
                for i in range(5):
                    q.tick(i, x, None)
                    q.observe_half(i, x)

    def test_waveforms_and_timing_provenance(self):
        from sim import stride_relay as r, stride_stream as s
        import numpy as np

        for name in ("frames", "rails", "confirm", "stress", "timing"):
            for j in list(s.select(name))[::6]:
                raw = s.delivery(j)
                for kind in r.KINDS:
                    x, z = r.timeline(raw, kind)
                    self.assertEqual(len(x), 1400)
                    self.assertTrue((np.diff(x) > 0).all())
                    self.assertGreaterEqual((x - np.arange(1400) * 10).min(), 0)
                    if kind != "direct":
                        self.assertGreater(min(x - raw + 10), 0)
                    if kind == "anchored":
                        np.testing.assert_array_equal(x, raw[0] + 10 * np.arange(1400))
                    if kind == "common4":
                        np.testing.assert_array_equal(x, 4 + 10 * np.arange(1400))
                    self.assertEqual(z["released_sha"], r.digest(x))

    def test_invalid_incoming_order_cannot_be_rounded_away(self):
        from sim import stride_relay as r
        import numpy as np

        for k in r.KINDS:
            with self.assertRaises(ValueError):
                r.timeline(np.arange(1400) * 10 + 30, k)

    def test_protocol_model_matches_closed_form_on_nonperiodic_inputs(self):
        import numpy as np
        from sim import stride_relay as r

        slots = np.arange(1400, dtype=np.int64) * 10
        lag = np.random.default_rng(77165).integers(1, 10, 1400)
        raw = slots + lag
        for first in range(11):
            raw[0] = first
            for kind, due in (
                ("direct", raw),
                ("anchored", slots + first),
                ("common4", slots + 4),
                ("residual1", slots + np.clip(raw - slots, first - 1, first + 1)),
            ):
                calculated, proof = r.timeline(raw, kind)
                np.testing.assert_array_equal(calculated, due)
                actual = raw - (0 if kind == "direct" else 10)
                self.assertEqual(proof["min_wait_ms"], int((due - actual).min()))
                self.assertEqual(proof["max_wait_ms"], int((due - actual).max()))
                self.assertEqual(
                    proof["peak_pending"],
                    int(
                        (
                            np.arange(1, 1401)
                            - np.searchsorted(due, actual, side="right")
                        ).max()
                    ),
                )
        with self.assertRaises(ValueError):
            r.timeline(np.array([0, 20]), "anchored")

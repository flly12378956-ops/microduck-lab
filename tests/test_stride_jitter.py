"""Offline command jitter, separate from the sensor arrival clock."""
import os
import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(dep) for dep in ("mujoco", "numpy")), "install lab dependencies"
)
class CommandClock(unittest.TestCase):
    def setUp(self):
        from tools import stride_jitter

        self.j = stride_jitter

    def test_decision_uses_only_the_received_packet(self):
        for floor in self.j.FLOORS:
            left, right = self.j.Receiver(floor), self.j.Receiver(floor)
            for k, delay in enumerate((2, 6, 4, 3)):
                now = 10 * k + delay
                expected = max(now, 10 * k + floor)
                self.assertEqual(left.put(k, 10 * k, now), expected)
                self.assertEqual(right.put(k, 10 * k, now), expected)
            self.assertEqual(left.put(4, 40, 42), max(42, 40 + floor))
            self.assertEqual(right.put(4, 40, 46), 46)
            with self.assertRaises(ValueError):
                left.finish()

    def test_no_reordering_interpolation_or_truncation(self):
        for packet in (
            (1, 10, 14), (0, -1, 4), (0, 1, 4), (0, 0, -1), (0, 0, 7),
            (0, 0, 3.0), (0, 0, True), (False, 0, 4), (0, 0, float("nan")),
        ):
            with self.assertRaises(ValueError):
                self.j.Receiver(6).put(*packet)
        for floor in (2, True, 4.0, 7):
            with self.assertRaises(ValueError):
                self.j.Receiver(floor)
        receiver = self.j.Receiver(5)
        receiver.put(0, 0, 2)
        for packet in ((0, 0, 4), (2, 20, 21), (1, 10, 9)):
            with self.assertRaises(ValueError):
                receiver.put(*packet)

    def test_bounded_paired_timestamps(self):
        import numpy as np

        j = self.j
        for kind in j.KINDS:
            for amp in (1, 2):
                for seed in j.SEEDS:
                    t = j.arrivals(kind, amp, seed)
                    offsets = t - j.TICKS - 4
                    self.assertEqual((offsets.min(), offsets.max()), (-amp, amp))
                    if kind != "random":
                        self.assertEqual(offsets.sum(), 0)
                    if kind == "burst":
                        self.assertEqual(np.count_nonzero(offsets), 14 * 6)
                    for floor in j.FLOORS:
                        a = j.schedule(kind, amp, seed, floor)
                        np.testing.assert_array_equal(a, np.maximum(t, j.TICKS + floor))
                        self.assertTrue((np.diff(a) > 0).all())
                    np.testing.assert_array_equal(a, j.TICKS + 6)

    def test_frozen_experiment_includes_references_and_all_pairs(self):
        j = self.j
        matrix, work = j.design()
        self.assertEqual((len(matrix), len(work)), (1800, 1128))
        self.assertEqual(len({x["id"] for x in matrix}), len(matrix))
        self.assertEqual(
            j.key(matrix),
            "cfe495a471c15d90bf6aa47b6c56f13690b5c3dfaa53e972e647edcdaef201d5",
        )
        self.assertEqual({r["physical"] for r in matrix}, set(work))

    def test_six_step_request_keeps_its_original_fork(self):
        import numpy as np

        j = self.j
        policy = j.Prescribed(6)
        dec = j.dispatch.Queue(policy, j.jobs()[49].channel)
        data = np.zeros(3)
        commands = []
        for k in range(1400):
            commands.append(dec.tick(k, data, None))
            dec.observe_half(k, data)
            if k < 540:
                self.assertFalse(dec.status()["switched"])
        dec.finish()
        state = dec.status()
        self.assertEqual(state["trigger_ms"], 5400)
        self.assertEqual((state["fork_ms"], state["tick_fork_ms"]), (6260, 6300))
        self.assertEqual(state["generated_samples"], 2800)
        self.assertEqual(state["issued"], 1400)
        self.assertEqual(j.plans.digest(np.asarray(commands)), j.FIXED[6])
        self.assertFalse(state["protected"])

    def test_twist_time_distinguishes_raw_and_joined_only(self):
        def metrics(raw, angle):
            return dict(
                first_over_ms=raw,
                filled=dict(intervals=[dict(twist_deg=angle, max_yaw_ms=6001)]),
            )

        self.assertEqual(self.j.twist_time(metrics(5418, 0.55)), ("raw", 5418))
        self.assertEqual(self.j.twist_time(metrics(None, 0.55)), ("joined_peak", 6001))
        self.assertEqual(self.j.twist_time(metrics(None, 0.4)), ("unknown", None))


    def test_pair_counts_keep_new_failures(self):
        j = self.j
        matrix, _ = j.design()
        items = [
            r for r in matrix
            if r["n"] == 12 and r["kind"] == "random" and r["amp"] == 2
            and r["floor"] in (0, 4) and r["terrain"] == "strip"
            and r["seed"] in j.SEEDS[:2]
        ]
        data = {}
        for r in items:
            failed = (r["seed"] == j.SEEDS[0]) == (r["floor"] == 0)
            errors = ["slip"] if failed else []
            data[r["physical"]] = dict(errors=errors, summary=dict(errors=errors))
        report = j.summarize(items, data)
        c = report["pairs"]["12 steps, +/-2 ms, floor 4 ms"]
        self.assertEqual((c["pairs"], c["failed"], c["recovered"], c["lost"]), (2, 1, 1, 1))
        self.assertFalse(report["authorizes_motion"])

    @unittest.skipUnless(os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "Linux and cc")
    def test_native_reference_and_bad_log(self):
        from copy import deepcopy

        j = self.j
        matrix, _ = j.design()
        item = next(
            r for r in matrix if r["n"] == 12 and r["kind"] == "standard"
            and r["terrain"] == "strip" and r["amp"] == 2 and r["floor"] == 0
        )
        row = j.simulate(item)
        j.check(item, row)
        old = j.evaluator.process(j.jobs()[54], policy="s43_open", bank=None, augment=None)
        self.assertEqual(row["summary"], old["summary"])
        for name, value in row["metrics"].items():
            if name != "switch":  # Extra gyro FIFO diagnostics for a prescribed path.
                self.assertEqual(value, old["metrics"][name])
        for field, value in (
            ("errors", ["saturation"]), ("commands_sha", ""), ("authorizes_motion", True),
        ):
            with self.assertRaises(ValueError):
                j.check(item, dict(row, **{field: value}))
        for field, value in (
            ("consumed_samples", 0), ("max_sample_age_ms", -1), ("protected", True),
        ):
            bad = deepcopy(row)
            bad["metrics"]["switch"][field] = value
            with self.assertRaises(ValueError):
                j.check(item, bad)

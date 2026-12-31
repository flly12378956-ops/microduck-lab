"""No file attachments, external devices or captured clocks are needed for tests."""
import os
from importlib.util import find_spec
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

if not all(find_spec(x) for x in ("mujoco", "numpy")):
    raise unittest.SkipTest("install the optional simulation dependencies")

import numpy as np
from tools import release_replay as r
from tools import release_clock as host


class Delivery(unittest.TestCase):
    def test_frozen_residual_and_ideal(self):
        self.assertEqual(
            r.j.key([r.j.digest(r.link(k)) for k in r.SEEDS]),
            "935db0bbd2a3382225fb22f71dffd00b8f9b4ecdadd599b864aee2444948060c",
        )
        for key in r.SEEDS:
            delay = r.link(key)
            self.assertEqual(set(delay.tolist()), {2, 3, 4})
        for bad in (True, 4.0, 1, 5, -1):
            with self.assertRaises(ValueError):
                r.link(bad)

    def test_ceil_only_after_link_and_absolute_epoch(self):
        tx = r.GRID.copy()
        tx[1:5] += [1, 499999, 500000, 500001]
        ticks = r.arrival(tx, r.link(3))
        np.testing.assert_array_equal(ticks[:5], [6, 27, 47, 67, 88])
        order = r.indices(ticks)
        self.assertEqual((order[5], order[6], order[26], order[27]), (0, 1, 1, 2))
        self.assertEqual(order.dtype, np.int32)
        self.assertTrue((order <= np.arange(28000) // 20 + 1).all())
        self.assertFalse(r.GRID.flags.writeable)

    def test_skips_hold_last_delivered_even_after_origin(self):
        tx = r.GRID.copy()
        tx[[0, 196, 197]] = -1
        wire = r.link(r.SEEDS[0])
        at = r.arrival(tx, wire)
        self.assertEqual(at[0], -1)
        self.assertEqual(at[198], 3960 + 2 * wire[198])
        order = r.indices(at)
        self.assertTrue((order[:at[1]] == 0).all())
        self.assertTrue((order[at[195]:at[198]] == 196).all())
        self.assertEqual(order[at[198]], 199)
        self.assertTrue((r.indices(np.full(1400, -1, dtype=int)) == 0).all())

    def test_no_rounding_forgery_or_time_travel(self):
        for tx in (r.GRID.astype(float), r.GRID[1:], r.GRID - 2, r.GRID + 10_000_000):
            with self.assertRaises(ValueError):
                r.arrival(tx, r.link(2))
        tx = r.GRID.copy()
        tx[0] = 9999999
        wire = r.link(2).copy()
        wire[0] = 4
        with self.assertRaises(ValueError):
            r.arrival(tx, wire)
        with self.assertRaises(ValueError):
            r.indices(np.arange(1400, dtype=int))
        with self.assertRaises(ValueError):
            r.indices(np.full(1400, -2, dtype=int))

    def test_convert_rows_without_inventing_missed_releases(self):
        base = 2**54 + 77
        rows = []
        for k in range(1400):
            if k == 197:
                continue
            t = base + k * host.PERIOD
            if k == 196:
                rows.append(host.row_for("gate2", k, t, t + 14_000_000, None, t + 14_000_000))
            else:
                rows.append(host.row_for("gate2", k, t, t, t + 1, t + 2_000_001))
        values = r.arms("gate2", rows)
        self.assertEqual(values["ideal"][196], r.GRID[196] + 2_000_000)
        for arm in ("gap", "planned", "observed"):
            self.assertEqual(np.flatnonzero(values[arm] == -1).tolist(), [196, 197])
        self.assertEqual(values["observed"][198], r.GRID[198] + 2_000_001)
        self.assertEqual(values["planned"][198], r.GRID[198] + 2_000_000)
        self.assertTrue(np.array_equal(values["planned"], values["gap"]))

    def test_route_fork_before_and_after_packet_loss(self):
        short, long = r.table(6), r.table(12)
        self.assertEqual(r.j.plans.first(short, long), (6260, 6260))
        self.assertEqual(r.j.plans.first(*[r.j.routes.plan("s43", n) for n in (6, 12)]),
                         (6260, 6300))
        p = r.Player(6)
        for k in range(630):
            p.seen = 2 * k
            observed = p.decide(k)
            self.assertEqual(p.sw is not None, k >= 540)
            np.testing.assert_array_equal(observed, short[k] if k >= 540 else long[k])
        at = r.arrival(r.GRID, r.link(3))
        self.assertEqual(r.transition(6, at, 28000)["first_tick_ms"], 6263)
        at[625:627] = -1
        self.assertEqual(r.transition(6, at, 28000)["first_tick_ms"], 6273)
        at[627] = -1
        self.assertEqual(r.transition(6, at, 28000)["first_tick_ms"], 6283)
        self.assertTrue(r.transition(6, at, 28000)["missed_fork"])
        self.assertIsNone(r.transition(12, at, 28000)["first_tick_ms"])
        self.assertTrue(r.transition(6, at, 12560)["missed_fork"])

    def test_counterfactual_does_not_need_private_records(self):
        matrix, times = r.design("scan", None)
        self.assertEqual(len(matrix), 1 + len(r.DROPS))
        self.assertEqual(len(times), len(matrix))
        self.assertEqual(len(r.tasks(times)), len(times) * 6)
        self.assertIsNone(matrix[0]["source"])
        self.assertEqual(matrix[0]["arm"], "ideal")
        for row, start in zip(matrix[1:], r.DROPS, strict=True):
            self.assertEqual(row["missing"], [start, start + 1])
            self.assertEqual(row["ideal"], matrix[0]["sha"])
        for group, records in [("fixed", None), ("independent", []),
                               ("scan", ["x"]), ("old", [])]:
            with self.assertRaises(ValueError):
                r.design(group, records)

    def test_read_three_synthetic_rounds_without_real_clock(self):
        with TemporaryDirectory() as root:
            paths = []
            for number in (1, 2, 3):
                path = Path(root) / str(number)
                path.mkdir()
                paths.append(path)
                traces = {}
                for i, mode in enumerate(host.order(number)):
                    base = 2**54 + (number * 3 + i) * 15_000_000_000
                    rows = []
                    for slot in range(1400):
                        due = base + slot * host.PERIOD
                        if mode == "gate2" and number == 1 and slot in (196, 197):
                            if slot == 196:
                                wake = due + 14_000_000
                                rows.append(host.row_for(mode, slot, due, wake, None, wake))
                            continue
                        mark = due + host.FLOOR[mode] + 1
                        rows.append(host.row_for(mode, slot, due, due, due, mark))
                    traces[mode] = rows
                    (path / (mode + ".csv")).write_bytes(host.csv_bytes(rows))
                summary = host.summarize(number, 1, [3, 12, 3], traces)
                (path / "summary.json").write_bytes(host.encode(summary))
            matrix, _ = r.design("fixed", paths)
            self.assertEqual(len(matrix), 108)
            row = next(x for x in matrix if x["arm"] == "observed" and x["missing"])
            self.assertEqual(row["missing"], [196, 197])
            self.assertEqual(row["source"]["expired"], [196])
            self.assertEqual(row["source"]["skipped"], 1)
            self.assertIn("sequence_gap", row["source"]["phase"])
            self.assertEqual(row["source"]["first_fault"]["slot"], 198)
            (paths[0] / "gate2.csv").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                r.design("fixed", paths)

    def test_source_status_survives_deduplication(self):
        matrix, times = r.design("scan", None)
        sample = matrix[0]
        duplicate = dict(sample, source={"round": "RECHECK", "phase": ["expired_wake"]})
        row = dict(timing_sha=sample["sha"], physical=[], delivery=[])
        a, b = r.labels([sample, duplicate], row)
        self.assertEqual(a["status"], "SIMULATION_ONLY")
        self.assertEqual(b["time_status"], "RECHECK")
        self.assertEqual(b["status"], "RECHECK")
        self.assertEqual(a["index"], 0)
        self.assertEqual(b["index"], 1)

    def test_status_does_not_pass_a_bad_source(self):
        source = {"round": "RECHECK", "phase": ["expired_wake", "skipped_slots"]}
        flags = r.status(source, [], [])
        self.assertEqual(flags, "RECHECK")
        self.assertEqual(r.status(None, ["missing"], []), "RECHECK")
        self.assertEqual(r.status(None, [], ["twist"]), "RECHECK")
        self.assertEqual(r.status(None, [], []), "SIMULATION_ONLY")


@unittest.skipUnless(os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "Linux and cc")
class Native(unittest.TestCase):
    def test_nominal_and_old_engine_identical(self):
        for n in (6, 12):
            tx = r.GRID + 1_000_000
            residual = r.link(r.SEEDS[0])
            at = r.arrival(tx, residual)
            job = r.j.jobs()[51]
            sig = r.j.stream.signals(job)
            q = r.j.dispatch.Queue(r.Player(n), sig.channel)
            a = r.integrate(job, q, sig, at)
            b = r.j.engine.rollout(
                job.run, r.j.dispatch.Queue(r.Player(n), sig.channel),
                sig.even, sig.odd, job.variant, arrivals=tx // 1_000_000 + residual,
            )
            np.testing.assert_array_equal(a.sim.qpos, b.sim.qpos)
            np.testing.assert_array_equal(a.sim.loads, b.sim.loads)
            self.assertEqual(a.audit["filled"], b.audit["filled"])

    def test_lost_pair_has_the_physics_of_holding_195(self):
        at = r.arrival(r.GRID, r.link(3))
        at[196:198] = -1
        job = r.j.jobs()[49]
        sig = r.j.stream.signals(job)
        a = r.integrate(job, r.j.dispatch.Queue(r.Player(12), sig.channel), sig, at)
        # Independent dense numerical reference for this test alone.
        policy = r.Player(12)
        policy.walk = policy.walk.copy()
        policy.walk[196:198] = policy.walk[195]
        b = r.j.engine.rollout(
            job.run, r.j.dispatch.Queue(policy, sig.channel),
            sig.even, sig.odd, job.variant, arrivals=r.GRID // host.MS + 3,
        )
        np.testing.assert_array_equal(a.sim.qpos, b.sim.qpos)
        np.testing.assert_array_equal(a.sim.loads, b.sim.loads)
        self.assertFalse(np.array_equal(a.sim.controls, b.sim.controls))

    def test_missing_fork_never_passes_timing(self):
        tx = r.GRID.copy()
        tx[626:628] = -1
        at = r.arrival(tx, r.link(3))
        row = r.simulate((6, "level", at))
        self.assertIn("missing", row["delivery"])
        self.assertIn("missed_fork", row["delivery"])
        self.assertEqual(row["first_tick_ms"], 6283)
        self.assertFalse(row["authorizes_motion"])
        row["metrics"]["switch"]["consumed_samples"] = 0
        with self.assertRaises(ValueError):
            r.evaluate((6, "level", at), row["metrics"])


if __name__ == "__main__":
    unittest.main()

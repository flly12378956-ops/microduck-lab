"""No device bindings. Check host-only recipe and paired S43 references."""

import os
import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(dep) for dep in ("numpy", "mujoco")), "install lab dependencies"
)
class HostTargets(unittest.TestCase):
    def setUp(self):
        from tools import stride_host

        self.h = stride_host

    def test_no_new_arrivals_overlap_development(self):
        import numpy as np

        h = self.h
        self.assertFalse(set(h.SEEDS) & set(h.clock.SEEDS))
        self.assertEqual(len(h.cases("validation")), 56)
        hashes = set()
        for c in h.cases("validation"):
            t = h.times(*c)
            self.assertEqual((len(t), t.dtype), (1400, np.int64))
            self.assertTrue((np.diff(t) > 0).all())
            self.assertEqual(np.max(abs(t - h.clock.TICKS - 4)), c[1])
            hashes.add(h.clock.digest(t))
        self.assertEqual(len(hashes), 56)
        known = h.cases("development") + h.cases("controls")
        self.assertTrue(hashes.isdisjoint(h.clock.digest(h.times(*c)) for c in known))
        self.assertEqual(
            h.manifest("validation", False)["input_sha"],
            "f81596caa4018ea039f16381b5fc9b78e6e5c1a841a97420c6b195bf845a144b",
        )
        with self.assertRaises(ValueError):
            h.times("random", 3, h.SEEDS[0])
        with self.assertRaises(ValueError):
            h.times("random", 2, -1)

    def test_initial_pose_integer_edits_and_fork(self):
        import numpy as np

        h = self.h
        for profile in h.PROFILES:
            full = h.table(profile, 12)
            short = h.table(profile, 6)
            self.assertEqual(h.plans.first(short, full), (6260, 6300))
            for n, w in ((6, short), (12, full)):
                normal = h.table("s43", n)
                np.testing.assert_array_equal(normal[:2], w[:2])
                d = (w[2:] - normal[2:]) / h.plant.TICK
                np.testing.assert_allclose(d, np.rint(d), rtol=0, atol=1e-10)
                self.assertLessEqual(np.max(abs(d)), 3.0000001)
                self.assertFalse(w.flags.writeable)
                self.assertEqual(h.plans.digest(w), h.DIGEST[profile][n])
        for name, n in (("raw", 12), ("host", 0), ("s43", 6.0), ("m17b", 8)):
            with self.assertRaises(ValueError):
                h.table(name, n)

    def test_observations_never_select_the_reference(self):
        import numpy as np

        h = self.h
        for n in (6, 12):
            policy = h.Player("host", n)
            link = h.clock.dispatch.Queue(policy, h.clock.jobs()[49].channel)
            commands = []
            for k in range(1400):
                # A large changing sensor signal cannot switch a prescribed action.
                sample = np.array([k, -k, 25.0])
                commands.append(link.tick(k, sample, None))
                link.observe_half(k, -sample)
                self.assertEqual(link.status()["switched"], n == 6 and k >= 540)
            link.finish()
            np.testing.assert_array_equal(commands, h.table("host", n))
            self.assertFalse(link.status()["protected"])

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "Linux and cc"
    )
    def test_native_same_unbuffered_reference(self):
        h = self.h
        for n in (6, 12):
            c = ("random", 2, h.clock.SEEDS[0])
            row = h.simulate(("s43", n, c, "strip"))
            old = h.clock.simulate(
                next(
                    x
                    for x in h.clock.design()[0]
                    if (x["kind"], x["amp"], x["seed"]) == c
                    and x["floor"] == 0
                    and x["terrain"] == "strip"
                    and x["n"] == n
                )
            )
            self.assertEqual(row["errors"], old["summary"]["errors"])
            for name, value in row["metrics"].items():
                self.assertEqual(value, old["metrics"][name], name)
            self.assertFalse(row["authorizes_motion"])
            self.assertFalse(row["hardware_output"])
            row["metrics"]["switch"]["consumed_samples"] = 0
            with self.assertRaises(ValueError):
                h.evaluate(("s43", n, c, "strip"), row["metrics"])

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "Linux and cc"
    )
    def test_quantized_request_applies_on_actual_receipt(self):
        h = self.h
        c = ("standard", 2, 0)
        row = h.simulate(("host", 6, c, "strip"), True)
        at = int(h.times(*c)[630])
        self.assertEqual(row["first_changed_goal_ms"], 6300)
        self.assertEqual(row["first_float_applied_ms"], at)
        self.assertEqual(row["first_applied_ms"], at)
        self.assertEqual(row["timing"], [])
        self.assertFalse(row["authorizes_motion"])

    def test_paired_report_separates_new_and_removed_failures(self):
        h = self.h
        rows = []
        for i, c in enumerate(h.cases("validation")[:2]):
            for p in h.PROFILES:
                error = (p == "s43" and i == 0) or (p == "host" and i == 1)
                rows.append(
                    dict(
                        item=[p, 12, list(c), "strip"], errors=["slip"] if error else []
                    )
                )
        report = h.summarize(rows)
        stats = next(iter(report["errors_per_profile"].values()))
        self.assertEqual((stats["pairs"], stats["recovered"], stats["lost"]), (2, 1, 1))
        self.assertFalse(report["authorizes_motion"])
        with self.assertRaises(ValueError):
            h.summarize(rows + rows[:1])
        with self.assertRaises(ValueError):
            h.summarize(rows[:-1])

    def test_quantized_parse_preserves_initial_pose(self):
        import numpy as np

        h = self.h
        for profile in h.PROFILES:
            short = h.table(profile, 6, True)
            full = h.table(profile, 12, True)
            self.assertEqual(h.plans.first(short, full), (6300, 6300))
            for n, w in ((12, full), (6, short)):
                reference = h.table(profile, n)
                np.testing.assert_array_equal(w[:2], reference[:2])
                q = np.rint(reference[2:] / h.plant.TICK)
                np.testing.assert_array_equal(w[2:], q * h.plant.TICK)
        with self.assertRaises(ValueError):
            h.table("host", 6, 1)

    def test_manifest_key_order_survives_json_roundtrip(self):
        import json

        h = self.h
        for quantized in (False, True):
            manifest = h.protocol.pack(h.manifest("validation", quantized))
            self.assertEqual(h.protocol.pack(json.loads(manifest)), manifest)

    def test_host_replays_the_shared_margin_route(self):
        from unittest.mock import patch

        h = self.h
        h.table.cache_clear()
        with patch.object(h.routes, "plan", wraps=h.routes.plan) as track:
            for count in (6, 12):
                h.table("m17b", count)
                track.assert_any_call("m17b", count)

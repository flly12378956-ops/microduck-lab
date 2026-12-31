"""M17B offline routes, received-sample causality and mixed-drive identity."""

from dataclasses import replace
from importlib.util import find_spec
import inspect
import unittest

SHA = {
    2: "8c5eaa27439f746f24ffe41a64c1e723ed94d4c735e5a23e222a53087c35e0a1",
    3: "b0ac2593073e72b4b3a89f764aa9774b1bb98c5abac5b3d5ea58d3752a4b77b1",
    6: "d1b2dce9ba8e38041cd1c3c35ecaeffffa0cafc6e215ec1cc3a2422d17854fb7",
    8: "f350858108e5377935407ccf2f7e836167f4fc12cc7cfc0534a6a5e85429a03d",
    10: "677a021df27a4280278fa7c7f9076574d80234757dccf27194a94c4e7a0c245c",
    11: "55670372dd475a65b89c6ac91a708ce70459f14943bd9cc02e517e1a1215164c",
    12: "61d72681daea363d68c017643168b0b7ace1f1018d046e14ee042ccc00de2ff6",
}


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class Margin(unittest.TestCase):
    def test_frozen_routes_and_shared_prefix(self):
        from sim import stride_routes as r

        walk = r.plan("m17b", 12)
        old = r.plan("s41", 12)
        self.assertEqual(
            r.plans.digest(old),
            "df5923c1b8a1246be0e3251126d130b6fb3d8eeda4ec3f2f2a0e313a200d2962",
        )
        for n, stamp in SHA.items():
            route = r.plan("m17b", n)
            self.assertFalse(route.flags.writeable)
            self.assertEqual(r.plans.digest(route), stamp)
            self.assertEqual(r.plans.first(route, r.plan("s41", n))[0], 4180)
        for k, n in r.DEADLINES:
            planned, chosen = r.choose("m17b", k)
            self.assertEqual(planned, n)
            first, sent = r.plans.first(chosen, walk)
            self.assertEqual(first, (k + 2) * 10)
            self.assertGreaterEqual(sent, first)
            self.assertFalse(chosen.flags.writeable)
        self.assertEqual(r.choose("m17b", 1044), (12, None))

    def test_mixed_drive_only_changes_the_simulated_plant(self):
        import numpy as np
        from sim import stride_stream as stream
        from sim.drive_margin import DriveMargin
        from tools import stream_trial as trial

        plain = trial.select(["frames"], 1)
        both = trial.select(["frames"], 1, mixed_drive=True)
        self.assertEqual(len(both), 2 * len(plain))
        self.assertEqual(len({stream.identity(j) for j in both}), 6)
        for i, normal in enumerate(plain):
            pair = both[2 * i : 2 * i + 2]
            self.assertEqual(pair[i % 2], normal)
            low = pair[1 - i % 2]
            self.assertEqual(low.run.drive, DriveMargin(torque_scale=0.90))
            self.assertEqual(replace(low, run=normal.run), normal)
            self.assertEqual(replace(low.run, drive=DriveMargin()), normal.run)
            a, b = stream.signals(normal), stream.signals(low)
            self.assertEqual(a.stats, b.stats)
            self.assertEqual(a.channel, b.channel)
            np.testing.assert_array_equal(a.even, b.even)
            np.testing.assert_array_equal(a.odd, b.odd)
            np.testing.assert_array_equal(stream.delivery(normal), stream.delivery(low))
        with self.assertRaises(ValueError):
            trial.select(["frames"], 1, mixed_drive=1)

    def test_manifest_routes_and_calibrations_are_separate(self):
        from tools import stream_trial as trial

        old = trial.manifest("s43", ["frames"], 1, 1)
        self.assertNotIn("mixed_drive", old)
        self.assertNotIn("sim/stride_margin.py", old["sources"])
        for policy in ("m17b", "m17b_open"):
            m = trial.manifest(policy, ["frames"], 1, 1, mixed_drive=True)
            self.assertEqual(m["expected"], 6)
            self.assertTrue(m["mixed_drive"])
            self.assertFalse(m["hardware_output"] or m["authorizes_motion"])
            self.assertIn("sim/stride_margin.py", m["sources"])
            self.assertEqual(m["reference"], SHA[12])
            self.assertEqual(m["primary"] is None, policy.endswith("_open"))
            self.assertEqual(m["secondary"] is None, policy.endswith("_open"))
            self.assertNotEqual(m["primary"], old["primary"])
            self.assertNotEqual(m["secondary"], old["secondary"])

    def test_queued_streak_can_only_act_after_arrival(self):
        import numpy as np
        from sim import stride_assist as assist, stride_controller as ctrl
        from sim import stride_dispatch as dispatch, stride_local as local
        from sim import stride_margin as margin, stride_stream as stream
        from sim import stride_routes as routes

        self.assertEqual(
            tuple(inspect.signature(margin.M17B).parameters),
            ("fit", "stats", "second", "assessor", "prior", "forward", "prefix"),
        )
        x = np.zeros((2, 2800, 3))
        lib = ctrl.library(x, window=3)
        p = margin.M17B(
            lib,
            stream.Stationary((0, 0, 0), 0.0, 0.0, 1),
            second=lib.fitted,
            assessor=assist.fit(x[:, : assist.N], np.zeros((2, 2))),
            prior=local.templates(x),
            forward=local.fit_forward(x[:, : local.FORWARD_N], np.zeros(2)),
        )
        link = dispatch.Queue(p, stream.Channel(receive_ms=5))
        result = []
        for k in range(1400):
            reading = (3, 0, 0) if 428 <= k <= 432 else (0, 0, 0)
            result.append(link.tick(k, reading, None))
            link.observe_half(k, (0, 0, 0))
            if k == 432:
                self.assertIsNone(link.status()["trigger_ms"])
            if k == 433:
                self.assertEqual(link.status()["trigger_ms"], 4330)
                self.assertEqual(link.status()["evidence_ms"], 4320)
        link.finish()
        sw = link.status()
        self.assertEqual(sw["reason"], "streak")
        self.assertEqual(sw["planned_steps"], 2)
        self.assertEqual(sw["fork_ms"], 4350)
        np.testing.assert_array_equal(result, routes.plan("m17b", 2))


if __name__ == "__main__":
    unittest.main()

"""Pixel capture time, range freshness and prefix integrity for a virtual encounter."""

from importlib.util import find_spec
import os
from types import SimpleNamespace
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "cv2", "mujoco")), "install lab dependencies"
)
class Encounters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from sim import stride_look as l, sightline as s

        cls.l, cls.s = l, s
        cls.pose = np.array([0, 0, 0.2, 1, 0, 0, 0] + [0.0] * 10)
        cls.q = np.tile(cls.pose, (1400, 1))

    def decision(self, name, **opts):
        return self.l.inspect(
            self.s.Scene(name, 70),
            self.s.Camera(opts.pop("portrait", False)),
            self.pose,
            self.q,
            **opts,
        )

    def test_no_sector_data_or_initial_blind_box_prevents_start(self):
        for name, reason in [("camera_only", "preflight"), ("low_box", "clearance")]:
            v = self.decision(name)
            self.assertFalse(v["start"])
            self.assertIsNone(v["request_ms"])
            self.assertEqual(v["veto"], reason)

    def test_sense_then_choose_with_one_way_delays(self):
        for delay in (1, 15, 39):
            v = self.decision("crossing", scan_delay=delay)
            self.assertTrue(v["start"])
            self.assertEqual(v["veto"], "clearance")
            self.assertEqual(v["request_ms"], 5300 + 10 * ((delay + 9) // 10))
            self.assertEqual(v["issued_frames"], v["received_frames"] + v["in_flight"])
            self.assertGreaterEqual(v["request_ms"], v["last_frame_ms"])
        for k in (True, -2, 0, 40, 1.0):
            with self.assertRaises(ValueError):
                self.decision("crossing", scan_delay=k)

    def test_no_future_pose_can_change_an_earlier_decision(self):
        import numpy as np

        a = self.decision("crossing")
        q = self.q.copy()
        q[535:] = np.nan
        b = self.l.inspect(
            self.s.Scene("crossing", 70), self.s.Camera(False), self.pose, q
        )
        self.assertEqual(a, b)

    def test_transport_releases_only_an_arrived_request(self):
        control = object.__new__(self.l.Interrupted)
        control.veto = False
        control.trigger = 100
        control.issued = 30
        control.receive_stop(30)
        self.assertIs(control.veto, False)
        with self.assertRaises(ValueError):
            control.receive_stop(31)

        class Spy:
            def __init__(self):
                self.requests = []

            def receive_stop(self, k):
                self.requests.append(k)

            def ingest(self, *packet):
                pass

            def decide(self, k):
                return tuple(self.requests)

        for stamp in (-10, 3, 14000, True, 10.0):
            with self.assertRaises(ValueError):
                self.l.DueRequest(Spy(), self.l.stride_stream.Channel(), stamp)
        spy = Spy()
        queue = self.l.DueRequest(spy, self.l.stride_stream.Channel(), 40)
        for k in range(8):
            self.assertEqual(queue.tick(k, (0, 0, 0), None), () if k < 4 else (4,))
            queue.observe_half(k, (0, 0, 0))
        self.assertEqual(vars(spy), {"requests": [4]})

    def test_inertial_missing_data_veto_and_no_future_access(self):
        import numpy as np

        c = self.s.Camera(True)
        ss = self.l.stride_stream
        gyro = np.zeros((120, 3))

        def replay(arr):
            return self.l.inspect(
                self.s.Scene("approach", 5),
                c,
                self.pose,
                self.q[:60],
                inertial=(arr, ss.Channel(4, 1, 1), (0, 0, 0)),
            )

        self.assertIsNone(replay(gyro)["veto"])
        gyro[20] = np.nan
        v = replay(gyro)
        self.assertEqual((v["veto"], v["request_ms"]), ("alignment", 190))
        self.assertEqual(replay(gyro[:20]), v)
        self.assertEqual(replay(gyro[:19])["request_ms"], 140)

    def test_causal_prefix_must_match_commands_poses_and_observations(self):
        import numpy as np

        def clone():
            return SimpleNamespace(
                sim=SimpleNamespace(
                    qpos=self.q.copy(),
                    gyro=np.zeros((1400, 3)),
                    controls=np.zeros((1400, 10)),
                ),
                sensor=SimpleNamespace(half=np.zeros((1400, 3))),
            )

        a, b = clone(), clone()
        b.sim.qpos[570, 1] = 0.01
        self.l.check_prefix(a, b, 5670)
        for key in ("controls", "qpos", "gyro", "half"):
            b = clone()
            field = b.sensor if key == "half" else b.sim
            getattr(field, key)[565, 0] = 0.01
            with self.assertRaises(ValueError):
                self.l.check_prefix(a, b, 5670)

    @unittest.skipUnless(
        os.getenv("MICRODUCK_NATIVE_PARITY") == "1", "opt in to synthetic stream replay"
    )
    def test_open_loop_pixels_and_failures(self):
        # At 20 Hz, losing the reading at 5300 leaves the preceding
        # exposure stale before the next one can arrive.
        self.assertEqual(
            self.decision("missed_scan", scan_period=50)["veto"], "scan_stale"
        )
        for portrait in (False, True):
            for name in ("approach", "follow", "missed_scan"):
                self.assertIsNone(self.decision(name, portrait=portrait)["veto"])
            for name, reason in [
                ("frozen_image", "frame_clock"),
                ("duplicate", "identity"),
                ("substitution", "identity"),
                ("halted_range", "scan_stale"),
                ("lost", "identity"),
                ("side_exit", "off_axis"),
                ("late", "clearance"),
            ]:
                if name == "late":
                    # The box at world X 550 mm only enters the clearance
                    # band after advancing. Use a separate moving test pose.
                    import numpy as np

                    q = self.q.copy()
                    q[:, 0] = np.linspace(0, 0.19, len(q))
                    v = self.l.inspect(
                        self.s.Scene(name, 70), self.s.Camera(portrait), self.pose, q
                    )
                else:
                    v = self.decision(name, portrait=portrait)
                self.assertEqual(v["veto"], reason, (name, v))
                self.assertGreaterEqual(v["request_ms"], 5300)
                if name == "late":
                    self.assertGreater(v["request_ms"], 10430)


if __name__ == "__main__":
    unittest.main()

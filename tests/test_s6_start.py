"""Startup order on a virtual IMU. No bus access or clock reconstruction."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from tools import field_trial
from test_duck import Sensor, Clock
from sim import timing_guard

duck = field_trial.duck


class Quiet(Clock):
    """Deterministic 50 us timer lateness, contrasting with the stall fixture."""

    def sleep(self, v):
        self.n += round(v * 10**9) + 50000
        self.j += 1


def collect(clock, immediate):
    args = ["--static", "--seconds", "35"]
    if immediate:
        args.append("--immediate-fifo")
    cfg = duck.options(args)
    dev = Sensor(clock)
    duck.identify(dev)
    raw = []
    meta = {}
    duck.collect(dev, cfg, raw, [], meta, clock, False)
    if dev.s != dev.initial or not meta["restored"]:
        raise AssertionError("restore")
    _, trace = duck.analyse(raw, "fifo", 35)
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "gyro.csv"
        file.write_bytes(trace)
        samples = list(timing_guard.read_imu(file))
    return meta, raw, samples


class Start(unittest.TestCase):
    def test_legacy_delay_vs_immediate_poll_without_erasing_packets(self):
        _, old, stale = collect(Clock(), False)
        m, new, early = collect(Clock(), True)
        self.assertEqual(m["fifo_start"], "immediate")
        self.assertEqual(new[0][1], old[0][1])
        self.assertEqual([t[8:] for t in new], [t[8:] for t in old[: len(new)]])
        self.assertEqual(len(new), len(early))
        self.assertGreaterEqual(len(new), 7000)
        self.assertLess(new[0][2], old[0][2])
        self.assertGreater(stale[0].receive_ns - stale[0].sample_ns, 8000000)
        self.assertLess(early[0].receive_ns - early[0].sample_ns, 8000000)
        # Injected 13.4 ms stalls must still be visible.
        report = timing_guard.replay(early)
        self.assertEqual(report["status"], "RECHECK")
        self.assertGreater(report["samples"], 0)
        self.assertFalse(report["authorizes_motion"])

    def test_regular_clock_with_simultaneous_wakes(self):
        m, raw, samples = collect(Quiet(), True)
        start = m["first_tick_deadline_ns"] - raw[0][1]
        clock = (
            timing_guard.Tick(k, start + k * 10000000 + 50000, 0, 50000)
            for k in range(3500)
        )
        r = timing_guard.replay(samples, clock)
        self.assertEqual(r["status"], "OBSERVED", r)
        self.assertEqual(r["ticks"], 3500)
        self.assertLessEqual(r["max_receive_delay_ms"], 8)
        self.assertFalse(r["authorizes_motion"])

    def test_explicit_option_accepts_no_other_mode(self):
        self.assertFalse(duck.options([]).immediate_fifo)
        self.assertTrue(duck.options(["--immediate-fifo"]).immediate_fifo)
        for arg in ("--list", "--probe", "--direct", "--clock-only"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                duck.options(["--immediate-fifo", arg])


if __name__ == "__main__":
    unittest.main()

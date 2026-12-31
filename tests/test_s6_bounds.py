"""Bounded S6 availability times, using only the virtual IMU and synthetic wakes."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import timing_guard as clock
from tools import field_trial
from test_duck import Clock, Sensor

duck = field_trial.duck
MS = clock.MS


class Quiet(Clock):
    def sleep(self, seconds):
        self.n += round(seconds * 1e9) + 50_000


class Paused(Sensor):
    extra = 0

    def read(self, reg, n=1):
        result = super().read(reg, n)
        if reg == duck.DATA and self.extra:
            self.clock.n += self.extra
            self.extra = 0
        return result


def capture(pause):
    cfg = duck.options(["--static", "--seconds", "35", "--immediate-fifo"])
    dev = Paused(Quiet())
    duck.identify(dev)
    raw, meta = [], {}
    sample = duck.sample

    def armed(*args, **kwargs):
        dev.extra = pause
        return sample(*args, **kwargs)

    with patch.object(duck, "sample", armed):
        duck.collect(dev, cfg, raw, [], meta, dev.clock, False)
    if not meta["restored"] or dev.initial != dev.s:
        raise AssertionError("virtual sensor restoration")
    stats, trace = duck.analyse(raw, "fifo", 35)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "imu.csv"
        path.write_bytes(trace)
        samples = list(clock.read_imu(path))
    origin = raw[0][1]
    seq = 1 + meta["discarded_bytes"] // 16
    if raw[0][9] != round(seq * 4687.5) & 65535:
        raise AssertionError("unexpected virtual first packet")
    generated = dev.start_power + seq * dev.period
    delay = raw[0][5] - generated
    start = meta["first_tick_deadline_ns"] - origin
    ticks = [
        clock.Tick(i, start + i * clock.PERIOD + 50_000, 0, 50_000) for i in range(3500)
    ]
    return samples, ticks, raw, origin, delay, stats["fifo_clock"]["clipped"]


def boundary(rx=8 * MS, wake=10 * MS):
    origin = 1_000_000_000
    samples, raw = [], []
    for i in range(600):
        t = 7 * MS + 5 * MS * i
        start = origin + t
        receive = t + MS if i else rx
        x = 0.01 * (-1) ** i
        samples.append(clock.Sample(i, t, receive, (x, -x, x)))
        prev = start - MS if i else origin
        raw.append(
            (
                i,
                prev,
                start,
                start,
                start,
                origin + receive,
                1,
                0,
                0x68,
                round(i * 4687.5) & 65535,
                10,
                0,
                0,
                8192,
                1,
                2,
                3,
            )
        )
    ticks = [clock.Tick(i, wake + i * clock.PERIOD) for i in range(300)]
    return samples, ticks, raw, origin


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab packages")
class Bounds(unittest.TestCase):
    def setUp(self):
        from tools import stream_field

        self.field = stream_field

    def test_estimate_alone_can_miss_a_late_first_packet(self):
        samples, ticks, raw, origin, delay, clipped = capture(4_800_000)
        self.assertEqual((len(samples), len(ticks), clipped), (7001, 3500, 0))
        self.assertEqual(delay, 8_043_000)
        self.assertEqual(samples[0].receive_ns, raw[0][5] - origin)
        initial = clock.replay(samples, ticks)
        self.assertEqual(initial["status"], "OBSERVED")
        self.assertAlmostEqual(initial["max_receive_delay_ms"], 7.686081, places=6)
        checked = self.field.audit_fifo(samples, ticks, raw, origin)
        self.assertEqual(checked["status"], "RECHECK")
        self.assertEqual(checked["fault"]["reason"], "receive_delay_uncertain")
        self.assertEqual(checked["fault"]["at_ns"], samples[0].receive_ns)
        self.assertEqual(
            checked["max_receive_delay_ms"], initial["max_receive_delay_ms"]
        )
        self.assertEqual(checked["max_receive_delay_upper_ms"], 11.167)
        self.assertFalse(checked["hardware_output"] or checked["authorizes_motion"])
        self.assertFalse(
            self.field.permitted(
                dict(
                    source="stationary_archives", timeline={"A": initial, "B": checked}
                ),
                False,
            )
        )

    def test_regular_clock_can_be_certified_with_the_same_budgets(self):
        samples, ticks, raw, origin, delay, _ = capture(0)
        report = self.field.audit_fifo(samples, ticks, raw, origin)
        self.assertEqual(report["status"], "OBSERVED")
        self.assertLess(delay, 8 * MS)
        self.assertLessEqual(report["max_receive_delay_upper_ms"], 8)
        self.assertLessEqual(report["max_age_upper_ms"], 10)
        self.assertEqual(report["max_receive_delay_ms"], 3.222865)

    def test_exact_budgets_and_uncertain_freshness(self):
        clean = self.field.audit_fifo(*boundary())
        self.assertEqual(clean["status"], "OBSERVED")
        self.assertEqual(clean["max_receive_delay_upper_ms"], 8)
        self.assertEqual(clean["max_age_upper_ms"], 10)
        for options, why in (
            ({"rx": 8 * MS + 1}, "receive_delay_uncertain"),
            ({"wake": 10 * MS + 1}, "sample_age_uncertain"),
        ):
            result = self.field.audit_fifo(*boundary(**options))
            self.assertEqual(result["status"], "RECHECK")
            self.assertEqual(result["fault"]["reason"], why)

    def test_corrupt_bounds_and_overlapping_transactions_are_rejected(self):
        samples, ticks, raw, origin = boundary()
        with self.assertRaises(ValueError):
            self.field.audit_fifo(samples, ticks, raw, origin + 1)
        for j, value in ((1, raw[0][2] + 1), (5, raw[1][5] + 1)):
            altered = list(raw)
            altered[1] = raw[1][:j] + (value,) + raw[1][j + 1 :]
            with self.assertRaises(ValueError):
                self.field.audit_fifo(samples, ticks, altered, origin)
        with self.assertRaises(ValueError):
            self.field.audit_fifo(samples, ticks, raw[:-1], origin)

    def test_one_pass_inputs_cannot_hide_age_or_drop_the_last_wake(self):
        samples, ticks, raw, origin = boundary(wake=10 * MS + 1)
        result = self.field.audit_fifo(iter(samples), iter(ticks), raw, origin)
        self.assertEqual(result["fault"]["reason"], "sample_age_uncertain")
        self.assertEqual(result["fault"]["at_ns"], ticks[0].when_ns)

    def test_two_packets_visible_at_the_same_wake(self):
        samples, ticks, raw, origin = boundary(rx=8 * MS, wake=8 * MS)
        for i in range(len(samples)):
            t = MS * (1 + 5 * i)
            receive = 8 * MS if i < 2 else t + MS
            samples[i] = clock.Sample(i, t, receive, samples[i].gyro_dps)
            start = origin + (7 * MS if i < 2 else t)
            prev = origin if i < 2 else start - MS
            raw[i] = (
                i,
                prev,
                start,
                start,
                start,
                origin + receive,
                2 if i < 2 else 1,
                i if i < 2 else 0,
                *raw[i][8:],
            )
        duck.sequence_checks(raw, "fifo")
        report = self.field.audit_fifo(samples, ticks, raw, origin)
        self.assertEqual(report["status"], "OBSERVED")
        self.assertEqual(report["max_age_upper_ms"], 8)
        self.assertEqual(report["max_receive_delay_ms"], 7)

    def test_an_existing_clock_fault_is_not_replaced(self):
        samples, ticks, raw, origin = boundary(rx=8 * MS + 1)
        ticks[100] = clock.Tick(100, ticks[100].when_ns, late_ns=2 * MS + 1)
        report = self.field.audit_fifo(samples, ticks, raw, origin)
        self.assertEqual(report["fault"]["reason"], "wake_late")
        self.assertEqual(report["status"], "RECHECK")

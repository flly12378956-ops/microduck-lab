"""Offline stationary 200 Hz gyro / 100 Hz planning timeline audit. No device I/O."""

import argparse
from collections import deque
import csv
from dataclasses import dataclass
from itertools import count
import json
from pathlib import Path
import re
import statistics

MS = 1_000_000
PERIOD = 10 * MS
IMU = "stream seq sample_ms receive_ms gx_dps gy_dps gz_dps quiet".split()
WAKE = "slot deadline_ns wake_ns late_ns skipped_after".split()
DEMOS = ("nominal", "duplicate", "loss", "reorder", "delay", "stale", "noise", "drift", "rate")
OFFLINE = dict(
    hardware_output=False,
    authorizes_motion=False,
    command_rtt_ms=None,
    planner_compute_ms=None,
)


def _integer(n):
    if type(n) is not int or not 0 <= n < 2**63:
        raise ValueError("invalid counter or time")
    return n


@dataclass(frozen=True)
class Sample:
    seq: int
    sample_ns: int
    receive_ns: int
    gyro_dps: tuple[float, float, float]

    def __post_init__(self):
        for number in (self.seq, self.sample_ns, self.receive_ns):
            _integer(number)
        if (
            type(self.gyro_dps) is not tuple or len(self.gyro_dps) != 3
            or any(type(v) not in (int, float) or not -250 <= v <= 250 for v in self.gyro_dps)
        ):
            raise ValueError("invalid gyro")


@dataclass(frozen=True)
class Tick:
    slot: int
    when_ns: int
    skipped_after: int = 0
    late_ns: int | None = None

    def __post_init__(self):
        for number in (self.slot, self.when_ns, self.skipped_after):
            _integer(number)
        if self.late_ns is not None:
            _integer(self.late_ns)


class _Fault(Exception):
    def __init__(self, reason, at_ns, axis=None):
        self.details = dict(reason=reason, at_ns=at_ns, axis=axis)


def _rate(times):
    if len(times) > 1:
        return round((len(times) - 1) * 1e9 / (times[-1] - times[0]), 6)


def _ms(ns):
    return None if ns is None else ns / MS


class _Timeline:
    def __init__(self):
        self.samples = []
        self.plans = []
        self.quiet = deque(maxlen=200)
        self.reference = None
        self.axes = {}
        self.last_seq = None
        self.last_rx = None
        self.max_delay = self.max_age = self.max_gap = self.max_late = None

    def check_static(self):
        # Compare successive stationary windows with the first one. No filter or repair.
        for i, axis in enumerate("xyz"):
            values = [row[i] for row in self.quiet]
            mean, std = statistics.fmean(values), statistics.stdev(values)
            shift = mean - self.reference[axis]["mean"] if self.reference else 0.0
            self.axes[axis] = dict(mean=mean, std=std, drift=shift)
        for axis, entry in self.axes.items():
            for bad, reason in (
                (entry["std"] == 0, "frozen"),
                (entry["std"] > 0.165, "noise"),
                (abs(entry["drift"]) > 0.08, "drift"),
                (abs(entry["mean"]) > 0.15, "bias"),
            ):
                if bad:
                    raise _Fault(reason, self.last_rx, axis)
        if self.reference is None:
            self.reference = self.axes.copy()

    def receive(self, row):
        t, now = row.sample_ns, row.receive_ns
        n = len(self.samples)
        if row.seq != n:
            why = "duplicate" if row.seq == n - 1 else "reordered"
            if row.seq > n:
                why = "sequence_gap"
            raise _Fault(why, now)
        if self.last_rx is not None and now < self.last_rx:
            raise _Fault("receive_order", now)
        if t > now:
            raise _Fault("future_sample", now)
        if n:
            gap = t - self.samples[-1]
            if gap <= 0:
                raise _Fault("sample_order", now)
            if not 4_250_000 <= gap <= 5_750_000:
                raise _Fault("sample_interval", now)
        self.max_delay = max(self.max_delay or 0, now - t)
        if now - t > 8 * MS:
            raise _Fault("receive_delay", now)
        self.samples.append(t)
        self.last_rx = now
        self.quiet.append(row.gyro_dps)
        if n >= 200 and not 195 <= 200e9 / (t - self.samples[-201]) <= 205:
            raise _Fault("sensor_rate", now)
        if (n + 1) % 200 == 0:
            self.check_static()

    def plan(self, tick):
        now = tick.when_ns
        n = len(self.plans)
        if tick.slot != n:
            raise _Fault("tick_sequence", now)
        if tick.late_ns is not None:
            self.max_late = max(self.max_late or 0, tick.late_ns)
        if tick.skipped_after:
            raise _Fault("tick_skipped", now)
        if tick.late_ns is not None and tick.late_ns > 2 * MS:
            raise _Fault("wake_late", now)
        if n:
            gap = now - self.plans[-1]
            if gap <= 0:
                raise _Fault("tick_order", now)
            self.max_gap = max(self.max_gap or 0, gap)
            if not 8 * MS <= gap <= 12 * MS:
                raise _Fault("tick_interval", now)
        self.plans.append(now)
        if n >= 100 and not 98 <= 100e9 / (now - self.plans[-101]) <= 102:
            raise _Fault("planner_rate", now)
        if not self.samples:
            if n:
                raise _Fault("no_sample", now)
            return  # A first wake before any FIFO delivery has no observation.
        age = now - self.samples[-1]
        self.max_age = max(self.max_age or 0, age)
        if age > PERIOD:
            raise _Fault("stale_sample", now)
        if self.last_seq == len(self.samples) - 1:
            raise _Fault("no_update", now)
        self.last_seq = len(self.samples) - 1

    def summary(self, fault, clock):
        n, k = len(self.samples), len(self.plans)
        status = "INSUFFICIENT" if n < 400 or k < 200 else "OBSERVED"
        return dict(
            status="RECHECK" if fault else status, fault=fault, planner_clock=clock,
            samples=n, ticks=k, last_used_seq=self.last_seq,
            sensor_hz=_rate(self.samples), planner_hz=_rate(self.plans),
            max_receive_delay_ms=_ms(self.max_delay), max_age_ms=_ms(self.max_age),
            max_planner_gap_ms=_ms(self.max_gap), max_wake_late_ms=_ms(self.max_late),
            static_dps=self.axes, **OFFLINE,
        )


def _checked(rows, expected):
    for row in rows:
        if type(row) is not expected:
            raise ValueError("invalid timeline entry")
        yield row


def replay(samples, ticks=None):
    """Audit in arrival order. An equal-time batch is visible to that tick."""
    state = _Timeline()
    recorded = ticks is not None
    clock = "recorded_wake" if recorded else "synthetic_100_hz"
    turns = _checked(ticks, Tick) if recorded else None
    upcoming = next(turns, None) if recorded else None
    try:
        for row in _checked(samples, Sample):
            if turns is None:
                start = row.receive_ns
                turns = (Tick(i, start + i * PERIOD) for i in count())
                upcoming = next(turns)
            while upcoming and upcoming.when_ns < row.receive_ns:
                state.plan(upcoming)
                upcoming = next(turns, None)
            if upcoming is None:
                if not state.plans:
                    raise _Fault("no_tick", row.receive_ns)
                if row.receive_ns - state.plans[-1] > PERIOD:
                    raise _Fault("tick_ended", row.receive_ns)
            state.receive(row)
        while upcoming and (recorded or upcoming.when_ns == state.last_rx):
            state.plan(upcoming)
            upcoming = next(turns, None)
        if not state.samples:
            raise _Fault("no_sample", None)
        if len(state.samples) > 200 and len(state.samples) % 200:
            state.check_static()
    except _Fault as failure:
        return state.summary(failure.details, clock)
    return state.summary(None, clock)


def _rows(path, header):
    if not path.is_file() or not 0 < path.stat().st_size <= 4 * 1024**2:
        raise ValueError("invalid file")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != header:
            raise ValueError("unexpected CSV header")
        for row in rows:
            if len(row) != len(header):
                raise ValueError("invalid CSV row")
            yield row


def _counter(raw):
    if not re.fullmatch(r"[0-9]{1,19}", raw):
        raise ValueError("invalid integer")
    return _integer(int(raw))


def _ns(raw):
    if not re.fullmatch(r"[0-9]{1,13}(\.[0-9]{1,6})?", raw):
        raise ValueError("expected fixed decimal milliseconds")
    whole, _, fraction = raw.partition(".")
    return int(whole) * MS + int(fraction.ljust(6, "0"))


def read_imu(path):
    """Read an S6 estimated stationary trace, keeping sample and receipt separate."""
    for kind, seq, sample, rx, x, y, z, quiet in _rows(path, IMU):
        if kind != "imu" or quiet != "1":
            raise ValueError("expected stationary FIFO estimates")
        yield Sample(_counter(seq), _ns(sample), _ns(rx), tuple(map(float, (x, y, z))))


def read_wakes(path, origin_ns):
    """Map S6 clock_with_imu.csv monotonic stamps to the estimate's origin."""
    _integer(origin_ns)
    start = None
    for row in _rows(path, WAKE):
        slot, due, wake, late, skipped = map(_counter, row)
        if start is None:
            start = due
        if due != start + slot * PERIOD or wake - due != late:
            raise ValueError("inconsistent wake schedule")
        yield Tick(slot, wake - origin_ns, skipped, late)


def demo(name):
    if name not in DEMOS:
        raise ValueError("unknown demo")
    for i in range(600):
        if (name == "loss" and i == 202) or (name == "stale" and 202 <= i <= 205):
            continue
        seq = {"duplicate": 201, "reorder": 200}.get(name, i) if i == 202 else i
        sample = i * (5_200_000 if name == "rate" else 5 * MS)
        # A blocked read delivers both packets together, in capture order.
        rx = 1019 * MS if name == "delay" and i in (202, 203) else sample + MS
        x = 0.01 * (-1) ** i
        y = x + (0.11 if name == "drift" and i >= 200 else 0)
        z = x * (40 if name == "noise" and i >= 200 else 1)
        yield Sample(seq, sample, rx, (x, y, z))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--demo", choices=DEMOS)
    input_group.add_argument("--imu", type=Path)
    parser.add_argument("--ticks", type=Path)
    parser.add_argument("--origin-ns", type=int)
    a = parser.parse_args(argv)
    if (a.ticks is None) != (a.origin_ns is None) or (a.demo and a.ticks):
        parser.error("--ticks and --origin-ns are a pair for --imu only")
    try:
        samples = demo(a.demo) if a.demo else read_imu(a.imu)
        ticks = read_wakes(a.ticks, a.origin_ns) if a.ticks else None
        report = replay(samples, ticks)
    except (ValueError, csv.Error, OSError, OverflowError):
        report = dict(status="INVALID", **OFFLINE)
    report["source"] = "synthetic" if a.demo else "user_csv_unverified"
    print(json.dumps(report, allow_nan=False, indent=2))
    return {"OBSERVED": 0, "INVALID": 2}.get(report["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())

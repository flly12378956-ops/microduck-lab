"""Virtual S6 poll cadence study and read-only FIFO timing diagnostics."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import zipfile
import zlib

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import review_s6, stream_field as field, stride_review
from tools.field_trial import ROOT, back, duck as d, require
from test_duck import Sensor, board

t, protocol = field.timing, field.protocol
MS, SECOND, SECONDS = t.MS, d.NSEC, 36
DEV = (64271, 64272)
CROSS = (782041, 782042, 782043, 782044)
PPM = (-1500, 0, 1500)
KINDS = ("steady", "first_read", "bursts", "blocked", "planner", "joint", "loss", "sweep")
MODES = ("fixed", "periodic", "adaptive", "paced")
ARMS = MODES + ("early",)
SUITES = ("demo", "development", "cross", "drift")


@dataclass(frozen=True)
class Case:
    seed: int
    ppm: int
    kind: str

    def __post_init__(self):
        require(
            type(self.seed) is int and self.seed in DEV + CROSS
            and type(self.ppm) is int and self.ppm in PPM + (-3000, 3000)
            and self.kind in KINDS, "unknown synthetic clock",
        )


def pause(mode, previous, started, finished, packets, was_one=False):
    """Next sleep in ns. Inputs are local observations from completed calls only."""
    require(
        mode in ARMS and all(type(v) is int for v in (previous, started, finished, packets))
        and 0 <= previous <= started <= finished < 2**63 and 0 <= packets <= 128
        and type(was_one) is bool,
        "chronology or count",
    )
    if mode == "fixed":
        return MS
    if mode == "periodic":
        target = started + 1_250_000
    elif mode in ("paced", "early"):
        slow = packets == 1 or (packets == 0 and was_one)
        target = started + (1_850_000 if slow else 950_000)
    elif packets == 1:
        target = previous + 4 * MS
    else:
        target = started + 750_000
    return max(100_000, target - finished)


def config():
    return d.options(["--static", "--immediate-fifo", "--seconds", str(SECONDS)])


def windows(case, start, planner):
    """Wall-time intervals are shared by all policies, never passed to pause()."""
    if case.kind == "sweep" and not planner:
        result = []
        for i in range(128):
            begin = start + (1000 + 250 * i) * MS + (i // 4) * 312_500
            result.append((begin, begin + (3500 + 500 * (i % 4)) * 1000))
        return result
    if case.kind == "bursts" and not planner:
        rng = random.Random(3 * case.seed + 2)
        result = []
        for sec, length in zip((2, 11, 22, 33), (3500, 4000, 4500, 5000), strict=True):
            begin = start + sec * SECOND + rng.randrange(10 * MS)
            result.append((begin, begin + length * 1000))
        return result
    if case.kind == "joint" or case.kind == ("planner" if planner else "blocked"):
        begin = start + 5 * MS + 1217 * t.PERIOD
        return [(begin, begin + (3_100_000 if case.kind == "planner" else 13_400_000))]
    return []


class Calendar:
    """One virtual monotonic epoch. Time-indexed jitter is independent of poll count."""

    def __init__(self, seed, planner=False, epoch=1000 * SECOND):
        self.epoch = self.n = epoch
        self.jitter = random.Random(3 * seed + int(planner)).randbytes(45_000)
        self.blocks = []

    def now(self):
        return self.n

    def sleep(self, seconds):
        due = self.n + round(seconds * SECOND)
        arrived = due + 40_000 + 120 * self.jitter[(due - self.epoch) // MS]
        for begin, end in self.blocks:
            if begin <= arrived < end:
                arrived = end
        self.n = arrived


class Fixture(Sensor):
    """Observe the existing S6 virtual FIFO. Never instantiate the physical adapter."""

    def __init__(self, case):
        super().__init__(Calendar(case.seed), seed=case.seed, period=5 * MS + 5 * case.ppm)
        self.case = case
        self.gap = 1900 if case.kind == "loss" else None
        self.running = self.seen_data = False
        self.queries = self.busy = self.started = self.start = self.warm_started = 0

    def read(self, reg, n=1):
        at = self.clock.now()
        if reg == d.COUNT:
            self.previous, self.started = self.started, at
            # The initial dry COUNT precedes the first COUNT inside warm().
            if self.previous and not self.warm_started:
                self.warm_started = at
        value = super().read(reg, n)
        if reg == d.LOST:
            # The existing collector checks this after warm-up and again after sampling.
            self.running = not self.running
            if self.running:
                self.start = self.clock.now()
                self.clock.blocks = windows(self.case, self.start, False)
        elif self.running:
            if reg == d.COUNT:
                self.queries += 1
                self.packets = int.from_bytes(value, "big") // 16
            if reg == d.DATA and not self.seen_data:
                self.seen_data = True
                if self.case.kind == "first_read":
                    self.clock.n += 4_800_000
            self.busy += self.clock.now() - at
        return value


class PollClock:
    def __init__(self, fixture, mode):
        self.fixture = fixture
        self.mode = mode
        self.was_one = False
        self.now = fixture.clock.now

    def sleep(self, seconds):
        f = self.fixture
        if f.running:
            require(seconds == 0.001, "unexpected collector cadence")
            seconds = pause(
                self.mode, f.previous, f.started, self.now(), f.packets, self.was_one,
            ) / SECOND
            self.was_one = f.packets == 1
        elif self.mode == "early" and seconds == 0.004 and f.warm_started and not f.start:
            # Keep the last warm read, complete at least 3 s, then query LOST as usual.
            remaining = f.warm_started + 3 * SECOND - self.now()
            if remaining <= 0:
                return
            seconds = min(seconds, remaining / SECOND)
        f.clock.sleep(seconds)


@dataclass
class Capture:
    case: Case
    mode: str
    rows: list
    wakes: list
    meta: dict
    queries: int
    busy: int
    powered: int
    period: int
    start: int
    warm_started: int


def capture(case, mode):
    require(type(case) is Case and mode in ARMS, "virtual case only")
    sensor = Fixture(case)
    address, _ = d.identify(sensor)
    rows, wakes = [], []
    meta = dict(bus=7, address=hex(address), who_am_i="0x47")
    d.collect(sensor, config(), rows, [], meta, PollClock(sensor, mode), live=False)
    require(
        meta["restored"] and sensor.s == sensor.initial and not sensor.running
        and meta["first_tick_deadline_ns"] == sensor.start + 5 * MS
        and sensor.start - sensor.warm_started >= 3 * SECOND,
        "invalid simulation end state",
    )
    planner = Calendar(case.seed, True)
    planner.blocks = windows(case, sensor.start, True)
    d.tickloop(wakes, meta["first_tick_deadline_ns"], SECONDS, planner)
    return Capture(
        case, mode, rows, wakes, meta, sensor.queries, sensor.busy,
        sensor.start_power, sensor.period, sensor.start, sensor.warm_started,
    )


def batch(row):
    seq, prior, start, counted, reading, done, size, index = row[:8]
    return dict(
        seq=seq, batch_size=size, batch_index=index, interval_ns=start - prior,
        count_ns=counted - start, setup_ns=reading - counted, transfer_ns=done - reading,
        lower_ns=done - counted, upper_ns=done - prior,
    )


def bounds(windows, limit):
    upper = sorted(w["upper_ns"] for w in windows)
    return dict(
        n=len(windows), certain=sum(w["lower_ns"] > limit for w in windows),
        uncertain=sum(w["lower_ns"] <= limit < w["upper_ns"] for w in windows),
        p99_ns=upper[(99 * len(upper) - 1) // 100] if upper else None,
        worst=max(windows, key=lambda w: w["upper_ns"], default=None),
        first_over=next((w for w in windows if w["upper_ns"] > limit), None),
    )


def diagnostics(rows, ticks):
    """Retain every sample, including a whole equal-time batch at the wake."""
    d.sequence_checks(rows, "fifo")
    for before, current in zip(rows, rows[1:]):
        if current[7] == 0:
            require(current[1] == before[2] or current[1] >= before[5], "overlapping FIFO query")
    origin = rows[0][1]
    receipts = [r[5] - origin for r in rows]
    ages = []
    for tick in ticks:
        i = bisect_right(receipts, tick.when_ns) - 1
        if i >= 0:
            now = tick.when_ns + origin
            ages.append(dict(
                seq=i, slot=tick.slot, since_receive_ns=now - rows[i][5],
                batch_size=rows[i][6], lower_ns=now - rows[i][3], upper_ns=now - rows[i][1],
            ))
    return dict(
        first_batch=batch(rows[0]), batches=sum(r[7] == 0 for r in rows),
        multi=sum(r[7] == 0 and r[6] > 1 for r in rows),
        max_batch=max(r[6] for r in rows), empty_wakes=len(ticks) - len(ages),
        read=bounds([batch(r) for r in rows], 8 * MS), age=bounds(ages, t.PERIOD),
    )


def describe(rows, wakes, imu, trace, source):
    origin = rows[0][1]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "clock.csv"
        path.write_bytes(d.to_csv(d.TICKS, wakes))
        ticks = list(t.read_wakes(path, origin))
        report = samples = None
        if trace is not None:
            path.write_bytes(trace)
            samples = list(t.read_imu(path))
            report = field.audit_fifo(samples, ticks, rows, origin)
    reasons = []
    if imu["blocked"]:
        reasons.append("s6_blocked")
    if imu["warnings"]:
        reasons.append("s6_warning")
    if report is None:
        reasons.append("no_trace")
    elif report["status"] != "OBSERVED":
        reasons.append(report["fault"]["reason"] if report["fault"] else report["status"])
    if not 7000 <= len(rows) <= 13000 or len(ticks) < 3400:
        reasons.append("insufficient")
    return dict(
        source=source, status="RECHECK" if reasons else "DIAGNOSTIC_ONLY",
        first_estimated_delay_ns=samples[0].receive_ns - samples[0].sample_ns if samples else None,
        reasons=reasons, blocked=imu["blocked"], warnings=imu["warnings"],
        clipped=imu.get("fifo_clock", {}).get("clipped"),
        samples=len(rows), ticks=len(ticks), skipped=sum(tick.skipped_after for tick in ticks),
        timeline=report, diag=diagnostics(rows, ticks),
        actual_timing_used_for_control=False, **field.LOCKED,
    ), samples


def evaluate(c):
    """Only this post-run diagnostic can use virtual packet generation times."""
    back.tickscheck(c.wakes, SECONDS)
    imu, trace = d.analyse(c.rows, "fifo", SECONDS)
    row, samples = describe(c.rows, c.wakes, imu, trace, "fixture")
    discarded = c.meta["discarded_bytes"] // 16
    generated, delays, ages = [], [], []
    for i, r in enumerate(c.rows, 1):
        seq = discarded + i
        seq += int(c.case.kind == "loss" and seq >= 1900)
        generated.append(c.powered + seq * c.period)
        require(
            r[9] == (round(seq * 4687.5) & 65535)
            and r[1] <= generated[-1] <= r[3], "virtual packet order or clock",
        )
        delays.append(r[5] - generated[-1])
    receipts = [r[5] for r in c.rows]
    for tick in c.wakes:
        k = bisect_right(receipts, tick[2]) - 1
        if k >= 0:
            ages.append(tick[2] - generated[k])
    drift = max_error = p99_error = None
    if samples:
        # Offline reconstruction only. None of these estimates reaches the collector.
        errors = [
            abs(s.sample_ns + c.rows[0][1] - g)
            for s, g in zip(samples, generated, strict=True)
        ]
        span = samples[-1].sample_ns - samples[0].sample_ns
        drift = round((span / (5 * MS * (len(samples) - 1)) - 1) * 1e6, 3)
        max_error, p99_error = max(errors), d.percentile(errors, 0.99)
    end = c.start + SECONDS * SECOND
    scheduled = (end - 1 - c.powered) // c.period - discarded
    lost = int(c.case.kind == "loss")
    pending = scheduled - lost - len(c.rows)
    require(pending >= 0 and generated[-1] < end, "invalid virtual coverage")
    if pending:
        row["status"] = "RECHECK"
        row["reasons"].append("fixture_tail")
    row.update(
        case=asdict(c.case), mode=c.mode, queries=c.queries, read_busy_ns=c.busy,
        warm_ns=c.start - c.warm_started, discarded=discarded,
        wakes_sha=sha256(d.to_csv(d.TICKS, c.wakes)).hexdigest(),
        prefix_sha=sha256(d.to_csv(d.RAW[8:], (r[8:] for r in c.rows[:7000]))).hexdigest(),
        truth=dict(
            scheduled=scheduled, lost=lost, pending=pending, first_delay_ns=delays[0],
            error_abs_max_ns=max_error, error_abs_p99_ns=p99_error, drift_ppm=drift,
            read_max_ns=max(delays), read_p99_ns=d.percentile(delays, 0.99), age_max_ns=max(ages),
            read_over=sum(x > 8 * MS for x in delays), age_over=sum(x > t.PERIOD for x in ages),
        ),
    )
    return row


def simulate(case, mode):
    return evaluate(capture(case, mode))


def archive(c, folder):
    """Exercise the S6 packer in a temporary directory for regression tests."""
    h = d.new_report(board(), config(), "fixture")
    idle = []
    idle_clock = Calendar(c.case.seed, epoch=969 * SECOND)
    d.tickloop(idle, idle_clock.now() + t.PERIOD, 30, idle_clock)
    imu, trace = d.analyse(c.rows, "fifo", SECONDS)
    h.update(
        static_confirmed=True, device=c.meta, idle=d.timing(idle, 30),
        during=d.timing(c.wakes, SECONDS), imu=imu,
    )
    return d.write_result(folder, h, c.rows, idle, c.wakes, trace)[0]


def inspect(path, *, virtual=False):
    """Read-only inspection of a compatible S6 archive. No permission to move."""
    require(path.is_file() and not path.is_symlink(), "expected ordinary input file")
    data = back.readzip(path)
    h, trace = back.validation(data, allow_fixture=virtual)
    require(
        h["source"] == ("fixture" if virtual else "jetson-i2c") and h["mode"] == "fifo"
        and (not virtual or h["device"].get("fifo_start") == "immediate"),
        "need FIFO and simultaneous wakes",
    )
    rows = back.csvrows(data["imu_raw.csv"], d.RAW)
    wakes = back.csvrows(data["clock_with_imu.csv"], d.TICKS)
    row, _ = describe(rows, wakes, h["imu"], trace, h["source"])
    notes = []
    if not virtual:
        review_s6.check_device(h, notes)
        if notes:
            row["reasons"].append("s6_device")
    clock_notes = []
    review_s6.check_clock(h["idle"], 30, "idle", clock_notes)
    review_s6.check_clock(h["during"], h["seconds_requested"], "during", clock_notes)
    if clock_notes:
        row["reasons"].append("s6_clock")
    row.update(idle_skipped=h["idle"]["skipped_slots"], notes=notes + clock_notes)
    if row["reasons"]:
        row["status"] = "RECHECK"
    return row


def jobs(suite):
    require(suite in SUITES, "unknown suite")
    if suite == "demo":
        cases = product(DEV[:1], (0,), ("steady", "first_read", "blocked"))
    else:
        seeds = DEV if suite == "development" else CROSS
        cases = product(seeds, (-3000, 3000) if suite == "drift" else PPM, KINDS)
    return [
        (Case(seed, ppm, kind), mode) for seed, ppm, kind in cases
        for mode in (ARMS if kind in ("steady", "first_read") else MODES)
    ]


def manifest(suite):
    names = (
        "s6/duck.py", "s6/test_duck.py", "s6/back.py", "sim/timing_guard.py",
        "tools/field_trial.py", "tools/stream_field.py", "tools/s6_cadence.py",
        "tools/stride_review.py", "tools/stride_trial.py", "tools/review_s6.py",
    )
    return dict(
        suite=suite, seconds=SECONDS, expected=len(jobs(suite)), source="fixture",
        python=sys.version.split()[0],
        code_sha={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in names},
        **field.LOCKED,
    )


def paired(suite):
    for case, mode in jobs(suite):
        row = simulate(case, mode)
        if mode == "fixed":
            ref = row
        require(
            row["case"] == asdict(case) == ref["case"] and row["mode"] == mode and row["discarded"] == ref["discarded"]
            and row["prefix_sha"] == ref["prefix_sha"]
            and (mode == "early" or row["wakes_sha"] == ref["wakes_sha"]),
            "unpaired virtual input",
        )
        yield row


def summarize(suite, rows):
    groups = defaultdict(Counter)
    for row in rows:
        mode, kind = row["mode"], row["case"]["kind"]
        if mode == "fixed":
            pair = {}
        fail = row["status"] == "RECHECK"
        pair[mode] = fail
        baseline = pair["paced" if mode == "early" else "fixed"]
        truth, diag = row["truth"], row["diag"]
        groups[kind + "/" + mode].update(dict(
            n=1, recheck=int(fail), recovered=int(baseline and not fail),
            regressed=int(fail and not baseline), tail=truth["pending"],
            query_count=row["queries"], virtual_read_over=truth["read_over"],
            read_certain=diag["read"]["certain"], age_certain=diag["age"]["certain"],
            virtual_age_over=truth["age_over"], read_uncertain=diag["read"]["uncertain"],
            age_uncertain=diag["age"]["uncertain"], lost=truth["lost"], skipped=row["skipped"],
            first_ns=truth["first_delay_ns"], p99_ns=truth["read_p99_ns"],
        ))
    for counts in groups.values():
        for key in ("first_ns", "p99_ns", "query_count"):
            counts["mean_" + key] = round(counts.pop(key) / counts["n"], 3)
    failed = sum(r["status"] == "RECHECK" for r in rows)
    return dict(
        status="RECHECK" if failed else "DIAGNOSTIC_ONLY", source="fixture", suite=suite,
        rows=len(rows), recheck=failed, groups=groups, **field.LOCKED,
    )


def run(suite, folder):
    rows = []
    with protocol.Log(folder, manifest(suite)) as log:
        for row in paired(suite):
            log.append(row)
            rows.append(row)
    return summarize(suite, rows)


def review(folder):
    """Check existing digests, then recompute every trial including failures."""
    limits = (("manifest.json", 65536), ("rows.jsonl", 16 * 1024**2), ("complete.json", 4096))
    for name, limit in limits:
        path = folder / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size < limit, "log")
    header, rows = stride_review.read_log(folder)
    suite = header["suite"]
    require(protocol.pack(header) == protocol.pack(manifest(suite)), "protocol or source mismatch")
    for saved, expected in zip(rows, paired(suite), strict=True):
        require(protocol.pack(saved) == protocol.pack(expected), "different replay")
    return summarize(suite, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--suite", choices=SUITES)
    group.add_argument("--review", type=Path)
    group.add_argument("--inspect", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if bool(args.suite) != bool(args.out):
        parser.error("--suite requires --out and only that mode writes a log")
    try:
        require(__debug__, "use the virtual checks")
        if args.suite:
            result = run(args.suite, args.out)
        elif args.review:
            result = review(args.review)
        else:
            result = inspect(args.inspect)
        print(protocol.pack(result))
        return int(result["status"] != "DIAGNOSTIC_ONLY")
    except (OSError, d.Stop, ValueError, LookupError, TypeError, ArithmeticError, csv.Error,
            EOFError, zlib.error, zipfile.BadZipFile, RuntimeError):
        print(protocol.pack(dict(status="INVALID", **field.LOCKED)))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

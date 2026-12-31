"""Bounded M18 look-ahead with a separate synthetic consumer. Offline only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microduck_lab.shadow import LIMITS
from tools import release_replay as r
from tools.stride_review import require

T, SIZE = r.host.PERIOD, r.host.SLOTS
MAX_AGE = LIMITS["period_max_us"] * 1000
PHASES = (2_000_000, 2_100_000)
SEEDS = tuple(range(231005201, 231005209))
ORDER = ("stop", "guard", "choice", "prepare", "consume")


class Buffer:
    """Pending items are immutable table addresses. No sensor, link or plant inputs."""

    def __init__(self, lead, diagnostic=False):
        require(type(lead) is int and lead in (0, 1, 2), "invalid look-ahead")
        require(type(diagnostic) is bool, "invalid diagnostic flag")
        self.lead, self.diagnostic = lead, diagnostic
        self.pending = {}
        self.guard = self.choice = self.stop = None
        self.now = self.consumed = self.prepared = -1
        self.age = self.depth = 0
        self.tx = np.full(SIZE, -1, dtype=np.int64)

    def trip(self, reason):
        self.stop = (self.now, reason)
        self.pending.clear()

    def event(self, ns, kind, arg=None):
        require(
            r.host.integer(ns) and ns >= self.now and kind in ORDER, "clock order or event"
        )
        self.now = ns
        if self.stop:
            return
        k, offset = divmod(ns, T)
        if kind == "stop":
            self.trip(arg)
            return
        require(k < SIZE, "outside horizon")
        if self.guard is not None and ns - self.guard > MAX_AGE:
            self.trip("stale_guard")
            return
        if kind == "guard":
            require(r.host.integer(arg) and arg <= ns, "future heartbeat")
            expected = 0 if self.guard is None else self.guard // T + 1
            if ns - arg > MAX_AGE or arg // T != expected:
                self.trip("invalid_guard")
            else:
                self.guard = arg
            return
        if kind == "choice":
            require(type(arg) is int and arg in (6, 12), "unknown route")
            if self.choice is not None or ns > 624 * T:
                self.trip("late_choice")
            else:
                self.choice = arg
            return
        if ns > 624 * T and self.choice is None:
            self.trip("no_choice")
            return
        if kind == "prepare":
            require(k > self.prepared, "duplicate preparation")
            self.prepared = k
            self.pending = {i: v for i, v in self.pending.items() if i >= k}
            for i in range(max(k, self.consumed + 1), min(k + self.lead + 1, SIZE)):
                if i < 626 or self.choice is not None:
                    self.pending[i] = (ns, 0 if i < 626 else self.choice)
            self.depth = max(self.depth, len(self.pending))
            return
        require(k > self.consumed and offset >= PHASES[0], "early or repeated release")
        self.consumed = k
        if self.guard is None or offset > PHASES[0] + r.STEP:
            self.trip("missing_guard_or_late_release")
        elif k in self.pending:
            ready, route = self.pending.pop(k)
            require(route == (0 if k < 626 else self.choice), "wrong table")
            self.age = max(self.age, ns - ready)
            self.tx[k] = ns
        elif not self.diagnostic:
            self.trip("unprepared")


def run(lead, events, diagnostic=False):
    buffer = Buffer(lead, diagnostic)
    for event in sorted(events, key=lambda v: (v[0], ORDER.index(v[1]))):
        buffer.event(*event)
    return buffer


def synthetic(phase, start, shared):
    """Generate a test fixture. The scheduler sees only completed events."""
    events = []
    for k in range(SIZE):
        ns = k * T
        missed = start is not None and start <= k < start + 2
        events.append((ns + 100_000, "guard", ns))
        if not missed:
            events.append((ns + 200_000, "prepare", None))
        if not missed or not shared:
            events.append((ns + phase, "consume", None))
    return events


def recorded(rows, fault, shared):
    events = []
    origin = rows[0]["deadline_ns"]
    for row in rows:
        k, ready = row["slot"], row["ready_ns"]
        if fault and k == fault["slot"]:
            events.append((ready - origin, "stop", fault["reason"]))
        if row["result"] != "marked":
            events.append((row["checked_ns"] - origin, "stop", row["result"]))
        if ready is not None and ready < origin + (k + 1) * T:
            events.append((ready - origin, "guard", row["wake_ns"] - origin))
            events.append((ready - origin, "prepare", None))
        if shared and row["release_ns"] is not None:
            events.append((row["release_ns"] - origin, "consume", None))
    if not shared:
        events.extend((k * T + PHASES[1], "consume", None) for k in range(SIZE))
    return events


def wire(key):
    if key in (2, 3, 4):
        return r.link(key)
    require(type(key) is int and key in SEEDS, "unknown wire")
    return np.random.Generator(np.random.PCG64(key)).integers(2, 5, SIZE, dtype=np.int64)


def schedule(events, lead, diagnostic):
    short, long = [
        run(lead, events + [(540 * T, "choice", n)], diagnostic) for n in (6, 12)
    ]
    require(np.array_equal(short.tx, long.tx) and short.stop == long.stop, "route timing")
    return short


def design(group, record):
    require(
        group in ("sparse", "scan", "recorded") and (group == "recorded") == bool(record),
        "recorded takes one original release_clock folder",
    )
    require(
        (624, 6) in r.j.routes.DEADLINES and np.array_equal(r.table(6)[:626], r.table(12)[:626])
        and not np.array_equal(r.table(6)[626], r.table(12)[626]), "changed common prefix",
    )
    matrix, times = [], {}
    source = None
    if record:
        report = r.host.review(record)
        source, _ = r.evidence(record, report, "gate2")
        raw = r.host.read_file(record / "gate2.csv", 1048576)
        require(sha256(raw).hexdigest() == source["release_sha"], "changed gate2 records")
        rows = r.host.parse(raw)
    for phase in (PHASES[1:] if record else PHASES):
        ideal = schedule(synthetic(phase, None, False), 0, False)
        for start in (r.DROPS if group == "scan" else (None,) if record else (196,)):
            def events(shared):
                if record:
                    return recorded(rows, source["first_fault"], shared)
                return synthetic(phase, start, shared)

            isolated = events(False)
            arms = dict(
                ideal=ideal,
                direct=schedule(isolated, 0, not record),
                ahead1=schedule(isolated, 1, not record),
                ahead2=schedule(isolated, 2, not record),
                shared=schedule(events(True), 2, not record),
            )
            for key in ((3,) if group == "scan" else (2, 3, 4) + SEEDS):
                residual = wire(key)
                ids = {}
                for name, b in arms.items():
                    at = r.arrival(b.tx, residual)
                    ids[name] = r.j.digest(at)
                    times[ids[name]] = at
                for name, b in arms.items():
                    bad_source = bool(source and (source["phase"] or source["round"] == "RECHECK"))
                    matrix.append(dict(
                        arm=name, link=key, start=start, phase_ns=phase, source=source,
                        sha=ids[name], ideal=ids["ideal"], base=ids["direct"],
                        depth=b.depth, age_ns=b.age, stop=b.stop,
                        missing=int((b.tx < 0).sum()), released_sha=r.j.digest(b.tx),
                        recheck=bool(b.stop or (b.tx < 0).any() or phase > PHASES[0]
                                     or (name != "ideal" and (start is not None or bad_source))),
                    ))
    return matrix, times


def simulate(item):
    """Same integration and verdict as release_replay, plus diagnostic excursions."""
    n, terrain, at = item
    job = r.j.jobs()[49 + r.j.TERRAINS.index(terrain)]
    signals = r.j.stream.signals(job)
    controller = r.j.dispatch.Queue(r.Player(n), signals.channel)
    trial = r.integrate(job, controller, signals, at)
    state = controller.status()
    metrics = r.j.score.motion(trial, state["planned_steps"])
    metrics.update(
        switch=state, landing_exact_mm=trial.audit["landing_exact_mm"],
        slip_exact_mm=trial.audit["slip_exact_mm"],
    )
    require(np.array_equal(trial.sim.controls, r.table(n)[:metrics["samples"]]), "bad table")
    row = r.evaluate(item, metrics)
    row["motion_after_mm"] = {}
    for k in (196, 197, 198, 540, 624, 626):
        xy = trial.sim.qpos[k:, :2]
        value = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000) if len(xy) else None
        row["motion_after_mm"][str(k)] = value
    return row


def manifest(group, matrix, times):
    recipe = r.manifest(group, matrix, times)
    recipe["sources"]["tools/producer_queue.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return recipe


def summarize(matrix, rows):
    lookup = {(x["timing_sha"], x["n"], x["terrain"]): x for x in rows}
    counts = {}
    for c in matrix:
        link = "random" if c["link"] in SEEDS else "fixed"
        label = f'{c["phase_ns"]} {link} {c["arm"]}'
        s = counts.setdefault(label, Counter())
        for n in (6, 12):
            for terrain in r.j.TERRAINS:
                row, base, ideal = (lookup[c[k], n, terrain] for k in ("sha", "base", "ideal"))
                bad, old = bool(row["physical"]), bool(base["physical"])
                s["cases"] += 1
                s["failed"] += int(bad)
                s["recheck"] += int(bool(c["recheck"] or row["delivery"]))
                s["latched"] += int(c["stop"] is not None)
                s["missed_fork"] += int(row["missed_fork"])
                s["recovered"] += int(old and not bad)
                s["lost"] += int(not old and bad)
                s["new_vs_ideal"] += int(not ideal["physical"] and bad)
    return dict(
        status="RECHECK" if any(s["failed"] or s["recheck"] for s in counts.values())
        else "SIMULATION_ONLY", comparisons=counts, rollouts=len(rows), logical=len(matrix) * 6,
        hardware_output=False, authorizes_motion=False, counterfactual=True,
    )


def review(folder, record):
    saved, rows = r.stride_review.read_log(folder)
    group = saved["group"]
    matrix, times = design(group, record)
    pack = r.protocol.pack
    require(pack(saved) == pack(manifest(group, matrix, times)), "changed source or fixture")
    for item, row in zip(r.tasks(times), rows, strict=True):
        expected = r.evaluate(item, row["metrics"])
        motion = row["motion_after_mm"]
        require(set(motion) == {"196", "197", "198", "540", "624", "626"}, "missing motion")
        for k, value in motion.items():
            require(
                value is None if int(k) >= row["metrics"]["samples"]
                else type(value) is float and 0 <= value < float("inf"), "bad motion",
            )
        expected["motion_after_mm"] = motion
        require(pack(expected) == pack(row), "changed results")
    return summarize(matrix, rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--review", type=Path)
    p.add_argument("--group", choices=("sparse", "scan", "recorded"))
    p.add_argument("--record", type=Path)
    p.add_argument("--workers", choices=(1, 2), type=int)
    args = p.parse_args(argv)
    if args.review and (args.workers or args.group):
        p.error("review takes a log and optionally its original release_clock folder")
    if args.out and (not args.group or args.out.exists()):
        p.error("choose a group and a new directory")
    try:
        if args.out:
            matrix, times = design(args.group, args.record)
            header = manifest(args.group, matrix, times)
            r.j.engine.build()
            with (
                r.protocol.Log(args.out, header) as log,
                ProcessPoolExecutor(
                    max_workers=args.workers or 1, mp_context=mp.get_context("fork")
                ) as pool,
            ):
                for row in pool.map(simulate, r.tasks(times)):
                    log.append(row)
        result = review(args.out or args.review, args.record)
        print(r.protocol.pack(result))
        return int(result["status"] == "RECHECK")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        print("STOP", error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

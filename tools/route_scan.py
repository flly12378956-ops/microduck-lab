"""Audit fixed hold/return tables offline, including paths the guard seldom picks.

Simulations are shared only when all physics, transmitted timing and reference
tables agree. These outcomes must never become runtime branch-selection labels.
"""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import partial, lru_cache
from hashlib import sha256
import argparse
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import stride_fast as engine, stride_stream as stream, stride_routes as routes
from sim import stride_score as score, stride_plans as plans
from tools import (
    stream_trial as trial,
    stride_trial as protocol,
    stride_review as review,
)
from tools.stride_review import require

TABLE = ("early", "late", "2", "3", "6", "8", "10", "11", "12")
# Unknown case fields are retained. No observation reaches score.Fixed.
SENSOR = frozenset(("seed", "noise_dps", "bias", "drift", "rho", "ramp", "cluster"))


def key(job):
    physical = {k: v for k, v in job.run.case.items() if k not in SENSOR}
    return protocol.pack([physical, asdict(job.run.drive), job.variant, job.jitter])


def collapse(jobs):
    groups = defaultdict(list)
    for job in jobs:
        groups[key(job)].append(job)
    return list(groups.values())


@lru_cache(maxsize=64)
def table(profile, name):
    if name not in TABLE:
        raise ValueError("unknown fixed branch")
    if name in ("early", "late"):
        return routes.choose(profile, 50 if name == "early" else 250)
    return int(name), routes.plan(profile, int(name))


def select(profile, tags, groups, names):
    if not names or len(set(names)) != len(names):
        raise ValueError("distinct paths required")
    samples = collapse(trial.select(tags, groups))
    for name in names:
        table(profile, name)
    return [(n, rows) for n in names for rows in samples]


def identity(entry):
    name, rows = entry
    return sha256(
        protocol.pack([name, [stream.identity(r) for r in rows]]).encode()
    ).hexdigest()


def verdict(n, errors, minimum):
    failures = set(errors)
    if n == 0:
        if minimum is None or not np.isfinite(minimum) or minimum <= 1:
            failures.add("hold_load")
    elif minimum is not None:
        raise ValueError("unexpected hold")
    return sorted(failures)


def failures(m, n):
    errors = score.reasons(m, n) + routes.exact_errors(
        m["landing_exact_mm"], m["slip_exact_mm"], n
    )
    return verdict(n, errors, m["hold_min_N"])


def hold_start(profile, name, times):
    n, t = table(profile, name)
    if n:
        return None
    _, sent = plans.first(t, routes.plan(profile, 12))
    return trial.arrived(sent, times, 14000)


def single(entry, *, profile):
    name, rows = entry
    n, walk = table(profile, name)
    job = rows[0]
    times = stream.delivery(job)
    z = np.zeros((1400, 3))
    sample = engine.rollout(
        job.run, score.Fixed(walk), z, z, job.variant, arrivals=times
    )
    data = score.motion(sample, n)
    start = hold_start(profile, name, times)
    data.update(
        landing_exact_mm=sample.audit["landing_exact_mm"],
        slip_exact_mm=sample.audit["slip_exact_mm"],
        hold_from_ms=start,
        hold_min_N=score.hold_minimum(sample.sim.loads, start),
    )
    errors = failures(data, n)
    return dict(
        id=identity(entry),
        table=name,
        first=asdict(job),
        rows=len(rows),
        metrics=data,
        errors=errors,
        commands_sha=plans.digest(sample.sim.controls),
        outcome="failed" if errors else "reference",
        hardware_output=False,
    )


def checked(entry, profile, r):
    name, rows = entry
    n, w = table(profile, name)
    m = r["metrics"]
    require(
        r["hardware_output"] is False
        and m["hardware_output"] is False
        and r["id"] == identity(entry)
        and r["table"] == name
        and r["rows"] == len(rows)
        and protocol.pack(asdict(rows[0])) == protocol.pack(r["first"]),
        "changed branch or case",
    )
    require(
        type(m["samples"]) is int
        and 1 <= m["samples"] <= 1400
        and plans.digest(w[: m["samples"]]) == r["commands_sha"],
        "wrong reference",
    )
    events = m["landings"]
    times = [x["ms"] for x in events]
    slip = m["slip_exact_mm"]
    require(
        all(type(x) is int and 0 <= x < 14000 for x in times)
        and m["steps_mm"]
        == [round(x, 5) for x in m["landing_exact_mm"]]
        == [x["length_mm"] for x in events]
        and m["sides"] == "".join(x["side"] for x in events)
        and m["intervals_ms"] == [b - a for a, b in zip(times, times[1:])]
        and m["peak_slip_mm"] == (None if slip is None else round(slip, 6))
        and m["hold_from_ms"] == hold_start(profile, name, stream.delivery(rows[0])),
        "measurement mismatch",
    )
    bad = failures(m, n)
    require(
        score.reasons(m, n) == m["duration_reasons"]
        and r["errors"] == bad
        and r["outcome"] == ("failed" if bad else "reference"),
        "verdict mismatch",
    )


def manifest(profile, tags, groups, names, workers):
    work = select(profile, tags, groups, names)
    source = trial.sources()
    source["tools/route_scan.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(
        source="fixed_branch_only",
        profile=profile,
        tags=tags,
        groups=groups,
        names=names,
        workers=workers,
        simulated_only=True,
        authorizes_motion=False,
        hardware_output=False,
        expected=len(work),
        input_sha=sha256(
            protocol.pack([identity(e) for e in work]).encode()
        ).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        mujoco=engine.mj.__version__,
        sources=source,
        tables={n: plans.digest(table(profile, n)[1]) for n in names},
    ), work


def report(folder):
    h, lines = review.read_log(folder)
    fresh, work = manifest(
        *(h[k] for k in ("profile", "tags", "groups", "names", "workers"))
    )
    require(
        protocol.pack(h) == protocol.pack(fresh),
        "input, software or environment mismatch",
    )
    by = defaultdict(Counter)
    for entry, row in zip(work, lines, strict=True):
        checked(entry, h["profile"], row)
        name, group = entry
        for keyname in [name + " unique"] + [name + " " + job.family for job in group]:
            counts = by[keyname]
            counts["total"] += 1
            counts[row["outcome"]] += 1
            counts.update(row["errors"])
    return dict(
        hardware_output=False, authorizes_motion=False, counts=by, expected=len(work)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=routes.PROFILES)
    p.add_argument("--suite", nargs="+", choices=stream.FAMILIES)
    p.add_argument("--routes", nargs="+", choices=TABLE)
    p.add_argument("--groups", type=int)
    p.add_argument("--workers", type=int, choices=range(1, 13))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--review", type=Path)
    a = p.parse_args()
    if a.review:
        if any(
            x is not None for x in (a.profile, a.suite, a.routes, a.groups, a.workers)
        ):
            p.error("--review reads its configuration from the saved log")
        print(protocol.pack(report(a.review)))
        return
    if not a.suite or not a.profile:
        p.error("give --profile and --suite for a scan")
    if a.out.exists():
        p.error("choose a new directory")
    h, work = manifest(
        a.profile, a.suite, a.groups, a.routes or list(TABLE), a.workers or 4
    )
    engine.build()
    start = time.perf_counter()
    fn = partial(single, profile=a.profile)
    with (
        protocol.Log(a.out, h) as log,
        ProcessPoolExecutor(h["workers"], mp_context=mp.get_context("fork")) as pool,
    ):
        for i, row in enumerate(pool.map(fn, work), 1):
            log.append(row)
            if i == 1 or i % 100 == 0 or i == len(work):
                print(
                    i,
                    len(work),
                    row["table"],
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()

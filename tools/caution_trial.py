"""M27 offline replay against a frozen M26 baseline. No real-time or I/O path.

The reference is read by the experiment harness only. Every changed episode
starts over at t=0 using only the stationary estimate, gyro and receiver.
The --full mode also replays every unchanged row, checking exact equality.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from sim import stride_caution as guard, stride_stream as stream, stride_relay as clock
from tools import relay_trial as relay, stream_trial as trial, stream_review as review
from tools import (
    stride_reserve as reserve,
    stride_trial as log,
    stride_review as reader,
)

require = review.require
KINDS = ("complete", "short", "hold", "damped", "failed")
FILES = (
    "sim/stride_caution.py",
    "tools/caution_trial.py",
    "tools/stream_review.py",
    "tools/stride_reserve.py",
    "tools/relay_trial.py",
    "sim/stride_relay.py",
)


def change(sw):
    """Offline equivalence test, never called by the controller."""
    alarm = sw["trigger_ms"]
    t = 14001 if alarm is None else alarm
    fit = sw["support_estimate"]
    if t > 2500 and fit is not None:
        if guard.side(fit, guard.at_support(sw["history_checks"])):
            return 2500, guard.SIDE
        x = sw["longitudinal_mm"]
        if t > 4330 and x is not None and guard.forward(fit[0], x):
            return 4330, guard.FRONT
    if guard.START * 10 <= t <= guard.LAST * 10:
        return t, "streak"
    return None


def same_prefix(before, now):
    request = change(before)
    require(
        request and request == (now["trigger_ms"], now["reason"]),
        "missed or invented intervention",
    )
    t, reason = request
    require(
        before["support_estimate"] == now["support_estimate"], "different support fit"
    )
    require(
        [h for h in before["history_checks"] if h["at"] * 10 <= t]
        == now["history_checks"],
        "different past gyro checks",
    )
    if t > 2500:
        require(
            before["longitudinal_mm"] == now["longitudinal_mm"], "different forward fit"
        )
    if reason in (guard.FRONT, guard.SIDE):
        require(now["evidence_ms"] == t - 10, "bad decision stamp")
    else:
        require(before["evidence_ms"] == now["evidence_ms"], "late alarm moved")


def damping_verdict(old, r, load):
    require(
        old["req"] == r["req"]
        and r["planned"] == 12
        and guard.START * 10 <= r["req"] <= guard.LAST * 10,
        "wrong damping interval",
    )
    errors = set(r["errors"])
    if r["after"] != 0:
        errors.add("late_landing")
    if type(load) not in (int, float) or not math.isfinite(load) or load <= 1:
        errors.add("contact_loss")
    if (
        any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for v in (r["move"], old["move"])
        )
        or r["move"] > old["move"]
    ):
        errors.add("more_travel")
    return dict(
        r,
        outcome="failed" if errors else "damped",
        errors=sorted(errors),
        support_min_N=load,
    )


def controller(bank, augment, stats):
    primary, secondary, entry = trial.learn(bank, augment, "m26")
    prior, forward = trial.local_prior(bank, augment, "m26")
    return guard.M27(
        primary,
        stats,
        second=secondary,
        assessor=trial.assessor(bank, "m26"),
        prior=prior,
        forward=forward,
        prefix=entry,
    )


def schedule(raw, kind):
    """Preserve the original non-relay profile, including delays above 10 ms."""
    if kind is None:
        return raw, None
    return clock.timeline(raw, kind)


def rerun(item, *, kind, bank, augment):
    index, job = item
    signals = stream.signals(job)
    times, proof = schedule(stream.delivery(job), kind)
    policy = controller(bank, augment, signals.stats)
    receiver = trial.dispatch.Queue if kind in (None, "direct") else clock.Committed
    control = receiver(policy, signals.channel)
    e = trial.engine.rollout(
        job.run, control, signals.even, signals.odd, job.variant, arrivals=times
    )
    if e.sim.stop_time is None:
        control.finish()
    metrics, summary = trial.measure(e, control, times, True, "m26")
    t = summary["trigger"]
    load = None
    if (
        t is not None
        and guard.START * 10 <= t <= guard.LAST * 10
        and len(e.sim.loads) > t
    ):
        load = float(e.sim.loads[t:].min())
    telemetry = e.extra()
    telemetry.update(
        demand_Nm=e.audit["demand_Nm"],
        delivery_sha=clock.digest(times),
        static=asdict(signals.stats),
    )
    if kind is not None:
        telemetry.update(relay=proof)
    r = dict(
        id=stream.identity(job),
        job=asdict(job),
        metrics=metrics,
        summary=summary,
        telemetry=telemetry,
        hardware_output=False,
    )
    return dict(index=index, record=r, load_after_N=load)


def analyze(item, row, old, job, kind):
    r = item["record"]
    now = review.describe(job, "m26", r, relay_kind=kind, caution=True)
    if kind is not None:
        relay.reserve(now, r["metrics"], kind)
    sw = row["metrics"]["switch"]
    request = change(sw)
    load = item["load_after_N"]
    if not request:
        require(
            load is None and log.pack(row) == log.pack(r),
            "unexpected change before any extra gate",
        )
        return now
    same_prefix(sw, r["metrics"]["switch"])
    if request[1] == "streak":
        return damping_verdict(old, now, load)
    require(load is None, "unexpected tail")
    return now


def baseline(folder):
    h, records = reader.read_log(folder)
    require(
        h["policy"] == "m26" and h["hardware_output"] is False, "M26 simulation only"
    )
    if h["source"] == "offline_reserve_baseline":
        h, jobs, records = reserve.validated(folder)
        old = [
            review.describe(j, "m26", r, relay_kind=h["relay"])
            for j, r in zip(jobs, records, strict=True)
        ]
        for a, r in zip(old, records, strict=True):
            relay.reserve(a, r["metrics"], h["relay"])
    else:
        header, old = (
            relay.verified(folder) if "relay" in h else review.verified(folder)
        )
        require(h == header, "wrong source")
        jobs = trial.select(
            h["families"], h["groups"], mixed_drive=h.get("mixed_drive", False)
        )
    require(
        [r["id"] for r in records] == [r["id"] for r in old]
        and h["input_sha"] == reserve.signature(jobs),
        "mismatched inputs",
    )
    return h, jobs, records, old


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def metadata(folder, h, records, workers, full):
    require(
        type(workers) is int and 1 <= workers <= 12 and type(full) is bool,
        "invalid settings",
    )
    route = [change(r["metrics"]["switch"]) for r in records]
    indices = [i for i, x in enumerate(route) if full or x is not None or i % 43 == 0]
    info = dict(
        schema=1,
        source="offline_caution",
        policy="m27",
        input_sha=h["input_sha"],
        reference_finish=checksum(folder / "complete.json"),
        hardware_output=False,
        authorizes_motion=False,
        clock=h.get("relay"),
        expected=len(indices),
        original_rows=h["expected"],
        full=full,
        workers=workers,
        interventions=sum(x is not None for x in route),
        decisions_sha=sha256(log.pack(route).encode("ascii")).hexdigest(),
        sources={n: checksum(log.ROOT / n) for n in FILES},
    )
    return info, indices


def interval(old, now, kind):
    clusters = defaultdict(list)
    if any(x["cluster"] is None for x in old):
        return None
    for a, b in zip(old, now, strict=True):
        clusters[(a["family"], a["cluster"])].append(
            int(b["outcome"] == kind) - int(a["outcome"] == kind)
        )
    if len(clusters) < 2 or len(set(map(len, clusters.values()))) != 1:
        return None
    values = np.array([np.mean(v) for v in clusters.values()])
    draws = np.random.default_rng(163054).integers(
        len(values), size=(5000, len(values))
    )
    return dict(
        groups=len(values),
        pp=float(100 * values.mean()),
        interval_pp=np.percentile(
            100 * values[draws].mean(axis=1), [2.5, 97.5]
        ).tolist(),
    )


def summarize(old, now):
    require(
        [a["id"] for a in old] == [b["id"] for b in now] and len(old) > 0, "wrong pairs"
    )

    def counts(items):
        c = Counter(x["outcome"] for x in items)
        require(set(c) <= set(KINDS), "unknown outcome")
        return {k: c[k] for k in KINDS}

    full = [x for x in now if x["outcome"] == "complete"]
    return dict(
        n=len(now),
        before=counts(old),
        after=counts(now),
        transitions=dict(
            Counter(
                a["outcome"] + "->" + b["outcome"]
                for a, b in zip(old, now, strict=True)
            )
        ),
        errors=dict(Counter(s for r in now for s in r["errors"])),
        complete_ci=interval(old, now, "complete"),
        failed_ci=interval(old, now, "failed"),
        complete_limits=dict(
            min_mm=min((min(r["dist"]) for r in full), default=None),
            max_ms=max((max(r["intervals"]) for r in full), default=None),
            max_deg=max((max(r["twist"]) for r in full), default=None),
            max_slip_mm=max((max(r["slip"]) for r in full), default=None),
            saturation=sum(r["sat"] for r in full),
        ),
    )


def groups(old, now):
    out = defaultdict(list)
    for a, b in zip(old, now, strict=True):
        for group in ("all", b["family"]):
            out[group].append((a, b))
            out[f"{group}/torque_{b['drive']['torque_scale']:.2f}"].append((a, b))
    return {k: summarize(*zip(*pairs, strict=True)) for k, pairs in out.items()}


def check(folder, base, data=None):
    h, jobs, records, old = baseline(base) if data is None else data
    header, items = reader.read_log(folder)
    expect, indices = metadata(base, h, records, header["workers"], header["full"])
    require(log.pack(header) == log.pack(expect), "bad comparison manifest")
    now = old.copy()
    for i, r in zip(indices, items, strict=True):
        require(type(r["index"]) is int and i == r["index"], "wrong replay order")
        now[i] = analyze(r, records[i], old[i], jobs[i], h.get("relay"))
    return dict(
        header=header,
        counts=groups(old, now),
        hardware_output=False,
        authorizes_motion=False,
        interventions=[
            dict(index=i, before=old[i], after=now[i])
            for i in indices
            if change(records[i]["metrics"]["switch"])
        ],
        failed=[b for b in now if b["outcome"] == "failed"],
    )


def run(args):
    data = baseline(args.base)
    h, jobs, records, _ = data
    header, indices = metadata(args.base, h, records, args.workers, args.full)
    fn = partial(rerun, kind=h.get("relay"), bank=args.bank, augment=args.augment)
    t = time.monotonic()
    print("required", len(indices), "of", len(jobs), flush=True)
    with log.Log(args.out, header) as audit:
        reserve.warmup(args.bank, args.augment)
        with ProcessPoolExecutor(
            args.workers, mp_context=mp.get_context("fork")
        ) as pool:
            plan = ((i, jobs[i]) for i in indices)
            for n, r in enumerate(pool.map(fn, plan), 1):
                audit.append(r)
                if n == 1 or n % 50 == 0 or n == len(indices):
                    print(
                        f"{n}/{len(indices)} {time.monotonic() - t:.1f} s", flush=True
                    )
    return check(args.out, args.base, data)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    kinds = p.add_subparsers(dest="mode", required=True)
    for action in ("run", "review"):
        sub = kinds.add_parser(action, allow_abbrev=False)
        sub.add_argument("--base", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if action == "run":
            sub.add_argument("--bank", type=Path, required=True)
            sub.add_argument("--augment", type=Path, required=True)
            sub.add_argument("--workers", type=int, choices=range(1, 13), default=3)
            sub.add_argument("--full", action="store_true")
        else:
            sub.add_argument("folder", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("output must be new")
    if a.mode == "run":
        data = run(a)
        path = a.out / "review.json"
    else:
        data = check(a.folder, a.base)
        path = a.out
    with path.open("x", encoding="ascii") as f:
        print(log.pack(data), file=f)
    for key, row in data["counts"].items():
        if "/" not in key:
            print(key, row["after"], row["errors"])


if __name__ == "__main__":
    main()

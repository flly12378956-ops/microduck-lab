"""Offline comparison of held 100 Hz target releases and a direct link.

Run via python -m tools.relay_trial. No live transport. Only native 200 Hz
synthetic trajectories with an arrival envelope of at most one period.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time

from sim import stride_dispatch as dispatch, stride_relay as clock
from sim import stride_stream as stream, stride_panel
from tools import stream_trial as trial, stream_review as review
from tools import stream_sources
from tools import stride_review as reader, stride_trial as protocol

FAMILIES = ("frames", "timing", "rails", *stream.NEW_SEED, *stride_panel.SETS)
FILES = ("sim/stride_relay.py", "tools/relay_trial.py")
require = review.require


def manifest(policy, tags, groups, workers, kind, mixed):
    if (
        policy not in trial.BRAKE
        or kind not in clock.KINDS
        or not set(tags).issubset(FAMILIES)
    ):
        raise ValueError("unsupported policy, receiver or panel")
    info = trial.manifest(policy, tags, groups, workers, mixed_drive=mixed)
    info.update(
        source="offline_committed_relay",
        relay=kind,
        assumption_only=True,
        real_motion_data=False,
    )
    for name in FILES:
        info["sources"][name] = sha256((protocol.ROOT / name).read_bytes()).hexdigest()
    return info


def process(job, *, policy, bank, augment, kind):
    # The receiver uses the receipt for each numbered packet. It never
    # passes a schedule, delay, surface, drive or mass to the controller.
    times, proof = clock.timeline(stream.delivery(job), kind)
    values = stream.signals(job)
    require(values.stats.lag_ticks == 1, "require native 200 Hz stream")
    runner = trial.controller(policy, bank, augment, values.stats)
    queue = dispatch.Queue if kind == "direct" else clock.Committed
    control = queue(runner, values.channel)
    e = trial.engine.rollout(
        job.run, control, values.even, values.odd, job.variant, arrivals=times
    )
    if e.sim.stop_time is None:
        control.finish()
    metrics, summary = trial.measure(e, control, times, True, policy)
    trace = e.extra()
    trace.update(
        demand_Nm=e.audit["demand_Nm"],
        delivery_sha=clock.digest(times),
        static=asdict(values.stats),
        relay=proof,
    )
    return dict(
        id=stream.identity(job),
        job=asdict(job),
        metrics=metrics,
        summary=summary,
        telemetry=trace,
        hardware_output=False,
    )


def reserve(row, metrics, kind):
    decision = row["req"]
    release = row["applied"]
    change = metrics["first_changed_goal_ms"]
    send = None
    if change is not None:
        send = change - (0 if kind == "direct" else clock.PERIOD)
        require(
            decision is not None and send - decision >= clock.PERIOD,
            "insufficient preparation",
        )
        require(release is None or release >= send, "earlier than transmission")
    return dict(
        decision_to_send_ms=None if send is None else send - decision,
        decision_to_release_ms=None if release is None else release - decision,
    )


def verified(folder):
    header, entries = reader.read_log(folder)
    kind = header["relay"]
    mix = header.get("mixed_drive", False)
    check = manifest(
        header["policy"],
        header["families"],
        header["groups"],
        header["workers"],
        kind,
        mix,
    )
    stamp = sha256(protocol.pack(header["sources"]).encode()).hexdigest()
    if review.same_sources(
        check["sources"], header["sources"]
    ) or stream_sources.pre_trim(header["policy"], stamp, relay=True):
        check["sources"] = header["sources"]
    require(protocol.pack(header) == protocol.pack(check), "invalid relay manifest")
    jobs = trial.select(header["families"], header["groups"], mixed_drive=mix)
    out = []
    for job, record in zip(jobs, entries, strict=True):
        q = review.describe(job, header["policy"], record, relay_kind=kind)
        proof = record["telemetry"]["relay"]
        q.update(reserve(q, record["metrics"], kind))
        q.update(
            wait=proof["min_wait_ms"],
            queue=proof["peak_pending"],
            changed=proof["changed"],
            period=proof["max_period_error_ms"],
        )
        out.append(q)
    return header, out


def groups(h, rows):
    table = defaultdict(list)
    for r in rows:
        suffix = [""]
        if h.get("mixed_drive"):
            suffix.append(f"/torque_{r['drive']['torque_scale']:.2f}")
        for scale in suffix:
            for key in ("all", r["family"], r["family"] + "/" + r["terrain"]):
                table[key + scale].append(r)
    return table


def report(folder, baseline=None):
    h, rows = verified(folder)
    previous = None
    if baseline is not None:
        before, old = verified(baseline)
        require(
            h["input_sha"] == before["input_sha"]
            and h["policy"] == before["policy"]
            and before["relay"] == "direct"
            and h["relay"] != "direct",
            "need a paired direct replay",
        )
        previous = groups(before, old)
    table = {}
    for key, batch in groups(h, rows).items():
        stats = review.statistics(batch)
        stats.update(
            min_wait_ms=min(r["wait"] for r in batch),
            peak_pending=max(r["queue"] for r in batch),
            max_period_error_ms=max(r["period"] for r in batch),
            changed_jobs=sum(bool(r["changed"]) for r in batch),
            min_send_reserve_ms=min(
                (
                    r["decision_to_send_ms"]
                    for r in batch
                    if r["decision_to_send_ms"] is not None
                ),
                default=None,
            ),
            max_response_ms=max(
                (
                    r["decision_to_release_ms"]
                    for r in batch
                    if r["decision_to_release_ms"] is not None
                ),
                default=None,
            ),
        )
        if previous is not None:
            stats["pair"] = review.paired(previous[key], batch)
        table[key] = stats
    return dict(
        policy=h["policy"],
        relay=h["relay"],
        counts=table,
        input_sha=h["input_sha"],
        unresolved=[r for r in rows if r["outcome"] == "failed"],
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
    )


def run(a):
    meta = manifest(a.policy, a.suite, a.groups, a.workers, a.clock, a.mixed_drive)
    jobs = trial.select(a.suite, a.groups, mixed_drive=a.mixed_drive)
    trial.engine.build()
    t = time.perf_counter()
    plan = trial.profile(a.policy)
    trial.learn(a.bank, a.augment, plan)
    trial.assessor(a.bank, plan)
    trial.local_prior(a.bank, a.augment, plan)
    fn = partial(process, policy=a.policy, bank=a.bank, augment=a.augment, kind=a.clock)
    with (
        protocol.Log(a.out, meta) as log,
        ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool,
    ):
        for i, r in enumerate(pool.map(fn, jobs), 1):
            log.append(r)
            if i == 1 or i % 60 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {time.perf_counter() - t:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_subparsers(dest="mode", required=True)
    sim = action.add_parser("run", allow_abbrev=False)
    sim.add_argument("--policy", required=True, choices=trial.BRAKE)
    sim.add_argument("--clock", required=True, choices=clock.KINDS)
    sim.add_argument("--bank", required=True, type=Path)
    sim.add_argument("--augment", required=True, type=Path)
    sim.add_argument("--suite", required=True, choices=FAMILIES, nargs="+")
    sim.add_argument("--mixed-drive", action="store_true")
    sim.add_argument("--groups", type=int)
    sim.add_argument("--workers", type=int, choices=range(1, 13), default=3)
    sim.add_argument("--out", type=Path, required=True)
    review_parser = action.add_parser("review", allow_abbrev=False)
    review_parser.add_argument("path", type=Path)
    review_parser.add_argument("--pair", type=Path)
    review_parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("output must be new")
    if a.mode == "run":
        run(a)
    else:
        result = report(a.path, a.pair)
        with a.out.open("x", encoding="utf-8") as fh:
            print(protocol.pack(result), file=fh)
        for name, v in result["counts"].items():
            if "/" not in name:
                print(
                    name,
                    *(
                        str(k) + "=" + str(v[k])
                        for k in ("complete", "short", "hold", "failed")
                    ),
                    v["errors"],
                )


if __name__ == "__main__":
    main()

"""Offline M32/M33 paired trial. Both start at rest. Optional audited M32 records.
Any stored reference and the physical labels stay outside the control loop.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache, partial
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from sim import (
    stride_stream as stream,
    stride_plans as plans,
    stride_score as score,
    stride_pitch_hold as pitch,
    stride_route_check as parent,
    stride_return_cases as fresh,
    stride_return_trim as trim,
    stride_caution as bounds,
)
from tools import (
    hold_trial as old,
    hold_review as audit,
    pitch_review as checker,
    takeoff_trial as baseline,
    stride_trial as protocol,
    stride_review as review,
)
from tools.stream_review import same_sources

trial = old.trial
require = review.require
ARMS = ("m32", "m33")
PANELS = ("priority", "independent", *old.PANELS)
MEASURES = ("complete", "short", "hold", "failed")
NINE = (
    ("unseen", (607, 610, 611)),
    ("development", (53, 54, 167, 168)),
    ("blind", (186,)),
    ("reserve", (738,)),
)
RETURNS = (
    "a6b71bb8269c9942b0c7d5fb3862992e567a2e1b7aabc4e14a533ba221ebf79e",
    "7fc55954d2f8aa8d9d5314768d97efe7739d744be6c4ed0e66d7f98e0340d28b",
    "419f043a98d8cdad8524e94f1a10cba4d947d64eab94b4092a92d04edbea5249",
)


def panel(name):
    if name == "independent":
        a = fresh.jobs()
        require(
            baseline.reserve.signature(a) == fresh.FINGERPRINT, "unseen input changed"
        )
        return a
    if name == "priority":
        a = list(old.panel("screen"))
        for group, ids in NINE:
            source = old.panel(group)
            a.extend(source[j - 1] for j in ids)
        return a
    return old.panel(name)


def consistency(a, b):
    """Before any new return the fit, sensor history and nominal table agree."""
    # Fitters use tuples in memory, while the on-disk JSON record uses lists.
    # Canonicalize exactly as the log writer does, without rounding any value.
    a, b = json.loads(protocol.pack([a, b]))
    left, right = a["switch"], b["switch"]
    if b["reason"] == trim.REASON:
        require(
            b["req"] == 2510
            and right["evidence_ms"] == 2500
            and b["planned"] == 2
            and right["qualification"] is None
            and (a["req"] is None or a["req"] > 2510),
            "early protection displaced a decision",
        )
        check = [t for t in left["history_checks"] if t["at"] <= 250]
        require(
            check == right["history_checks"]
            and left["support_estimate"] == right["support_estimate"]
            and trim.precaution(left["support_estimate"][0], bounds.at_support(check)),
            "unsupported precaution",
        )
        return "early"
    require(
        left == right
        and (a["planned"], a["req"], a["reason"])
        == (b["planned"], b["req"], b["reason"]),
        "decision changed",
    )
    if b["req"] is None or b["req"] > 2510:
        require(
            not trim.precaution(
                right["support_estimate"][0], bounds.at_support(right["history_checks"])
            ),
            "skipped precaution",
        )
    if b["planned"] in (4, 6):
        return "return_" + str(b["planned"])
    require(a == dict(b, arm="m32"), "unchanged route diverged")
    return "unchanged"


def measure(job, times, kind, signals, policy):
    """No ground truth goes into the policy. Evaluate only after integration."""
    require(
        type(policy) is trim.M33 and policy.walk is pitch.full(),
        "wrong motion",
    )
    require(kind in ("direct", "anchored"), "invalid clock")
    baseline.base.check_grid(job, signals)
    cls = trial.dispatch.Queue if kind == "direct" else baseline.base.clock.Committed
    receiver = cls(policy, signals.channel)
    run = trial.engine.rollout(
        job.run, receiver, signals.even, signals.odd, job.variant, arrivals=times
    )
    sim = run.sim
    if sim.stop_time is None:
        receiver.finish()
    state = receiver.status()
    n, alert = state["planned_steps"], state["trigger_ms"]
    ref = path = pitch.full()
    if alert is not None:
        require(
            state["evidence_ms"] is not None
            and signals.channel.ready(state["evidence_ms"] // 5) <= alert,
            "unavailable observation",
        )
        if alert < 14000:
            steps, branch = trim.choice(alert // 10)
            require(
                n == steps and state["switched"] == (branch is not None),
                "different branch",
            )
            if branch is not None:
                path = branch
    require(
        np.array_equal(sim.controls, path[: len(sim.controls)]),
        "unexpected target history",
    )
    first, sent = plans.first(sim.controls, ref)
    end = sim.stop_time * 1000 if sim.stop_time is not None else len(sim.controls) * 10
    load = (
        score.hold_minimum(sim.loads, trial.arrived(sent, times, end))
        if n == 0
        else None
    )
    timing, _, applied = trial.timing(state, first, sent, times, end, load)
    baseline.base.audit.relay.reserve(
        dict(req=alert, applied=applied), dict(first_changed_goal_ms=sent), kind
    )
    quality = score.motion(run, n)
    lengths = run.audit["landing_exact_mm"]
    slip = run.audit["slip_exact_mm"]
    errors = set(
        quality["duration_reasons"]
        + trial.routes.exact_errors(lengths, slip, n)
        + timing
    )
    if alert is not None and n == 12 and state["switched"]:
        errors.add("pending_damping_check")
    return dict(
        arm="m33",
        arm_sha=plans.digest(sim.controls),
        outcome=baseline.base.outcome(n, errors, alert),
        errors=sorted(errors),
        planned=n,
        req=alert,
        reason=state["reason"],
        switch=state,
        applied=applied,
        sat=quality["saturation_substeps"],
        first_sat=run.extra()["first_sat_ms"],
        torque=max(run.audit["demand_Nm"]),
        dist=lengths,
        intervals=quality["intervals_ms"],
        twist=max(
            quality["peak_twist_deg"],
            quality["joined_twist_deg"],
            quality["filled"]["twist_deg"],
        ),
        slip=max(
            (
                v
                for v in (quality["peak_slip_mm"], slip, quality["filled"]["slip_mm"])
                if v is not None
            ),
            default=None,
        ),
        physical=quality,
        hardware_output=False,
    )


@lru_cache(maxsize=240)
def _expected(alert, samples):
    if alert is not None:
        require(
            type(alert) is int and 0 <= alert <= 14000 and not alert % 10,
            "unknown alert",
        )
    require(type(samples) is int and 0 <= samples <= 1400, "bad sample count")
    n, path = (
        trim.choice(alert // 10) if alert is not None and alert < 14000 else (12, None)
    )
    ref = pitch.full()
    selected = ref if path is None else path
    return (
        n,
        path is not None,
        plans.first(selected, ref),
        plans.digest(selected[:samples]),
    )


def command(row):
    sw = row["switch"]
    n, branch, fork, digest = _expected(row["req"], row["physical"]["samples"])
    require(
        row["planned"] == n
        and branch == sw["switched"]
        and row["arm_sha"] == digest
        and fork == (sw["fork_ms"], sw["tick_fork_ms"]),
        "target history mismatch",
    )
    if branch:
        require(row["req"] + 20 <= fork[0], "not enough warning")


def crosscheck(job, key, row, schedule):
    if key == "m32":
        return old.crosscheck(job, key, row, schedule)
    require(key == "m33" and row["arm"] == "m33", "unknown row")
    old.verify_arm("m32", dict(row, arm="m32"))
    command(row)
    available = checker.available
    t = old.prior
    sw, m = row["switch"], row["physical"]
    require(
        m["hardware_output"] is False
        and m["duration_reasons"] == score.reasons(m, row["planned"]),
        "inconsistent physics",
    )
    require(
        sw["trigger_ms"] == row["req"]
        and sw["reason"] == row["reason"]
        and sw["planned_steps"] == row["planned"],
        "misreported decision",
    )
    if row["req"] is not None:
        available(job.channel, sw["evidence_ms"], row["req"])
    limit = m["stop_s"] * 1000 if m["stop_s"] is not None else m["samples"] * 10
    applied = t.trial.arrived(sw["tick_fork_ms"], schedule, limit)
    require(row["applied"] == applied, "impossible delivery")
    require(
        m["saturation_substeps"] == row["sat"]
        and (row["sat"] == 0) == (row["first_sat"] is None),
        "inconsistent saturation",
    )
    require(
        row["intervals"] == m["intervals_ms"]
        and len(row["dist"]) == len(m["steps_mm"])
        and np.allclose(row["dist"], m["steps_mm"], rtol=0, atol=5.01e-6),
        "landing mismatch",
    )
    require(
        row["twist"]
        == max(m["peak_twist_deg"], m["joined_twist_deg"], m["filled"]["twist_deg"]),
        "twist mismatch",
    )
    require(
        all(
            row["slip"] >= v
            for v in (m["peak_slip_mm"], m["filled"]["slip_mm"])
            if v is not None
        ),
        "slip mismatch",
    )
    errors = set(
        m["duration_reasons"]
        + t.trial.routes.exact_errors(row["dist"], row["slip"], row["planned"])
    )
    require(errors <= set(row["errors"]), "dropped violation")


def pair(item, *, fit, kind):
    job, reference = item
    schedule, proof = baseline.base.clock.timeline(stream.delivery(job), kind)
    signals = stream.signals(job)
    model, kw = old.learn(fit)
    if reference is None:
        ref = old.measure(
            job, schedule, kind, signals, parent.M32(model, signals.stats, **kw)
        )
    else:
        require(
            reference["id"] == stream.identity(job) and reference["relay"] == proof,
            "reference input mismatch",
        )
        ref = reference["arms"]["m32"]
    new = measure(job, schedule, kind, signals, trim.M33(model, signals.stats, **kw))
    return dict(
        id=stream.identity(job),
        profile=job.family,
        cluster=job.run.case["cluster"],
        drive=asdict(job.run.drive),
        relay=proof,
        arms=dict(m32=ref, m33=new),
        route=consistency(ref, new),
        hardware_output=False,
    )


def counts(rows):
    return dict(
        n=len(rows),
        counts={k: dict(Counter(r["arms"][k]["outcome"] for r in rows)) for k in ARMS},
        errors={
            k: dict(Counter(e for r in rows for e in r["arms"][k]["errors"]))
            for k in ARMS
        },
        routes=dict(Counter(r["route"] for r in rows)),
        changes=dict(
            Counter(
                r["arms"]["m32"]["outcome"] + "->" + r["arms"]["m33"]["outcome"]
                for r in rows
            )
        ),
    )


def manifest(jobs, suite, workers, kind, reference_sha):
    h = old.manifest(jobs, suite, workers, kind)
    required = [plans.digest(trim.choice(k)[1]) for k in (251, 540, 600)]
    require(tuple(required) == RETURNS, "return signature changed")
    for file in (
        "sim/stride_return_trim.py",
        "sim/stride_return_cases.py",
        "tools/hold_review.py",
        "tools/return_trial.py",
    ):
        h["sources"][file] = sha256((protocol.ROOT / file).read_bytes()).hexdigest()
    h.update(
        policy="return_trim",
        arms=list(ARMS),
        reference=plans.digest(pitch.full()),
        candidate=plans.digest(pitch.full()),
        returns=required,
        archived_m32=reference_sha,
    )
    return h


def fingerprint(rows):
    return sha256(
        protocol.pack([(r["id"], r["relay"], r["arms"]["m32"]) for r in rows]).encode(
            "ascii"
        )
    ).hexdigest()


def inspect(folder):
    head, rows = review.read_log(folder)
    jobs = panel(head["suite"])
    ref = head["archived_m32"]
    if ref is not None:
        require(
            ref == fingerprint(rows) and head["suite"] in old.PANELS,
            "reference changed",
        )
    h = manifest(jobs, head["suite"], head["workers"], head["clock"], ref)
    if same_sources(h["sources"], head["sources"]):
        h["sources"] = head["sources"]
    require(h == head and len(jobs) == len(rows), "source mismatch")
    for job, r in zip(jobs, rows, strict=True):
        schedule, proof = baseline.base.clock.timeline(
            stream.delivery(job), head["clock"]
        )
        require(
            r["id"] == stream.identity(job)
            and r["relay"] == proof
            and r["profile"] == job.family
            and r["cluster"] == job.run.case["cluster"]
            and r["drive"] == asdict(job.run.drive)
            and r["hardware_output"] is False
            and set(r["arms"]) == set(ARMS),
            "bad input",
        )
        for k, v in r["arms"].items():
            crosscheck(job, k, v, schedule)
        require(
            r["route"] == consistency(r["arms"]["m32"], r["arms"]["m33"]),
            "route mismatch",
        )

    def group(key):
        return {
            k: counts([v for v in rows if v[key] == k])
            for k in sorted({v[key] for v in rows})
        }

    return dict(
        **counts(rows),
        profiles=group("profile"),
        by_route=group("route"),
        new_failures=[
            i
            for i, r in enumerate(rows, 1)
            if r["arms"]["m32"]["outcome"] != "failed"
            and r["arms"]["m33"]["outcome"] == "failed"
        ],
        limits={k: audit.describe([r["arms"][k] for r in rows]) for k in ARMS},
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
    )


def run(name, folder, fit, kind, workers, reference=None):
    require(
        name in PANELS
        and kind in ("direct", "anchored")
        and type(workers) is int
        and 1 <= workers <= 12,
        "invalid trial configuration",
    )
    require(not folder.exists(), "choose an unused output directory")
    jobs = panel(name)
    saved = [None] * len(jobs)
    ref = None
    if reference is not None:
        require(name in old.PANELS, "this group needs a fresh reference")
        report = audit.report(reference)
        require(report["cohort"] == name and report["clock"] == kind, "wrong baseline")
        _, saved = review.read_log(reference)
        ref = fingerprint(saved)
    h = manifest(jobs, name, workers, kind, ref)
    print(
        name,
        h["input_sha"],
        "from scratch" if ref is None else "reused M32 " + ref,
        flush=True,
    )
    start = time.monotonic()
    fn = partial(pair, fit=fit, kind=kind)
    with protocol.Log(folder, h) as log:
        trial.engine.build()
        old.learn(fit)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for i, row in enumerate(pool.map(fn, zip(jobs, saved, strict=True)), 1):
                log.append(row)
                if i % 24 == 0 or i in (1, len(jobs)):
                    print(
                        f"{i}/{len(jobs)} {time.monotonic() - start:.1f} s", flush=True
                    )
    report = inspect(folder)
    with (folder / "summary.json").open("x", encoding="ascii") as dst:
        print(protocol.pack(report), file=dst)
    print(
        report["counts"],
        report["changes"],
        "new failures",
        report["new_failures"],
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("review")
    c.add_argument("folder", type=Path)
    e = sub.add_parser("run")
    e.add_argument("--suite", choices=PANELS, required=True)
    e.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    e.add_argument("--clock", choices=("direct", "anchored"), default="direct")
    e.add_argument("--reference", type=Path)
    for k in ("fit", "out"):
        e.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    if a.cmd == "review":
        report = inspect(a.folder)
        require(
            json.loads((a.folder / "summary.json").read_bytes()) == report,
            "summary changed",
        )
        print(
            report["counts"], report["errors"], "new failures", report["new_failures"]
        )
        return
    run(a.suite, a.out, a.fit, a.clock, a.workers, a.reference)


if __name__ == "__main__":
    main()

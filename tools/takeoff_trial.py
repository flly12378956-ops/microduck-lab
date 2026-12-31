"""Matched offline trials on a separately calibrated early trajectory.

Never instantiate a physical transport. The input generator and evaluator
remain separate from the policy and its calibration.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache, partial
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from sim import stride_assist, stride_controller, stride_local
from sim import stride_takeoff as plan, stride_stream as stream, stride_cases as cases
from sim.drive_margin import DriveMargin
from tools import takeoff_fit as fit, unload_trial as base, stride_reserve as reserve

trial, protocol, require = base.trial, base.protocol, base.require
SEED = 943757123
FRESH = "31eea3fbfe151d44fb47a3ae1bed79e1ccbc656076a9790e683ea022b1094d04"
STAMPS = (
    "808475036f67595154f7022a7f42234eaa99670731542d5db21953e182385b85",
    "3e6b821518d188b361116abda34faa4832cf6ed3027746ead8a45f6149fb9717",
)
ARMS = ("m26", "m27", "m29")
PANELS = ("examples", "challenge", "reserve", "fresh", "edge")


def unseen():
    rng = np.random.default_rng(SEED)
    result = []
    for i in range(54):
        tag = ("center", "center", "front", "front", "jitter", "voltage")[i // 9]
        c = i % 9
        mass = round(float(rng.uniform(-48, 48)), 5)
        offset = rng.uniform(-0.60, 0.60, 3).round(6).tolist()
        if tag in ("front", "voltage"):
            mass = round(float(rng.uniform(32, 60)), 5)
            offset[0] = round(float(rng.uniform(0.4, 0.8)), 6)
        wide = tag == "jitter"
        mu = round(float(rng.uniform(0.73, 0.89)), 6) if wide else 0.8
        common = dict(cluster=i, delta_g=mass, trunk_shift_mm=offset, delay_ms=c, mu=mu)
        pulse = dict(
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
            pulse_shift_ms=int(rng.integers(-100, 101)),
        )
        channel = stream.Channel(
            int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2 if wide else 1
        )
        drive = (
            DriveMargin(0.9)
            if tag != "voltage"
            else DriveMargin(0.95, 0.94, 3300, 5400)
        )
        for rep in range(2):
            z = 2 * i + rep
            noise = dict(
                seed=SEED + 10000 + z,
                noise_dps=round(float(rng.uniform(0.22, 0.52 if wide else 0.42)), 6),
                rho=round(float(rng.uniform(0, 0.48 if wide else 0.30)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(6).tolist(),
                ramp=rng.uniform(-0.10, 0.10, 3).round(6).tolist(),
            )
            for k, floor in enumerate(cases.SURFACES):
                row = dict(common, terrain=floor, **noise)
                if floor == "pulse":
                    row.update(pulse)
                pair = (DriveMargin(), drive)
                for factor in pair if (k + z) % 2 == 0 else pair[::-1]:
                    task = cases.Run(tag, 3 * z + k + 1, row, factor)
                    result.append(
                        stream.Job(
                            tag, task, channel=channel, jitter=min(c, 2) if wide else 0
                        )
                    )
    return result


def panel(name):
    if name == "fresh":
        return unseen()
    if name == "examples":
        a = base.panel("reserve")
        return [a[i] for i in (0, 697, 714, 733)]
    if name in ("challenge", "reserve"):
        return base.panel(name)
    if name == "edge":
        return trial.select(["load", "supply", "rails"], None)
    raise ValueError("unknown panel")


@lru_cache(maxsize=1)
def learn(folder):
    x, ids, a = fit.read(folder / "basic", "basic")
    y, _, b = fit.read(folder / "broad", "broad")
    require((a, b) == STAMPS, "unrecognized M29 calibration")
    grid = fit.grid("basic")
    source = [grid[i - 1].case for i in ids]
    main = stride_controller.library(x)
    second = trial.phase_kernel.train(
        np.concatenate((x[::2], y[::2])), window=110, ridge=0.27, quadratic=1.0
    )
    support = stride_assist.fit(
        x[:, : stride_assist.N],
        [(r["delta_g"], r["trunk_shift_mm"][1]) for r in source],
    )
    forward = stride_local.fit_forward(
        x[:, : stride_local.FORWARD_N], [r["trunk_shift_mm"][0] for r in source]
    )
    return main, dict(
        second=second,
        assessor=support,
        forward=forward,
        prior=stride_local.templates(np.concatenate((x, y))),
        prefix=trial.dispatch.entry(main),
    )


def process(job, *, bank, augment, templates, kind):
    times, proof = base.clock.timeline(stream.delivery(job), kind)
    arms = {k: base.run_arm(k, job, times, kind, bank, augment) for k in ARMS[:-1]}
    signals = stream.signals(job)
    primary, kw = learn(templates)
    current = plan.M29(primary, signals.stats, **kw)
    arms["m29"] = base.measured("m29", job, times, kind, signals, current)
    for arm in ("m27", "m29"):
        r = arms[arm]
        if "pending_damping_check" in r["errors"]:
            if arm == "m27" and arms["m26"]["req"] == r["req"]:
                r["errors"].remove("pending_damping_check")
                arms[arm] = base.audit.damping_verdict(arms["m26"], r, r["post_load"])
            else:
                # No matched undamped control on the new motion. Never
                # promote this to completion or protective recovery.
                require(r["outcome"] == "failed", "unverified braking")
    return dict(
        id=stream.identity(job),
        profile=job.family,
        cluster=job.run.case["cluster"],
        drive=asdict(job.run.drive),
        arms=arms,
        relay=proof,
        hardware_output=False,
    )


def counts(rows):
    def column(k):
        return Counter(r["arms"][k]["outcome"] for r in rows)

    transitions = Counter(
        r["arms"]["m27"]["outcome"] + "->" + r["arms"]["m29"]["outcome"] for r in rows
    )
    return dict(
        n=len(rows),
        counts={k: dict(column(k)) for k in ARMS},
        changes=dict(transitions),
        errors={
            k: dict(Counter(e for r in rows for e in r["arms"][k]["errors"]))
            for k in ARMS
        },
    )


def summary(rows):
    by_profile = {
        tag: counts([r for r in rows if r["profile"] == tag])
        for tag in sorted({r["profile"] for r in rows})
    }
    return dict(
        **counts(rows),
        profiles=by_profile,
        hardware_output=False,
        real_motion_data=False,
        authorizes_motion=False,
    )


def manifest(jobs, suite, workers, kind):
    h = base.manifest(jobs, suite, workers, kind)
    src = fit.manifest("basic", workers)["sources"]
    h["sources"].update(src)
    h["sources"]["tools/takeoff_trial.py"] = base.sha256(
        (protocol.ROOT / "tools/takeoff_trial.py").read_bytes()
    ).hexdigest()
    h.update(
        policy="takeoff", reference=base.plans.digest(plan.full()), fit_sha=list(STAMPS)
    )
    return h


def inspect(folder):
    header, rows = base.history.read_log(folder)
    name = header["suite"]
    jobs = panel(name)
    h = manifest(jobs, name, header["workers"], header["clock"])
    if base.audit.review.same_sources(h["sources"], header["sources"]):
        h["sources"] = header["sources"]
    require(h == header and len(jobs) == len(rows), "source mismatch")
    for j, r in zip(jobs, rows, strict=True):
        require(
            r["id"] == stream.identity(j)
            and r["drive"] == asdict(j.run.drive)
            and r["profile"] == j.family
            and r["cluster"] == j.run.case["cluster"]
            and r["hardware_output"] is False,
            "input mismatch",
        )
        for name in ARMS:
            a = r["arms"][name]
            require(a["hardware_output"] is False and a["arm"] == name, "arm mismatch")
            if a["outcome"] == "damped":
                require(
                    name == "m27"
                    and a["planned"] == 12
                    and a["req"] is not None
                    and not a["errors"]
                    and a["after"] == 0
                    and a["post_load"] > 1
                    and a["move"] <= r["arms"]["m26"]["move"],
                    "invalid damper",
                )
            else:
                require(
                    base.outcome(a["planned"], a["errors"], a["req"]) == a["outcome"],
                    "invented success",
                )
            if a["outcome"] == "complete":
                require(
                    a["sat"] == 0
                    and a["twist"] <= 0.5
                    and a["slip"] <= 2
                    and len(a["dist"]) == 12
                    and min(a["dist"]) >= 20
                    and len(a["intervals"]) == 11
                    and max(a["intervals"]) <= 700
                    and not a["physical"]["duration_reasons"],
                    "limits violated",
                )
    return summary(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--suite", choices=PANELS, required=True)
    p.add_argument("--clock", choices=("direct", "anchored"), default="direct")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    for name in ("bank", "augment", "templates", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("output must be new")
    jobs = panel(a.suite)
    h = manifest(jobs, a.suite, a.workers, a.clock)
    require(a.suite != "fresh" or h["input_sha"] == FRESH, "fresh cohort drift")
    print(a.suite, h["input_sha"], flush=True)
    start = time.monotonic()
    fn = partial(
        process, bank=a.bank, augment=a.augment, templates=a.templates, kind=a.clock
    )
    with protocol.Log(a.out, h) as log:
        reserve.warmup(a.bank, a.augment)
        learn(a.templates)
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
            for i, row in enumerate(pool.map(fn, jobs), 1):
                log.append(row)
                if i == 1 or i % 20 == 0 or i == len(jobs):
                    print(
                        f"{i}/{len(jobs)} {time.monotonic() - start:.1f} s", flush=True
                    )
    report = inspect(a.out)
    with (a.out / "summary.json").open("x", encoding="ascii") as dst:
        print(protocol.pack(report), file=dst)
    print(report["counts"], flush=True)


if __name__ == "__main__":
    main()

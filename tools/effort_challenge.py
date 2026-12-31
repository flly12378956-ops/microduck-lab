"""Paired fixed-motion experiment. Simulation truth is used only for scoring."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np

from sim import stride_compact as motion, stride_cases as cases, stride_stream as stream
from sim import stride_relay as relay, stride_sealed, stride_score as score
from sim.drive_margin import DriveMargin
from tools import (
    takeoff_trial,
    unload_trial,
    stride_reserve as reserve,
    stride_trial as protocol,
    stride_review as review,
)

require = review.require
trial = unload_trial.trial
SEED = 1349064419
FINGERPRINT = "727c17f1bcd9fdbecbf1ccbd2dfb90c94e2da3551bb17e416727e04adaa3281d"
PANELS = ("forward", "repeat", "reserve", "new", "edge", "examples")
ARMS = ("j4", "j5")


def new_jobs():
    """36 different bodies. No sensor repetition since control is fixed."""
    g = np.random.default_rng(SEED)
    for i in range(36):
        tag = ("level_mix", "advance", "sag", "jitter")[i // 9]
        delay = i % 9
        high = tag in ("advance", "sag")
        mass = round(float(g.uniform(32, 60) if high else g.uniform(-48, 48)), 5)
        shift = g.uniform(-0.6, 0.6, 3).round(6).tolist()
        if high:
            shift[0] = round(float(g.uniform(0.40, 0.8)), 6)
        noisy = tag == "jitter"
        mu = round(float(g.uniform(0.73, 0.89)), 6) if noisy else 0.80
        terrain_data = dict(
            pulse_mu=round(float(g.uniform(0.555, 0.675)), 6),
            pulse_shift_ms=int(g.integers(-100, 101)),
        )
        for k, t in enumerate(cases.SURFACES):
            settings = dict(
                cluster=i,
                terrain=t,
                delay_ms=delay,
                mu=mu,
                delta_g=mass,
                trunk_shift_mm=shift,
            )
            if t == "pulse":
                settings.update(terrain_data)
            drive = (
                DriveMargin(0.95, 0.94, 3300, 5400)
                if tag == "sag"
                else DriveMargin(0.90)
            )
            pair = (DriveMargin(), drive)
            for d in pair if (i + k) % 2 == 0 else pair[::-1]:
                run = cases.Run(tag, 3 * i + k + 1, settings, d)
                yield stream.Job(tag, run, jitter=min(2, delay) if noisy else 0)


def inputs(name):
    if name == "new":
        return list(new_jobs())
    if name == "examples":
        q = unload_trial.challenge()
        return [q[i] for i in (52, 53, 86, 87)]
    if name == "edge":
        return takeoff_trial.panel("edge")
    if name == "reserve":
        rows = stride_sealed.jobs()
    elif name == "repeat":
        rows = takeoff_trial.panel("fresh")
    elif name == "forward":
        rows = unload_trial.challenge()
    else:
        raise ValueError("unknown panel")
    # Each background in these older panels appears twice for gyro noise.
    # Only the first draw is relevant to a fixed open-loop run.
    return [row for i, row in enumerate(rows) if i % 12 < 6]


def manifest(name, kind, workers):
    if kind not in ("direct", "anchored"):
        raise ValueError("unsupported arrival clock")
    rows = inputs(name)
    if name == "new":
        require(reserve.signature(rows) == FINGERPRINT, "changed cohort")
    refs = {p: motion.plans.digest(motion.table(p)) for p in ARMS}
    src = trial.sources("m26")
    for f in (
        "sim/stride_compact.py",
        "sim/stride_effort_mild.py",
        "sim/stride_effort_full.py",
        "sim/stride_effort.py",
        "sim/stride_sealed.py",
        "sim/stride_relay.py",
        "tools/takeoff_trial.py",
        "tools/unload_trial.py",
        "tools/effort_challenge.py",
        "tools/stride_reserve.py",
        "sim/drive_margin.py",
    ):
        src[f] = sha256((protocol.ROOT / f).read_bytes()).hexdigest()
    return dict(
        suite=name,
        expected=len(rows),
        clock=kind,
        workers=workers,
        reference=refs,
        inputs=reserve.signature(rows),
        sources=src,
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
        protective_return=False,
        uses_gyro=False,
        mujoco=trial.engine.mj.__version__,
        numpy=np.__version__,
    )


def run(job, times, profile):
    w = motion.table(profile)
    silent = np.zeros((1400, 3))
    tested = trial.engine.rollout(
        job.run, score.Fixed(w), silent, silent, job.variant, arrivals=times
    )
    sim = tested.sim
    require(np.array_equal(w[: len(sim.controls)], sim.controls), "motion changed")
    m = score.motion(tested, 12)
    d = tested.audit["landing_exact_mm"]
    slip = tested.audit["slip_exact_mm"]
    reasons = set(m["duration_reasons"] + trial.routes.exact_errors(d, slip, 12))
    twist = max(m["peak_twist_deg"], m["joined_twist_deg"], m["filled"]["twist_deg"])
    worst = max(
        (z for z in (m["peak_slip_mm"], m["filled"]["slip_mm"], slip) if z is not None),
        default=None,
    )
    if not reasons:
        require(
            len(d) == 12
            and min(d) >= 20
            and len(m["intervals_ms"]) == 11
            and max(m["intervals_ms"]) <= 700
            and twist <= 0.50
            and worst <= 2
            and sim.saturated == 0
            and len(sim.controls) == 1400,
            "inconsistent physical result",
        )
    return dict(
        complete=not reasons,
        errors=sorted(reasons),
        sides=m["sides"],
        steps=d,
        intervals=m["intervals_ms"],
        twist=twist,
        slip=worst,
        saturation=sim.saturated,
        first_sat_ms=tested.extra()["first_sat_ms"],
        peak_Nm=max(tested.audit["demand_Nm"]),
        warnings=m["warnings"],
        rest=m["rest_tail"],
        stop_s=sim.stop_time,
        dx_mm=m["dx_mm"],
        dy_mm=m["dy_mm"],
        passed_targets=len(sim.controls),
    )


def pair(job, *, kind):
    times, proof = relay.timeline(stream.delivery(job), kind)
    return dict(
        id=stream.identity(job),
        profile=job.family,
        cluster=job.run.case["cluster"],
        terrain=job.run.case["terrain"],
        drive=asdict(job.run.drive),
        relay=proof,
        arms={p: run(job, times, p) for p in ARMS},
    )


def describe(rows):
    def metrics(p):
        data = [r["arms"][p] for r in rows]
        return dict(
            complete=sum(x["complete"] for x in data),
            errors=dict(Counter(e for x in data for e in x["errors"])),
            peak_Nm=max(x["peak_Nm"] for x in data),
            max_twist=max(x["twist"] for x in data),
            max_slip=max(
                (x["slip"] for x in data if x["slip"] is not None), default=None
            ),
            min_step=min((d for x in data for d in x["steps"]), default=None),
            max_gap=max((v for x in data for v in x["intervals"]), default=None),
        )

    change = [
        int(r["arms"]["j5"]["complete"]) - int(r["arms"]["j4"]["complete"])
        for r in rows
    ]
    return dict(
        n=len(rows),
        gain=change.count(1),
        loss=change.count(-1),
        **{k: metrics(k) for k in ARMS},
    )


def summary(rows):
    groups = sorted({r["profile"] for r in rows})
    return dict(
        all=describe(rows),
        groups={k: describe([r for r in rows if r["profile"] == k]) for k in groups},
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
        uses_gyro=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--suite", choices=PANELS, required=True)
    p.add_argument("--clock", choices=("direct", "anchored"), default="direct")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("output must be new")
    work = inputs(a.suite)
    h = manifest(a.suite, a.clock, a.workers)
    trial.engine.build()
    print(h["inputs"], h["reference"], flush=True)
    start = time.monotonic()
    with (
        protocol.Log(a.out, h) as store,
        ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool,
    ):
        for i, result in enumerate(pool.map(partial(pair, kind=a.clock), work), 1):
            store.append(result)
            if i == 1 or i % 24 == 0 or i == len(work):
                print(i, len(work), round(time.monotonic() - start, 2), flush=True)
    actual, rows = review.read_log(a.out)
    require(
        h == actual and [r["id"] for r in rows] == [stream.identity(j) for j in work],
        "invalid output",
    )
    result = summary(rows)
    with (a.out / "summary.json").open("x", encoding="ascii") as dst:
        print(protocol.pack(result), file=dst)
    print(result["all"], flush=True)


if __name__ == "__main__":
    main()

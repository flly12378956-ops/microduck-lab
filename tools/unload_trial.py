"""M28 paired shadow experiment. No actuator output or real device access."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from sim import stride_unload as exp, stride_focus as m26, stride_caution as m27
from sim import stride_cases as cases, stride_stream as stream, stride_score as score
from sim import stride_plans as plans, stride_relay as clock
from tools import (
    caution_trial as audit,
    stride_reserve as reserve,
    stream_trial as trial,
)
from tools import stride_trial as protocol, stride_review as history
from sim.drive_margin import DriveMargin

require = history.require
SEED = 748024151
ARMS = ("m26", "m27", "m28")


def challenge():
    """New forward-load challenge, not training. 27 bodies x 2 x 3 x 2."""
    g = np.random.default_rng(SEED)
    out = []
    for group in range(27):
        profile = dict(
            cluster=group,
            delay_ms=group % 9,
            mu=0.8,
            delta_g=round(g.uniform(32, 50), 4),
            trunk_shift_mm=[
                round(g.uniform(0.40, 0.65), 5),
                *g.uniform(-0.45, 0.45, 2).round(5).tolist(),
            ],
        )
        pulse = dict(
            pulse_mu=round(g.uniform(0.58, 0.65), 6),
            pulse_shift_ms=int(g.integers(-70, 71)),
        )
        channel = stream.Channel(int(g.integers(2, 7)), int(g.integers(1, 3)), 1)
        for draw in range(2):
            n = 2 * group + draw
            obs = dict(
                seed=SEED + 10000 + n,
                noise_dps=round(g.uniform(0.22, 0.42), 5),
                bias=g.uniform(-0.4, 0.4, 3).round(5).tolist(),
                ramp=g.uniform(-0.1, 0.1, 3).round(5).tolist(),
                rho=round(g.uniform(0, 0.3), 5),
            )
            for k, terrain in enumerate(cases.SURFACES):
                data = dict(profile, **obs, terrain=terrain)
                if terrain == "pulse":
                    data.update(pulse)
                for level in (1.0, 0.9) if (k + n) % 2 == 0 else (0.9, 1.0):
                    run = cases.Run(
                        "forward", 3 * n + k + 1, data, DriveMargin(torque_scale=level)
                    )
                    out.append(stream.Job("forward", run, channel=channel))
    return out


def panel(name):
    if name == "challenge":
        return challenge()
    if name == "reserve":
        return reserve.sealed.jobs()
    if name not in ("examples", "development"):
        raise ValueError("unknown panel")
    base = trial.select(["replica", "variable"], None, mixed_drive=True)
    if name == "examples":
        return [base[i] for i in (738, 780, 1698)]
    extra = trial.select(["confirm", "stress"], None, mixed_drive=True)
    return base[738:756] + base[882:888] + extra[468:474]


def outcome(n, reasons, alarm):
    if n == 12 and alarm is not None:
        return "failed"
    return trial.label(n, reasons, True)


def init_policy(arm, signals, bank, augment):
    if arm == "m26":
        return trial.controller("m26", bank, augment, signals.stats)
    if arm == "m27":
        return audit.controller(bank, augment, signals.stats)
    require(arm == "m28", "unknown policy")
    primary, second, entry = trial.learn(bank, augment, "m26")
    prior, forward = trial.local_prior(bank, augment, "m26")
    return exp.M28(
        primary,
        signals.stats,
        second=second,
        assessor=trial.assessor(bank, "m26"),
        prefix=entry,
        prior=prior,
        forward=forward,
    )


def check_grid(job, signals):
    """Two interleaved historical 100 Hz draws and native 200 Hz are distinct."""
    expected = 2 if job.family in ("load", "supply") else 1
    require(
        type(signals.stats.lag_ticks) is int and signals.stats.lag_ticks == expected,
        "unexpected IMU correlation interval for this cohort",
    )


def run_arm(arm, job, times, kind, bank, augment):
    signals = stream.signals(job)
    check_grid(job, signals)
    v = init_policy(arm, signals, bank, augment)
    return measured(arm, job, times, kind, signals, v)


def measured(arm, job, times, kind, signals, v):
    """Integrate an already fitted policy, keeping a single common evaluator."""
    require(kind in ("direct", "anchored"), "unknown relay")
    check_grid(job, signals)
    if arm == "m29":
        from sim import stride_takeoff as early

        require(type(v) is early.M29, "expected the calibrated takeoff policy")
    else:
        require(arm in ARMS, "unknown policy")
    cls = trial.dispatch.Queue if kind == "direct" else clock.Committed
    control = cls(v, signals.channel)
    run = trial.engine.rollout(
        job.run, control, signals.even, signals.odd, job.variant, arrivals=times
    )
    sim = run.sim
    if sim.stop_time is None:
        control.finish()
    state = control.status()
    n = state["planned_steps"]
    alert = state["trigger_ms"]
    activated = bool(getattr(v, "relieved", False))
    ref = exp.reference(alert) if activated else m26.full()
    if arm == "m29":
        ref = early.full()
    require(v.walk is ref, "unrecognized walk")
    path = ref
    if alert is not None and alert < 14000:
        choose = (
            exp.option if activated else (m26.choice if arm == "m26" else m27.choice)
        )
        if arm == "m29":
            choose = early.choice
        steps, branch = choose(alert // 10)
        require(
            n == steps and state["switched"] == (branch is not None),
            "unexpected return",
        )
        if branch is not None:
            path = branch
    require(
        np.array_equal(sim.controls, path[: len(sim.controls)]),
        "actual transmitted trace",
    )
    first, sent = plans.first(sim.controls, ref)
    end = sim.stop_time * 1000 if sim.stop_time is not None else len(sim.controls) * 10
    load = (
        score.hold_minimum(sim.loads, trial.arrived(sent, times, end))
        if n == 0
        else None
    )
    timing, _, applied = trial.timing(state, first, sent, times, end, load)
    audit.relay.reserve(
        dict(req=alert, applied=applied), dict(first_changed_goal_ms=sent), kind
    )
    if activated:
        require(alert is None or alert > 4330, "late decision")
        require(signals.channel.ready(863) <= 4330, "missing gyro prefix")
    if alert is not None:
        require(
            state["evidence_ms"] is not None
            and signals.channel.ready(state["evidence_ms"] // 5) <= alert,
            "future alarm",
        )
    quality = score.motion(run, n)
    lengths = run.audit["landing_exact_mm"]
    slip = run.audit["slip_exact_mm"]
    errors = set(
        quality["duration_reasons"]
        + trial.routes.exact_errors(lengths, slip, n)
        + timing
    )
    # In this study an alarm on a twelve-step plan is never a clean completion.
    moved = after = post = None
    if alert is not None:
        xy = sim.qpos[alert // 10 :, :2]
        if len(xy):
            moved = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000)
        after = sum(z["ms"] >= alert for z in quality["landings"])
        if n == 12 and state["switched"]:
            if len(sim.loads) > alert:
                post = float(sim.loads[alert:].min())
            errors.add("pending_damping_check")
    times_changed = plans.first(sim.controls, m26.full())[1]
    return dict(
        arm=arm,
        activated=activated,
        arm_sha=plans.digest(sim.controls),
        outcome=outcome(n, errors, alert),
        errors=sorted(errors),
        planned=n,
        req=alert,
        reason=state["reason"],
        switch=state,
        applied=applied,
        correction_ms=trial.arrived(times_changed, times, end)
        if activated and times_changed == 4960
        else None,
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
                x
                for x in (quality["peak_slip_mm"], slip, quality["filled"]["slip_mm"])
                if x is not None
            ),
            default=None,
        ),
        physical=quality,
        post_load=post,
        move=moved,
        after=after,
        hardware_output=False,
    )


def process(job, *, bank, augment, kind="direct"):
    times, proof = clock.timeline(stream.delivery(job), kind)
    arms = {k: run_arm(k, job, times, kind, bank, augment) for k in ARMS}
    old = arms["m26"]
    mid = arms["m27"]
    alt = arms["m28"]
    for k in ("m27", "m28"):
        r = arms[k]
        if "pending_damping_check" in r["errors"] and old["req"] == r["req"]:
            r["errors"].remove("pending_damping_check")
            arms[k] = audit.damping_verdict(old, r, r["post_load"])
    mid, alt = arms["m27"], arms["m28"]
    require(
        (mid["reason"] == m27.FRONT) == alt["activated"], "conditioning did not match"
    )
    if not alt["activated"]:
        require(
            protocol.pack(dict(mid, arm="m28")) == protocol.pack(alt),
            "change outside selected window",
        )
    else:
        require(
            mid["req"] == 4330
            and mid["switch"]["longitudinal_mm"] == alt["switch"]["longitudinal_mm"]
            and mid["switch"]["support_estimate"] == alt["switch"]["support_estimate"],
            "different prefix",
        )
    return dict(
        id=stream.identity(job),
        profile=job.family,
        cluster=job.run.case["cluster"],
        drive=job.run.drive.torque_scale,
        relay=proof,
        arms=arms,
        hardware_output=False,
    )


def summary(rows):
    def counts(batch):
        return {k: dict(Counter(x["arms"][k]["outcome"] for x in batch)) for k in ARMS}

    transitions = Counter(
        (x["arms"]["m26"]["outcome"], x["arms"]["m28"]["outcome"]) for x in rows
    )
    active = [r for r in rows if r["arms"]["m28"]["activated"]]
    changed = [r for r in active if r["arms"]["m28"]["correction_ms"] is not None]
    return dict(
        n=len(rows),
        counts=counts(rows),
        selected=len(active),
        applied=len(changed),
        selected_counts=counts(active),
        changes={"->".join(k): v for k, v in transitions.items()},
        errors={
            k: dict(Counter(e for r in rows for e in r["arms"][k]["errors"]))
            for k in ARMS
        },
        hardware_output=False,
        authorizes_motion=False,
    )


def manifest(jobs, suite, workers, kind):
    src = trial.sources("m26")
    for name in (
        *audit.FILES,
        "sim/stride_sealed.py",
        "sim/stride_unload.py",
        "tools/unload_trial.py",
    ):
        src[name] = sha256((protocol.ROOT / name).read_bytes()).hexdigest()
    return dict(
        policy="unload",
        suite=suite,
        expected=len(jobs),
        reference=plans.digest(exp.active()),
        workers=workers,
        clock=kind,
        input_sha=reserve.signature(jobs),
        sources=src,
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--suite",
        choices=("examples", "development", "challenge", "reserve"),
        required=True,
    )
    p.add_argument("--workers", type=int, choices=range(1, 13), default=3)
    p.add_argument("--clock", choices=("direct", "anchored"), default="direct")
    for k in ("bank", "augment", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("output must be new")
    jobs = panel(a.suite)
    h = manifest(jobs, a.suite, a.workers, a.clock)
    print(a.suite, h["input_sha"], flush=True)
    fn = partial(process, bank=a.bank, augment=a.augment, kind=a.clock)
    start = time.monotonic()
    with protocol.Log(a.out, h) as log:
        reserve.warmup(a.bank, a.augment)
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
            for i, r in enumerate(pool.map(fn, jobs), 1):
                log.append(r)
                if i == 1 or i % 20 == 0 or i == len(jobs):
                    print(
                        f"{i}/{len(jobs)} {time.monotonic() - start:.1f} s", flush=True
                    )
    hh, rows = history.read_log(a.out)
    require(
        h == hh and [r["id"] for r in rows] == [stream.identity(j) for j in jobs],
        "wrong results",
    )
    report = summary(rows)
    with (a.out / "summary.json").open("x", encoding="ascii") as f:
        print(protocol.pack(report), file=f)
    print(report, flush=True)


if __name__ == "__main__":
    main()

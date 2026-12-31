"""Paired M29/M30 R2 experiment. Replays every arm from zero without hardware."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache, partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from sim import (
    stride_assist,
    stride_controller,
    stride_local,
    stride_plans as plans,
    stride_stream as stream,
    stride_score as score,
    stride_pitch_cases as inputs,
    stride_pitch_window as pitch,
    stride_takeoff as old,
)
from tools import (
    pitch_fit as fit,
    takeoff_trial as baseline,
    stride_trial as protocol,
    stride_review as review,
)
from tools.stream_review import same_sources

trial = baseline.trial
ARM_NAMES = ("m29", "m30")
PANELS = (
    "saturation",
    "development",
    "reserve",
    "challenge",
    "edge",
    "blind",
    "examples",
)
SATURATION = (542, 543, 546, 547, 550, 551, 595, 598, 599, 602, 603, 606, 607, 610, 611)
STAMPS = (
    "694530b9ee1ebe4a0b3f4108b5fc57c3bbce605d8cdcff87791e8548d351dcf0",
    "d3496e6782e8ff3378366cdb760a3a5db226e09feeb1c8b0239367acb7cac059",
)
require = review.require


def panel(name):
    if name == "blind":
        rows = inputs.jobs()
        require(baseline.reserve.signature(rows) == inputs.FINGERPRINT, "input drift")
        return rows
    if name in ("development", "saturation"):
        rows = baseline.panel("fresh")
        require(
            baseline.reserve.signature(rows) == baseline.FRESH,
            "changed development panel",
        )
        return [rows[x - 1] for x in SATURATION] if name == "saturation" else rows
    if name not in PANELS:
        raise ValueError("unknown panel")
    return baseline.panel(name)


@lru_cache(maxsize=1)
def learn(folder):
    """Fit the existing gyro estimator using only M30 calibration motion."""
    x, ids, a = fit.read(folder, "basic")
    y, _, b = fit.read(folder, "broad")
    require((a, b) == STAMPS, "unexpected pitch calibration")
    rows = fit.baseline.grid("basic")
    labels = [rows[i - 1].case for i in ids]
    main = stride_controller.library(x)
    return main, dict(
        second=trial.phase_kernel.train(
            np.concatenate((x[::2], y[::2])), window=110, ridge=0.27, quadratic=1.0
        ),
        assessor=stride_assist.fit(
            x[:, : stride_assist.N],
            [(r["delta_g"], r["trunk_shift_mm"][1]) for r in labels],
        ),
        forward=stride_local.fit_forward(
            x[:, : stride_local.FORWARD_N], [r["trunk_shift_mm"][0] for r in labels]
        ),
        prior=stride_local.templates(np.concatenate((x, y))),
        prefix=trial.dispatch.entry(main),
    )


def measure(job, times, kind, signals, policy):
    """No ground truth goes into the policy. Evaluate only after integration."""
    require(type(policy) is pitch.M30 and policy.walk is pitch.full(), "wrong motion")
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
            steps, branch = pitch.choice(alert // 10)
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
        arm="m30",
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


def verify_arm(name, v):
    """Cross-check labels including holds and short selections, not just success."""
    n, reason = v["planned"], v["errors"]
    physical = v["physical"]
    if name not in ARM_NAMES or name != v["arm"] or v["hardware_output"] is not False:
        raise ValueError("unexpected arm")
    if v["outcome"] != baseline.base.outcome(n, reason, v["req"]):
        raise ValueError("false result label")
    if v["outcome"] == "failed":
        return
    valid = (
        v["sat"] == physical["saturation_substeps"] == 0
        and v["first_sat"] is None
        and 0 <= v["twist"] <= 0.5
        and 0 <= v["slip"] <= 2
        and len(v["dist"]) == n
        and all(np.isfinite(x) and x >= 20 for x in v["dist"])
        and len(v["intervals"]) == max(0, n - 1)
        and all(1 <= x <= 700 for x in v["intervals"])
        and physical["sides"] == "RL" * (n // 2) + "R" * (n % 2)
        and physical["samples"] == 1400
        and physical["warnings"] == 0
        and physical["stop_s"] is None
        and physical["rest_tail"]["quiet_diagnostic"]
        and not physical["duration_reasons"]
        and ((n == 12) == (v["req"] is None))
    )
    if not valid:
        raise ValueError("invalid passes or stops")


def pair(job, *, before, after, kind):
    times, proof = baseline.base.clock.timeline(stream.delivery(job), kind)
    sig = stream.signals(job)
    a, kw = baseline.learn(before)
    a0 = baseline.base.measured(
        "m29", job, times, kind, sig, old.M29(a, sig.stats, **kw)
    )
    b, kw = learn(after)
    a1 = measure(job, times, kind, sig, pitch.M30(b, sig.stats, **kw))
    arms = {"m29": a0, "m30": a1}
    for name, v in arms.items():
        verify_arm(name, v)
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
    arms = [r["arms"] for r in rows]
    return dict(
        n=len(rows),
        counts={k: dict(Counter(r[k]["outcome"] for r in arms)) for k in ARM_NAMES},
        errors={
            k: dict(Counter(e for r in arms for e in r[k]["errors"])) for k in ARM_NAMES
        },
        changes=dict(
            Counter(r["m29"]["outcome"] + "->" + r["m30"]["outcome"] for r in arms)
        ),
    )


def manifest(rows, name, workers, kind):
    head = baseline.manifest(rows, name, workers, kind)
    head["sources"].update(fit.manifest("basic", workers)["sources"])
    for f in ("sim/stride_pitch_cases.py", "tools/pitch_trial.py"):
        head["sources"][f] = sha256((protocol.ROOT / f).read_bytes()).hexdigest()
    head.update(
        policy="pitch_window",
        arms=list(ARM_NAMES),
        candidate=plans.digest(pitch.full()),
        pitch_fit_sha=list(STAMPS),
        numpy=np.__version__,
        mujoco=trial.engine.mj.__version__,
    )
    return head


def inspect(folder):
    head, rows = review.read_log(folder)
    jobs = panel(head["suite"])
    expected = manifest(jobs, head["suite"], head["workers"], head["clock"])
    if same_sources(expected["sources"], head["sources"]):
        expected["sources"] = head["sources"]
    require(head == expected and len(jobs) == len(rows), "wrong input or source")
    for job, row in zip(jobs, rows, strict=True):
        require(
            row["id"] == stream.identity(job)
            and row["profile"] == job.family
            and row["cluster"] == job.run.case["cluster"]
            and row["hardware_output"] is False
            and row["drive"] == asdict(job.run.drive)
            and set(row["arms"]) == set(ARM_NAMES),
            "different row",
        )
        _, proof = baseline.base.clock.timeline(stream.delivery(job), head["clock"])
        require(proof == row["relay"], "different delivery")
        for name, arm in row["arms"].items():
            verify_arm(name, arm)
    groups = sorted({r["profile"] for r in rows})
    return dict(
        **counts(rows),
        profiles={k: counts([r for r in rows if r["profile"] == k]) for k in groups},
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--suite", choices=PANELS, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--clock", choices=("direct", "anchored"), default="direct")
    for k in ("before", "after", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("choose an unused output folder")
    jobs = panel(a.suite)
    h = manifest(jobs, a.suite, a.workers, a.clock)
    print(a.suite, h["input_sha"], flush=True)
    fn = partial(pair, before=a.before, after=a.after, kind=a.clock)
    start = time.monotonic()
    with protocol.Log(a.out, h) as log:
        trial.engine.build()
        baseline.learn(a.before)
        learn(a.after)
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
            for i, row in enumerate(pool.map(fn, jobs), 1):
                log.append(row)
                if i % 20 == 0 or i in (1, len(jobs)):
                    print(
                        f"{i}/{len(jobs)} {time.monotonic() - start:.1f} s", flush=True
                    )
    report = inspect(a.out)
    with (a.out / "summary.json").open("x", encoding="ascii") as dst:
        print(protocol.pack(report), file=dst)
    print(report["counts"], report["errors"], flush=True)


if __name__ == "__main__":
    main()

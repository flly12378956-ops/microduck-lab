"""Matched M30/M31/M32 R2 study. Replays every arm from zero without hardware."""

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
    stride_hold_cases as inputs,
    stride_pitch_hold as pitch,
    stride_route_check as alternate,
)
from tools import (
    hold_fit as fit,
    pitch_trial as prior,
    pitch_review as checker,
    takeoff_trial as baseline,
    stride_trial as protocol,
    stride_review as review,
)
from tools.stream_review import same_sources

trial = baseline.trial
ARM_NAMES = ("m30", "m31", "m32")
PANELS = ("screen", "unseen", "blind", "development", "reserve", "edge", "challenge")
REGRESSIONS = (
    183,
    186,
    189,
    192,
    195,
    198,
    201,
    207,
    327,
    330,
    333,
    336,
    339,
    342,
    345,
    351,
)
STAMPS = (
    "414b3c2399942a93710d08ad208af293563d4bedd324fdd16d255de48082eea3",
    "77e29cce8abd0c971b5e191c16c416bdb823df90e04c09a2b76c9d24fb745595",
)
require = review.require


def panel(name):
    if name == "unseen":
        rows = inputs.jobs()
        require(baseline.reserve.signature(rows) == inputs.FINGERPRINT, "input drift")
        return rows
    if name == "screen":
        edge, other, old = map(prior.panel, ("edge", "challenge", "blind"))
        return (
            [edge[n - 1] for n in REGRESSIONS]
            + [other[58]]
            + prior.panel("saturation")
            + [old[i - 1] for i in (63, 115, 206, 350)]
        )
    if name not in PANELS:
        raise ValueError("unknown panel")
    return prior.panel(name)


@lru_cache(maxsize=1)
def learn(folder):
    """Fit the existing gyro estimator using only M31 calibration motion."""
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
    require(
        type(policy) in (pitch.M31, alternate.M32) and policy.walk is pitch.full(),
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
        arm="m31" if type(policy) is pitch.M31 else "m32",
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


@lru_cache(maxsize=240)
def _expected(alert, samples):
    if alert is not None:
        require(
            type(alert) is int and 0 <= alert <= 14000 and not alert % 10,
            "unknown alert",
        )
    require(type(samples) is int and 0 <= samples <= 1400, "bad sample count")
    n, path = (
        pitch.choice(alert // 10) if alert is not None and alert < 14000 else (12, None)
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


def comparable(a, b, channel):
    """M32 may differ only when the original 4.33 s M31 choice was qualified."""
    left, right = a["switch"], b["switch"]
    require("qualification" in right, "missing advisory log")
    selected = right["qualification"]
    if a["reason"] in alternate.ADVISORIES:
        require(a["req"] == 4330 and a["planned"] == 2, "unexpected reference route")
        expected = alternate.qualification(
            a["reason"],
            left["support_estimate"],
            left["longitudinal_mm"],
            left["history_checks"],
        )
        require(expected == selected, "wrong routing evidence")
        checker.available(channel, selected["evidence_ms"], selected["decision_ms"])
        require(
            all(left[k] == right[k] for k in ("support_estimate", "longitudinal_mm"))
            and left["history_checks"]
            == [v for v in right["history_checks"] if v["at"] <= 433],
            "inconsistent calibration prefix",
        )
        if selected["approved"]:
            require(b["req"] is None or b["req"] > 4330, "prior brake displaced")
            return
    else:
        require(selected is None, "unexpected decision")
    without = dict(right)
    without.pop("qualification")
    require(a == dict(b, arm=a["arm"], switch=without), "unqualified branch mismatch")


def pair(job, *, before, after, kind):
    schedule, proof = baseline.base.clock.timeline(stream.delivery(job), kind)
    signals = stream.signals(job)
    base, kw = prior.learn(before)
    old = prior.measure(
        job, schedule, kind, signals, prior.pitch.M30(base, signals.stats, **kw)
    )
    primary, kw = learn(after)
    # Re-create every observation state and integrate each model independently.
    arms = {"m30": old}
    for key, cls in (("m31", pitch.M31), ("m32", alternate.M32)):
        arms[key] = measure(
            job, schedule, kind, signals, cls(primary, signals.stats, **kw)
        )
    for name, v in arms.items():
        verify_arm(name, v)
    comparable(arms["m31"], arms["m32"], job.channel)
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
    affected = [
        r["m32"]
        for r in arms
        if r["m32"]["switch"]["qualification"]
        and r["m32"]["switch"]["qualification"]["approved"]
    ]
    return dict(
        n=len(rows),
        counts={k: dict(Counter(r[k]["outcome"] for r in arms)) for k in ARM_NAMES},
        errors={
            k: dict(Counter(e for r in arms for e in r[k]["errors"])) for k in ARM_NAMES
        },
        changes={
            a + "_" + b: dict(
                Counter(r[a]["outcome"] + "->" + r[b]["outcome"] for r in arms)
            )
            for a, b in (("m30", "m31"), ("m30", "m32"), ("m31", "m32"))
        },
        qualified=dict(Counter(v["outcome"] for v in affected)),
    )


def manifest(rows, name, workers, kind):
    head = prior.manifest(rows, name, workers, kind)
    head["sources"].update(fit.manifest("basic", workers)["sources"])
    for f in (
        "sim/stride_hold_cases.py",
        "sim/stride_route_check.py",
        "tools/hold_trial.py",
        "tools/pitch_review.py",
    ):
        head["sources"][f] = sha256((protocol.ROOT / f).read_bytes()).hexdigest()
    head.update(
        policy="pitch_hold",
        arms=list(ARM_NAMES),
        reference=plans.digest(prior.pitch.full()),
        candidate=plans.digest(pitch.full()),
        hold_fit_sha=list(STAMPS),
    )
    return head


def crosscheck(job, key, row, schedule):
    if key == "m30":
        return checker.crosscheck(job, key, row, schedule)
    verify_arm(key, row)
    command(row)
    available = checker.available
    t = prior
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
        schedule, proof = baseline.base.clock.timeline(
            stream.delivery(job), head["clock"]
        )
        require(proof == row["relay"], "different delivery")
        for name, arm in row["arms"].items():
            crosscheck(job, name, arm, schedule)
        comparable(row["arms"]["m31"], row["arms"]["m32"], job.channel)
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
        prior.learn(a.before)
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

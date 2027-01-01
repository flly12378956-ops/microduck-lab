"""Frozen M34 direct clock. T is closed-loop, K is a matched offline replay.

No feedback library is used by K. The A and T measurement adapter has
the same physical, exact, alert and reserve calls as landing_trial.measure.
The full A record is checked against the original archived references.
"""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
import math
import time
import numpy as np

from sim import support_plans as s
from tools import crossed_screen as c

t, p, require = c.t, c.p, c.require
SEEDS = (371824473, 371825323)
P0 = (
    8,
    11,
    19,
    9,
    12,
    20,
    21,
    7,
    10,
    13,
    14,
    15,
    16,
    17,
    18,
    22,
    23,
    24,
    70,
    1,
    2,
    3,
    4,
)
OLD = {
    **c.old.KNOWN,
    "timing/50/direct": "ca704e9dc7f5bbd52478082972f83ce44a63dc1d298d1ed4d2af9188e69f9b2a",
    "timing/51/direct": "0e3b2d8986d5c034387e29b7a6aa9d523ed34d75bd60d0d32350026bc267e907",
    "p0/70/direct": "b89a71da57b917f6906c52e2335cd8bd0c4a65e0aba57e2fb8ad5082036c8a02",
    "reserve/728/direct": "6bee08efe502db66894e36cd9f13323da34c6f5f662afe2d769559ba61e2282a",
}
FINGERPRINT = "a8c40d1463982fccbabe51cce4a49c08d7a90c96410d1ea8a88bcd1d70162f19"


def reference(case):
    return OLD[f"{case.source}/{case.row}/direct"]


def panel():
    history = p.panel()
    rows = [history[i - 1] for i in P0]
    rows.append(p.Case("reserve", 728, "archive", 0, t.panel("reserve")[727]))
    for b, seed in enumerate(SEEDS, 1):
        centered = c.x.background(seed, 0, False)
        centered.update(delay_ms=4, noise_dps=0.27, mu=0.8)
        heavy = c.x.background(seed, 2, True)
        # Local perturbation of the M34 heavy, forward-shifted failure region.
        heavy.update(
            delay_ms=7,
            noise_dps=0.31,
            mu=0.8,
            delta_g=(56.8, 58.5)[b - 1],
            trunk_shift_mm=[(0.72, 0.75)[b - 1], 0.55, -0.24],
        )
        for i, cfg in enumerate(
            (centered, dict(centered, mu=(0.75, 0.86)[b - 1]), heavy)
        ):
            ch = p.stream.Channel(2 if i == 2 else 3, 1, 1)
            for surface in ("level", "pulse", "strip"):
                for torque, voltage in (
                    (1.0, 1.0),
                    (0.95, 1.0),
                    (1.0, 0.94),
                    (0.95, 0.94),
                ):
                    run = dict(cfg, terrain=surface, cluster=3 * (b - 1) + i)
                    drive = p.DriveMargin(torque, voltage, 3300, 5400)
                    rows.append(
                        c.x.make_case(
                            "motion", len(rows) + 1, "base", b, run, drive, ch
                        )
                    )
    return rows


@lru_cache(maxsize=13)
def fixed_input(sha):
    """Resolve a previously recorded *command*, without score or plant labels."""
    for n, base in s.paths():
        if t.plans.digest(base) == sha:
            return n, s.knee(n, base)
    raise ValueError("unknown or truncated direct table")


def physical(run, n, arm):
    # Use all three twist and all three slip tests, including unrounded data.
    q = t.score.motion(run, n)
    lengths = run.audit["landing_exact_mm"]
    slip = run.audit["slip_exact_mm"]
    reasons = q["duration_reasons"] + t.trial.routes.exact_errors(lengths, slip, n)
    return dict(
        arm=arm,
        arm_sha=t.plans.digest(run.sim.controls),
        planned=n,
        errors=sorted(set(reasons)),
        sat=q["saturation_substeps"],
        first_sat=run.extra()["first_sat_ms"],
        torque=max(run.audit["demand_Nm"]),
        dist=lengths,
        intervals=q["intervals_ms"],
        twist=max(q["peak_twist_deg"], q["joined_twist_deg"], q["filled"]["twist_deg"]),
        slip=max(
            (
                v
                for v in (q["peak_slip_mm"], slip, q["filled"]["slip_mm"])
                if v is not None
            ),
            default=None,
        ),
        physical=q,
        hardware_output=False,
    )


def resources(run, values, clock, ref):
    sim = run.sim
    n = values["planned"]
    first, sent = t.plans.first(sim.controls, ref)
    end = sim.stop_time * 1000 if sim.stop_time is not None else len(sim.controls) * 10
    load = (
        t.score.hold_minimum(sim.loads, t.trial.arrived(sent, clock, end))
        if n == 0
        else None
    )
    return (
        dict(
            result=values,
            hold_load=load,
            demand_Nm=run.audit["demand_Nm"],
            slip_exact_mm=run.audit["slip_exact_mm"],
        ),
        first,
        sent,
        end,
    )


def replay(task):
    case, sha = task
    start = time.monotonic_ns()
    n, table = fixed_input(sha)
    zero = np.zeros((1400, 3))
    clock = c.x.clocks(case).direct
    job = case.job
    run = t.trial.engine.rollout(
        job.run, t.score.Fixed(table), zero, zero, job.variant, arrivals=clock
    )
    require(
        np.array_equal(run.sim.controls, table[: len(run.sim.controls)]),
        "fixed commands changed",
    )
    v = physical(run, n, "K")
    part, _, _, _ = resources(run, v, clock, s.knee(12, t.pitch.full()))
    if n == 0 and (part["hold_load"] is None or part["hold_load"] <= 1):
        v["errors"] = sorted(set(v["errors"] + ["hold_load"]))
    v["outcome"] = "failed" if v["errors"] else "fixed_clean"
    return dict(part, elapsed_ns=time.monotonic_ns() - start)


def measured(task):
    case, arm, fit = task
    start = time.monotonic_ns()
    job, cl = case.job, c.x.clocks(case)
    model, opts = t.old.learn(fit)
    signals = replace(p.stream.signals(job), channel=cl.channel)
    t.baseline.base.check_grid(job, signals)
    cls = {"direct": t.trim.M34, "T": s.T}[arm]
    policy = cls(model, signals.stats, **opts)
    require(policy.walk is t.pitch.full(), "incompatible calibration")
    receiver = t.trial.dispatch.Queue(policy, signals.channel)
    run = t.trial.engine.rollout(
        job.run, receiver, signals.even, signals.odd, job.variant, arrivals=cl.direct
    )
    if run.sim.stop_time is None:
        receiver.finish()
    state = receiver.status()
    n, alert = state["planned_steps"], state["trigger_ms"]
    ref = path = t.pitch.full()
    if alert is not None:
        sample = state["evidence_ms"]
        require(
            sample is not None and cl.channel.ready(sample // 5) <= alert, "unpublished"
        )
        if alert < 14000:
            steps, branch = (t.trim.choice if arm == "direct" else s.choice)(
                alert // 10
            )
            require(
                n == steps and state["switched"] == (branch is not None), "wrong fork"
            )
            if branch is not None:
                path = branch
    require(
        np.array_equal(run.sim.controls, path[: len(run.sim.controls)]),
        "unexpected sequence",
    )
    v = physical(run, n, "m34" if arm == "direct" else "T")
    part, first, sent, end = resources(run, v, cl.direct, ref)
    timing, _, applied = t.trial.timing(
        state, first, sent, cl.direct, end, part["hold_load"]
    )
    t.baseline.base.audit.relay.reserve(
        dict(req=alert, applied=applied), dict(first_changed_goal_ms=sent), "direct"
    )
    errors = set(v["errors"] + timing)
    if alert is not None and n == 12 and state["switched"]:
        errors.add("pending_damping_check")
    v.update(
        outcome=t.baseline.base.outcome(n, errors, alert),
        errors=sorted(errors),
        req=alert,
        reason=state["reason"],
        switch=state,
        applied=applied,
    )
    return dict(
        part,
        elapsed_ns=time.monotonic_ns() - start,
        timing=c.evidence(case, cl, v, "direct"),
    )


def check_measurements(part):
    v = part["result"]
    q, n = v["physical"], v["planned"]
    raw = part["slip_exact_mm"]
    peaks = part["demand_Nm"]
    require(
        len(peaks) == 10
        and all(math.isfinite(a) and a >= 0 for a in peaks)
        and max(peaks) == v["torque"],
        "missing axis peaks",
    )
    require(
        q["hardware_output"] is False
        and q["duration_reasons"] == t.score.reasons(q, n)
        and v["sat"] == q["saturation_substeps"]
        and (v["first_sat"] is None) == (v["sat"] == 0),
        "changed saturation or grade",
    )
    require(
        v["twist"]
        == max(q["peak_twist_deg"], q["joined_twist_deg"], q["filled"]["twist_deg"])
        and v["slip"]
        == max(
            (
                x
                for x in (q["peak_slip_mm"], q["filled"]["slip_mm"], raw)
                if x is not None
            ),
            default=None,
        ),
        "missing peak",
    )
    require(
        v["intervals"] == q["intervals_ms"]
        and len(v["dist"]) == len(q["steps_mm"])
        and np.allclose(v["dist"], q["steps_mm"], rtol=0, atol=5.01e-6),
        "different landings",
    )
    require(n == 0 or part["hold_load"] is None, "wrong hold")
    return set(q["duration_reasons"] + t.trial.routes.exact_errors(v["dist"], raw, n))


def check_feedback(case, cl, arm, part, a):
    v = part["result"]
    errors = check_measurements(part)
    c.visible(case, cl, part, "direct")
    if arm == "direct":
        t.crosscheck(case.job, "m34", v, cl.direct)
    else:
        require(
            v["arm"] == "T"
            and all(
                a[k] == v[k] for k in ("switch", "req", "planned", "applied", "reason")
            ),
            "T changed a decision",
        )
        if v["planned"] == 6:
            t.old.verify_arm("m32", dict(v, arm="m32"))
            require(
                v["arm_sha"] == t.plans.digest(s.six()[: v["physical"]["samples"]])
                and v["arm_sha"] != a["arm_sha"],
                "wrong six-step table",
            )
        else:
            require(dict(v, arm="m34") == a, "T changed other branch")
    sw = v["switch"]
    stop = v["physical"]["stop_s"]
    limit = stop * 1000 if stop is not None else v["physical"]["samples"] * 10
    flags, _, applied = t.trial.timing(
        sw, sw["fork_ms"], sw["tick_fork_ms"], cl.direct, limit, part["hold_load"]
    )
    errors.update(flags)
    if v["req"] is not None and v["planned"] == 12 and sw["switched"]:
        errors.add("pending_damping_check")
    require(
        v["applied"] == applied and v["errors"] == sorted(errors),
        "timing or score mismatch",
    )


def check_fixed(a, part):
    v = part["result"]
    n, path = fixed_input(a["arm_sha"])
    require(
        v["arm"] == "K"
        and n == v["planned"] == a["planned"]
        and v["arm_sha"] == t.plans.digest(path[: v["physical"]["samples"]])
        and not {"req", "switch", "applied", "reason"}.intersection(v)
        and "timing" not in part,
        "unmatched or mislabeled replay",
    )
    errors = check_measurements(part)
    if n == 0 and (part["hold_load"] is None or part["hold_load"] <= 1):
        errors.add("hold_load")
    require(
        v["errors"] == sorted(errors)
        and v["outcome"] == ("failed" if errors else "fixed_clean"),
        "K is not feedback",
    )
    if n == 0:
        require(a["physical"] == v["physical"], "hold was modified")


class Support:
    name = "motion"
    arms = ("direct", "T", "K")
    panel = staticmethod(panel)
    seeds = SEEDS
    deps = ("sim/support_plans.py", "tools/support_screen.py", "tools/p0_reference.py")
    fingerprint = FINGERPRINT

    @staticmethod
    def controls():
        return dict(s.controls(), history=[*P0, "reserve-728"])

    @staticmethod
    def evaluate(mapper, case, active, fit):
        closed = [a for a in active if a != "K"]
        values = mapper(measured, [(case, a, fit) for a in closed])
        arms = dict(zip(closed, values, strict=True))
        if "K" in active:
            a = arms["direct"]["result"]
            require(a["physical"]["samples"] == 1400, "cannot match partial history")
            arms["K"] = mapper(replay, [(case, a["arm_sha"])])[0]
        return arms

    @staticmethod
    def validate(case, row, past, cl):
        arms = row["arms"]
        a = arms["direct"]["result"]
        if row["index"] <= 24:
            require(c.digest(a) == reference(case), "direct history changed")
        for key, part in arms.items():
            if key == "K":
                check_fixed(a, part)
            else:
                check_feedback(case, cl, key, part, a)
        if case.source == "motion" and case.job.run.case["cluster"] % 3 == 1:
            require(row["timing"] == past[-12]["timing"], "unpaired friction input")

    @staticmethod
    def summary(rows):
        # P0 row 70 must retain its original publisher but is historical, not fresh.
        normalized = [
            dict(r, case=dict(r["case"], block=0)) if r["index"] <= 24 else r
            for r in rows
        ]
        data = c.summarize(normalized, "T", 36)
        data["by_background"] = c.grouped(
            rows[24:],
            lambda r: r["case"]["job"]["run"]["case"]["cluster"],
            ("direct", "T"),
        )
        data["six_affected"] = [
            r["index"]
            for r in rows
            if "T" in r["arms"] and r["arms"]["direct"]["result"]["planned"] == 6
        ]
        fixed = [r for r in rows if "K" in r["arms"]]
        data["fixed_failed_at"] = [r["index"] for r in rows if "K" in r["regressions"]]
        data["fixed_diagnostic"] = dict(
            counts=dict(Counter(r["arms"]["K"]["result"]["outcome"] for r in fixed)),
            integrations=len(fixed),
            feedback=False,
            expand=False,
        )
        return data


if __name__ == "__main__":
    c.cli(Support)

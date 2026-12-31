"""Offline-only deterministic replay. Run from the repository root on Linux."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache, partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import stride_dispatch as dispatch, stride_stream as stream
from sim import stride_plans as plans, stride_routes as routes
from sim import stride_fast as engine, stride_score as score
from sim import phase_kernel, stride_bank, stride_aug
from sim import stride_panel
from sim.drive_margin import DriveMargin
from tools import stride_trial as protocol, stride_run

AUGMENT = "facf33c85d7c4e435c2c9222a9f59fc65d97289d80730d3719c6c1062c2b250b"
S40_BANK = "61e6136b51148dade8956641013d73746c003a7c72f9e007c54bbcab1b7dd3c3"
S40_AUG = "34697cc5d4dba3d68529095c7162e0656c7dd521adcbda8001261d05c0419a9f"
S41_BANK = "2aeffb514bf2706a1786845913f7cf27da1f68e91720b74a1e84f10568e2b217"
S41_AUG = "caf1ce4306d76f94da7413aac47a5c836ecf0940649121774735db1bf6e82e37"
S43_BANK = "ac05db8aa84a8f6daf93b57a804bbfb86e6691bbac991c86023853b1fa9b922b"
S43_AUG = "45aaa7b8cf29133e3ce328bb5510d78b7578fc86b2f5d88766912987c7611d35"
M17B_BANK = "860543677e2871611bab39ba6e4700ae98e580cc20094c472b6e4ac4ac72bda5"
M17B_AUG = "8059fc8a5d1b5d5ff2098adf9e8d3393a9cbb306cf65464dee841d645720fd7f"
REFIT = ("m22", "m22f", "m23")
RELIEF = ("m21", "m21f", *REFIT, "m24", "m25", "m26")
BRAKE = ("m20", "m20f", *RELIEF)
LOCAL = ("s42", "s43", "m17b", "m18", "m19", *BRAKE)
OPEN = ("open", "s40_open", "s42_open", "s43_open", "m17b_open", "m18_open")
POLICIES = dispatch.MODES + OPEN + ("assist", "s40", "s40d", *LOCAL)
DUAL = ("pair", "assist", "s40d", *LOCAL)
SUPPORT = ("assist", "s40", "s40d", *LOCAL)
BANKS = {
    "e3": stride_run.BANK_STAMP["e3"],
    "s40": S40_BANK,
    "s42": S41_BANK,
    "s43": S43_BANK,
    "m17b": M17B_BANK,
    "m18": "4c40493db87ddfcf6fc9f66d4aa5267d7454cf14c8f79f83a873b10795c59baf",
    "m21": "e0a4432cc78b80360979677312a37e6d8576c17af8ceb65042ff81d335062dbc",
    "m24": "d8689c320c4076a1dae03ca66691690819ab5b4a32d6cc1cb30f8102de9096df",
    "m25": "16a81df2f0cfb130b2cd069090b27891efc638f497edfbf5fbabb933dbde3f14",
    "m26": "83a64d85f0009d7efdf5601e2d0f9be5ff8a0300c7e37c0f0f95bc160553054d",
}
AUXILIARY = {
    "e3": AUGMENT,
    "s40": S40_AUG,
    "s42": S41_AUG,
    "s43": S43_AUG,
    "m17b": M17B_AUG,
    "m18": "57eea0e6baa7e5dc61543a2300070f18beef1ab96c1429fe4942149f48f33cb8",
    "m21": "392e5358e202a5dcca9fa19f4fdb787e2914cebf07a00e07ff94676fa4498d9c",
    "m24": "2291bb38d98281300d74d134878c049e3cd695eab7cddd5bb42b88c9b0432f09",
    "m25": "a1d9b30bd6f61c4e2c2de7ba20d93443f6bf75af64cdfaa63f2851d6cea1a938",
    "m26": "9d943950efaa65c4754c6069a78a16f1c0f6c0df47d4f03cbfb839e923cfa00f",
}
FILES = (
    "sim/stride_fast.py",
    "sim/stride_window.c",
    "sim/stride_routes.py",
    "sim/stride_aug.py",
    "sim/stride_dispatch.py",
    "sim/stride_stream.py",
    "sim/stride_panel.py",
    "tools/stream_trial.py",
)


def profile(policy):
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    if policy in ("m24", "m25", "m26"):
        return policy
    if policy in REFIT:
        return "m21"
    if policy in ("m19", *BRAKE):
        # Calibration profile. M21's executed motion differs after 5.74 s.
        return "m18"
    if policy.removesuffix("_open") in LOCAL:
        return policy.removesuffix("_open")
    return "s40" if policy.startswith("s40") else "e3"


def reference(policy):
    """Executed twelve-step motion. Do not substitute its calibration table."""
    if policy in ("m24", "m25", "m26"):
        return stride_aug.reference(policy)
    if policy in RELIEF:
        from sim import stride_relief

        return stride_relief.motion(12)
    return routes.plan(profile(policy) if policy in POLICIES else policy, 12)


def sources(policy="base"):
    out = protocol.sources("e3")
    extra = ("sim/stride_assist.py",) if policy in SUPPORT else ()
    if policy in LOCAL:
        extra += ("sim/stride_local.py",)
    if policy in ("m20f", "m21f", "m22f"):
        extra += ("sim/stride_fusion.py",)
    if policy in RELIEF:
        extra += ("sim/stride_relief.py",)
    if policy in ("m23", "m24", "m25", "m26"):
        extra += ("sim/stride_extension.py",)
    if policy == "m26":
        extra += ("sim/stride_focus.py",)
    if policy in ("m25", "m26"):
        extra += ("sim/stride_trim.py",)
    if policy == "m24":
        extra += ("sim/stride_posture.py",)
    if policy in BRAKE:
        extra += ("sim/stride_brake.py",)
    if policy in ("m19", *BRAKE):
        extra += ("sim/stride_opening.py",)
    if policy in ("m18", "m18_open", "m19", *BRAKE):
        extra += ("sim/stride_active.py",)
    if policy in ("m17b", "m17b_open", "m18", "m18_open", "m19", *BRAKE):
        extra += ("sim/stride_margin.py",)
    for name in (*FILES, *stride_run.FILES, *extra):
        out[name] = sha256((protocol.ROOT / name).read_bytes()).hexdigest()
    return out


def select(tags, groups, *, mixed_drive=False):
    if (
        not tags
        or len(set(tags)) != len(tags)
        or (groups is not None and (type(groups) is not int or groups < 1))
    ):
        raise ValueError("need distinct sets and a positive count")
    rows = []
    for tag in tags:
        part = list(
            stride_panel.inputs(tag) if tag in stride_panel.SETS else stream.select(tag)
        )
        if groups is not None and groups * 3 > len(part):
            raise ValueError("not enough triples")
        rows.extend(part if groups is None else part[: groups * 3])
    if type(mixed_drive) is not bool:
        raise ValueError("mixed_drive must be boolean")
    if not mixed_drive:
        return rows
    # Only the plant changes. Keep gyro errors, receipt times and every other
    # input paired. Alternate the execution order, never the controller.
    paired = []
    for i, job in enumerate(rows):
        if job.run.drive != DriveMargin():
            raise ValueError("mixed drive requires nominal input jobs")
        low = replace(job, run=replace(job.run, drive=DriveMargin(torque_scale=0.90)))
        paired.extend((low, job) if i % 2 else (job, low))
    return paired


def manifest(policy, families, groups, workers, *, mixed_drive=False):
    if policy not in POLICIES or type(workers) is not int or not 1 <= workers <= 12:
        raise ValueError("unknown replay")
    rows = select(families, groups, mixed_drive=mixed_drive)
    ids = [stream.identity(r) for r in rows]
    if len(set(ids)) != len(rows):
        raise ValueError("duplicate identities")
    return dict(
        schema=2,
        **({"mixed_drive": True} if mixed_drive else {}),
        source="offline_gyro_stream",
        authorizes_motion=False,
        hardware_output=False,
        policy=policy,
        families=families,
        groups=groups,
        expected=len(rows),
        input_sha=sha256(protocol.pack(ids).encode()).hexdigest(),
        sources=sources(policy),
        primary=None if policy in OPEN else BANKS[profile(policy)],
        secondary=AUXILIARY[profile(policy)] if policy in DUAL else None,
        reference=plans.digest(reference(policy)),
        workers=workers,
        python=platform.python_version(),
        numpy=np.__version__,
        mujoco=engine.mj.__version__,
    )


@lru_cache(maxsize=1)
def primary(bank, plan):
    if plan not in BANKS:
        raise ValueError("unknown calibration profile")
    w = stride_aug.reference(plan)
    curves, ids = stride_bank.read(bank, w)
    if stride_bank.signature(w, curves, ids) != BANKS[plan]:
        raise ValueError("unexpected primary calibration")
    return curves, ids


@lru_cache(maxsize=1)
def secondary(augment, plan):
    # S42 changes the short returns only. Reuse the original S41 fits.
    source = "s41" if plan == "s42" else plan
    if plans.digest(stride_aug.reference(source)) != plans.digest(
        stride_aug.reference(plan)
    ):
        raise ValueError("calibration path mismatch")
    a, code = stride_aug.read(augment, source)
    if code != AUXILIARY[plan]:
        raise ValueError("unexpected auxiliary calibration")
    return a


@lru_cache(maxsize=1)
def learn(bank, augment, plan="e3"):
    from sim import stride_controller as ctrl

    c, _ = primary(bank, plan)
    base = ctrl.library(c)
    other = None
    if augment is not None:
        a = secondary(augment, plan)
        other = phase_kernel.train(
            np.concatenate((c[::2], a[::2])), window=110, ridge=0.27, quadratic=1.0
        )
    return base, other, dispatch.entry(base)


@lru_cache(maxsize=1)
def assessor(bank, plan="e3"):
    from sim import stride_assist as assist

    c, ids = primary(bank, plan)
    grid = stride_bank.grid()
    cases = [grid[i - 1].case for i in ids]
    labels = [(r["delta_g"], r["trunk_shift_mm"][1]) for r in cases]
    return assist.fit(c[:, : assist.N], labels)


@lru_cache(maxsize=1)
def local_prior(bank, augment, plan):
    from sim import stride_local as local

    c, ids = primary(bank, plan)
    grid = stride_bank.grid()
    labels = [grid[i - 1].case["trunk_shift_mm"][0] for i in ids]
    forward = local.fit_forward(c[:, : local.FORWARD_N], labels)
    prior = local.templates(np.concatenate((c, secondary(augment, plan))))
    return prior, forward


def arrived(stamp, schedule, limit):
    if stamp is None:
        return None
    if type(stamp) is not int or not 0 <= stamp < 14000 or stamp % 10:
        raise ValueError("invalid emission")
    t = int(schedule[stamp // 10])
    return t if t < limit else None


def timing(sw, first, sent, schedule, limit, load):
    fork, t, n = sw["fork_ms"], sw["trigger_ms"], sw["planned_steps"]
    changed = arrived(first, schedule, limit)
    applied = arrived(sent, schedule, limit)
    errors = []
    if sw["switched"]:
        if (
            t is None
            or fork is None
            or t + 20 > fork
            or first != fork
            or sent is None
            or sent != sw["tick_fork_ms"]
            or applied is None
            or changed is None
            or sent < fork
        ):
            errors.append("transition")
    elif t is not None or n != 12 or first is not None or sent is not None:
        errors.append("unhandled_request")
    if sw["too_late"] and "unhandled_request" not in errors:
        errors.append("unhandled_request")
    if n == 0 and (load is None or not np.isfinite(load) or load <= 1):
        errors.append("hold_load")
    return errors, changed, applied


def label(n, errors, guarded):
    if errors:
        return "failed"
    if not guarded:
        return "reference"
    if n == 0:
        return "hold"
    return "complete" if n == 12 else "short"


def measure(trial, control, times, guarded, plan="e3"):
    sim = trial.sim
    sw = control.status()
    n = sw["planned_steps"]
    val = score.motion(trial, n)
    first, sent = plans.first(sim.controls, reference(plan))
    limit = (
        sim.stop_time * 1000 if sim.stop_time is not None else len(sim.controls) * 10
    )
    load = (
        score.hold_minimum(sim.loads, arrived(sent, times, limit)) if n == 0 else None
    )
    mismatches, raw, applied = timing(sw, first, sent, times, limit, load)
    t = sw["trigger_ms"]
    after = move = None
    if t is not None:
        after = sum(x["ms"] >= t for x in val["landings"])
        if sw.get("late_recovery") and after:
            mismatches.append("late_landing")
        xy = sim.qpos[t // 10 :, :2]
        if len(xy):
            move = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000.0)
    exact, slip = trial.audit["landing_exact_mm"], trial.audit["slip_exact_mm"]
    physical = sorted(
        set(val["duration_reasons"] + routes.exact_errors(exact, slip, n))
    )
    errors = sorted(set(physical + mismatches))
    kind = label(n, errors, guarded)
    val.update(
        switch=sw,
        requested=12,
        protected=guarded,
        landing_exact_mm=exact,
        slip_exact_mm=slip,
        after_hold_min_N=load,
        first_float_goal_ms=first,
        first_changed_goal_ms=sent,
        first_float_applied_ms=raw,
        first_applied_ms=applied,
        max_post_request_xy_mm=move,
        later_landings=after,
        physical_screen=not physical,
        extended_failures=errors,
        full_clean=kind == "complete",
        hold_ok=kind == "hold",
        branch_ok=kind in ("short", "complete"),
    )
    return val, dict(outcome=kind, errors=errors, planned=n, trigger=t, applied=applied)


def controller(policy, bank, augment, stats):
    """Fit on separate calibration motions and initialize from stationary gyro."""
    plan = profile(policy)
    if (policy in DUAL) != (augment is not None) or (policy in OPEN) != (bank is None):
        raise ValueError("incorrect calibration arguments")
    if policy in OPEN:
        control = stride_run.Diagnostic("e3")
        control.walk = routes.plan(plan, 12)
        return control
    base, second, prefix = learn(bank, augment, plan)
    if policy in LOCAL:
        from sim import stride_local as local

        prior, forward = local_prior(bank, augment, plan)
        if policy == "m26":
            from sim.stride_focus import M26

            model = M26
        elif policy == "m25":
            from sim.stride_trim import M25

            model = M25
        elif policy == "m24":
            from sim.stride_posture import M24

            model = M24
        elif policy == "m23":
            from sim.stride_extension import M23

            model = M23
        elif policy in RELIEF:
            from sim.stride_relief import M21

            model = M21
            if policy in ("m21f", "m22f"):
                from sim.stride_fusion import M20F

                class M21F(M21, M20F):
                    """Ablation. Change only M21's fusion on samples 389..396."""

                model = M21F
        elif policy == "m20f":
            from sim.stride_fusion import M20F

            model = M20F
        elif policy == "m20":
            from sim.stride_brake import M20

            model = M20
        elif policy == "m19":
            from sim.stride_opening import M19

            model = M19
        elif policy == "m18":
            from sim.stride_active import M18

            model = M18
        elif policy == "m17b":
            from sim.stride_margin import M17B

            model = M17B
        else:
            model = {"s42": local.S42, "s43": local.S43}[policy]
        return model(
            base,
            stats,
            second=second,
            assessor=assessor(bank, plan),
            prefix=prefix,
            prior=prior,
            forward=forward,
        )
    if policy in SUPPORT:
        from sim import stride_assist as assist

        model = assist.S40 if plan == "s40" else assist.Monitor
        return model(
            base, stats, second=second, prefix=prefix, assessor=assessor(bank, plan)
        )
    return dispatch.Policy(policy, base, stats, second=second, prefix=prefix)


def process(job, *, policy, bank, augment):
    guarded = policy not in OPEN
    values = stream.signals(job)
    arrivals = stream.delivery(job)
    dec = controller(policy, bank, augment, values.stats)
    control = dispatch.Queue(dec, values.channel) if guarded else dec
    e = engine.rollout(
        job.run, control, values.even, values.odd, job.variant, arrivals=arrivals
    )
    if policy in SUPPORT and e.sim.stop_time is None:
        control.finish()
    val, summary = measure(e, control, arrivals, guarded, policy)
    trace = e.extra()
    trace.update(
        demand_Nm=e.audit["demand_Nm"],
        delivery_sha=sha256(arrivals.astype("<i8").tobytes()).hexdigest(),
        static=asdict(values.stats),
    )
    return dict(
        id=stream.identity(job),
        job=asdict(job),
        metrics=val,
        summary=summary,
        telemetry=trace,
        hardware_output=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path)
    p.add_argument("--augment", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--suite",
        required=True,
        nargs="+",
        choices=(*stream.FAMILIES, *stride_panel.SETS),
    )
    p.add_argument(
        "--groups", type=int, help="first N triples of each set, smoke tests only"
    )
    p.add_argument(
        "--mixed-drive",
        action="store_true",
        help="pair nominal and 90%% torque plants under the same fixed policy",
    )
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--policy", required=True, choices=POLICIES)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output folder")
    if (a.policy in DUAL) != (a.augment is not None) or (a.policy not in OPEN) != (
        a.bank is not None
    ):
        p.error(
            "use --bank for protected policies and --augment for " + ", ".join(DUAL)
        )
    rows = select(a.suite, a.groups, mixed_drive=a.mixed_drive)
    meta = manifest(a.policy, a.suite, a.groups, a.workers, mixed_drive=a.mixed_drive)
    engine.build()
    start = time.perf_counter()
    if a.bank:
        plan = profile(a.policy)
        base, other, _ = learn(a.bank, a.augment, plan)
        if a.policy in SUPPORT:
            assessor(a.bank, plan)
        if a.policy in LOCAL:
            local_prior(a.bank, a.augment, plan)
        print(
            "CPU fits",
            round(time.perf_counter() - start, 2),
            base.fitted.residual,
            "" if other is None else other.residual,
            flush=True,
        )
    fn = partial(process, policy=a.policy, bank=a.bank, augment=a.augment)
    # Fork only after single-thread CPU fitting. No CUDA context in the process.
    with (
        protocol.Log(a.out, meta) as log,
        ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool,
    ):
        for i, record in enumerate(pool.map(fn, rows), 1):
            log.append(record)
            if i == 1 or i % 60 == 0 or i == len(rows):
                print(
                    f"{i}/{len(rows)}  {time.perf_counter() - start:.1f} s", flush=True
                )


if __name__ == "__main__":
    main()

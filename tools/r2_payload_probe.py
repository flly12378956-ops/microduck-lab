"""Offline M34 payload comparison on three fixed branches of the fresh panel.

Run with python -B -m tools.r2_payload_probe in the Linux simulation environment.
Keep the nominal 274 g battery in R2. Only the extra mass from background 44
is represented by a point at its assumed center. See docs/r2-inertia.md.

Trigger times are the old decisions, even for the counterfactual payloads.
First_over_ms is the original unmerged support test. All three support
tests contribute to the final errors for each planned landing count.
"""

import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from sim import (
    plant,
    r2_inertia,
    stride_fast as engine,
    stride_landing,
    stride_landing_cases as cases,
    stride_pitch_hold,
    stride_plans,
    stride_routes,
    stride_score,
    stride_stream,
)
from tools import stride_reserve

TRUNK_CAD_MM = (0, 0, 200)
BATTERY_CAD_MM = (107, 0, 171.5)
KINDS = ("fresh", "point", "com_only", "inertia_only")
# One-based fresh/direct row, historical request time and complete plan digest.
# Do not let the outcome of a new physical replay select a different branch.
BRANCHES = (
    (529, None, "2e9c9557eaf95ac44d0a0f8663fe39a5dfd32bc20e2e9ec2573e94943d13c65b"),
    (530, 4330, "7a8bb9aca01f59061b349cab81eea20fec5bf03a4b43a94a4ca67c06ea5a1314"),
    (533, 5980, "419f043a98d8cdad8524e94f1a10cba4d947d64eab94b4092a92d04edbea5249"),
)


@lru_cache(maxsize=1)
def _panel():
    jobs = cases.jobs()
    if stride_reserve.signature(jobs) != cases.FINGERPRINT:
        raise RuntimeError("M34 fresh inputs changed")
    return jobs


def _tensor(body):
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, body.iquat)
    rotation = rotation.reshape(3, 3)
    return (rotation * body.inertia) @ rotation.T


def model(kind):
    """Return a fresh model. The two mixed cases isolate each change."""
    if kind not in KINDS:
        raise ValueError("unknown payload hypothesis")
    case = _panel()[BRANCHES[0][0] - 1].run.case
    grams = case["delta_g"]
    result = r2_inertia.model("r2", grams, case["trunk_shift_mm"])
    if kind == "fresh":
        return result

    nominal = r2_inertia.model("r2")
    base = nominal.body("trunk")
    trunk = result.body("trunk")
    a, b = float(base.mass[0]), grams / 1000
    position = np.subtract(BATTERY_CAD_MM, TRUNK_CAD_MM) / 1000
    if kind in ("point", "com_only"):
        trunk.ipos[:] = (a * base.ipos + b * position) / (a + b)
    if kind in ("point", "inertia_only"):
        # Parallel-axis theorem about the combined center. The additional
        # point has zero intrinsic inertia. Diagonalize in a right-handed frame.
        d = position - base.ipos
        tensor = _tensor(base) + a * b / (a + b) * (
            (d @ d) * np.eye(3) - np.outer(d, d)
        )
        principal, axes = np.linalg.eigh(tensor)
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        trunk.inertia[:] = principal
        mj.mju_mat2Quat(trunk.iquat, axes.flatten())
    mj.mj_setConst(result, mj.MjData(result))
    return result


def properties(m):
    """Report the straight CAD pose, without the simulated floor offset."""
    t = m.body("trunk")
    data = mj.MjData(m)
    mj.mj_forward(m, data)
    local = t.ipos * 1000
    whole = (data.subtree_com[t.id] - data.xpos[t.id]) * 1000
    return dict(
        whole_mass_g=float(m.body_mass.sum() * 1000),
        trunk_mass_g=float(t.mass[0] * 1000),
        whole_cad_mm=(whole + TRUNK_CAD_MM).tolist(),
        trunk_local_mm=local.tolist(),
        trunk_cad_mm=(local + TRUNK_CAD_MM).tolist(),
        trunk_tensor_kg_m2=_tensor(t).tolist(),
    )


def _replay(m, job, plan, steps):
    """Supply the selected model directly to the existing 5 ms CPU kernel."""
    engine.validate(m)
    run = job.run
    options = engine.options(run)
    order = engine.schedule(run.case["delay_ms"], stride_stream.delivery(job))
    commands = np.ascontiguousarray(np.vstack((m.key_ctrl[0], plan)), dtype=np.float64)
    if commands.shape != (1401, 10) or not np.isfinite(commands).all():
        raise ValueError("expected one complete F00 trajectory")
    step = engine.build()
    d = mj.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    mj.mj_forward(m, d)
    m.geom_friction[:, 0] = options[1]
    if run.case["terrain"] == "strip":
        m.geom_friction[m.geom("floor").id, 0] = 0.005
    # sim/stride_window.c writes one history row per 10 ms and one contact
    # row per ms. Keep all arrays alive until the final native call.
    history = np.zeros((1400, 43))
    contacts = np.empty((14000, 28))
    gyro = np.empty((1400, 3))
    args = tuple(x.ctypes.data for x in (options, order, commands, history, contacts))
    if step(m._address, d._address, -1, *args):
        raise RuntimeError("cannot initialize fixed replay")
    stop = None
    for tick in range(2800):
        if tick % 2 == 0:
            gyro[tick // 2] = np.rad2deg(d.sensordata[:3])
        status = step(m._address, d._address, tick, *args)
        if status < 0:
            raise RuntimeError(f"simulation kernel failed with code {status}")
        if status:
            stop = round(float(d.time), 4)
            break
    n = tick // 2 + 1
    h = history[:n]
    raw = contacts[: 10 * n - (9 if stop is not None else 0)]
    if (
        not np.isfinite(h).all()
        or not np.isfinite(raw).all()
        or np.any(d.xfrc_applied)
        or np.any(d.qfrc_applied)
    ):
        raise RuntimeError("invalid fixed replay")
    loads, footprint, audit = engine.measurements(raw)
    sim = plant.Rollout(
        qpos=h[:, :17],
        gyro=gyro[:n],
        loads=loads,
        tilt=np.rad2deg(np.arccos(np.clip(h[:, 30], -1, 1))),
        torque=h[:, 17:27],
        controls=commands[1 : n + 1],
        com=h[:, 27:30],
        mass=float(m.body_mass.sum()),
        saturated=int(h[:, 31].sum()),
        stop_time=stop,
        warnings=int(sum(w.number for w in d.warning)),
        footprint=footprint,
    )
    trial = SimpleNamespace(sim=sim, model=m, audit=audit)
    first = float(h[np.flatnonzero(h[:, 31])[0], 32]) if sim.saturated else None
    return _score(trial, steps, first, float(h[:, 33:].max()))


def _score(trial, steps, first, demand):
    """M34 physical screen and unrounded checks from tools/landing_trial.py."""
    sim, audit = trial.sim, trial.audit
    score = stride_score.motion(trial, steps)
    lengths = audit["landing_exact_mm"]
    slip = audit["slip_exact_mm"]
    errors = score["duration_reasons"] + stride_routes.exact_errors(
        lengths, slip, steps
    )
    filled = score["filled"]
    twist = dict(
        raw=score["peak_twist_deg"],
        joined=score["joined_twist_deg"],
        filled=filled["twist_deg"],
    )
    slips = (score["peak_slip_mm"], slip, filled["slip_mm"])
    return dict(
        errors=sorted(set(errors)),
        steps_mm=lengths,
        sides=score["sides"],
        landing_ms=[event["ms"] for event in score["landings"]],
        intervals_ms=score["intervals_ms"],
        twist_deg=max((v for v in twist.values() if v is not None), default=None),
        twist_by_screen_deg=twist,
        first_over_ms=score["first_over_ms"],
        slip_mm=max((v for v in slips if v is not None), default=None),
        saturation_substeps=sim.saturated,
        first_sat_ms=first,
        peak_demand_Nm=demand,
        peak_applied_Nm=float(sim.torque.max()),
        peak_axis=score["peak_axis"],
        dx_mm=score["dx_mm"],
        dy_mm=score["dy_mm"],
        peak_tilt_deg=score["peak_tilt_deg"],
        stop_s=sim.stop_time,
        warnings=sim.warnings,
    )


def report():
    """Use the same delivered targets for every model within a row."""
    jobs = _panel()
    case = jobs[BRANCHES[0][0] - 1].run.case
    models = {kind: properties(model(kind)) for kind in KINDS}
    rows = []
    full = stride_pitch_hold.full()
    for row, trigger, digest in BRANCHES:
        job = jobs[row - 1]
        r = job.run.case
        if (
            job.variant != "r2"
            or job.jitter
            or r["cluster"] != 44
            or r["delta_g"] != case["delta_g"]
            or r["trunk_shift_mm"] != case["trunk_shift_mm"]
        ):
            raise RuntimeError("expected a single fixed R2 background")
        count, plan = (
            (12, full) if trigger is None else stride_landing.choice(trigger // 10)
        )
        if plan is None or stride_plans.digest(plan) != digest:
            raise RuntimeError("M34 trajectory changed")
        fork, sent = stride_plans.first(plan, full)
        if fork != sent:
            raise RuntimeError("inconsistent return times")
        delay = r["delay_ms"]
        kinds = KINDS if row == 530 else ("fresh", "point")
        rows.append(
            dict(
                fresh_row=row,
                planned=count,
                plan_sha256=digest,
                trigger_ms=trigger,
                applied_ms=None if fork is None else fork + delay,
                terrain=r["terrain"],
                delay_ms=delay,
                drive=asdict(job.run.drive),
                variants={
                    kind: _replay(model(kind), job, plan, count) for kind in kinds
                },
            )
        )
    return dict(
        source="M34 fresh direct, fixed branches, one-based rows",
        first_over_ms_scope="Raw continuous support intervals only",
        input_sha256=cases.FINGERPRINT,
        policy_replayed=False,
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
        substep_ms=plant.DT * 1000,
        added_g=case["delta_g"],
        battery_placeholder_g=274,
        point_cad_mm=BATTERY_CAD_MM,
        trunk_origin_cad_mm=TRUNK_CAD_MM,
        hypotheses=dict(
            fresh="Proportional trunk inertia and the original independent COM shift",
            point="Increment at battery center with zero intrinsic inertia, parallel-axis sum",
            com_only="Point COM with fresh inertia",
            inertia_only="Fresh COM with point inertia",
        ),
        models=dict(r2=properties(r2_inertia.model()), **models),
        rows=rows,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(report(), indent=2, allow_nan=False))

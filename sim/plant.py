"""Offline floating-base dynamics. The only applied forces are contacts and position servos."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from .footprint import Feet, measure

ROOT = Path(__file__).resolve().parent
DT = 0.0005
SECONDS = 14
SAMPLES = 1400
TICK = 2 * np.pi / 4096
TERRAINS = ("level", "strip", "pulse")


def model():
    m = mj.MjModel.from_xml_path(str(ROOT / "models/f00.xml"))
    if (m.nq, m.nv, m.nu, m.opt.timestep) != (17, 16, 10, DT):
        raise ValueError("incompatible model")
    return m


def targets(m, name):
    if name not in TERRAINS:
        raise ValueError("unknown profile")
    from microduck_lab.shadow import AXES

    filename = ROOT / "profiles" / f"{name}.csv"
    with filename.open(encoding="utf-8") as src:
        if src.readline().strip().split(",") != ["time_ms", *AXES]:
            raise ValueError("incompatible joint order")
    rows = np.loadtxt(filename, delimiter=",", skiprows=1)
    step = rows[:, 0] / 10
    if (
        rows.shape[1] != 11
        or step[0] != 2
        or step[-1] >= SAMPLES
        or not np.isfinite(rows).all()
        or not np.all(rows == np.round(rows))
        or not np.all(step == np.round(step))
        or np.any(np.diff(step) <= 0)
        or np.max(np.abs(rows[:, 1:])) > 512
    ):
        raise ValueError("invalid reference table")
    k = np.searchsorted(step, np.arange(SAMPLES), side="right") - 1
    ref = rows[k, 1:] * TICK
    ref[:2] = m.key_ctrl[0]
    return ref


@dataclass
class Rollout:
    qpos: np.ndarray
    gyro: np.ndarray
    loads: np.ndarray
    tilt: np.ndarray
    torque: np.ndarray
    controls: np.ndarray
    com: np.ndarray
    mass: float
    saturated: int
    stop_time: float | None
    warnings: int
    footprint: dict


def force_limit(m, d, goal):
    """Simplified torque-speed envelope, independent of trial outcomes."""
    velocity = d.qvel[6:]
    demand = 40.0 * (goal - d.qpos[7:]) - 0.6 * velocity
    drive = np.minimum(1.43825, 4.0425 * np.maximum(0.0, 1 - np.abs(velocity) / 6.5633333333))
    cap = np.where(demand * velocity > 0, drive, 1.43825)
    m.actuator_forcerange[:, 0] = -cap
    m.actuator_forcerange[:, 1] = cap
    return bool(np.any(np.abs(demand) > cap + 1e-6))


def run(
    terrain="level",
    profile="level",
    feedback=None,
    *,
    delay_ms=0,
    mu=0.8,
    noise_dps=0.0,
    seed=7,
    gyro_trace=None,
    pulse_mu=0.619401,
    pulse_shift_ms=0,
):
    """Simulate 14 s. Extra delay starts at the recorded *delivered* targets."""
    if (
        terrain not in TERRAINS
        or type(delay_ms) is not int
        or not 0 <= delay_ms <= 100
        or not 0.15 <= mu <= 1.4
        or not 0 <= noise_dps <= 5
    ):
        raise ValueError("out of experiment bounds")
    if type(pulse_shift_ms) is not int or abs(pulse_shift_ms) > 1000 or not 0.15 <= pulse_mu <= 1.4:
        raise ValueError("invalid pulse parameters")
    if gyro_trace is not None:
        if gyro_trace.shape != (SAMPLES, 3) or not np.isfinite(gyro_trace).all() or noise_dps:
            raise ValueError("invalid gyro perturbation or multiple noise sources")
    m = model()
    ref = targets(m, profile)
    d = mj.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    mj.mj_forward(m, d)
    feet = np.array([m.geom(f"{lr}05_collision_patch_{i}").id for lr in "LR" for i in range(4)])
    floor = m.geom("floor").id
    side = {gid: j // 4 for j, gid in enumerate(feet)}
    rng = np.random.default_rng(seed)
    extra = delay_ms * 2
    commands = np.empty_like(ref)
    qpos = np.empty((SAMPLES, 17))
    gyro = np.empty((SAMPLES, 3))
    com = np.empty((SAMPLES, 3))
    force = np.zeros((SAMPLES * 10, 2))
    footprints = Feet(m, feet, len(force))
    wrench = np.empty(6)
    tilt = np.empty(SAMPLES)
    tau = np.zeros((SAMPLES, 10))
    saturated = 0
    stop_time = None
    m.geom_friction[:, 0] = mu
    if terrain == "strip":
        m.geom_friction[floor, 0] = 0.005
    for i in range(SAMPLES * 20):
        sample = i // 20
        if terrain == "strip":
            x = d.geom_xpos[feet, 0] - 0.053
            m.geom_friction[feet, 0] = np.where((x >= 0) & (x < 0.027), 0.41, mu)
        elif terrain == "pulse":
            if i == 9470 + 2 * pulse_shift_ms:
                m.geom_friction[:, 0] = pulse_mu
            elif i == 11110 + 2 * pulse_shift_ms:
                m.geom_friction[:, 0] = mu
        if i % 10 == 0:
            mj.mj_forward(m, d)
        if i % 20 == 0:
            gyro[sample] = np.rad2deg(d.sensordata[:3]) + rng.normal(0, noise_dps, 3)
            if gyro_trace is not None:
                gyro[sample] += gyro_trace[sample]
            commands[sample] = (
                ref[sample]
                if feedback is None
                else feedback.tick(sample, gyro[sample].copy(), ref[sample].copy())
            )
            if not np.isfinite(commands[sample]).all():
                raise ValueError("non-finite controller output")
        goal = commands[(i - extra) // 20] if i >= extra else m.key_ctrl[0]
        saturated += force_limit(m, d, goal)
        d.ctrl[:] = goal
        mj.mj_step(m, d)
        tau[sample] = np.maximum(tau[sample], np.abs(d.actuator_force))
        if i % 2 == 0:
            footprints.record(d, i // 2)
            for j, contact in enumerate(d.contact):
                a, b = map(int, contact.geom)
                pad = b if a == floor else a if b == floor else -1
                if pad in side:
                    mj.mj_contactForce(m, d, j, wrench)
                    nz = contact.frame[2] * (1 if a == floor else -1)
                    if nz > 0.5:
                        force[i // 2, side[pad]] += max(0.0, wrench[0] * nz)
        if i % 20 == 0:
            mj.mj_forward(m, d)
            qpos[sample] = d.qpos
            com[sample] = d.subtree_com[1]
            tilt[sample] = np.rad2deg(np.arccos(np.clip(d.xmat[1, 8], -1, 1)))
            if stop_time is None and (tilt[sample] > 30 or d.qpos[2] < 0.145):
                stop_time = round(float(d.time), 4)
                # Only foot-ground contacts are represented. Falling past this point
                # cannot give meaningful impact or damage predictions.
                qpos, gyro, com, tilt, tau, commands = [
                    v[: sample + 1] for v in (qpos, gyro, com, tilt, tau, commands)
                ]
                force = force[: i // 2 + 1]
                break
    if not np.isfinite(qpos).all() or np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
        raise RuntimeError("simulation invalid")
    return Rollout(
        qpos,
        gyro,
        force,
        tilt,
        tau,
        commands,
        com,
        float(m.body_mass.sum()),
        saturated,
        stop_time,
        int(sum(w.number for w in d.warning)),
        measure(footprints, force),
    )

"""Frozen paired tests. Truth is used by the simulator and scorer, never by the policy."""

import numpy as np

from tools import gyro_match as gm
from tools import gyro_veto as gv


def challenge():
    """16 unseen combinations and four deliberately beyond the calibration grid.

    Two seeds per physical group, not two independent physical configurations.
    Pulse time, friction and sensor model are varied independently of the ground label.
    """
    rng = np.random.default_rng(9006471)
    cases = []
    for i in range(20):
        g = round(float(rng.uniform(8, 44)), 3) * (-1 if i % 2 else 1)
        shift = np.zeros(3)
        axes = rng.choice(3, 2, replace=False)
        shift[axes] = rng.uniform(0.18, 0.73, 2) * rng.choice([-1, 1], 2)
        delay = (3 * i + 2) % 8 + 1
        if i >= 16:
            delay = (9, 11, 12, 14)[i - 16]
            g += 10
        for j in range(2):
            for terrain in gm.frozen.loaded.TERRAIN:
                row = dict(
                    terrain=terrain,
                    group="interior" if i < 16 else "extrapolation",
                    cluster=i,
                    seed=385270 + 17 * i + j,
                    noise_dps=(0.22, 0.32, 0.38, 0.43)[(i + 2 * j) % 4],
                    delta_g=g,
                    delay_ms=delay,
                    trunk_shift_mm=shift.round(5).tolist(),
                    bias=[0.17, -0.32, 0.29] if j else [-0.12, 0.33, -0.21],
                    ramp=[0.09, -0.13, 0.06] if j else [0, 0, 0],
                    rho=0.42 if j else 0.0,
                )
                if terrain == "pulse":
                    row.update(
                        pulse_shift_ms=(-87, -41, 41, 87)[i % 4],
                        pulse_mu=(0.57, 0.64)[(i // 4) % 2],
                    )
                cases.append(row)
    return cases


def scenarios(name):
    if name == "original":
        return gm.cases() + gv.final_cases()
    if name == "challenge":
        return challenge()
    if name == "core":
        return [
            dict(
                terrain=t,
                seed=72021,
                delay_ms=0,
                noise_dps=0.3,
                bias=[0.21, 0.18, -0.35],
            )
            for t in gm.frozen.loaded.TERRAIN
        ]
    raise ValueError("unknown suite")


def inputs(row):
    """Reject silently ignored experiment knobs. Keep original traces unchanged."""
    allowed = {
        "terrain",
        "seed",
        "noise_dps",
        "delta_g",
        "delay_ms",
        "trunk_shift_mm",
        "bias",
        "drift",
        "rho",
        "ramp",
        "group",
        "cluster",
        "pulse_shift_ms",
        "pulse_mu",
        "mu",
    }
    if set(row) - allowed or not {"seed", "noise_dps", "terrain", "delay_ms"} <= set(
        row
    ):
        raise ValueError("unknown or missing scenario fields")
    if row["terrain"] != "pulse" and {"pulse_shift_ms", "pulse_mu"} & set(row):
        raise ValueError("pulse parameters require pulse terrain")
    noise, rho = row["noise_dps"], row.get("rho", 0.0)
    if not (0 <= rho < 1 and 0 <= noise <= 5):
        raise ValueError("invalid noise or correlation")
    bias = np.asarray(row.get("bias", [0] * 3), float)
    ramp = np.asarray(row.get("ramp", [0] * 3), float)
    drift = np.asarray(row.get("drift", [0] * 3), float)
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (bias, ramp, drift)):
        raise ValueError("invalid synthetic signal")

    def generate(n, seed):
        z = np.random.default_rng(seed).normal(0, noise, (n, 3))
        if rho:
            z[1:] *= np.sqrt(1 - rho * rho)
            for i in range(1, n):
                z[i] += rho * z[i - 1]
        return z

    static = generate(7000, row["seed"] + 300) + bias
    trace = generate(gm.LENGTH, row["seed"]) + bias + drift
    trace += np.linspace(0, 1, gm.LENGTH)[:, None] * ramp
    return static.mean(axis=0), float(np.sqrt(np.mean(np.var(static, axis=0)))), trace


def physical(row):
    """Parameters passed only to the plant."""
    return {
        k: row[k]
        for k in ("terrain", "delay_ms", "pulse_shift_ms", "pulse_mu", "mu")
        if k in row
    }

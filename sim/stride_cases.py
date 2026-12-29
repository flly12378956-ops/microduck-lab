"""Paired, offline stress inputs. Only sensor readings may reach the policy."""

from dataclasses import dataclass

import numpy as np

from sim.drive_margin import DriveMargin
from tools import forecast_scenarios as fs
from tools import last_window as legacy

SURFACES = ("level", "pulse", "strip")
FAMILIES = ("past", "load", "blind", "outside", "supply")
FIT_SEED = 4170091
SEED = {"blind": 36807601, "outside": 48902084, "supply": 64202439}
HALF_OFFSET = 24018918


@dataclass(frozen=True)
class Run:
    name: str
    row: int
    case: dict
    drive: DriveMargin = DriveMargin()


def seeds(seed):
    """Even stream, stationary calibration, odd stream. No future readings reused."""
    return seed, seed + 300, seed + HALF_OFFSET


def noise(run):
    b, s, x = fs.inputs(run.case)
    _, _, half = fs.inputs(dict(run.case, seed=seeds(run.case["seed"])[2]))
    return b, s, x, half


def training():
    """Synthetic, zero-noise calibration only. Never concatenate scoring trials."""
    r = np.random.default_rng(FIT_SEED)
    for d in range(9):
        for i in range(26):
            g = float(r.uniform(-50, 50))
            shift = r.uniform(-0.72, 0.72, 3)
            if i == 0:
                g = 0.0
                shift *= 0
            if i in (1, 2, 3):
                shift *= 0
            if 4 <= i < 10:
                g = 0.0
                shift *= 0
                shift[(i - 4) // 2] = 0.72 * (-1 if i % 2 == 0 else 1)
            for j, t in enumerate(SURFACES):
                row = dict(
                    terrain=t,
                    delta_g=round(g, 4),
                    trunk_shift_mm=shift.round(5).tolist(),
                    delay_ms=d,
                )
                if j == 1:
                    row.update(
                        pulse_mu=(0.58, 0.619401, 0.65)[i % 3],
                        pulse_shift_ms=(-70, 0, 70)[(i // 3 + d) % 3],
                    )
                yield row


def margins():
    """Dimensionless hypotheses only. Pairs with the same product may coincide."""
    return (
        DriveMargin(),
        DriveMargin(0.97),
        DriveMargin(voltage_scale=0.97),
        DriveMargin(0.95),
        DriveMargin(voltage_scale=0.95),
        DriveMargin(0.90),
        DriveMargin(voltage_scale=0.90),
        DriveMargin(0.80),
        DriveMargin(0.95, 0.95),
        DriveMargin(0.90, 0.90),
        DriveMargin(1, 0.85, 3100, 4100),
        DriveMargin(1, 0.85, 4600, 5600),
    )


def inputs(tag):
    """Rows in each triple share all perturbations except the floor."""
    if tag in ("past", "load"):
        for part in ("all", "new", "cross") if tag == "past" else ("mass",):
            for name, k, row in legacy.tasks(part):
                yield Run(name, k, row)
        return
    if tag not in SEED:
        raise ValueError("unknown scenario set")
    rng = np.random.default_rng(SEED[tag])
    n = {"blind": 108, "outside": 36, "supply": 48}[tag]
    for i in range(n):
        drive = DriveMargin()
        # 36 distinct physical settings replicated with three noise records.
        cluster = i // 3 if tag == "blind" else i
        if tag == "blind":
            if i % 3 == 0:
                delta_g = round(float(rng.uniform(-48, 48)), 4)
                shift = rng.uniform(-0.60, 0.60, 3).round(5).tolist()
                pulse = dict(
                    pulse_mu=round(float(rng.uniform(0.58, 0.65)), 5),
                    pulse_shift_ms=int(rng.integers(-70, 71)),
                )
            props = dict(delay_ms=cluster % 9, delta_g=delta_g, trunk_shift_mm=shift)
        elif tag == "outside":
            props = dict(
                delay_ms=(2, 6, 9, 12, 15, 18)[i % 6],
                delta_g=round(float(rng.uniform(80, 250)), 4)
                * (-1 if (i // 6 + i) % 2 else 1),
                trunk_shift_mm=rng.uniform(-3.5, 3.5, 3).round(5).tolist(),
                mu=round(float(rng.uniform(0.58, 1.01)), 5),
            )
            pulse = dict(
                pulse_mu=round(float(rng.uniform(0.43, 0.70)), 5),
                pulse_shift_ms=int(rng.integers(-120, 121)),
            )
        else:
            k = i // len(margins())
            props = dict(
                delay_ms=(0, 4, 8, 3)[k],
                delta_g=(0, -30, 30, 15)[k],
                trunk_shift_mm=(
                    [0, 0, 0],
                    [0, 0, 0.45],
                    [0.4, -0.3, 0],
                    [-0.4, 0.2, -0.3],
                )[k],
            )
            pulse = {}
            drive = margins()[i % len(margins())]
        row = dict(
            seed=SEED[tag] + 10000 + i,
            cluster=cluster,
            noise_dps=round(
                float(rng.uniform(0.22, 0.8 if tag == "outside" else 0.42)), 5
            ),
            bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
            ramp=rng.uniform(-0.1, 0.1, 3).round(5).tolist(),
            rho=round(float(rng.uniform(0, 0.6 if tag == "outside" else 0.3)), 4),
            **props,
        )
        for j, t in enumerate(SURFACES):
            yield Run(
                "holdout" if tag == "blind" else tag,
                3 * i + j + 1,
                dict(row, terrain=t, **(pulse if t == "pulse" else {})),
                drive,
            )

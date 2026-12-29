"""Fixed F00 reference and two-step fallback experiments, simulation only.

No motor IDs or command export. The timed four-step trial deliberately omits
the early brake, so it cannot replace a safety supervisor. The matched-gyro
reference in protected mode is generated on stock flat ground before testing.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import plant, footprint, study  # noqa: E402
from sim.controller import BranchGuard  # noqa: E402
from tools import check_loaded_f00 as loaded  # noqa: E402

# Centre and half-width in 10 ms simulation samples, then integer offsets
# in simulated joint order. Evaluated offline only. Never bus values.
PULSES = (
    (359, 42, (-1, 0, 0, -6, 4, 1, -4, 0, 0, 5)),
    (485, 35, (4, 0, 2, 0, 5, 0, 0, -5, 2, 0)),
    (512, 23, (0, 0, 0, 0, 4, 3, 0, 0, -1, 0)),
    (544, 24, (0, 0, 1, -3, 0, -1, 0, 0, 0, 0)),
    (620, 32, (2, 4, 1, -1, -1, 0, 0, -3, 0, 0)),
    (668, 32, (0, -3, 0, 0, 0, 4, -8, -3, 0, -1)),
)
LANDING_PULSE = (453, 10, (0, 0, -5, 0, 0, 0, -1, 1, 0, 0))
DECEL_START, HOLD = 450, 458
MODES = ("nominal", "trim", "candidate", "settle", "protected")


def pulse(table, center, width, amplitudes):
    window = 0.5 + 0.5 * np.cos(np.pi * np.arange(-width, width + 1) / width)
    table[center - width : center + width + 1] += (
        np.rint(window[:, None] * np.asarray(amplitudes)[None, :]) * plant.TICK
    )


def plans(model):
    walk = plant.targets(model, "level")
    for event in PULSES:
        pulse(walk, *event)
    short = plant.targets(
        model, "strip"
    )  # Archived short trajectory, independent of trial terrain.
    pulse(short, *PULSES[0])
    # Ease command progress from speed one to zero. No time-smearing of contacts.
    step = np.arange(plant.SAMPLES)
    duration = HOLD - DECEL_START
    u = np.clip((step - DECEL_START) / (2 * duration), 0, 1)
    t = np.minimum(step, DECEL_START) + (2 * u - u * u) * duration
    k = t.astype(int)
    fraction = (t - k)[:, None]
    sampled = (1 - fraction) * short[k] + fraction * short[k + 1]
    short[DECEL_START:] = plant.TICK * np.rint(sampled[DECEL_START:] / plant.TICK)
    pulse(short, *LANDING_PULSE)
    diverges = np.flatnonzero(np.any(walk != short, axis=1))
    if len(diverges) == 0 or int(diverges[0]) != 435:
        raise ValueError("The archived common prefix changed")
    return walk, short


class Candidate:
    """Timed reference or causal, one-way short branch. No labels or future observations."""

    def __init__(self, model, *, request_ms=None, flat_gyro=None):
        if request_ms is not None and (
            flat_gyro is not None
            or type(request_ms) is not int
            or not 0 <= request_ms < plant.SAMPLES * 10
            or request_ms % 10
        ):
            raise ValueError("One request at a known time, or measured gyro")
        self.ref = None
        if flat_gyro is not None:
            self.ref = np.array(flat_gyro, dtype=float, copy=True)
            if self.ref.shape != (plant.SAMPLES, 3) or not np.isfinite(self.ref).all():
                raise ValueError("Invalid flat reference")
        self.walk, self.short = plans(model)
        self.request_ms = request_ms
        self.index = self.streak = 0
        self.trigger = None
        self.brake = False

    def tick(self, sample, gyro, nominal):
        if (
            sample != self.index
            or sample >= plant.SAMPLES
            or np.shape(gyro) != (3,)
            or not np.isfinite(gyro).all()
        ):
            raise ValueError("Stale or invalid simulated observation")
        self.index += 1
        if self.trigger is None:
            if self.ref is not None:
                residual = np.linalg.norm(gyro - self.ref[sample])
                self.streak = self.streak + 1 if residual > 1.2 else 0
            if self.streak >= 5 or sample * 10 == self.request_ms:
                self.trigger = sample
                # 20 ms minimum advance. Never splice after commands diverge.
                self.brake = sample + 2 <= 435
        return (self.short if self.brake else self.walk)[sample].copy()

    def status(self):
        return dict(
            trigger_ms=None if self.trigger is None else self.trigger * 10,
            switched=self.brake,
            too_late=self.trigger is not None and not self.brake,
            fork_ms=4350 if self.brake else None,
        )


@lru_cache(maxsize=1)
def flat_reference():
    trial = plant.run(feedback=Candidate(loaded.BASE_MODEL()))
    if (
        len(trial.gyro) != plant.SAMPLES
        or trial.warnings
        or trial.stop_time is not None
    ):
        raise RuntimeError("Cannot create an independent full-length calibration")
    return trial.gyro


def strict_yaw(feet, loads):
    """Extra audit. Join adjacent qualifying support intervals separated by <=10 ms."""
    yaw = np.unwrap(feet.yaw[: len(loads)], axis=0)
    merged = []
    for foot in (0, 1):
        spans = []
        z = feet.clearance[: len(loads), foot]
        for a, b in footprint.intervals((z <= 0.0015) & (loads[:, foot] > 1.0)):
            if b - a - 1 < 60:
                continue
            if spans and a - spans[-1][1] <= 10:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        for a, b in spans:
            merged.append(
                float(np.max(np.abs(np.rad2deg(yaw[a:b, foot] - yaw[a, foot]))))
            )
    return round(max(merged), 6) if merged else None


def holdout():
    """Predeclared physical perturbations, all scored identically across modes."""

    def three(group, **kw):
        return [dict(group=group, terrain=t, **kw) for t in loaded.TERRAIN]

    records = []
    for g in (-45, -30, -12, 12, 30, 45):
        records += three("mass", delta_g=g)
    for axis in range(3):
        for value in (-0.65, 0.65):
            shift = [0, 0, 0]
            shift[axis] = value
            records += three("com", trunk_shift_mm=shift)
    for d in (3, 7):
        records += three("delay", delay_ms=d)
    for u in (0.59, 0.64):
        for t in (-67, -43, 43, 67):
            records.append(
                dict(group="pulse", terrain="pulse", pulse_mu=u, pulse_shift_ms=t)
            )
    for g in (-18, 18):
        for x in (-0.45, 0.45):
            for t in ("level", "strip"):
                records.append(
                    dict(
                        group="joint",
                        terrain=t,
                        delay_ms=3,
                        delta_g=g,
                        trunk_shift_mm=[x, 0, 0],
                    )
                )
        records.append(
            dict(
                group="joint",
                terrain="pulse",
                delay_ms=7,
                delta_g=g,
                trunk_shift_mm=[0, 0, 0.45],
                pulse_mu=0.60,
                pulse_shift_ms=-43,
            )
        )
    return [
        dict(**row, seed=91200 + i, noise_dps=0.33) for i, row in enumerate(records)
    ]


def cases(suite):
    if suite == "development":
        rows = cases("core")
        for grams in (50, -50, 20, -20):
            rows.extend(
                dict(group="mass", terrain=t, delta_g=grams) for t in loaded.TERRAIN
            )
        for axis in range(3):
            for offset in (1, -1):
                shift = [0, 0, 0]
                shift[axis] = offset
                rows.extend(
                    dict(group="com", terrain=t, trunk_shift_mm=shift)
                    for t in loaded.TERRAIN
                )
        rows.extend(
            dict(group="pulse", terrain="pulse", pulse_mu=u, pulse_shift_ms=h)
            for h in (-50, 50)
            for u in (0.59, 0.63)
        )
        rows.extend(
            dict(group="delay", terrain=t, delay_ms=d)
            for d in (4, 8)
            for t in loaded.TERRAIN
        )
        rows.extend(
            dict(group="joint", terrain="pulse", delta_g=g, delay_ms=d)
            for g, d in ((25, 4), (-25, 8))
        )
        return rows
    if suite == "holdout":
        return holdout()
    if suite == "inertia":
        return [
            dict(group=name, terrain=t, delta_g=g, trunk_shift_mm=list(s))
            for name, g, s in loaded.variants()
            for t in loaded.TERRAIN
        ]
    if suite == "window":
        return [
            dict(group="window", terrain=t, request_ms=k)
            for t in loaded.TERRAIN
            for k in (3000, 3900, 4170, 4300, 4330, 4340, 4500, 4800, 5400, 6000)
        ]
    if suite == "core":
        return [dict(group="core", terrain=t) for t in loaded.TERRAIN]
    raise ValueError("unknown experiment")


def evaluate(job):
    row, mode, folder = job
    # The calibration never uses the evaluation terrain, mass, or future signals.
    ref = (
        loaded.stock_gyro()
        if mode == "trim"
        else flat_reference()
        if mode == "protected"
        else None
    )
    pars = row.copy()
    pars.pop("group")
    terrain = pars.pop("terrain")
    mass = pars.pop("delta_g", 0)
    shift = pars.pop("trunk_shift_mm", (0, 0, 0))
    request = pars.pop("request_ms", 4170)
    model = loaded.inertial_variant(mass, shift)
    if mode == "nominal":
        policy = None
    elif mode == "trim":
        policy = BranchGuard(model, ref, trim=True)
    elif mode == "candidate":
        policy = Candidate(model)
    elif mode == "settle":
        policy = Candidate(model, request_ms=request)
    elif mode == "protected":
        policy = Candidate(model, flat_gyro=ref)
    elif mode == "original_stop":
        policy = loaded.HypotheticalRequest(model, request)
    else:
        raise ValueError("unknown mode")
    audit = {}

    def measure(feet, loads):
        # Post-processing only, after the last dynamics step.
        audit["joined_twist_deg"] = strict_yaw(feet, loads)
        return footprint.measure(feet, loads)

    with (
        patch.object(plant, "model", lambda: model),
        patch.object(plant, "measure", measure),
    ):
        outcome = plant.run(terrain, feedback=policy, **pars)
    data = loaded.describe(outcome, model=model)
    data.update(audit)
    data.update(
        mode=mode,
        source="offline_simulation",
        mass_kg=round(outcome.mass, 8),
        hardware_output=False,
    )
    meta = dict(terrain=terrain, mode=mode, **pars)
    if mode == "trim":
        meta["guard"] = data["guard"] = policy.status()
    elif mode in ("settle", "candidate", "protected"):
        meta["switch"] = data["switch"] = policy.status()
    if mode in ("settle", "original_stop"):
        i = request // 10
        xy = outcome.qpos[:, :2] * 1000
        selected = policy.branch if mode == "original_stop" else policy.brake
        meta["request_ms"] = data["request_ms"] = request
        data.update(
            switched_to_short=selected,
            request_observed=i < len(xy),
            max_post_request_xy_mm=(
                round(float(np.linalg.norm(xy[i:] - xy[i], axis=1).max()), 6)
                if i < len(xy)
                else None
            ),
            landings_after=sum(x["ms"] >= request for x in data["landings"]),
        )
    # Distinct from the unchanged seven-condition walking result. Diagnostic only.
    tail = data["rest_tail"]
    data["two_step_tail_quiet"] = bool(
        data["sides"] in ("LR", "RL") and tail and tail["quiet_diagnostic"]
    )
    if folder is not None:
        study.save(folder, outcome, meta)
    return data


def tally(records):
    out = {}
    for mode in records[0]["modes"]:
        rows = [row["modes"][mode] for row in records]
        out[mode] = dict(
            total=len(rows),
            four_step_pass=sum(r["checks_pass"] for r in rows),
            saturated=sum(r["saturation_substeps"] > 0 for r in rows),
            early_exit=sum(r["stop_s"] is not None for r in rows),
            two_step_quiet=sum(r["two_step_tail_quiet"] for r in rows),
            joined_over=sum((r["joined_twist_deg"] or 0) > 0.5 for r in rows),
            failed_checks=dict(Counter(k for r in rows for k in r["failed"])),
        )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument(
        "--suite",
        choices=("core", "development", "holdout", "inertia", "window"),
        default="core",
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("choose a new run directory")
    args.out.mkdir(parents=True)
    records = [dict(case=x, modes={}) for x in cases(args.suite)]
    modes = ("original_stop", "settle") if args.suite == "window" else MODES
    jobs = [
        (
            r["case"],
            m,
            args.out / m / r["case"]["terrain"] if args.suite == "core" else None,
        )
        for r in records
        for m in modes
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(evaluate, jobs)):
            r = records[i // len(modes)]
            r["modes"][res["mode"]] = res
            if len(r["modes"]) == len(modes):
                print(
                    i // len(modes) + 1,
                    "/",
                    len(records),
                    r["case"]["terrain"],
                    "  ".join(
                        f"{m} {a['sides'] or '-'} {a['peak_twist_deg']}°"
                        for m, a in r["modes"].items()
                    ),
                    flush=True,
                )
    content = dict(
        suite=args.suite,
        source="offline_simulation",
        hardware_output=False,
        scope="Fixed trunk, four steps and tail only. No robot control.",
        mujoco=mj.__version__,
        numpy=np.__version__,
        plan_sha256=hashlib.sha256(
            b"".join(a.astype("<f8").tobytes() for a in plans(loaded.BASE_MODEL()))
        ).hexdigest(),
        summary=tally(records),
        records=records,
    )
    with (args.out / "summary.json").open("x", encoding="utf8") as dest:
        json.dump(content, dest, ensure_ascii=False, indent=2, allow_nan=False)
        dest.write("\n")
    print(content["summary"])
    print("仅离线模拟。退出码表示任务已完成，各工况是否通过请读 summary.json。")


if __name__ == "__main__":
    main()

"""Offline gyro-only reference comparison, never reads sensors or controls hardware."""

import argparse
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
from sim import plant, footprint  # noqa: E402
from tools import gait_candidate as frozen, late_settle as late  # noqa: E402

LOCK = 380
HISTORY = 80
SCALE = 3.0
LENGTH = plant.SAMPLES


def library_conditions():
    """Synthetic calibration grid, independent of each evaluation trajectory."""
    items = [(g, (0, 0, 0)) for g in (0, 25, -25, 50, -50)]
    for axis in range(3):
        for value in (-1, -0.5, 0.5, 1):
            shift = [0, 0, 0]
            shift[axis] = value
            items.append((0, tuple(shift)))
    return [(g, shift, d) for d in range(9) for g, shift in items]


def make_reference(case):
    mass, shift, delay = case
    model = frozen.loaded.inertial_variant(mass, shift)
    with patch.object(plant, "model", lambda: model):
        sim = plant.run(feedback=frozen.Candidate(model), delay_ms=delay)
    if sim.stop_time is not None or sim.warnings or len(sim.gyro) != plant.SAMPLES:
        raise RuntimeError("incomplete calibration")
    return sim.gyro[:LENGTH].copy()


def fingerprint():
    walk = frozen.plans(plant.model())[0]
    return dict(
        source="offline_simulation",
        hardware_output=False,
        mujoco=mj.__version__,
        numpy=np.__version__,
        plan_sha256=hashlib.sha256(walk.astype("<f8").tobytes()).hexdigest(),
        model_sha256=hashlib.sha256(
            (plant.ROOT / "models/f00.xml").read_bytes()
        ).hexdigest(),
        grid=library_conditions(),
        samples=LENGTH,
    )


def calibrate(out, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(make_reference, library_conditions()):
            rows.append(row)
            if len(rows) % 12 == 0:
                print("平地参考", len(rows), flush=True)
    table = np.stack(rows)
    dest = out / "reference.npy"
    np.save(dest, table, allow_pickle=False)
    data = dict(fingerprint(), sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    (out / "bank.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


@lru_cache(maxsize=1)
def load_bank(path):
    metadata = json.loads((path / "bank.json").read_text(encoding="utf8"))
    expected = json.loads(json.dumps(fingerprint()))
    filename = path / "reference.npy"
    if (
        any(metadata.get(k) != v for k, v in expected.items())
        or metadata.get("sha256") != hashlib.sha256(filename.read_bytes()).hexdigest()
    ):
        raise ValueError("incorrect reference bank; repeat calibration")
    bank = np.load(filename, allow_pickle=False, mmap_mode="r")
    if (
        bank.shape != (len(library_conditions()), LENGTH, 3)
        or not np.isfinite(bank).all()
    ):
        raise ValueError("bad reference bank")
    return bank


class CausalMatcher:
    """Read an independent model bank at t and observations strictly before t."""

    def __init__(self, bank):
        self.bank = bank
        n = len(bank)
        self.buffer = np.zeros((HISTORY, n))
        self.cost = np.zeros(n)
        self.weights = np.zeros(n)
        self.weights[0] = 1.0
        self.pending = False
        self.sample = 0

    def expected(self):
        if self.pending or self.sample >= LENGTH:
            raise ValueError("expect one sample at a time")
        if 0 < self.sample <= LOCK:
            z = np.exp(-(self.cost - self.cost.min()) / SCALE)
            self.weights = z / z.sum()
        self.pending = True
        return self.weights @ self.bank[:, self.sample]

    def observe(self, observation):
        if (
            not self.pending
            or np.shape(observation) != (3,)
            or not np.isfinite(observation).all()
        ):
            raise ValueError("invalid observation")
        i = self.sample
        if i < LOCK:
            slot = i % HISTORY
            self.cost -= self.buffer[slot]
            # Squared error is capped for template selection only. Raw residuals
            # go to the unmodified 1.2 deg/s, 5-sample test before this update.
            self.buffer[slot] = np.minimum(
                100.0, np.sum((self.bank[:, i] - observation) ** 2, axis=1)
            )
            self.cost += self.buffer[slot]
        self.sample += 1
        self.pending = False


class GyroGuard:
    def __init__(self, model, bank, bias, enabled):
        self.estimate = np.asarray(bias, dtype=float).copy()
        if self.estimate.shape != (3,) or not np.isfinite(self.estimate).all():
            raise ValueError("invalid stationary estimate")
        self.bank = bank
        self.match = CausalMatcher(bank) if enabled else None
        self.guard = late.SecondWindow(model, flat_gyro=np.zeros((plant.SAMPLES, 3)))

    def tick(self, sample, gyro, nominal):
        expected = self.match.expected() if self.match else self.bank[0, sample]
        reading = gyro - self.estimate
        out = self.guard.tick(sample, reading - expected, nominal)
        if self.match:
            self.match.observe(reading)
        return out

    def status(self):
        return self.guard.status()


def cases():
    loads = [
        dict(delta_g=g, delay_ms=d) for g, d in ((-17, 2), (17, 2), (-39, 6), (39, 6))
    ]
    for axis, d in enumerate((1, 4, 8)):
        for value in (-0.72, 0.72):
            shift = [0, 0, 0]
            shift[axis] = value
            loads.append(dict(trunk_shift_mm=shift, delay_ms=d))
    loads.extend(
        dict(delta_g=g, delay_ms=4, trunk_shift_mm=[0, y, 0])
        for g, y in ((-21, 0.35), (21, -0.35))
    )
    loads.extend(dict(delay_ms=d) for d in (0, 1, 6, 8))
    rows = []
    for i, pars in enumerate(loads):
        for terrain in frozen.loaded.TERRAIN:
            rows.append(
                dict(
                    terrain=terrain,
                    noise_dps=(0.22, 0.36, 0.46, 0.28)[i % 4],
                    seed=101200 + i,
                    bias=[0.33, -0.28, 0.20] if i % 2 == 0 else [-0.22, 0.26, -0.36],
                    drift=[0.055, -0.035, 0.045] if i % 3 == 0 else [0, 0, 0],
                    **pars,
                )
            )
    return rows


def signals(row):
    """Synthesize a short pre-run stationary recording and an independent measured perturbation."""
    n = row["noise_dps"]
    rng = np.random.default_rng(row["seed"] + 300)
    bias = np.asarray(row.get("bias", [0, 0, 0]))
    drift = np.asarray(row.get("drift", [0, 0, 0]))
    static = bias + rng.normal(0, n, (7000, 3))
    trace = (
        np.random.default_rng(row["seed"]).normal(0, n, (plant.SAMPLES, 3))
        + bias
        + drift
    )
    # The previous 60 cases had no added bias and no stationary estimate.
    return (static.mean(axis=0) if "bias" in row else np.zeros(3)), trace


def audit(job):
    row, library, mode = job
    bank = load_bank(library)
    estimate, trace = signals(row)
    m = frozen.loaded.inertial_variant(
        row.get("delta_g", 0), row.get("trunk_shift_mm", [0, 0, 0])
    )
    p = GyroGuard(
        m, bank, estimate if mode != "uncorrected" else np.zeros(3), mode == "matched"
    )
    joined = []

    def measure(feet, loads):
        joined.append(frozen.strict_yaw(feet, loads))
        return footprint.measure(feet, loads)

    with (
        patch.object(plant, "model", lambda: m),
        patch.object(plant, "measure", measure),
    ):
        sim = plant.run(
            row["terrain"],
            feedback=p,
            gyro_trace=trace,
            delay_ms=row.get("delay_ms", 0),
            pulse_mu=row.get("pulse_mu", 0.619401),
            pulse_shift_ms=row.get("pulse_shift_ms", 0),
        )
    result = frozen.loaded.describe(sim, model=m)
    result.update(
        mode=mode, switch=p.status(), joined_twist_deg=joined[0], hardware_output=False
    )
    result["expected_sequence"] = (
        result["sides"] == {2: "RL", 3: "RLR", 4: "RLRL"}[p.status()["planned_steps"]]
    )
    result["tail_and_motion"] = bool(
        result["expected_sequence"]
        and result["rest_tail"]
        and result["rest_tail"]["quiet_diagnostic"]
        and result["screen"]["every_step_20mm"]
        and max(result["intervals_ms"]) <= 700
        and result["screen"]["no_saturation"]
        and result["screen"]["twist_max_half_degree"]
        and result["screen"]["slip_max_2mm"]
        and joined[0] is not None
        and joined[0] <= 0.5
    )
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("bank", "development", "holdout"), required=True)
    p.add_argument("--bank", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists() or (a.bank is None) != (a.suite == "bank"):
        p.error(
            "use a new output directory; --bank is needed only for development/holdout"
        )
    if a.suite == "bank":
        a.out.mkdir(parents=True)
        calibrate(a.out, a.workers)
        return
    load_bank(a.bank)
    a.out.mkdir(parents=True)
    rows = frozen.holdout() if a.suite == "development" else cases()
    modes = (
        ("static", "matched")
        if a.suite == "development"
        else ("uncorrected", "static", "matched")
    )
    jobs = [(row, a.bank, m) for row in rows for m in modes]
    result = [dict(case=r, modes={}) for r in rows]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, trial in enumerate(pool.map(audit, jobs)):
            rec = result[i // len(modes)]
            rec["modes"][trial["mode"]] = trial
            if len(rec["modes"]) == len(modes):
                print(
                    i // len(modes) + 1,
                    rec["case"]["terrain"],
                    {
                        m: (v["switch"]["trigger_ms"], v["sides"])
                        for m, v in rec["modes"].items()
                    },
                    flush=True,
                )
    data = dict(
        suite=a.suite,
        records=result,
        source="offline_simulation",
        hardware_output=False,
        mujoco=mj.__version__,
        numpy=np.__version__,
        history_samples=HISTORY,
        lock_ms=LOCK * 10,
        scale=SCALE,
        reference_sha256=json.loads((a.bank / "bank.json").read_text(encoding="utf8"))[
            "sha256"
        ],
    )
    with (a.out / "summary.json").open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print("仅作离线比较。提前收步不能计为四步完成。")


if __name__ == "__main__":
    main()

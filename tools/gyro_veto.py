"""Conservative gyro cross-check. Offline comparison, no hardware interfaces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import plant  # noqa: E402
from tools import gyro_match as gm, late_settle as late  # noqa: E402

NOISE_CAP = 0.40
EXCESS_LIMIT = 0.25
HISTORY = 80
DECISIONS = (433, 521)


def unexplained(samples, noise):
    """Per-component excess RMS, not a confidence level. Unreliable inputs are rejected."""
    x = np.asarray(samples, dtype=float)
    if (
        x.shape != (HISTORY, 3)
        or not np.isfinite(x).all()
        or not np.isfinite(noise)
        or noise < 0
    ):
        raise ValueError("invalid stationary or dynamic history")
    return float(np.sqrt(max(0.0, np.mean(x * x) - min(float(noise), NOISE_CAP) ** 2)))


class Veto:
    """Never cancel the matched alarm. Revisit a pending baseline alarm at both deadlines."""

    def __init__(self, model, bank, bias, stationary_noise):
        self.bias = np.asarray(bias, dtype=float).copy()
        if (
            self.bias.shape != (3,)
            or not np.isfinite(self.bias).all()
            or not np.isfinite(stationary_noise)
            or stationary_noise < 0
        ):
            raise ValueError("invalid stationary observation")
        self.noise = stationary_noise
        self.estimate = gm.CausalMatcher(bank)
        self.base = late.SecondWindow(model, flat_gyro=bank[0])
        self.matched = late.SecondWindow(model, flat_gyro=np.zeros((plant.SAMPLES, 3)))
        self.extra = late.SecondWindow(model)
        self.history = np.zeros((HISTORY, 3))
        self.active = False
        self.audit = []

    def tick(self, sample, gyro, nominal):
        predicted = self.estimate.expected()
        reading = gyro - self.bias
        residual = reading - predicted
        self.base.tick(sample, reading, nominal)
        normal = self.matched.tick(sample, residual, nominal)
        if (
            not self.active
            and self.matched.first.trigger is None
            and self.base.first.trigger is not None
            and sample in DECISIONS
        ):
            # Exclude the current observation from the 80-sample confidence check.
            value = unexplained(self.history, self.noise)
            self.audit.append(dict(at_ms=10 * sample, excess_rms_dps=value))
            if value > EXCESS_LIMIT:
                self.active = True
                self.extra.first.request_ms = 10 * sample
        reserve = self.extra.tick(sample, reading, nominal)
        self.history[sample % HISTORY] = residual
        self.estimate.observe(reading)
        return reserve if self.active else normal

    def status(self):
        status = self.extra.status() if self.active else self.matched.status()
        status.update(
            baseline_first_ms=self.base.status()["trigger_ms"],
            used_veto=self.active,
            history_checks=self.audit,
        )
        return status


def final_cases():
    loads = [
        dict(delta_g=g, delay_ms=d)
        for g, d in ((-14, 5), (14, 5), (-28, 1), (28, 1), (-42, 6), (42, 6))
    ]
    for axis, d in enumerate((7, 2, 5)):
        for value in (-0.78, 0.78):
            v = [0, 0, 0]
            v[axis] = value
            loads.append(dict(trunk_shift_mm=v, delay_ms=d))
    loads.extend(
        dict(delta_g=g, trunk_shift_mm=[0, y, 0], delay_ms=4)
        for g in (-19, 19)
        for y in (-0.28, 0.28)
    )
    loads.extend(
        dict(delta_g=g, trunk_shift_mm=[x, 0, 0], delay_ms=3)
        for g in (-32, 32)
        for x in (-0.42, 0.42)
    )
    loads.extend(
        [
            dict(delay_ms=2),
            dict(delay_ms=5, delta_g=6),
            dict(delay_ms=7, delta_g=-6),
            dict(delay_ms=9),
        ]
    )
    rows = []
    for i, params in enumerate(loads):
        for terrain in gm.frozen.loaded.TERRAIN:
            rows.append(
                dict(
                    terrain=terrain,
                    seed=118900 + i,
                    noise_dps=(0.31, 0.24, 0.44, 0.35)[i % 4],
                    bias=[0.28, -0.31, 0.18] if i % 2 == 0 else [-0.41, 0.19, -0.26],
                    drift=([0, 0, 0], [0.04, -0.06, 0.03], [-0.07, 0.06, -0.05])[i % 3],
                    **params,
                )
            )
    return rows


def compare(job):
    row, bank, mode = job
    if mode != "veto":
        return gm.audit(job)
    # Generate a separate pre-run stationary sample. The controller receives
    # measured statistics only, not the true noise, load, delay, drift or terrain.
    stationary = np.random.default_rng(row["seed"] + 300).normal(
        0, row["noise_dps"], (7000, 3)
    )
    stationary += np.array(row.get("bias", [0, 0, 0]))
    measured_noise = float(np.sqrt(np.mean(np.var(stationary, axis=0))))

    def policy(model, gallery, bias, enabled):
        return Veto(model, gallery, bias, measured_noise)

    # Reuse identical physics, inputs and scoring in this isolated worker process.
    with patch.object(gm, "GyroGuard", policy):
        return gm.audit(job)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("regression", "final"), required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        p.error("choose a new output directory")
    gm.load_bank(a.bank)
    a.out.mkdir(parents=True)
    rows = gm.cases() if a.suite == "regression" else final_cases()
    modes = ("static", "matched", "veto")
    result = [dict(case=r, modes={}) for r in rows]
    jobs = [(r, a.bank, m) for r in rows for m in modes]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, data in enumerate(pool.map(compare, jobs)):
            rec = result[i // 3]
            rec["modes"][data["mode"]] = data
            if len(rec["modes"]) == 3:
                print(
                    i // 3 + 1,
                    rec["case"]["terrain"],
                    {
                        m: (v["switch"]["trigger_ms"], v["sides"], v["tail_and_motion"])
                        for m, v in rec["modes"].items()
                    },
                    flush=True,
                )
    out = dict(
        source="offline_simulation",
        hardware_output=False,
        suite=a.suite,
        records=result,
        mujoco=mj.__version__,
        numpy=np.__version__,
        noise_cap_dps=NOISE_CAP,
        excess_limit_dps=EXCESS_LIMIT,
        history=HISTORY,
        deadlines_ms=[d * 10 for d in DECISIONS],
        bank_sha256=json.loads((a.bank / "bank.json").read_text(encoding="utf8"))[
            "sha256"
        ],
    )
    with (a.out / "summary.json").open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print("仅比较离线收步分支。读完相同输入下原有与改动后的负例再判断。")


if __name__ == "__main__":
    main()

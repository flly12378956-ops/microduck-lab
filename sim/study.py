"""Run contact studies without device access, external meshes or private files."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .controller import BranchGuard
from .plant import ROOT, SAMPLES, TERRAINS, model, run


def summary(r):
    segments = []
    for j, name in enumerate(("L", "R")):
        air = r.loads[:, j] < 0.7
        intervals = np.flatnonzero(np.diff(np.r_[False, air, False])).reshape(-1, 2)
        for a, b in intervals:
            if b - a >= 250 and a > 0 and b < len(air):
                segments.append((int(b), name, int(b - a)))
    segments.sort()
    delta = 1000 * (r.qpos[-1, :3] - r.qpos[0, :3])
    landing = r.footprint["landings"]
    spans = [b["ms"] - a["ms"] for a, b in zip(landing, landing[1:])]
    checks = {
        "completed_14s": len(r.qpos) == SAMPLES and r.stop_time is None and r.warnings == 0,
        "four_alternating": "".join(x["side"] for x in landing) in ("LRLR", "RLRL"),
        "every_step_20mm": bool(landing) and all(x["length_mm"] >= 20 for x in landing),
        "interval_max_700ms": len(spans) == 3 and max(spans) <= 700,
        "twist_max_half_degree": r.footprint["twist_screen"] == "within",
        "slip_max_2mm": r.footprint["peak_slip_mm"] is not None and r.footprint["peak_slip_mm"] <= 2,
        "no_saturation": r.saturated == 0,
    }
    return dict(
        screen=checks,
        all_listed_checks=all(checks.values()),
        intervals_ms=spans,
        mass_kg=round(r.mass, 8),
        samples=len(r.qpos),
        dx_mm=round(float(delta[0]), 5),
        dy_mm=round(float(delta[1]), 5),
        peak_abs_motor_Nm=round(float(r.torque.max()), 6),
        peak_tilt_deg=round(float(r.tilt.max()), 5),
        saturation_substeps=r.saturated,
        stop_s=r.stop_time,
        warnings=r.warnings,
        **r.footprint,
        unload_intervals=[dict(side=n, end_ms=t, ms=length) for t, n, length in segments],
    )


def compare_archive(rollout, name):
    # One 17-coordinate checkpoint per sampled state. These are simulated
    # coordinates of the original chassis and ten joints, not real measurements.
    expected = np.loadtxt(ROOT / f"profiles/{name}_state.csv", delimiter=",", skiprows=1)
    if expected.shape != (SAMPLES, 18) or not np.array_equal(
        expected[:, 0], np.arange(SAMPLES) * 10 + 0.5
    ):
        raise ValueError("unexpected checkpoint set")
    if rollout.qpos.shape != (SAMPLES, 17):
        return {"match": False, "reason": "incomplete"}
    delta = abs(rollout.qpos - expected[:, 1:])
    peak = float(delta.max())
    return {
        "match": peak < 1e-6,
        "max_coordinate_difference": peak,
        "samples": SAMPLES,
        "tolerance": 1e-6,
    }


def save(folder, result, metadata):
    folder.mkdir(parents=True, exist_ok=False)
    fields = [
        "state_ms",
        "contact_and_gyro_ms",
        "x_mm",
        "y_mm",
        "z_mm",
        "tilt_deg",
        "left_N",
        "right_N",
        "gyro_x_dps",
        "gyro_y_dps",
        "gyro_z_dps",
        "max_abs_motor_Nm",
        "com_x_mm",
        "com_y_mm",
        "com_z_mm",
    ]
    dest = folder / "motion.csv"
    with dest.open("x", encoding="utf8", newline="") as out:
        w = csv.writer(out)
        w.writerow(fields)
        for i, q in enumerate(result.qpos):
            w.writerow(
                [
                    i * 10 + 0.5,
                    i * 10,
                    *np.round(q[:3] * 1000, 6),
                    round(result.tilt[i], 5),
                    *np.round(result.loads[i * 10], 5),
                    *np.round(result.gyro[i], 6),
                    round(result.torque[i].max(), 6),
                    *np.round(result.com[i] * 1000, 6),
                ]
            )
    metadata.update(
        outcome=summary(result),
        trace_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        source="offline_simulation",
        mujoco=mj.__version__,
        hardware_output=False,
    )
    (folder / "result.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def study(name, mode, folder, baseline=None, reference_delay_ms=0, gyro_trace=None, **options):
    params = dict(terrain=name, mode=mode, reference_delay_ms=reference_delay_ms, **options)
    guard = None
    if mode in ("guarded", "trim"):
        if baseline is None:
            baseline = run(delay_ms=reference_delay_ms)
        guard = BranchGuard(model(), baseline.gyro, trim=mode == "trim")
    ref = name if mode == "archive" else "level"
    r = run(name, ref, guard, gyro_trace=gyro_trace, **options)
    if guard is not None:
        params["guard"] = guard.status()
    if mode == "archive":
        params["comparison"] = compare_archive(r, name)
    save(folder, r, params)
    return params


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--terrain", choices=(*TERRAINS, "all"), default="all")
    cli.add_argument("--mode", choices=("archive", "nominal", "guarded", "trim"), default="archive")
    cli.add_argument("--reference-delay-ms", type=int, default=0)
    cli.add_argument("--delay-ms", type=int, default=0)
    cli.add_argument("--mu", type=float, default=0.8)
    cli.add_argument("--noise-dps", type=float, default=0.0)
    cli.add_argument("--seed", type=int, default=7)
    a = cli.parse_args(argv)
    if a.reference_delay_ms and (
        a.mode not in ("guarded", "trim") or not 0 <= a.reference_delay_ms <= 100
    ):
        cli.error("reference delay requires a feedback mode and must be 0..100 ms")
    if a.mode == "archive" and (a.mu != 0.8 or a.delay_ms or a.noise_dps):
        cli.error("use nominal or guarded for perturbations")
    if a.seed < 0 or not (0.15 <= a.mu <= 1.4 and 0 <= a.noise_dps <= 5 and 0 <= a.delay_ms <= 100):
        cli.error("invalid simulation parameters")
    if a.out.exists():
        cli.error("use a fresh output directory")
    a.out.mkdir(parents=True)
    names = TERRAINS if a.terrain == "all" else [a.terrain]
    baseline = run(delay_ms=a.reference_delay_ms) if a.mode in ("guarded", "trim") else None
    status = 0
    for name in names:
        row = study(
            name,
            a.mode,
            a.out / name,
            baseline,
            reference_delay_ms=a.reference_delay_ms,
            delay_ms=a.delay_ms,
            mu=a.mu,
            noise_dps=a.noise_dps,
            seed=a.seed,
        )
        d = row["outcome"]
        ok = row.get("comparison", {}).get("match", True)
        if not ok or d["warnings"] or d["stop_s"] is not None:
            status = 2
        print(
            name,
            a.mode,
            "dx_mm",
            d["dx_mm"],
            "dy_mm",
            d["dy_mm"],
            "landings",
            len(d["landings"]),
            "twist_deg",
            d["peak_twist_deg"],
            d["twist_screen"],
            "checks",
            d["all_listed_checks"],
            "stop_s",
            d["stop_s"],
            row.get("guard", row.get("comparison", "")),
        )
    print("SIMULATION ONLY | 结果只描述当前模型与输入。")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

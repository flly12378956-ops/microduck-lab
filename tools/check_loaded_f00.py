"""Offline sensitivity of the fixed-upper-body F00 model. No hardware access.

Run from the repository root. A scale reading is used as a hypothetical whole-body
mass only. All deviation is assigned to the rigid trunk. Inputs and generated files
are private when you use measured values. Do not export targets to the robot.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import plant  # noqa: E402
from sim.controller import BranchGuard  # noqa: E402
from sim.study import summary  # noqa: E402

BASE_MODEL = plant.model
BASE_MASS_G = float(BASE_MODEL().body_mass.sum()) * 1000
TERRAIN = ("level", "pulse", "strip")


def inertial_variant(delta_g, local_shift_mm):
    """Counterfactual, NOT an identified load. Keep link masses and all actuator limits unchanged."""
    shift = np.asarray(local_shift_mm, dtype=float)
    if (
        shift.shape != (3,)
        or not np.isfinite(shift).all()
        or not np.isfinite(delta_g)
        or not 1800 <= BASE_MASS_G + delta_g <= 4000
        or np.max(np.abs(shift)) > 30
    ):
        raise ValueError("Hypothesis outside simulation study")
    model = BASE_MODEL()
    trunk = model.body("trunk")
    before = float(trunk.mass[0])
    after = before + delta_g / 1000
    if delta_g or np.any(shift):
        if after <= 0:
            raise ValueError("non-positive upper body mass")
        trunk.mass[0] = after
        # Uniform density change with preserved radius of gyration, then translate whole inertia.
        trunk.inertia[:] *= after / before
        trunk.ipos[:] += shift / 1000
        mj.mj_setConst(model, mj.MjData(model))
    np.testing.assert_allclose(
        model.body_mass.sum() * 1000, BASE_MASS_G + delta_g, atol=1e-6
    )
    np.testing.assert_allclose(
        model.body_subtreemass[trunk.id] * 1000, BASE_MASS_G + delta_g, atol=1e-6
    )
    return model


def initial(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    idx = model.body("trunk").id
    xyz = data.subtree_com[idx].copy()
    return xyz * 1000, data.xmat[idx].reshape(3, 3).T @ (xyz - data.xpos[idx]) * 1000


def xyz3(a):
    return [round(float(x), 6) for x in a]


def describe(r, guard=None, model=None):
    stats = summary(r)
    max_motor = int(np.argmax(r.torque.max(axis=0)))
    row = dict(
        checks_pass=stats["all_listed_checks"],
        screen=stats["screen"],
        failed=[k for k, v in stats["screen"].items() if not v],
        landings=stats["landings"],
        sides="".join(event["side"] for event in stats["landings"]),
        steps_mm=[event["length_mm"] for event in stats["landings"]],
        intervals_ms=stats["intervals_ms"],
        peak_twist_deg=stats["peak_twist_deg"],
        first_over_ms=stats["first_twist_over_ms"],
        peak_slip_mm=stats["peak_slip_mm"],
        peak_tilt_deg=stats["peak_tilt_deg"],
        dx_mm=stats["dx_mm"],
        dy_mm=stats["dy_mm"],
        saturation_substeps=r.saturated,
        peak_abs_motor_Nm=stats["peak_abs_motor_Nm"],
        peak_axis=model.actuator(max_motor).name if model is not None else None,
        stop_s=r.stop_time,
        warnings=r.warnings,
        samples=len(r.qpos),
        guard=guard.status() if guard else None,
    )
    if not stats["screen"]["completed_14s"]:
        row["rest_tail"] = None
        return row
    q = r.qpos[-100:, :7]
    pos = q[:, :2] * 1000
    w, x, y, z = q[:, 3:7].T
    yaw = np.rad2deg(
        np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    )
    metrics = dict(
        max_xy_from_first_mm=float(np.linalg.norm(pos - pos[0], axis=1).max()),
        peak_com_speed_mm_s=float(
            np.linalg.norm(np.diff(r.com[-100:], axis=0), axis=1).max() * 100000
        ),
        tilt_span_deg=float(np.ptp(r.tilt[-100:])),
        yaw_span_deg=float(np.ptp(yaw)),
        min_load_left_N=float(r.loads[-1000:, 0].min()),
        min_load_right_N=float(r.loads[-1000:, 1].min()),
    )
    # Additional tail diagnostic only. Never a hardware or four-step pass.
    metrics["quiet_diagnostic"] = (
        metrics["min_load_left_N"] > 1
        and metrics["min_load_right_N"] > 1
        and metrics["max_xy_from_first_mm"] <= 1
        and metrics["peak_com_speed_mm_s"] <= 5
        and metrics["tilt_span_deg"] <= 0.5
        and metrics["yaw_span_deg"] <= 0.5
    )
    row["rest_tail"] = {
        key: (round(val, 6) if isinstance(val, float) else val)
        for key, val in metrics.items()
    }
    return row


@lru_cache(maxsize=1)
def stock_gyro():
    # Independent flat reference for every unknown inertial variant.
    return plant.run().gyro


def case(job):
    name, delta_g, shift, compare = job
    stock = stock_gyro()
    model = inertial_variant(delta_g, shift)
    com_world, com_trunk = initial(model)
    old_world, old_trunk = initial(BASE_MODEL())
    result = dict(
        label=name,
        delta_g=round(delta_g, 6),
        mass_g=round(BASE_MASS_G + delta_g, 6),
        trunk_shift_mm=xyz3(shift),
        world_com0_mm=xyz3(com_world),
        world_shift_mm=xyz3(com_world - old_world),
        base_frame_com0_mm=xyz3(com_trunk),
        base_frame_shift_mm=xyz3(com_trunk - old_trunk),
        rows=[],
    )
    with patch.object(plant, "model", lambda: inertial_variant(delta_g, shift)):
        for terrain in TERRAIN:
            guard = BranchGuard(model, stock, trim=True)
            r = plant.run(terrain, feedback=guard)
            result["rows"].append(
                dict(terrain=terrain, mode="trim", **describe(r, guard, model))
            )
        if compare:
            # Matched reference is a separate optimistic study, acquired on level terrain first.
            flat = plant.run("level")
            for terrain in TERRAIN:
                r = flat if terrain == "level" else plant.run(terrain)
                result["rows"].append(
                    dict(terrain=terrain, mode="nominal", **describe(r, model=model))
                )
            if (
                len(flat.gyro) == plant.SAMPLES
                and not flat.warnings
                and flat.stop_time is None
            ):
                for terrain in TERRAIN:
                    guard = BranchGuard(model, flat.gyro, trim=True)
                    r = plant.run(terrain, feedback=guard)
                    result["rows"].append(
                        dict(
                            terrain=terrain,
                            mode="matched_trim",
                            **describe(r, guard, model),
                        )
                    )
    return result


def variants():
    yield "baseline", 0, (0, 0, 0)
    for g in (-300, -200, -100, -50, -20, 20, 50, 100, 200, 300):
        yield f"mass_{g:+d}g", g, (0, 0, 0)
    for axis, name in enumerate("xyz"):
        for mm in (-10, -5, -2, -1, 1, 2, 5, 10):
            shift = [0, 0, 0]
            shift[axis] = mm
            yield f"trunk_{name}_{mm:+d}mm", 0, tuple(shift)
    for delta in (-100, 100):
        for dx in (-5, 5):
            for dy in (-5, 5):
                yield f"mix_{delta:+d}g_{dx:+d}x_{dy:+d}y_5z", delta, (dx, dy, 5)


class HypotheticalRequest:
    """Synthetic experiment. Only the common-prefix two-step continuation is eligible."""

    def __init__(self, model, request_ms):
        reference = plant.targets(model, "level")
        self.short = plant.targets(model, "strip")
        self.fork = int(np.flatnonzero(np.any(reference != self.short, axis=1))[0])
        if (
            type(request_ms) is not int
            or request_ms < 0
            or request_ms % 10
            or request_ms >= plant.SAMPLES * 10
        ):
            raise ValueError("Choose a known controller tick")
        self.request_tick = request_ms // 10
        self.branch = False

    def tick(self, sample, gyro, nominal):
        if sample == self.request_tick:
            self.branch = sample + 2 <= self.fork
        return self.short[sample] if self.branch else nominal


def run_case(item):
    terrain, request_ms = item
    model = plant.model()
    policy = HypotheticalRequest(model, request_ms)
    r = plant.run(terrain, feedback=policy)
    row = describe(r, model=model)
    i = request_ms // 10
    assert i < len(r.qpos)
    if policy.branch:
        np.testing.assert_array_equal(
            r.controls, plant.targets(model, "strip")[: len(r.qpos)]
        )
    else:
        np.testing.assert_array_equal(
            r.controls, plant.targets(model, "level")[: len(r.qpos)]
        )
    distances = np.linalg.norm(r.qpos[i:, :2] - r.qpos[i, :2], axis=1) * 1000
    last = np.flatnonzero(np.any(np.diff(r.controls, axis=0) != 0, axis=1))
    row.update(
        terrain=terrain,
        request_ms=request_ms,
        request_sample_ms=request_ms + 0.5,
        fork_ms=10 * policy.fork,
        switched_to_short=policy.branch,
        landings_after=sum(event["ms"] >= request_ms for event in row["landings"]),
        last_target_change_ms=10 * (int(last[-1]) + 1) if len(last) else None,
        max_post_request_xy_excursion_mm=round(float(distances.max()), 5),
        net_post_request_dx_mm=round(float(r.qpos[-1, 0] - r.qpos[i, 0]) * 1000, 5),
    )
    return row


def stop_window(a):
    a.out.mkdir(parents=True, exist_ok=False)
    jobs = [
        (t, k)
        for t in ("level", "strip", "pulse")
        for k in (3000, 3900, 4170, 4300, 4330, 4340, 4500, 4820, 5100, 5800)
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(run_case, jobs))
    for row in rows:
        print(
            *[
                row[k]
                for k in (
                    "terrain",
                    "request_ms",
                    "switched_to_short",
                    "landings_after",
                    "max_post_request_xy_excursion_mm",
                    "stop_s",
                )
            ]
        )
    out = {
        "source": "offline synthetic timed requests not provided by the stock controller",
        "interpretation": "Missed requests keep the original level trajectory as a counterexample. Never a safe fallback or emergency stop.",
        "hardware_output": False,
        "rows": rows,
    }
    (a.out / "stop_window.json").write_text(
        json.dumps(out, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    p.add_argument(
        "--matrix", action="store_true", help="43 predefined inertia variants"
    )
    p.add_argument(
        "--mass-g",
        type=float,
        help="Hypothetical whole-robot grams, assigned only to trunk",
    )
    p.add_argument(
        "--trunk-shift-mm",
        nargs=3,
        type=float,
        help="Hypothetical trunk-only displacement XYZ",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Include fixed gait and a separate ideal reference",
    )
    p.add_argument(
        "--stop-window",
        action="store_true",
        help="Offline two-step switch counterexamples, never an emergency stop",
    )
    a = p.parse_args(argv)
    if a.stop_window:
        if (
            a.matrix
            or a.compare
            or a.mass_g is not None
            or a.trunk_shift_mm is not None
        ):
            p.error("--stop-window uses the stock model only")
        stop_window(a)
        return
    if a.matrix and (a.mass_g is not None or a.trunk_shift_mm is not None):
        p.error("Use --matrix or a single hypothetical load")
    g = BASE_MASS_G if a.mass_g is None else a.mass_g
    shift = a.trunk_shift_mm or [0.0, 0.0, 0.0]
    if not (1800 <= g <= 4000) or not all(abs(s) <= 30 for s in shift):
        p.error(
            "study ranges only: 1800..4000 grams, each trunk displacement -30..30 mm"
        )
    jobs = list(variants()) if a.matrix else [("custom", g - BASE_MASS_G, shift)]
    a.out.mkdir(parents=True, exist_ok=False)
    records = []
    with ProcessPoolExecutor(max_workers=min(len(jobs), a.workers)) as pool:
        for row in pool.map(case, ((*j, a.compare) for j in jobs)):
            records.append(row)
            print(
                row["label"],
                round(row["mass_g"], 2),
                row["base_frame_shift_mm"],
                [
                    (q["terrain"], q["checks_pass"], len(q["landings"]))
                    for q in row["rows"]
                    if q["mode"] == "trim"
                ],
                flush=True,
            )
    document = dict(
        source="offline simulation, assumed inertia, fixed upper body. Mass input not independently verified",
        hardware_output=False,
        xml_sha256=hashlib.sha256(
            (plant.ROOT / "models/f00.xml").read_bytes()
        ).hexdigest(),
        versions=dict(
            mujoco=mj.__version__, numpy=np.__version__, python=sys.version.split()[0]
        ),
        original_mass_g=BASE_MASS_G,
        run_count=sum(len(j["rows"]) for j in records),
        studies=records,
    )
    (a.out / "inertia.json").write_text(
        json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(
        document["run_count"],
        "scored simulations. No robot commands. See inertia.json for failures.",
    )


if __name__ == "__main__":
    main()

"""Check simulated hip angles against reported R2 rear-head distance minima.

Only the fixed S43 core branches are replayed. Private mesh distances are inputs
to the bound. This module neither loads meshes nor controls hardware.
"""

import argparse
import json
from unittest.mock import patch

import mujoco as mj
import numpy as np

from sim import plant, r2_inertia, stride_plans, stride_routes, stride_score
from tools import forecast_scenarios

PLAN_SHA = {
    "2": "573347d2d5ee2fde823fd035a22fa7b2b6b84e06eb99d49c89e86797f1a29899",
    "3": "4587a8f9d738b9a16954b5e20e17dd742b17c1c823e1ff29bd4a05db7e14dffc",
    "6": "d5d68088ad45a2efbc6c3d9d734fa28b0f533c687da822c437961db23c832c70",
    "8": "a34e35a3914255eec35d958d21ba6be6ba86dff5e3815fa96ba1a30743e38e6f",
    "10": "2fce683fe5014f8adad43b6c4f19ed50aa72a70501a48ef57c96a70345c8d235",
    "11": "79bf69e2721c39f8e1aa3df2dc3f52a0d960ad0af269e1cea7be4b1613492f35",
    "12": "11a70d8da9e3a12ab42c978444c48692667a0ac93a271051922d1f80701666ea",
    "hold52": "1b8b62a69b64da1adcd112c9dc7a61602b9ea96f50618938e6aab297c6b5b62d",
    "hold252": "f8ac6516607d7f277b66f914aac8cf36e256cc6ce160e809d030d5855a87e32e",
}
SURFACES = ("level", "strip", "pulse")
COLUMNS = {"left": 7, "right": 12}
# Nominal outer 96-gon, 2,501 nodes per side, from docs/r2-s43-clearance.md.
GRID_FLOOR_NM = {"left": 335571, "right": 335571}
MAX_RAD = 0.125
STEP_URAD = 100
RADIUS_UM = 9852
PAD_NM = 2


def summarize_poses(poses):
    """Report angular domain coverage, conditional on the stated assembly."""
    q = np.asarray(poses)
    if (
        q.shape != (28001, 17)
        or q.dtype.kind != "f"
        or not np.isfinite(q).all()
        or np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1.0)) > 1e-9
    ):
        raise ValueError("expected the full finite 14 s R2 pose history with initial pose")
    # d(x) >= d(nearest grid node) - radius * half step - numerical padding.
    # A micrometre times a microradian is 1/1000 nanometre. Round loss up.
    loss_nm = (RADIUS_UM * STEP_URAD + 1999) // 2000 + PAD_NM
    report = {
        "source": "reported_grid_minima",
        "hardware_output": False,
        "authorizes_motion": False,
        "samples": len(q),
        "qpos_sha256": stride_plans.digest(q),
    }
    for side, index in COLUMNS.items():
        lo, hi = float(q[:, index].min()), float(q[:, index].max())
        covered = -MAX_RAD <= lo and hi <= MAX_RAD
        floor = GRID_FLOOR_NM[side]
        report[side] = {
            "range_rad": [lo, hi],
            "covered": covered,
            "grid_floor_nm": floor,
            "lower_nm": floor - loss_nm if covered else None,
        }
    return report


def replay(branch, terrain):
    """Rebuild measured simulation states with the original 0.5 ms integrator."""
    if branch not in PLAN_SHA or terrain not in SURFACES:
        raise ValueError("unknown fixed S43 branch or terrain")
    if branch.startswith("hold"):
        table = stride_routes.choose("s43", int(branch[4:]) - 2)[1]
    else:
        table = stride_routes.plan("s43", int(branch))
    if stride_plans.digest(table) != PLAN_SHA[branch]:
        raise RuntimeError("changed S43 reference table")
    row = next(x for x in forecast_scenarios.scenarios("core") if x["terrain"] == terrain)
    _, _, trace = forecast_scenarios.inputs(row)
    model = r2_inertia.model("r2")
    for side, index in COLUMNS.items():
        if int(model.joint(side + "_hip_yaw").qposadr[0]) != index:
            raise RuntimeError("unexpected R2 joint order")
    if model.opt.timestep != 0.0005 or row.get("delay_ms") != 0:
        raise RuntimeError("unexpected integration or delivery interval")
    poses = [model.key_qpos[0].copy()]
    step = mj.mj_step

    def record(m, d):
        step(m, d)
        poses.append(d.qpos.copy())

    # Use a standalone process. The temporary recorder wraps the simulator globally.
    with patch.object(plant, "model", return_value=model), patch.object(mj, "mj_step", record):
        result = plant.run(
            feedback=stride_score.Fixed(table),
            gyro_trace=trace,
            **forecast_scenarios.physical(row),
        )
    q = np.asarray(poses)
    if (
        result.stop_time is not None
        or result.warnings
        or not np.array_equal(result.controls, table)
        or not np.array_equal(result.qpos, q[1::20])
    ):
        raise RuntimeError("incomplete or inconsistent fixed replay")
    return {
        **summarize_poses(q),
        "branch": branch,
        "terrain": terrain,
        "plan_sha256": PLAN_SHA[branch],
        "landings": len(result.footprint["landings"]),
        "saturated_substeps": int(result.saturated),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=tuple(PLAN_SHA), default="12")
    parser.add_argument("--terrain", choices=SURFACES, default="level")
    args = parser.parse_args()
    report = replay(args.branch, args.terrain)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0 if all(report[s]["covered"] for s in COLUMNS) else 1


if __name__ == "__main__":
    raise SystemExit(main())

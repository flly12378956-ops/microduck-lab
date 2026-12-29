"""An independent second opportunity for a planned stop. Simulation only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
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
from tools import gait_candidate as frozen  # noqa: E402

FORK = 523
HOLD = 527
NOTICE = 2


def third_plan(walk):
    """Same complete prefix, then an 80 ms cosine-free deceleration to a fixed posture."""
    out = walk.copy()
    n = HOLD - FORK
    u = np.minimum(1, np.arange(len(walk) - FORK) / (2 * n))
    t = FORK + (2 * u - u * u) * n
    k = t.astype(int)
    f = (t - k)[:, None]
    out[FORK:] = plant.TICK * np.rint(
        ((1 - f) * walk[k] + f * walk[k + 1]) / plant.TICK
    )
    return out


class SecondWindow:
    """Same causal trigger as before. A late request cannot alter past commands."""

    def __init__(self, model, *, request_ms=None, flat_gyro=None):
        self.first = frozen.Candidate(model, request_ms=request_ms, flat_gyro=flat_gyro)
        self.third = third_plan(self.first.walk)
        self.use_third = False

    def tick(self, sample, gyro, reference):
        value = self.first.tick(sample, gyro, reference)
        if (
            self.first.trigger == sample
            and not self.first.brake
            and sample + NOTICE <= FORK
        ):
            self.use_third = True
        if self.use_third:
            return self.third[sample].copy()
        return value

    def status(self):
        s = self.first.status()
        if self.use_third:
            s.update(switched=True, too_late=False, fork_ms=FORK * 10)
        s["planned_steps"] = 2 if self.first.brake else 3 if self.use_third else 4
        return s


def new_cases():
    axes = []
    for g in (-24, 24):
        axes.append(dict(group="mass", delta_g=g))
    for j in range(3):
        for x in (-0.55, 0.55):
            shift = [0, 0, 0]
            shift[j] = x
            axes.append(dict(group="com", trunk_shift_mm=shift))
    axes.append(dict(group="delay", delay_ms=5))
    rows = [dict(**a, terrain=t) for a in axes for t in frozen.loaded.TERRAIN]
    rows.extend(
        dict(group="pulse", terrain="pulse", pulse_mu=u, pulse_shift_ms=h)
        for h in (-31, 31)
        for u in (0.6, 0.65)
    )
    return [dict(**r, seed=i + 97100, noise_dps=0.3) for i, r in enumerate(rows)]


def experiments(suite):
    if suite == "holdout":
        return [(row, 4820) for row in new_cases()]
    if suite == "development":
        return [(row, 4820) for row in frozen.cases("development")]
    if suite == "core":
        return [
            (row, k)
            for row in frozen.cases("core")
            for k in (4330, 4340, 4820, 5210, 5220, 5300, 5800, None)
        ]
    raise ValueError("unknown suite")


def score(res, policy, audit):
    d = frozen.loaded.describe(res)
    status = policy.status()
    t = status["trigger_ms"]
    if t is not None and t // 10 < len(res.qpos):
        xy = res.qpos[t // 10 :, :2]
        d["max_post_request_xy_mm"] = round(
            float(np.max(np.linalg.norm(xy - xy[0], axis=1)) * 1000), 6
        )
        d["later_landings"] = sum(x["ms"] >= t for x in d["landings"])
    d.update(switch=status, joined_twist_deg=audit, hardware_output=False)
    tail = d["rest_tail"]
    d["three_step_diagnostic"] = bool(
        status.get("planned_steps") == 3
        and d["sides"] == "RLR"
        and tail
        and tail["quiet_diagnostic"]
        and d["screen"]["completed_14s"]
        and d["screen"]["no_saturation"]
        and d["screen"]["every_step_20mm"]
        and max(d["intervals_ms"]) <= 700
        and d["screen"]["twist_max_half_degree"]
        and d["screen"]["slip_max_2mm"]
        and audit is not None
        and audit <= 0.5
    )
    return d


def compare(job):
    row, request, folder = job
    pars = row.copy()
    pars.pop("group")
    terrain = pars.pop("terrain")
    grams = pars.pop("delta_g", 0)
    shift = pars.pop("trunk_shift_mm", [0, 0, 0])
    gyro = frozen.flat_reference() if request is None else None
    trials = []
    controls = []
    for policy_type in (frozen.Candidate, SecondWindow):
        m = frozen.loaded.inertial_variant(grams, shift)
        policy = policy_type(m, request_ms=request, flat_gyro=gyro)
        audit = []

        def measure(feet, loads):
            audit.append(frozen.strict_yaw(feet, loads))
            return footprint.measure(feet, loads)

        with (
            patch.object(plant, "model", lambda: m),
            patch.object(plant, "measure", measure),
        ):
            res = plant.run(terrain, feedback=policy, **pars)
        trials.append(score(res, policy, audit[0]))
        controls.append(res.controls)
        if policy_type is SecondWindow and folder is not None and request == 4820:
            study.save(
                folder / terrain,
                res,
                dict(
                    terrain=terrain,
                    mode="third",
                    request_ms=request,
                    switch=policy.status(),
                    **pars,
                ),
            )
    n = min(map(len, controls))
    # Old and new must be byte-identical until the second fork.
    prefix = min(n, FORK)
    if not np.array_equal(controls[0][:prefix], controls[1][:prefix]):
        raise RuntimeError("control history diverged before the second window")
    if trials[1]["switch"]["planned_steps"] != 3 and not np.array_equal(*controls):
        raise RuntimeError("unexpected change outside the second window")
    return dict(
        case=row,
        request_ms=request,
        trigger_source="gyro" if request is None else "scheduled",
        original=trials[0],
        second=trials[1],
        identical_prefix_samples=prefix,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--suite", choices=("core", "holdout", "development"), default="core"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("choose an unused output folder")
    args.out.mkdir(parents=True)
    jobs = [
        (r, k, args.out / "third" if args.suite == "core" else None)
        for r, k in experiments(args.suite)
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rec in pool.map(compare, jobs):
            rows.append(rec)
            print(
                len(rows),
                rec["case"]["terrain"],
                rec["request_ms"],
                rec["second"]["switch"],
                rec["second"]["sides"],
                rec["second"]["three_step_diagnostic"],
                flush=True,
            )
    attempted = [r for r in rows if r["second"]["switch"]["planned_steps"] == 3]
    meta = dict(
        suite=args.suite,
        mujoco=mj.__version__,
        numpy=np.__version__,
        source="offline_simulation",
        hardware_output=False,
        tried_third=len(attempted),
        three_step_diagnostic=sum(
            r["second"]["three_step_diagnostic"] for r in attempted
        ),
        plan_sha256=hashlib.sha256(
            third_plan(frozen.plans(plant.model())[0]).astype("<f8").tobytes()
        ).hexdigest(),
        records=rows,
    )
    with (args.out / "summary.json").open("x", encoding="utf8") as dest:
        json.dump(meta, dest, indent=2, allow_nan=False)
        dest.write("\n")
    print("仅作仿真诊断。计划三次落地不能计为四步通过或实机急停。")


if __name__ == "__main__":
    main()

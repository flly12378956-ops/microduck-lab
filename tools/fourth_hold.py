"""Probe one late response slot in closed loop. Retain every missed deadline.

This is a separate simulation experiment, not an actuator or an emergency stop.
The reference arrays contain commanded positions, never future observations.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import gait_shape as g

ALARM = 593
FORK = 595


def return_plan(walk):
    if walk.shape != (g.plant.SAMPLES, 10) or not np.isfinite(walk).all():
        raise ValueError("need a finite 14-second plan")
    pos = np.rint(walk / g.plant.TICK).astype(np.int64)
    clock = np.arange(len(walk) - FORK)
    w = (0.5 - 0.5 * np.cos(np.pi * np.clip(clock / 85, 0, 1)))[:, None]
    v = (0.5 - 0.5 * np.cos(np.pi * np.clip((clock - 85) / 75, 0, 1)))[:, None]
    midway = np.rint((1 - w) * pos[603] + w * pos[665])
    target = np.rint((1 - v) * midway + v * pos[-1]).astype(np.int64)
    for i in range(FORK, FORK + 60):
        prev = pos[i - 1]
        vel = prev - pos[i - 2]
        wanted = np.clip(target[i - FORK] - prev, -3, 3)
        pos[i] = prev + np.clip(wanted, vel - 3, vel + 3)
    pos[FORK + 60 :] = target[60:]
    if (
        np.max(abs(np.diff(pos, axis=0))) > 8
        or np.max(abs(np.diff(pos, n=2, axis=0))) > 3
    ):
        raise ValueError("return outside difference limits")
    out = walk.copy()
    out[FORK:] = pos[FORK:] * g.plant.TICK
    return out


class Probe:
    def __init__(self, inner):
        self.inner = inner
        self.plan = return_plan(inner.matched.first.walk)
        self.active = False

    def tick(self, sample, gyro, nominal):
        ordinary = self.inner.tick(sample, gyro, nominal)
        if sample == ALARM:
            status = self.inner.status()
            self.active = bool(
                status["too_late"]
                and status["trigger_ms"] == 10 * sample
                and status["planned_steps"] == 4
                and not status["switched"]
            )
        return self.plan[sample].copy() if self.active and sample >= FORK else ordinary

    def status(self):
        # Do not clear the late flag or turn the trial into a successful walk.
        return self.inner.status()


def replay(row, policy, trace):
    m = g.gm.frozen.loaded.inertial_variant(row["delta_g"], row["trunk_shift_mm"])
    audit = {}

    def measure(feet, loads):
        audit.update(
            previous=g.gm.frozen.strict_yaw(feet, loads),
            filled=g.lab.joined_support(feet, loads),
        )
        return g.lab.footprint.measure(feet, loads)

    with (
        patch.object(g.plant, "model", lambda: m),
        patch.object(g.plant, "measure", measure),
    ):
        sim = g.plant.run(feedback=policy, gyro_trace=trace, **g.fs.physical(row))
    if not policy.active:
        return g.lab.score(
            sim, m, policy, policy.inner.matched.first.walk, audit, row["delay_ms"]
        ), sim
    stats = g.gm.frozen.loaded.describe(sim, model=m)
    xy = sim.qpos[ALARM:, :2]
    post = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000)
    extra = sum(j["ms"] >= ALARM * 10 for j in stats["landings"])
    physics = bool(
        stats["checks_pass"]
        and stats["rest_tail"]
        and stats["rest_tail"]["quiet_diagnostic"]
        and audit["previous"] is not None
        and audit["previous"] <= 0.5
        and audit["filled"]["within"]
        and not extra
        and not stats["warnings"]
        and stats["stop_s"] is None
    )
    return dict(
        **stats,
        switch=policy.status(),
        max_post_request_xy_mm=round(post, 6),
        later_landings=extra,
        filled=audit["filled"],
        joined_twist_deg=audit["previous"],
        physical_screen=physics,
        branch_ok=False,
        four_clean=False,
        hardware_output=False,
    ), sim


def compare(job):
    idx, row, root, changed = job
    _, b = g.banks(root, changed)
    bias, sigma, noise = g.fs.inputs(row)
    old = g.LateRecovery(g.alternative(b, bias, sigma))
    new = Probe(g.LateRecovery(g.alternative(b, bias, sigma)))
    ref, controls, gyro = g.lab.run_one(row, old, noise, old.matched.first.walk)
    stats, sim = replay(row, new, noise)
    first, _ = g.lab.first_difference(sim.controls, controls, row["delay_ms"])
    applied = g.lab.applied_time(first, row["delay_ms"], sim)
    if not new.active:
        if (
            ref != stats
            or not np.array_equal(controls, sim.controls)
            or not np.array_equal(gyro, sim.gyro)
        ):
            raise RuntimeError("untriggered trajectory changed")
        ok = True
    else:
        if (
            first != FORK * 10
            or g.lab.exact_departure(sim.controls, controls) != first
            or applied is None
            or not np.array_equal(
                gyro[: applied // 10 + 1], sim.gyro[: applied // 10 + 1]
            )
            or stats["switch"] != ref["switch"]
            or not stats["switch"]["too_late"]
        ):
            raise RuntimeError("late-decision invariant failed")
        ok = bool(
            stats["physical_screen"]
            and stats["landings"] == ref["landings"]
            and stats["max_post_request_xy_mm"] < ref["max_post_request_xy_mm"]
        )
    return dict(
        row=idx,
        case=row,
        triggered=new.active,
        first_changed_ms=first,
        first_applied_ms=applied,
        reduced_or_identical=ok,
        reference=ref,
        response=stats,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--shape", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower() != ".json":
        p.error("choose a new JSON file")
    g.banks(a.bank, a.shape)
    jobs = [
        (i, row, a.bank, a.shape)
        for i, row in enumerate(g.final_checks(True), 1)
        if row["terrain"] == "level"
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(compare, jobs))
    changed = [v for v in results if v["triggered"]]
    for v in changed:
        print(
            v["row"],
            "ms",
            v["first_applied_ms"],
            "mm",
            v["reference"]["max_post_request_xy_mm"],
            "->",
            v["response"]["max_post_request_xy_mm"],
            "仍记迟报",
        )
    ok = bool(changed) and all(v["reduced_or_identical"] for v in results)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                source="offline_posthoc_replay",
                hardware_output=False,
                authorizes_motion=False,
                trials=results,
                triggered=len(changed),
                total=len(results),
                checks_ok=ok,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
    print("事后复核", len(results), "组。触发", len(changed), "组。原判定保持不变。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

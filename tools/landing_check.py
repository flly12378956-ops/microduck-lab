"""Additional fourth landing experiment. Fixed offline references, no devices."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import gait_shape as g, step_review as view

EVENTS = g.EVENTS + ((570, 9, (0, 0, 0, 0, 0, 0, 0, 0, 0, 2)),)
FIRST = 564
SEED = 96201587
ORDER = ("core", "original", "challenge", "reserve", "fresh", "final", "blind")


def replay_inputs():
    for suite in ORDER:
        if suite == "blind":
            tests = g.final_checks(True)
        elif suite == "final":
            tests = g.final_checks()
        elif suite in ("reserve", "fresh"):
            tests = getattr(g, suite)()
        else:
            tests = g.fs.scenarios(suite)
        for number, row in enumerate(tests, 1):
            yield suite, number, row


def additional():
    """72 new physical groups; each sensor sequence is reused for three surfaces."""
    rng = np.random.default_rng(SEED)
    for i in range(72):
        group = ("mass", "axis", "combined")[i // 24]
        delta = (
            0
            if group == "axis"
            else round(float(rng.uniform(2, 40)), 3) * (-1 if i % 2 else 1)
        )
        shift = np.zeros(3)
        if group == "axis":
            shift[(i // 2) % 3] = rng.choice([-1, 1]) * rng.uniform(0.10, 0.68)
        if group == "combined":
            shift = rng.uniform(-0.60, 0.60, 3)
        cond = dict(
            group=group,
            cluster=i,
            seed=SEED + 1000 + i,
            delta_g=delta,
            trunk_shift_mm=shift.round(5).tolist(),
            delay_ms=(7 * i + 3) % 9,
            noise_dps=round(float(rng.uniform(0.21, 0.43)), 3),
            bias=rng.uniform(-0.39, 0.39, 3).round(5).tolist(),
            rho=(0.0, 0.15, 0.28, 0.25)[(i // 2) % 4],
            ramp=rng.uniform(-0.1, 0.1, 3).round(5).tolist(),
        )
        for j, terrain in enumerate(view.TERRAINS):
            row = dict(cond, terrain=terrain)
            if terrain == "pulse":
                row.update(
                    pulse_shift_ms=(-60, 0, 60)[(i // 3) % 3],
                    pulse_mu=(0.59, 0.619401, 0.648)[i % 3],
                )
            yield "new", 3 * i + j + 1, row


def loads():
    """Stress only: uncalibrated mass and local trunk shift, not a battery model."""
    for i, delta in enumerate((-250, -150, -80, 80, 150, 250)):
        for j, shift in enumerate(((0, 0, 0), (3, 0, 0), (0, -3, 0), (0, 0, 3))):
            k = i * 4 + j
            for t, terrain in enumerate(view.TERRAINS):
                yield (
                    "mass",
                    3 * k + t + 1,
                    dict(
                        group="wide",
                        cluster=k,
                        terrain=terrain,
                        seed=SEED + 2000 + k,
                        delta_g=delta,
                        trunk_shift_mm=list(shift),
                        delay_ms=(4, 6, 2, 8)[j],
                        noise_dps=0.30,
                        bias=[0.25, -0.32, 0.22],
                        rho=0.2,
                        ramp=[0.05, -0.05, 0.07],
                    ),
                )


def tests(suite):
    if suite == "all":
        yield from replay_inputs()
    elif suite == "new":
        yield from additional()
    elif suite == "mass":
        yield from loads()
    elif suite == "quick":
        for name, k, c in replay_inputs():
            if name == "blind" and k in (10, 11, 12, 82, 83, 84):
                yield name, k, c
    else:
        raise ValueError("unknown suite")


@lru_cache(maxsize=1)
def libraries(root, original, other):
    _, a = g.banks(root, original)
    _, b = g.banks(root, other, EVENTS)
    if not np.array_equal(a[:, : FIRST + 1], b[:, : FIRST + 1]):
        raise ValueError(
            "reference data changed before command could affect observations"
        )
    return a, b


def simulate(job):
    tag, k, c, paths, cut = job
    a, b = libraries(*paths)
    bias, sigma, trace = g.fs.inputs(c)

    def one(lib, events):
        ctrl = g.LateRecovery(g.alternative(lib, bias, sigma, events))
        return g.lab.run_one(c, ctrl, trace, ctrl.matched.first.walk)

    left, ca, ga = one(a, g.EVENTS)
    right, cb, gb = one(b, EVENTS)
    old = left["switch"]
    new = right["switch"]
    first = g.lab.exact_departure(ca, cb)
    start = None if first is None else first + c["delay_ms"]
    terminal_ms = min(
        1000 * v["stop_s"] if v["stop_s"] is not None else 10 * v["samples"]
        for v in (left, right)
    )
    common = min(len(ga), len(gb))
    if start is not None:
        common = min(common, start // 10 + 1)
    if first not in (None, FIRST * 10) or not np.array_equal(ga[:common], gb[:common]):
        raise RuntimeError("command or observation prefix changed")
    if new["planned_steps"] != old["planned_steps"]:
        raise RuntimeError("a prior decision changed")
    if old["planned_steps"] < 4 and (
        not np.array_equal(ca, cb)
        or not np.array_equal(ga, gb)
        or any(left[f] != right[f] for f in left if f != "switch")
        or any(
            old[f] != new[f]
            for f in ("trigger_ms", "fork_ms", "too_late", "planned_steps", "switched")
        )
    ):
        raise RuntimeError("different early stop")
    if old["planned_steps"] == 4 and min(len(ca), len(cb)) > FIRST and first is None:
        raise RuntimeError("no change in a complete four-step reference")
    for v in (left, right):
        if v["branch_ok"]:
            view.condensed(v, c["delay_ms"])

    def signature(x, y):
        return hashlib.sha256(
            np.hstack((x[:cut], y[:cut])).astype("<f8").tobytes()
        ).hexdigest()

    return dict(
        suite=tag,
        row=k,
        case=c,
        before=left,
        after=right,
        first_difference_ms=first,
        application_ms=start if start is not None and start < terminal_ms else None,
        noise_sha=hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest(),
        signatures=[signature(ca, ga), signature(cb, gb)],
    )


def jobs(suite, paths):
    raw = list(tests(suite))
    for start in range(0, len(raw), 3):
        triple = raw[start : start + 3]
        if tuple(r["terrain"] for _, _, r in triple) != view.TERRAINS:
            raise ValueError("wrong order")
        cut = (4735 + triple[1][2].get("pulse_shift_ms", 0) + 9) // 10
        for tag, i, r in triple:
            yield tag, i, r, paths, cut


def verify_triple(rows):
    if len(rows) != 3 or len({v["noise_sha"] for v in rows}) != 1:
        raise ValueError("unpaired sensor input")
    if rows[0]["signatures"] != rows[1]["signatures"]:
        raise ValueError("level and pulse changed before friction change")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite", required=True, choices=("grid", "quick", "all", "new", "mass")
    )
    p.add_argument("--bank", type=Path)
    p.add_argument("--shape", type=Path)
    p.add_argument("--landing", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output directory")
    if a.suite == "grid":
        a.out.mkdir(parents=True)
        g.calibrate(a.out, a.workers, EVENTS)
        return
    paths = (a.bank, a.shape, a.landing)
    if None in paths:
        p.error("all three reference directories required")
    libraries(*paths)
    a.out.mkdir(parents=True)
    records = []
    work = list(jobs(a.suite, paths))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(simulate, work):
            records.append(row)
            if len(records) % 3 == 0:
                verify_triple(records[-3:])
            if len(records) % 30 == 0 or len(records) == len(work):
                print(len(records), "/", len(work), flush=True)
    report = dict(
        suite=a.suite,
        source="offline_landing_replay",
        hardware_output=False,
        authorizes_motion=False,
        numpy=np.__version__,
        mujoco=g.mj.__version__,
        events=EVENTS,
        source_sha={**view.hashes(), "landing_check.py": g.lab.digest(Path(__file__))},
        reference_sha=[
            g.lab.digest(v / n)
            for v, n in zip(paths, ("reference.npy", "shaped.npy", "shaped.npy"))
        ],
        records=records,
    )
    g.lab.write_data(a.out, report)
    for ground in view.TERRAINS:
        for key in ("before", "after"):
            selected = [r[key] for r in records if r["case"]["terrain"] == ground]
            print(
                ground,
                key,
                len(selected),
                "four",
                sum(v["four_clean"] for v in selected),
                "late",
                sum(v["switch"]["too_late"] for v in selected),
                "branch_fail",
                sum(not v["branch_ok"] for v in selected),
            )
    print("已复算并保留失败行。没有连接硬件，不授权实机。")


if __name__ == "__main__":
    main()

"""Fixed synthetic examples only. Never opens a camera, bus, bank or input log."""

import argparse
from itertools import islice
import json

import cv2
import numpy as np

from sim import floor_probe as p
from sim.floor_probe import Box, Case
from vision.floor_watch import check
from vision.tag_watch import CLEARANCE_M

CASES = (
    Case("clear"),
    Case("original", Box(0.300, 0.065, 0.13, 0.10)),
    Case("low", Box(0.300, 0.065, 0.13, 0.04)),
    Case("toe", Box(0.290, 0.065, 0.13, 0.04)),
    Case("inside", Box(0.290, 0.065, 0.13, 0.04), 10400),
    Case("inside_late", Box(0.290, 0.065, 0.13, 0.04), 10400, 40),
    Case("between", Box(0.300, 0.060, 0.03, 0.10)),
    Case("side", Box(0.370, 0.20, 0.03, 0.08)),
    Case("approach", Box(0.665, 0.04, 0.08, 0.04)),
    Case("appears", Box(0.440, 0.04, 0.08, 0.04), 5300),
    Case("too_close", Box(0.320, 0.04, 0.08, 0.04), 7540),
    Case("last_30", Box(0.390, 0.04, 0.08, 0.04), 10400, 30),
    Case("last_40", Box(0.390, 0.04, 0.08, 0.04), 10400, 40),
    Case("silent", onset=5300, drop="floor"),
    Case("transparent", Box(0.300, 0.065, 0.13, 0.04), drop="transparent"),
)
METHODS = ("raw", "ideal", "three", "joint", "timed")


def coverage(count=512):
    """Paired 30 by 30 mm footprints at three heights plus empty controls."""
    rng = np.random.default_rng(31122026)
    heights = [20, 40, 100]
    floor = [0] * 3
    three = [0] * 3
    empty = 0
    for j in range(count):
        a = rng.uniform(-0.15, 0.15)
        pose = (0, 0, 0.2, np.cos(a / 2), 0, 0, np.sin(a / 2))
        x, y = rng.uniform([0.160, -0.100], [0.460, 0.100])
        x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        t = j * 20
        empty += int(check(p.echo(t, pose, None)) is not None)
        for i, h in enumerate(heights):
            b = Box(x - 0.015, y + 0.015, 0.030, h / 1000)
            reading = p.triple(t, pose, b)
            three[i] += int(min(reading.distances) - reading.error > CLEARANCE_M)
            floor[i] += int(check(p.echo(t, pose, b)) is None)
    return dict(
        per_height=count,
        heights_mm=heights,
        three_misses=three,
        floor_misses=floor,
        clear_vetoes=empty,
    )


def foot_witness(q, box, onset):
    """One strict point-in-box witness, not a separation or collision solver."""
    import mujoco as mj
    from sim.r2_inertia import model

    m = model()
    d = mj.MjData(m)
    patches = {}
    for leg in "LR":
        for j in range(4):
            g = m.geom(f"{leg}05_collision_patch_{j}").id
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            patches[g] = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
    low, high = box.points().min(0), box.points().max(0)
    best, witness = 0.0, None
    for k, sample in enumerate(q):
        if k * 10 + 0.5 < onset:
            continue
        d.qpos[:] = sample
        mj.mj_forward(m, d)
        for g, local in patches.items():
            pts = local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            inner = np.minimum(pts - low, high - pts).min(1)
            i = int(inner.argmax())
            if inner[i] > best:
                best = float(inner[i])
                witness = dict(
                    patch=m.geom(g).name,
                    vertex=i,
                    sample_ms=k * 10 + 0.5,
                    point_mm=(pts[i] * 1000).round(6).tolist(),
                    inside_mm=round(best * 1000, 6),
                )
    return witness


def score(case, view, bank, foot_cache=None):
    """Evaluation only, after the first veto and never used by any observer."""
    if not view["started"]:
        return dict(view, outcome="denied", planned=None, issues=[], minimum_mm=None)
    request = view["request_ms"]
    choices = [
        (row, q)
        for row, q in bank
        if (
            row["planned"] == 12
            if request is None
            else row["first_ms"] <= request <= row["last_ms"]
        )
    ]
    if len(choices) != 1:
        raise ValueError("missing or duplicate return window")
    row, q = choices[0]
    n = row["planned"]
    issues = list(row["errors"])
    if request is not None and n == 12:
        issues.append("late")
    source = p.Source("approach", 33122, case)
    gaps = [
        d
        for k, pose in enumerate(q)
        if (d := source.clearance(pose, 10 * k)) is not None
    ]
    witness = None
    if gaps and min(gaps) <= 0:
        issues.append("front_screen")
        if foot_cache is not None:
            key = (case.block, case.onset, row["first_ms"])
            if key not in foot_cache:
                foot_cache[key] = foot_witness(q, case.block, case.onset)
            witness = foot_cache[key]
            if witness:
                issues.append("foot_inside")
    status = "complete" if n == 12 else "hold" if n == 0 else "short"
    return dict(
        view,
        outcome="failed" if issues else status,
        planned=n,
        foot=witness,
        issues=issues,
        minimum_mm=round(1000 * min(gaps), 4) if gaps else None,
    )


def scenarios(surface, initial, bank, inertial):
    full = next(q for row, q in bank if row["planned"] == 12)
    last = max(row["last_ms"] for row, _ in bank if row["planned"] != 12)
    if last != p.LAST_WINDOW_MS:
        raise ValueError("re-evaluate the last finite return")
    foot_cache = {}
    for portrait in (False, True):
        for case in CASES:
            view = p.observe(case, initial, full, portrait, inertial=inertial)
            results = {m: score(case, view[m], bank, foot_cache) for m in METHODS}
            yield dict(surface=surface, portrait=portrait, case=case.name, **results)


def moving():
    from sim import floor_return, stride_stream

    # This is a post-hoc fixed-table comparison. It assumes no previous IMU veto.
    for job in islice(stride_stream.select("frames"), 3):
        trials = list(floor_return.branches(job))
        base = trials[0][1]
        cfg = stride_stream.signals(job)
        inertial = base.readings(), cfg.channel, cfg.stats.bias
        bank = [(row, e.sim.qpos) for row, e in trials]
        yield from scenarios(
            job.run.case["terrain"], base.model.key_qpos[0], bank, inertial
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion", action="store_true", help="also replay fixed M20 returns"
    )
    options = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    report = dict(
        status="SYNTHETIC_ONLY",
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
        coverage=coverage(),
    )
    if options.motion:
        report["cases"] = list(moving())
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

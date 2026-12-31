"""Finite synthetic sensors, front-screen counterexamples and fixed time limits.

Only the transport creates observations from the scene. The veto has no access
to source labels, poses, geometry or undelivered readings. No output interface.
"""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from struct import pack

import cv2
import numpy as np

from sim import floor_probe as p
from tools import floor_replay as replay
from vision import floor_watch as fw
from vision.inertial_view import Alignment
from vision.tag_watch import PREVIEW, Watch

CASES = {case.name: case for case in replay.CASES}
CAP_MS = 6960


@dataclass(frozen=True)
class Packet:
    kind: str
    captured: int
    ready: int
    data: object

    def encoded(self):
        header = pack("<ii", self.captured, self.ready)
        if self.kind == "image":
            array = np.asarray(self.data, dtype="u1")
            header += pack("<ii", *array.shape)
        elif self.kind == "floor":
            array = np.asarray(self.data.ranges_mm, dtype="<u2")
        elif self.kind == "three":
            array = np.asarray((*self.data.distances, self.data.error), dtype="<f8")
        else:
            array = np.asarray(self.data, dtype="<f8")
        return header + array.tobytes()


class Incoming(p.Source):
    """An extra opaque 40 mm box moving toward the robot at 50 mm/s."""

    def obstacle(self, ms):
        b = self.case.block
        return replace(b, near=b.near - 0.05 * max(0, ms) / 1000)


def incoming(mm):
    block = p.Box(mm / 1000, 0.065, 0.13, 0.04)
    return Incoming("approach", 33122, p.Case(f"incoming_{mm}", block))


def packets(case, portrait, initial, poses, readings, channel, *, source=None):
    """One 10 ms group. Keep the actual scene in the renderer even on echo loss."""
    camera = p.NearCamera(portrait)
    scene = source if source is not None else p.Source("approach", 33122, case)
    if not 1 <= len(poses) <= 1400 or readings.shape != (2 * len(poses), 3):
        raise ValueError("bad synthetic recording length")
    for t in range(-PREVIEW, len(poses) * 10, 10):
        pose = initial if t < 0 else poses[t // 10]
        now = t + PREVIEW
        fault = case.drop if t >= case.onset else None
        batch = []
        if now % 50 == 0 and fault != "image":
            batch.append(Packet("image", t, t + 40, camera.expose(pose, scene, t)))
        if now % fw.PERIOD_MS == 0:
            box = None if fault == "transparent" else scene.obstacle(t)
            for kind, sensor in (("three", p.triple), ("floor", p.echo)):
                if kind != fault:
                    batch.append(
                        Packet(kind, t, t + case.delay, sensor(now, pose, box))
                    )
        if t >= 0:
            for k in (t // 5, t // 5 + 1):
                batch.append(Packet("gyro", 5 * k, channel.ready(k), readings[k]))
        yield t, batch


def compare(left, right):
    """Compare raw values and both clocks directly before reporting hashes."""
    stats = {}
    hashes = {}
    end = None
    for (t, a), (u, b) in zip(left, right, strict=True):
        if t != u or (end is not None and t != end + 10):
            raise ValueError("different observation clocks")
        end = t
        for x, y in zip(a, b, strict=True):
            if x.kind != y.kind:
                raise ValueError("channel mismatch")
            kind = x.kind
            if kind not in stats:
                stats[kind] = dict(captures=0, first_difference_ms=None)
                hashes[kind] = (sha256(), sha256(), [], [])
            info = stats[kind]
            h1, h2, times1, times2 = hashes[kind]
            a1, a2 = x.encoded(), y.encoded()
            if a1 != a2 and info["first_difference_ms"] is None:
                info["first_difference_ms"] = x.captured
            h1.update(a1)
            h2.update(a2)
            info["captures"] += 1
            times1.append(x.ready)
            times2.append(y.ready)
            if x.captured == 10400:
                info["example"] = dict(
                    captured_ms=x.captured,
                    ready_ms=x.ready,
                    sha256=[sha256(v).hexdigest() for v in (a1, a2)],
                )
    if set(stats) != {"image", "three", "floor", "gyro"} or end is None:
        raise ValueError("missing sensor stream")
    for key, info in stats.items():
        a, b, timings, other = hashes[key]
        info["received"] = sum(t <= end for t in timings)
        info["other_received"] = sum(t <= end for t in other)
        info["sha256"] = [a.hexdigest(), b.hexdigest()]
    return dict(
        identical=all(r["first_difference_ms"] is None for r in stats.values()),
        last_tick_ms=end,
        channels=stats,
    )


def release(stream):
    """Expose only packets ready by the current receiver tick."""
    pending = {}
    last = -PREVIEW - 10
    for t, group in stream:
        if type(t) is not int or t != last + 10:
            raise ValueError("invalid simulation clock")
        last = t
        for packet in group:
            tick = ((packet.ready + 9) // 10) * 10
            if packet.ready < packet.captured or tick < t:
                raise ValueError("bad packet timing")
            pending.setdefault(tick, []).append(packet)
        yield t, pending.pop(t, ())
    if last < 0:
        raise ValueError("incomplete preview")


def decide(stream, portrait, bias, limits=(None,)):
    """Latch each requested deadline on its tick, after any real sensor veto."""
    if not limits or any(
        t is not None and (type(t) is not int or t % 10 or not 0 <= t < 14000)
        for t in limits
    ):
        raise ValueError("expected 10 ms receiver ticks or None")
    limits = set(limits)
    decisions = {}
    camera = p.NearCamera(portrait)
    align = Alignment(camera.calibration, p.OFFSET, bias)
    tag, floor = Watch(12), fw.FloorWatch()
    gyro = {}
    for t, ready in release(stream):
        now = t + PREVIEW
        pending = {}
        for a in ready:
            if a.kind == "gyro":
                if a.captured in gyro or a.captured < 5 * align.used:
                    raise ValueError("duplicate or stale gyro")
                gyro[a.captured] = a
            else:
                if a.kind in pending:
                    raise ValueError("duplicate payload on receiver tick")
                pending[a.kind] = a
        frame = None
        try:
            if "image" in pending:
                image = pending["image"]
                frame = camera.read(image.captured + PREVIEW, image.data, 12)
                for i in range(align.used, image.captured // 5):
                    r = gyro.pop(i * 5)
                    align.push(i, r.ready, t, r.data)
                frame = align.apply(frame, now)
            if t == 0:
                align.lock()
        except (KeyError, ValueError):
            tag.deny_alignment(now)
        tag.tick(now, frame, pending["three"].data if "three" in pending else None)
        floor.tick(now, pending["floor"].data if "floor" in pending else None)
        if tag.fault or floor.fault:
            veto = p._result(tag if tag.fault else floor)
            return {key: decisions.get(key, veto) for key in limits}
        if t in limits:
            decisions[t] = dict(started=True, fault="deadline", request_ms=t)
            if len(decisions) == len(limits):
                return decisions
    if limits - decisions.keys() != {None}:
        raise ValueError("recording ended before the requested cutoff")
    decisions[None] = p._result(tag)
    return decisions


def projection(pose, block):
    pos, axes = p.horizontal(pose)
    corners = (block.points() * 1000 - pos) @ axes.T
    x, y = corners[:, 0], corners[:, 1]
    return dict(
        x_mm=[float(x.min()), float(x.max())],
        y_mm=[float(y.min()), float(y.max())],
        front_mm=float(x.min() - fw.FRONT_MM),
        contained=bool(
            x.min() >= 0 and x.max() <= fw.FRONT_MM and abs(y).max() <= fw.HALF_MM
        ),
    )


def bounds(points, box):
    """Distance lower bound from axis-aligned enclosures, upper from a vertex."""
    lo, hi = box
    sep = np.maximum(lo - points.max(0), points.min(0) - hi)
    gaps = np.maximum(lo - points, points - hi)
    d = np.linalg.norm(np.maximum(0, gaps), axis=1)
    index = int(d.argmin())
    return float(np.linalg.norm(np.maximum(0, sep))), float(d[index]), index


def feet(model, q, case):
    """Bound the minimum over 100 Hz foot patches against one fixed solid box."""
    import mujoco as mj

    d = mj.MjData(model)
    patches = {}
    for leg in "LR":
        for i in range(4):
            g = model.geom(f"{leg}05_collision_patch_{i}").id
            mesh = model.geom_dataid[g]
            j = model.mesh_vertadr[mesh]
            patches[g] = model.mesh_vert[j : j + model.mesh_vertnum[mesh]]
    corners = case.block.points() * 1000
    box = np.array([corners.min(0), corners.max(0)])
    lower = upper = float("inf")
    witness = first_inside = initial = None
    for k, pose in enumerate(q):
        t = k * 10 + 0.5
        if t < case.onset:
            continue
        d.qpos[:] = pose
        mj.mj_fwdPosition(model, d)
        frame_low = frame_high = float("inf")
        for g, local in patches.items():
            pts = (local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]) * 1000
            low, high, i = bounds(pts, box)
            frame_low, frame_high = min(frame_low, low), min(frame_high, high)
            if (
                first_inside is None
                and high == 0
                and np.any(((pts > box[0]) & (pts < box[1])).all(1))
            ):
                first_inside = t
            if high < upper:
                upper = high
                witness = dict(
                    patch=model.geom(g).name,
                    sample_ms=t,
                    vertex=i,
                    xyz_mm=pts[i].tolist(),
                )
        lower = min(lower, frame_low)
        if initial is None:
            initial = dict(sample_ms=t, mm=[frame_low, frame_high])
    if witness is None:
        raise ValueError("no post-onset samples")
    return dict(
        initial=initial,
        minimum_mm=[lower, upper],
        witness=witness,
        first_strict_vertex_ms=first_inside,
    )


def branch(bank, request):
    [(row, q)] = [
        (r, x)
        for r, x in bank
        if r["first_ms"] <= (13990 if request is None else request) <= r["last_ms"]
    ]
    return row, q


def proximity(job, bank, model):
    """Evaluate geometry only after the branch has been fixed."""
    from sim import stride_stream

    delivery = stride_stream.delivery(job)
    items = []
    for name, times in (
        ("inside", (CAP_MS, 6970, 10420, 10440, None)),
        ("transparent", (CAP_MS, 6970, 8030, None)),
    ):
        case = CASES[name]
        last = None
        for r, q in bank:
            if r["available"] and not r["errors"]:
                test = dict(started=True, request_ms=r["last_ms"], fault="diagnostic")
                if not replay.score(case, test, bank)["issues"]:
                    last = max(r["last_ms"], last or 0)
        for t in times:
            r, q = branch(bank, t)
            start = max(0, case.onset)
            first = r["first_difference_ms"]
            items.append(
                dict(
                    case=name,
                    request_ms=t,
                    last_clear_request_ms=last,
                    planned=r["planned"],
                    first_difference_ms=first,
                    delivered_ms=None if first is None else int(delivery[first // 10]),
                    first_projection=projection(q[start // 10], case.block),
                    patches=feet(model, q, case),
                )
            )
    return items


def onset(initial_walk):
    """First possible scan and its data, before any reaction to the box."""
    rows = []
    for name in ("inside", "inside_late"):
        case = CASES[name]
        ms = case.onset
        if ms % fw.PERIOD_MS:
            raise ValueError("examples require scan-aligned appearance")
        q = initial_walk[ms // 10]
        before = p.echo(ms + PREVIEW, q, None)
        after = p.echo(ms + PREVIEW, q, case.block)
        changed = np.flatnonzero(np.asarray(before.ranges_mm) != after.ranges_mm)
        rows.append(
            dict(
                case=name,
                appearance_ms=ms,
                captured_ms=ms,
                pose_sample_ms=ms + 0.5,
                first_arrival_ms=ms + case.delay,
                image_arrival_ms=ms + 40,
                projection=projection(q, case.block),
                floor_fault=fw.check(after),
                changed_rays=int(len(changed)),
                changed_old=int(sum(changed < 1739)),
            )
        )
    return rows


def moving_score(source, view, bank):
    """Check the changing box through the entire tail even after an early cap."""
    if not view["started"]:
        return dict(view, planned=None, outcome="denied", issues=[], minimum_mm=None)
    r, q = branch(bank, view["request_ms"])
    gaps = [
        g
        for i, pose in enumerate(q)
        if (g := source.clearance(pose, 10 * i)) is not None
    ]
    issues = list(r["errors"])
    if view["request_ms"] is not None and not r["available"]:
        issues.append("late")
    closest = min(gaps, default=None)
    if closest is not None and closest <= 0:
        issues.append("front_screen")
    status = {0: "hold", 12: "complete"}.get(r["planned"], "short")
    return dict(
        view,
        planned=r["planned"],
        outcome="failed" if issues else status,
        issues=issues,
        minimum_mm=None if closest is None else round(1000 * closest, 4),
    )


LIMITS = {
    "extended": None,
    "cap10640": 10640,
    "cap6970": 6970,
    "cap6960": CAP_MS,
    "cap5650": 5650,
}


def tail_gap(source, poses):
    """The last logged posture is at 13990.5 ms. The scene continues to 14000."""
    if len(poses) != 20:
        raise ValueError("expected last twenty half-millisecond nodes")
    gaps = []
    first = None
    for i, pose in enumerate(poses):
        ms = 13990.5 + 0.5 * i
        gap = source.clearance(pose, ms)
        if gap is None:
            raise ValueError("incoming test box left the corridor")
        gaps.append(float(1000 * gap))
        if first is None and gap <= 0:
            first = ms
    return dict(
        first_mm=gaps[0],
        last_mm=gaps[-1],
        minimum_mm=min(gaps),
        first_nonpositive_ms=first,
    )


def tail_poses(job, reference, expected):
    """Single-process reference replay. Capture the final 20 integration nodes."""
    from collections import deque
    from unittest.mock import patch
    from sim import plant, stride_eval, stride_score, stride_stream

    nodes = deque(maxlen=20)
    backend = plant.mj

    class Record:
        def __getattr__(self, name):
            return getattr(backend, name)

        def mj_step(self, model, data):
            backend.mj_step(model, data)
            nodes.append(data.qpos.copy())

    sig = stride_stream.signals(job)
    with patch.object(plant, "mj", Record()):
        run = stride_eval.rollout(
            job.run, stride_score.Fixed(reference), sig.even, sig.odd, job.variant
        )
    if (
        run.sim.stop_time is not None
        or run.sim.warnings
        or not np.array_equal(run.sim.qpos, expected)
        or not np.array_equal(nodes[0], expected[-1])
    ):
        raise ValueError("inconsistent tail replay")
    return tuple(nodes)


def trial(job):
    from sim import (
        floor_return,
        stride_fast,
        stride_routes,
        stride_score,
        stride_stream,
    )

    runs = list(floor_return.branches(job, extended=True))
    bank = [(r, e.sim.qpos) for r, e in runs]
    if any(r["errors"] for r, _ in bank):
        raise ValueError("physical branch screen failed")
    base = runs[0][1]
    sig = stride_stream.signals(job)
    second = stride_fast.rollout(
        job.run,
        stride_score.Fixed(stride_routes.plan("m18", 12)),
        sig.even,
        sig.odd,
        job.variant,
        arrivals=stride_stream.delivery(job),
    )
    if (
        second.sim.stop_time is not None
        or second.sim.warnings
        or not np.array_equal(second.sim.qpos, base.sim.qpos)
    ):
        raise ValueError("unpaired reference replay")

    def emit(case, portrait, run=base, source=None):
        return packets(
            case,
            portrait,
            run.model.key_qpos[0],
            run.sim.qpos,
            run.readings(),
            sig.channel,
            source=source,
        )

    surface = job.run.case["terrain"]
    evidence = dict(
        surface=surface,
        input_sha=stride_stream.identity(job),
        windows=[
            dict(r, progress_mm=float(1000 * (x[-1, 0] - x[0, 0]))) for r, x in bank
        ],
        first=onset(base.sim.qpos),
        distances=proximity(job, bank, base.model),
        comparisons=[],
    )
    fixed, moving, cache = [], [], {}
    for portrait in (False, True):
        paired = compare(
            emit(CASES["clear"], portrait), emit(CASES["transparent"], portrait, second)
        )
        evidence["comparisons"].append(dict(portrait=portrait, **paired))
        for src in (None, incoming(990), incoming(940)):
            for case in CASES.values() if src is None else (src.case,):
                sensor = emit(case, portrait, source=src)
                decisions = decide(sensor, portrait, sig.stats.bias, LIMITS.values())
                row = dict(surface=surface, portrait=portrait, case=case.name)
                for method, t in LIMITS.items():
                    limited = decisions[t]
                    row[method] = (
                        replay.score(case, limited, bank, cache)
                        if src is None
                        else moving_score(src, limited, bank)
                    )
                (fixed if src is None else moving).append(row)
    # Score the timer only against previously selected, paired fixed trajectories.
    # Keep the original 100 Hz outcome visible even if the end check fails.
    tables = {lo: ref for lo, _, _, ref in floor_return.windows(extended=True)}
    tails = {}
    sources = {s.case.name: s for s in (incoming(990), incoming(940))}
    for row in moving:
        for method in LIMITS:
            result = row[method]
            result["sampled_outcome"] = result["outcome"]
            if result["started"]:
                r, q = branch(bank, result["request_ms"])
                key = r["first_ms"]
                if key not in tails:
                    tails[key] = tail_poses(job, tables[key], q)
                tail = tail_gap(sources[row["case"]], tails[key])
                result["tail"] = tail
                result["sampled_minimum_mm"] = result["minimum_mm"]
                result["minimum_mm"] = min(result["minimum_mm"], tail["minimum_mm"])
                if tail["minimum_mm"] <= 0 and "front_screen" not in result["issues"]:
                    result["issues"].append("front_screen")
                    result["outcome"] = "failed"
    return evidence, fixed, moving


def study():
    from sim import stride_stream
    from tools.floor_compare import summary

    evidence, fixed, moving = [], [], []
    for job in islice(stride_stream.select("frames"), 3):
        proof, rows, extra = trial(job)
        evidence.append(proof)
        fixed.extend(rows)
        moving.extend(extra)
    if (len(evidence), len(fixed), len(moving)) != (3, 90, 12):
        raise ValueError("unexpected synthetic scope")
    return dict(
        status="SYNTHETIC_ONLY",
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
        rear_free_assumed=False,
        evidence=evidence,
        fixed=fixed,
        moving=moving,
        fixed_summary=summary(fixed, LIMITS),
        moving_summary=summary(moving, LIMITS),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new JSON file")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    data = study()
    with args.out.open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False), file=f)
    for key in ("fixed_summary", "moving_summary"):
        print(key, json.dumps(data[key], sort_keys=True))


if __name__ == "__main__":
    main()

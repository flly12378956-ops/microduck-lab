"""Counterfactual projection on published M20 exercises. Simulation, no I/O to devices.

The cutout polygons and box are post-run scoring geometry. Neither the tracker
nor any motion selector sees this analysis. The projection adds an opaque
box to the silhouettes originally painted by candidate_scene.expose.
"""

from functools import lru_cache
from itertools import islice
import json

import cv2
import numpy as np

from sim import floor_probe, stride_brake, stride_fast, stride_interrupt
from sim import stride_plans, stride_score, stride_stream
from sim.sightline import Box, Camera, FOCAL, OFFSET, transform
from vision import floor_watch
from tools import candidate_deadline, candidate_replay

TILTS = range(0, 31, 5)
EMITTER_MM = np.array([100.0, 0.0, -86.0])
# Previously observed trend branches. No branch or sensor input is selected online.
FIXED = {
    "follow": 12,
    "parcel": 12,
    "brisk": 5,
    "close_parcel": 11,
    "crossing": 4,
    "occlusion": 4,
    "low_box": 4,
    "early_box": 11,
    "inside": 4,
}


def local(poses, points):
    """Lens-centred vectors in the trunk basis. Broadcast stationary polygons."""
    R = np.stack([transform(p)[1] for p in poses])
    return (points - poses[:, None, :3]) @ R - OFFSET


def project(vectors, down, portrait):
    """Hold the lens location fixed, pitch the optical axes downward in degrees."""
    c = Camera(portrait)
    a = np.deg2rad(down)
    x, y, z = np.moveaxis(vectors, -1, 0)
    depth = x * np.cos(a) - z * np.sin(a)
    if np.any(depth <= 1e-6) or not np.isfinite(vectors).all():
        raise ValueError("invalid projection")
    tilted = x * np.sin(a) + z * np.cos(a)
    return c.c - FOCAL * np.stack((y, tilted), axis=-1) / depth[..., None]


def box_room(vectors, down, portrait):
    """Signed projected distance of the highest point from the bottom edge."""
    c = Camera(portrait)
    xy = project(vectors, down, portrait)
    if (xy <= 0).any() or (xy[..., 0] >= c.w).any():
        raise ValueError("requires a box wholly between the side edges and below the top")
    return c.h - xy[..., 1].min(axis=1)


def near_return(pose, box, rays):
    """Shortening of valid opaque first returns relative to a known flat floor, mm."""
    base, R = transform(pose)
    origin = base * 1000 + R @ EMITTER_MM
    dirs = rays @ R.T
    if not np.allclose(np.linalg.norm(dirs, axis=1), 1.0) or origin[2] <= 0:
        raise ValueError("expected unit rays above the ground")
    ground = origin[2] / np.maximum(-dirs[:, 2], 1e-15)
    obj = floor_probe.hit(box, origin, dirs)
    valid = (40 <= obj) & (obj < ground) & (ground <= 600)
    return np.where(valid, ground - obj, 0.0)


def certified_margin(pose, box, rays):
    """Post hoc separation under the existing mount/range bounds, not a detector.

    Entry into a box shrunk by 3 mm on all sides is a witness. Up to that
    distance, 1 mm translation and 0.25 degree pointing errors must jointly
    displace the nominal point by less than 3 mm. Zero means no certificate.
    """
    base, R = transform(pose)
    origin = base * 1000 + R @ EMITTER_MM
    rays = rays @ R.T
    if not np.allclose(np.linalg.norm(rays, axis=1), 1.0, rtol=0, atol=1e-10):
        raise ValueError("expected unit rays")
    if box is None or min(box.height, box.width, box.depth) <= 0.006:
        return np.zeros(len(rays))
    inner = Box(
        box.near + 0.003, box.left - 0.003, box.width - 0.006,
        box.height - 0.006, box.depth - 0.006,
    )
    witness = floor_probe.hit(inner, origin - [0, 0, 3], rays)
    corner = box.points() * 1000
    closest = np.clip(origin, corner.min(0), corner.max(0))
    err, chord = floor_watch.MOUNT_ERROR, floor_watch.CHORD
    d = -rays[:, 2]
    ground_lo = (origin[2] - err) / np.maximum(d + chord, 1e-15)
    ground_hi = (origin[2] + err) / np.maximum(d - chord, 1e-15)
    good = (
        (np.linalg.norm(origin - closest) - err >= 40)
        & (err + chord * witness < 3)
        & (ground_hi <= 600)
        & (d > chord)
    )
    margin = ground_lo - witness - 2 * floor_watch.RANGE_ERROR
    return np.where(good, np.maximum(margin, 0), 0)


def fan():
    """Hypothetical pencil rays. Yaw positive left, pitch positive down."""
    h, v = np.deg2rad(np.meshgrid(np.arange(-25, 26, 5), np.arange(12, 41, 2)))
    return np.stack(
        (np.cos(h) * np.cos(v), np.sin(h) * np.cos(v), -np.sin(v)), axis=-1
    ).reshape(-1, 3)


def aperture(xy, portrait):
    """Worst signed edge margin per frame. Positive means all vertices are in."""
    c = Camera(portrait)
    return np.minimum(xy, (c.w, c.h) - xy).min(axis=(1, 2))


def overlap(first, second, portrait):
    """Peak obscuration fraction of the farther cutout at sampled crossing times."""
    c = Camera(portrait)
    best = 0.0
    for p, q in zip(first, second):
        lo = np.rint(np.maximum(p.min(0), q.min(0)))
        hi = np.rint(np.minimum(p.max(0), q.max(0)))
        if (hi < lo).any():
            continue
        masks = np.zeros((2, c.h, c.w), np.uint8)
        for layer, polygon in zip(masks, (p, q)):
            cv2.fillPoly(layer, [np.rint(polygon).astype(np.int32)], 1)
        pixels = int(masks[1].sum())
        if pixels:
            best = max(best, int((masks[0] & masks[1]).sum()) / pixels)
    return best


def branch(src, suite, surface, repeat):
    """Read off the paired trial result for scoring. No online target selection."""
    if src.name == "late_box":
        return 1069 if src.floor_ms == 10 else 1072
    # Earlier 11th landing on two published close-parcel trials, after alerts
    # at 10140 and 10380 ms. The other 10 took the 1066 ending.
    if src.name == "close_parcel" and suite == "audit" and surface == 1:
        if repeat in (0, 2):
            return 1045
    return FIXED[src.name]


def reference(key):
    if key == 1045:
        return stride_interrupt.choice(1014)[1]
    if key == 1069:
        return candidate_deadline.extra()
    if key == 1072:
        return candidate_deadline.latest()
    if key == 4:
        return stride_brake.early_four()
    if key == 12:
        return stride_interrupt.full()
    return stride_interrupt.ending(key)


@lru_cache(maxsize=7)
def trajectory(surface, key):
    job = list(islice(stride_stream.select("frames"), 3))[surface]
    sig = stride_stream.signals(job)
    ref = reference(key)
    trial = stride_fast.rollout(
        job.run, stride_score.Fixed(ref), sig.even, sig.odd, job.variant,
        arrivals=stride_stream.delivery(job),
    )
    if trial.sim.stop_time is not None or trial.sim.warnings:
        raise ValueError("incomplete simulation")
    return trial.sim.qpos, stride_plans.digest(ref)


def portrait_bands(src, poses, down, *, half=False):
    """Post-run, unoccluded y extrema before clipping. Never feed to a detector.

    Columns are ms, near cutout top/bottom and obstacle top/bottom. Missing
    obstacles are NaN. Full resolution 540x960 or half resolution 270x480.
    The synthetic exercise must have all projected vertices in front.
    """
    if poses.ndim != 2 or poses.shape[0] != 1400:
        raise ValueError("expected full 100 Hz positions")
    ms = np.arange(0, 14000, 50)
    rows = np.full((len(ms), 5), np.nan)
    rows[:, 0] = ms

    def pair(points, q):
        y = project(local(q, points), down, True)[..., 1]
        return np.column_stack((y.min(1), y.max(1)))

    target = np.array([src.objects(t)[0].face() for t in ms])
    rows[:, 1:3] = pair(target, poses[::5])
    box = src.obstacle(src.onset)
    if box is not None:
        active = ms >= src.onset
        rows[active, 3:] = pair(box.points()[None], poses[::5][active])
    if half:
        rows[:, 1:] = rows[:, 1:] / 2 - 0.25
    return rows


def inspect(src, poses):
    """Use the published 50 ms image ticks, even after a veto. No re-selection."""
    ms = np.arange(0, 14000, 50)
    objects = [src.objects(t) for t in ms]
    active = ms >= src.onset
    first = local(poses[::5], np.array([items[0].face() for items in objects]))
    if src.name == "crossing":
        second = local(
            poses[::5][active],
            np.array([items[1].face() for items in objects if len(items) > 1]),
        )
    box = src.obstacle(src.onset)
    # Keep the optical centre fixed. The depth axis changes with pitch.
    ticks = np.arange(0, 14000, 10)
    target = np.column_stack((*src.path(ticks), np.full(len(ticks), 0.335)))
    center = local(poses, target[:, None, :])[:, 0]
    depths = {}
    for down in TILTS:
        a = np.deg2rad(down)
        depth = center[:, 0] * np.cos(a) - center[:, 2] * np.sin(a)
        depths[down] = float(1000 * depth.min())
    result = {"frames": len(ms), "center_mm": depths, "views": {}}
    if box is not None:
        k = 20 * ((src.onset + 19) // 20)
        gap = near_return(poses[k // 10], box, fan())
        margin = certified_margin(poses[k // 10], box, fan())
        result["echo"] = dict(
            sampled_ms=k, received_ms=k + src.floor_ms,
            shortened=int((gap > 0).sum()), peak_mm=float(gap.max()),
            robust=int((margin > 0).sum()), robust_mm=float(margin.max()),
        )
    if src.name == "late_box":
        near = local(poses[::5][active], box.points()[None])
    if src.name == "occlusion":
        # The original exposure model blanks each such frame unconditionally.
        result["blank"] = int((active & (ms < src.onset + 250)).sum())
    for portrait in (False, True):
        c = Camera(portrait)
        top_limit = np.rad2deg(
            np.arctan(c.c[1] / FOCAL) - np.arctan2(first[..., 2], first[..., 0]).max()
        )
        view = dict(top_limit_deg=float(top_limit), tilts={})
        if src.name == "late_box":
            required = -np.arctan2(near[..., 2], near[..., 0])
            edge = np.arctan((c.h - c.c[1]) / FOCAL)
            view["any_deg"] = float(np.rad2deg(required.min(1).max() - edge))
            view["full_deg"] = float(np.rad2deg(required.max() - edge))
        for tilt in TILTS:
            xy = project(first, tilt, portrait)
            m = aperture(xy, portrait)
            row = dict(whole=int((m > 0).sum()), margin_px=float(m.min()))
            if portrait and tilt in (15, 20) and src.name != "inside":
                bands = portrait_bands(src, poses, tilt)
                row["target_y"] = [float(bands[:, 1].min()), float(bands[:, 2].max())]
                if box is not None:
                    row["box_y"] = [
                        float(bands[active, 3].min()), float(bands[active, 4].max())
                    ]
            if src.name == "crossing":
                row["peak_overlap"] = overlap(
                    xy[active], project(second, tilt, portrait), portrait
                )
            if src.name == "late_box":
                room = box_room(near, tilt, portrait)
                box_xy = project(near, tilt, portrait)
                solid = aperture(box_xy, portrait)
                row.update(
                    box_frames=len(room),
                    box_any=int((room > 0).sum()),
                    box_full=int((solid > 0).sum()),
                    box_room_px=float(room.min()),
                    box_margin_px=float(solid.min()),
                    both=int(((room > 0) & (m[active] > 0)).sum()),
                    separation_px=float(
                        (box_xy[..., 1].min(1) - xy[active, :, 1].max(1)).min()
                    ),
                )
            view["tilts"][tilt] = row
        result["views"]["portrait" if portrait else "landscape"] = view
    return result


def reports():
    for surface in range(3):
        for suite in ("development", "audit"):
            for i, j, src in candidate_replay.matrix(suite):
                if i != surface or src.name not in (*FIXED, "late_box"):
                    continue
                key = branch(src, suite, surface, j)
                poses, digest = trajectory(surface, key)
                yield dict(
                    suite=suite, surface=surface, repeat=j, scene=src.name,
                    table_sha=digest, poses_sha=stride_plans.digest(poses),
                    **inspect(src, poses),
                )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    for record in reports():
        print(json.dumps(record, sort_keys=True, allow_nan=False))

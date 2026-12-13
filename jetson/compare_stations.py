"""Compare only the marked, coplanar panel to the right of each printed station tag."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from missions import HERE, completed_pair
from guard_watch import publish

sys.path.insert(0, str(HERE.parent / "vision"))
from marker import DICTIONARY


def panel(image, tag):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, params).detectMarkers(gray)
    match = [] if ids is None else [q[0] for q, i in zip(corners, ids.ravel()) if int(i) == tag]
    if len(match) != 1:
        raise ValueError("marker_ambiguous_or_missing")
    pts = match[0].astype(np.float32)
    if np.min(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)) < 38:
        raise ValueError("marker_too_small_for_comparison")
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    square = unit * 63
    basis = cv2.getPerspectiveTransform(unit, pts)
    region = cv2.perspectiveTransform((unit + [1.20, 0.0]).astype(np.float32)[None, :, :], basis)[0]
    h, w = gray.shape
    if not (
        (region[:, 0] > 3) & (region[:, 0] < w - 4) & (region[:, 1] > 3) & (region[:, 1] < h - 4)
    ).all():
        raise ValueError("panel_out_of_view")

    def warp(poly):
        return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(poly, square), (64, 64)).astype(
            float
        )

    anchor = warp(pts)
    black, white = np.percentile(anchor, [15, 93])
    if white - black < 70:
        raise ValueError("reference_marker_contrast_low")
    return np.clip((cv2.GaussianBlur(warp(region), (5, 5), 0) - black) / (white - black), 0, 1)


def read_visit(folder, visit):
    frames = visit["frames"]
    times = [v["t"] for v in frames]
    if (
        len(frames) != 3
        or not all(np.isfinite(times))
        or not (0.03 < times[2] - times[0] <= 0.31)
        or not times[0] < times[1] < times[2]
    ):
        raise ValueError("need_three_distinct_recent_exposures")
    imgs = []
    for rec in frames:
        source = (folder / rec["image"]).resolve()
        if source.parent != folder.resolve():
            raise ValueError("image_outside_archive")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            raise ValueError("image_digest_mismatch")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("unreadable_exposure")
        imgs.append(panel(image, int(visit["tag"])))
    return np.array(imgs)


def delta_fraction(a, b):
    return float((abs(a - b) > 0.20).mean())


def compare(before, after, out):
    before, after, out = map(Path, (before, after, out))
    a, b = completed_pair(before, after)
    out.mkdir(parents=True, exist_ok=False)
    report = []
    for v1, v2 in zip(a["visits"], b["visits"], strict=True):
        tag = v1["tag"]
        if v2["tag"] != tag:
            raise ValueError("Station identity mismatch")
        row = dict(tag=tag)
        try:
            r, q = read_visit(before, v1), read_visit(after, v2)
            ref = np.median(r, axis=0)
            current = np.median(q, axis=0)
            jitter = max(delta_fraction(x, np.median(arr, axis=0)) for arr in (r, q) for x in arr)
            changed = [delta_fraction(ref, x) for x in q]
            if jitter > 0.06:
                status = "inconclusive_motion_or_lighting"
            elif min(changed) >= 0.12:
                status = "persistent_change"
            elif max(changed) <= 0.04:
                status = "no_change_above_threshold"
            else:
                status = "inconclusive_borderline"
            diff = (abs(ref - current) > 0.2).astype(float)
            preview = (np.hstack([ref, current, diff]) * 255).astype("uint8")
            name = f"panel_{tag}_before_after_delta.png"
            if not cv2.imwrite(
                str(out / name),
                cv2.resize(preview, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
            ):
                raise OSError(name)
            row.update(
                status=status,
                changed_fraction=changed,
                within_visit_variation=jitter,
                comparison=name,
            )
        except (ValueError, KeyError, OSError, cv2.error) as e:
            row.update(status="inconclusive", reason=str(e))
        report.append(row)
    result = dict(
        baseline_session=a["session"],
        current_session=b["session"],
        baseline_source=a["source"],
        current_source=b["source"],
        stations=report,
        comparison="Finite-area appearance change across three exposures, not an object identity or stock count.",
    )
    publish(out / "comparison.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("recheck", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(compare(a.baseline, a.recheck, a.out), ensure_ascii=False, indent=2))

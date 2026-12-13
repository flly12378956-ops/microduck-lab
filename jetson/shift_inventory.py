"""Per-view, three-exposure object counts from two completed, guarded station visits."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
from PIL import Image
import numpy as np
import cv2
import torch
from missions import HERE, completed_pair
from guard_watch import publish

sys.path.insert(0, str(HERE.parent / "vision"))
from observe import Detector, observation_quality
from marker import DICTIONARY


def count_visit(directory, visit, detector):
    frames = visit["frames"]
    stamps = [v["t"] for v in frames]
    if (
        len(frames) != 3
        or not (stamps[0] < stamps[1] < stamps[2])
        or not 0.03 < stamps[-1] - stamps[0] <= 0.31
    ):
        raise ValueError("need_three_exposures")
    counts = []
    results = []
    for entry in frames:
        f = (directory / entry["image"]).resolve()
        if (
            f.parent != directory.resolve()
            or hashlib.sha256(f.read_bytes()).hexdigest() != entry["sha256"]
        ):
            raise ValueError("archive_image_mismatch")
        with Image.open(f) as photo:
            image = photo.convert("RGB")
        if not observation_quality(image):
            raise ValueError("low_image_quality")
        corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(
            np.asarray(image.convert("L"))
        )
        found = (
            []
            if ids is None
            else [q[0] for q, i in zip(corners, ids.ravel()) if int(i) == visit["tag"]]
        )
        if len(found) != 1:
            raise ValueError("station_target_missing_or_ambiguous")
        pts = found[0]
        boxes = detector.detect(image, threshold=0.60)
        counts.append(Counter(b["label"] for b in boxes))
        results.append(
            dict(image=entry["image"], size=list(image.size), anchor=pts.tolist(), detections=boxes)
        )
    return counts, results


def audit(before, after, out, device):
    before, after, out = map(Path, (before, after, out))
    a, b = completed_pair(before, after)
    out.mkdir(parents=True, exist_ok=False)
    detector = Detector(device)
    report = []
    for va, vb in zip(a["visits"], b["visits"], strict=True):
        tag = va["tag"]
        if tag != vb["tag"]:
            raise ValueError("Station positions mismatch")
        row = dict(tag=tag)
        try:
            # Fixed-view comparison only. Require similar measured head orientation and a common image grid.
            if abs(va["telemetry"]["head_yaw_deg"] - vb["telemetry"]["head_yaw_deg"]) > 1.5:
                raise ValueError("viewpoint_yaw_changed")
            if abs(va["telemetry"]["tilt_deg"] - vb["telemetry"]["tilt_deg"]) > 1.5:
                raise ValueError("body_tilt_changed")
            ca, ra = count_visit(before, va, detector)
            cb, rb = count_visit(after, vb, detector)
            if ra[0]["size"] != rb[0]["size"]:
                raise ValueError("view_resolution_changed")
            first = np.array(ra[-1]["anchor"])
            side = np.linalg.norm(first[0] - first[1])
            if any(
                np.max(np.linalg.norm(np.asarray(frame["anchor"]) - first, axis=1))
                > max(4.0, 0.20 * side)
                for frame in ra + rb
            ):
                raise ValueError("station_registration_changed")
            changes = {}
            uncertain = {}
            labels = sorted({k for c in ca + cb for k in c})
            for key in labels:
                x = [c[key] for c in ca]
                y = [c[key] for c in cb]
                if len(set(x)) == len(set(y)) == 1:
                    changes[key] = dict(before=x[0], after=y[0], delta=y[0] - x[0])
                else:
                    uncertain[key] = dict(before=x, after=y)
            row.update(
                status="compared",
                classes=changes,
                unstable_classes=uncertain,
                before_frames=ra,
                after_frames=rb,
            )
        except (ValueError, KeyError, OSError) as e:
            row.update(status="inconclusive", reason=str(e))
        report.append(row)
    result = dict(
        device=str(detector.device),
        model="SSDLite320 MobileNetV3 COCO",
        confidence_min=0.60,
        processor=torch.cuda.get_device_name(detector.device)
        if detector.device.type == "cuda"
        else "CPU",
        source=[a["source"], b["source"]],
        sessions=[a["session"], b["session"]],
        stations=report,
        scope="Counts are per view; transient detections are uncertain. No unique identity, no stock total.",
    )
    publish(out / "inventory.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("recheck", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    r = audit(a.baseline, a.recheck, a.out, a.device)
    print([(s["tag"], s["status"], s.get("classes", {})) for s in r["stations"]])

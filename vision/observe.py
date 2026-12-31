"""Onboard camera observations. GPU inference and local inventory, with no motor I/O."""

import argparse
import hashlib
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHT = Path("private") / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
DIGEST = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


class Detector:
    def __init__(self, device="cuda", weight=WEIGHT):
        if hashlib.sha256(Path(weight).read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Detector weights do not match published file")
        import torch
        from torchvision.models.detection import (
            ssdlite320_mobilenet_v3_large,
            SSDLite320_MobileNet_V3_Large_Weights,
        )

        self.device = torch.device(device)
        self.names = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT.meta["categories"]
        self.net = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
        self.net.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        self.net.to(self.device).eval()

    def detect(self, image, threshold=0.55):
        import torch
        from torchvision.transforms.functional import pil_to_tensor

        with torch.inference_mode():
            frame = pil_to_tensor(image.convert("RGB")).to(self.device, dtype=torch.float32).div_(255)
            prediction = self.net([frame])[0]
        mask = prediction["scores"] >= threshold
        boxes = prediction["boxes"][mask].cpu().tolist()
        scores = prediction["scores"][mask].cpu().tolist()
        labels = prediction["labels"][mask].cpu().tolist()
        return [
            dict(label=self.names[c], confidence=round(s, 5), xyxy=[round(z, 2) for z in b])
            for b, s, c in zip(boxes, scores, labels)
        ]


def observation_quality(image):
    gray = np.asarray(image.convert("L").resize((240, 180)), dtype=float)
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    return contrast >= 25 and 15 <= np.mean(gray) <= 242


def _valid_person(box, w, h):
    score = box.get("confidence")
    coords = box.get("xyxy")
    if (
        type(score) not in (float, int) or not 0.70 <= score <= 1
        or not isinstance(coords, (list, tuple)) or len(coords) != 4
        or not all(type(v) in (int, float) for v in coords)
    ):
        return False
    left, top, right, bottom = coords
    return 0 <= left < right <= w and 0 <= top < bottom <= h


class Session:
    def __init__(self):
        self.recent = deque(maxlen=3)
        self.previous = None
        self.lost = False
        self.last = None

    def process(self, image, stamp, detections):
        if (
            type(stamp) not in (int, float)
            or not 0 <= stamp <= 2**53
            or (self.last is not None and stamp <= self.last)
        ):
            self.lost = True
            self.recent.clear()
            raise ValueError("Capture times must increase")
        if self.last is not None and stamp - self.last > 0.35:
            self.recent.clear()
            if self.previous is not None:
                self.lost = True
        self.last = stamp
        quality = bool(observation_quality(image))
        w, h = image.size
        counts = Counter(x["label"] for x in detections) if quality else Counter()
        self.recent.append(counts)
        inventory = {
            k: min(row[k] for row in self.recent)
            for k in counts
            if len(self.recent) == 3 and all(row[k] for row in self.recent)
        }
        # A weak second detection can be the original subject during a crossing.
        # An ambiguous view, including the first frame, needs a new selection.
        persons = [x for x in detections if x["label"] == "person"]
        if len(persons) > 1:
            self.lost = True
        selected = None
        if quality and len(persons) == 1 and not self.lost and _valid_person(persons[0], w, h):
            p = persons[0]
            l, u, r, b = p["xyxy"]
            box = np.array([l / w, u / h, r / w, b / h])
            center = (box[:2] + box[2:]) / 2
            if self.previous is None or np.linalg.norm(center - self.previous) < 0.20:
                selected = dict(
                    target_id="person:1",
                    x=float(2 * center[0] - 1),
                    confidence=p["confidence"],
                    range_m=None,
                )
                self.previous = center
        if selected is None and self.previous is not None:
            self.lost = True
        return dict(
            t=stamp,
            quality_ok=quality,
            inventory=inventory,
            detections=detections,
            target=selected,
            needs_reselect=self.lost,
        )


def main():
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", nargs="+", type=Path)
    src.add_argument("--camera", type=int)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--jsonl", type=Path)
    ap.add_argument("--weight", type=Path, default=WEIGHT)
    args = ap.parse_args()
    net = Detector(args.device, args.weight)
    state = Session()
    from timing_audit import host_info

    machine = host_info() if args.camera is not None else {}
    cap = None
    if args.camera is not None:
        import cv2

        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError("Camera unavailable")
    out = args.jsonl.open("x", encoding="utf8") if args.jsonl else None
    try:
        for k in range(args.frames if cap is not None else len(args.images)):
            if cap is not None:
                # Host timestamp at dequeue; camera exposure and upstream USB buffering must be measured separately.
                ok, bgr = cap.read()
                stamp = time.monotonic()
                if not ok:
                    raise RuntimeError("Camera read failed")
                rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                stamp = 0.1 * k
                rgb = Image.open(args.images[k]).convert("RGB")
            start = time.monotonic()
            dets = net.detect(rgb)
            rec = state.process(rgb, stamp, dets)
            finish = time.monotonic()
            rec.update(
                inference_ms=(finish - start) * 1000,
                source="usb" if cap is not None else str(args.images[k]),
                timestamp_kind="host_dequeue" if cap is not None else "illustrative_10Hz",
            )
            if cap is not None:
                rec.update(machine, decision_t=finish, camera_index=args.camera)
            line = json.dumps(rec, ensure_ascii=False)
            print(line, flush=True)
            if out:
                out.write(line + "\n")
                out.flush()
    finally:
        if cap is not None:
            cap.release()
        if out:
            out.close()


if __name__ == "__main__":
    main()

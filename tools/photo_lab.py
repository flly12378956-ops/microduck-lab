"""Offline SSDLite exercise. Only local test inputs, no camera, output images or hardware."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(args):
    import torch
    from PIL import Image, ImageEnhance, ImageFilter
    from vision.observe import Detector, Session
    from edge.task_control import TaskController

    if args.out.exists():
        raise FileExistsError("Pick a new output folder")
    torch.set_num_threads(2)
    detector = Detector(args.device, args.weight)
    with Image.open(args.scene) as photo:
        scene = photo.convert("RGB")
    with Image.open(args.group) as photo:
        group = photo.convert("RGB")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    first = detector.detect(scene)
    people = [d for d in first if d["label"] == "person"]
    if not people:
        raise ValueError("No person detected in test scene")
    # Scene crop for testing image position. Not person identification.
    feature = max(people, key=lambda d: d["confidence"])
    x, y, X, Y = feature["xyxy"]
    crop = scene.crop(
        (
            max(0, int(x) - 10),
            max(0, int(y) - 12),
            min(scene.width, int(X) + 10),
            min(scene.height, int(Y) + 15),
        )
    )
    if min(crop.size) < 10:
        raise ValueError("Test crop too small")

    def place(i):
        canvas = Image.new("RGB", (2 * crop.width, crop.height), (98, 98, 98))
        canvas.paste(crop, (round(crop.width * i), 0))
        return canvas

    black = Image.new("RGB", place(0).size)
    inventory = {
        key: dict(Counter(x["label"] for x in detector.detect(im)))
        for key, im in (("street", scene), ("group", group), ("blank", black))
    }
    ms = []

    def detect(im):
        if args.device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        dets = detector.detect(im)
        if args.device == "cuda":
            torch.cuda.synchronize()
        ms.append(1000 * (perf_counter() - start))
        return dets

    # Artificial timestamps and stable feedback isolates the visual state machine.
    policy = TaskController().start("frame_person", "person:1")
    session = Session()
    events = []
    for k, im in enumerate([place(0)] * 5 + [black] + [place(0)] * 3):
        ts = k / 10
        rec = session.process(im, ts, detect(im))
        feed = dict(
            t=ts,
            imu_t=ts,
            head_yaw_deg=0.0,
            tilt_deg=0.0,
            support="double",
            gait_state="idle",
            path_clear=False,
        )
        feed.update(rec["target"] or {})
        decision = policy.tick(ts, feed)
        events.append(
            dict(
                k=k,
                visible=bool(rec["target"]),
                needs_reselect=rec["needs_reselect"],
                action=decision["action"],
                intent_only=decision["intent_only"],
            )
        )
    # Keep failed sighting tests visible. No hardware or simulated movement is requested.
    checks = dict(
        acquired=any(r["action"] == "head_yaw" for r in events[:5]),
        loss_latched=all(
            r["action"] == "stop" and r["needs_reselect"] and not r["visible"]
            for r in events[5:]
        ),
        no_walk=all(
            r["action"] in ("hold", "head_yaw", "stop", "ready", "capture")
            and r["intent_only"]
            for r in events
        ),
    )
    counts = {}
    for b in (0.15, 0.35, 0.65, 1.0, 1.35):
        for blur in (0.0, 2.0, 5.0, 9.0):
            cases = dict(images=args.positions, selected=0, side_match=0)
            for k in range(args.positions):
                pos = k / (args.positions - 1)
                im = ImageEnhance.Brightness(place(pos)).enhance(b)
                if blur:
                    im = im.filter(ImageFilter.GaussianBlur(radius=blur))
                item = Session().process(im, 0, detect(im))
                if item["target"] is not None:
                    cases["selected"] += 1
                    expected = pos - 0.5
                    measured = item["target"]["x"]
                    cases["side_match"] += int(abs(measured - expected) <= 0.10)
            counts[f"brightness_{b}_blur_{blur}"] = cases
    result = dict(
        source="two_local_still_images_and_synthetic_crops",
        authorizes_motion=False,
        hint="Repeated variations of one crop. No field accuracy, exposure, Jetson latency or range estimate.",
        inventory=inventory,
        events=events,
        checks=checks,
        grid=counts,
        device=args.device,
        torch_version=str(torch.__version__),
        measurements=len(ms),
        median_ms=round(median(ms), 3),
        p95_ms=round(sorted(ms)[math.ceil(0.95 * len(ms)) - 1], 3),
        grid_frames=sum(t["images"] for t in counts.values()),
        grid_selected=sum(t["selected"] for t in counts.values()),
        grid_center_matches=sum(t["side_match"] for t in counts.values()),
        peak_memory_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2)
        if args.device == "cuda"
        else None,
    )
    args.out.mkdir(parents=True)
    (args.out / "photo.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("grid", "events")},
            ensure_ascii=False,
        )
    )
    print("离线图像测试。只能检查构图建议、丢失锁存和计算耗时。")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weight", "scene", "group", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--positions", type=int, default=9)
    a = cli.parse_args()
    if not 2 <= a.positions <= 64:
        cli.error("Choose 2..64 positions")
    sys.exit(run(a))

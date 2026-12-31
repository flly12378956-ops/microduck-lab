"""CPU-only geometric ArUco regression. No camera, saved images or movement backend."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from edge.task_control import TaskController  # noqa: E402
from vision.marker import read_tag  # noqa: E402

SEEDS = {"dev": 38241067, "sealed": 80432519, "audit": 73216583}
SIZES = ((320, 240), (640, 480), (960, 540), (1280, 720))
TAGS = (7, 12)
FRAMES = 8
FAMILIES = (
    "clean", "missing", "wrong", "duplicate", "hidden_copy", "mixed", "distractor",
    "dim", "bright", "blur", "tilted", "tiny", "occluded", "bad_matrix",
    "bad_resolution", "inside", "outside", "axis", "range_edge", "depth",
)
# Square edge 80 mm. Coordinates use +y downward in an undistorted pinhole view.
SQUARE = 0.04 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
SRC = np.float32([[-0.5, -0.5], [299.5, -0.5], [299.5, 299.5], [-0.5, 299.5]])
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


@lru_cache(maxsize=50)
def tile(tag):
    return cv2.aruco.generateImageMarker(DICTIONARY, tag, 300)


def cases(split):
    """No input files. Each row has its own reproducible optical parameters."""
    for code, family in enumerate(FAMILIES):
        for i in range(98 if family == "wrong" else 24):
            rng = np.random.default_rng([SEEDS[split], code, i])
            tag = TAGS[i // 49 if family == "wrong" else (i // 4) % 2]
            shown = i % 49 + int(i % 49 >= tag) if family == "wrong" else tag
            w, h = SIZES[i % 4]
            f = w * rng.uniform(0.66, 0.76)
            side = int(rng.choice([-1, 1]))
            x, z = rng.uniform(-0.03, 0.03), rng.uniform(0.46, 0.62)
            yaw, pitch, roll = rng.uniform(-8, 8, 3)
            black, white, blur, cover = 12, 238, 1, 0.0
            if family == "distractor":
                x = side * 0.49
            elif family == "dim":
                black, white = 5, int(rng.integers(17, 89))
            elif family == "bright":
                black, white = int(rng.integers(156, 246)), 252
            elif family == "blur":
                blur = int(rng.choice([3, 7, 11, 17, 23]))
            elif family == "tilted":
                yaw, pitch = side * rng.uniform(32, 68), rng.uniform(-24, 24)
            elif family == "tiny":
                z = 0.08 * f / (10, 13, 15, 17, 21, 28)[i // 4]
            elif family in ("occluded", "hidden_copy"):
                cover = 0.55 if family == "hidden_copy" else rng.uniform(0.04, 0.46)
            elif family in ("inside", "outside", "axis"):
                # Put centre and mean-of-corners on opposite sides of a decision boundary.
                near = family == "inside"
                x = side * ((0.10 if family == "axis" else 0.075)
                            + (-1 if near else 1) * rng.uniform(0.0035, 0.0065))
                yaw = side * (1 if near else -1) * rng.uniform(32, 46)
                z = rng.uniform(0.355, 0.405)
            elif family == "range_edge":
                z = rng.uniform(0.56, 0.60)
                blur = int(rng.choice([1, 3, 7, 11]))
                yaw = rng.uniform(-43, 43)
            elif family == "depth":
                z = (0.33, 0.36, 0.79, 1.15, 1.39, 1.46)[i // 4]
            yield dict(
                family=family, index=i, tag=tag, shown=shown, w=w, h=h, f=f, x=x, z=z,
                yaw=yaw, pitch=pitch, roll=roll, black=black, white=white, blur=blur,
                cover=cover, side=side, blur_angle=rng.uniform(-90, 90),
            )


def camera(s):
    return np.array([[s["f"], 0, (s["w"] - 1) / 2],
                     [0, s["f"], (s["h"] - 1) / 2], [0, 0, 1.0]])


def calibration(s):
    k = camera(s)
    size = [s["w"], s["h"]]
    if s["family"] == "bad_resolution":
        size[0] += 1
    elif s["family"] == "bad_matrix":
        row, col, value = [(2, 2, 0), (2, 2, 2), (0, 1, 10), (1, 0, 10)][s["index"] // 6]
        k[row, col] = value
    return dict(K=k, dist=[0.0] * 5, resolution_px=size, tag_black_width_m=0.08,
                validated_error_m=0.025, validated_z_interval_m=[0.35, 1.4])


def draw(canvas, s, tag, x, frame, hidden):
    k = camera(s)
    tx = (s["w"] * (1 + x) / 2 - k[0, 2]) * s["z"] / s["f"]
    ty = (frame - 3.5) * 0.22 * s["z"] / s["f"]
    t = np.array([tx, ty, s["z"]])
    rotations = [cv2.Rodrigues(axis * np.deg2rad(s[key]))[0]
                 for axis, key in zip(np.eye(3), ("pitch", "yaw", "roll"))]
    r = rotations[2] @ rotations[1] @ rotations[0]
    pts = cv2.projectPoints(SQUARE, r, t, k, None)[0].reshape(4, 2)
    lo, hi = np.floor(pts.min(0)).astype(int) - 2, np.ceil(pts.max(0)).astype(int) + 3
    if min(lo) < 0 or hi[0] > s["w"] or hi[1] > s["h"]:
        raise ValueError("unexpected clipping")
    mat = cv2.getPerspectiveTransform(SRC, (pts - lo).astype("float32"))
    patch = cv2.warpPerspective(tile(tag), mat, tuple(map(int, hi - lo)), borderValue=255)
    region = canvas[lo[1]:hi[1], lo[0]:hi[0]]
    region[:] = cv2.convertScaleAbs(patch, alpha=(int(canvas[0, 0]) - s["black"]) / 255,
                                    beta=s["black"])
    if hidden:
        region[:, : round(region.shape[1] * s["cover"])] = canvas[0, 0]
    return float(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1).min())


def render(s, frame):
    """Eight distinct exposures with vertical motion and a small brightness change."""
    family = s["family"]
    image = np.full((s["h"], s["w"]), s["white"] - frame % 3, np.uint8)
    size = None
    if family != "missing":
        size = draw(image, s, s["shown"], s["x"], frame, family == "occluded")
    if family in ("mixed", "duplicate", "hidden_copy", "distractor"):
        other = 19 - s["tag"] if family in ("mixed", "distractor") else s["tag"]
        x = 0 if family == "distractor" else 0.51 * s["side"]
        draw(image, s, other, x, frame, family == "hidden_copy")
    n = s["blur"]
    if n > 1:
        a = np.deg2rad(s["blur_angle"])
        offset = np.rint((n // 2) * np.array([np.cos(a), np.sin(a)])).astype(int)
        kernel = np.zeros((n, n), np.float32)
        cv2.line(kernel, tuple(n // 2 - offset), tuple(n // 2 + offset), 1)
        image = cv2.filter2D(image, -1, kernel / kernel.sum())
    image[0, 0] = frame
    return image, size


def evaluate(s):
    """Only the static gate is exercised. No intent dictionary is returned or saved."""
    family, tag = s["family"], s["tag"]
    single = family not in ("wrong", "missing", "duplicate", "hidden_copy")
    gate = TaskController().start("inspect_tag", f"tag:{tag}")
    cal, digest, samples = calibration(s), sha256(), []
    for i in range(FRAMES):
        image, size = render(s, i)
        digest.update(image.tobytes())
        seen = read_tag(image, tag, cal)
        stamp = i / 10
        state = dict(t=stamp, imu_t=stamp, head_t=stamp, gait_t=stamp,
                     head_yaw_deg=0.0, tilt_deg=0.0, gait_state="idle",
                     support="double", motion_ok=False)
        if seen is not None:
            state.update(seen)
        gate.tick(stamp + 0.01, state)
        samples.append((None, None) if seen is None else (seen["x"], seen["range_m"]))
    xs = [x for x, _ in samples if x is not None]
    zs = [z for _, z in samples if z is not None]
    expected = abs(s["x"]) <= 0.075
    distractor = 0.0 if family == "distractor" else 0.51 * s["side"]
    return dict(
        spec=s, pixels_sha256=digest.hexdigest(), min_side_px=size, samples=samples,
        hits=len(xs), ranges=len(zs), confirmed=gate.captured,
        visible_false_hits=len(xs) if family in ("wrong", "missing", "duplicate") else 0,
        ambiguous_confirm=gate.captured and family == "hidden_copy",
        wrong_location=sum(abs(x - distractor) < abs(x - s["x"]) for x in xs)
        if family in ("mixed", "distractor") else 0,
        false_center=single and not expected and gate.captured,
        missed_center=single and expected and not gate.captured,
        axis_false_hits=sum(abs(x) <= 0.10 for x in xs) if single and abs(s["x"]) > 0.10 else 0,
        invalid_ranges=len(zs) if family in ("bad_matrix", "bad_resolution") else 0,
        out_of_domain=len(zs) if not 0.35 <= s["z"] <= 1.4 else 0,
        error_over_25mm=sum(abs(z - s["z"]) > 0.025 for z in zs),
        false_far=sum(z - 0.025 > 0.60 for z in zs) if s["z"] <= 0.60 else 0,
        tiny_hits=len(xs) if size is not None and size < 16 else 0,
    )


COUNTS = (
    "hits", "ranges", "confirmed", "visible_false_hits", "ambiguous_confirm",
    "wrong_location", "false_center", "missed_center", "axis_false_hits",
    "invalid_ranges", "out_of_domain", "error_over_25mm", "false_far", "tiny_hits",
)


def summarize(rows):
    return dict(scenes=len(rows), frames=FRAMES * len(rows),
                **{key: sum(int(x[key]) for x in rows) for key in COUNTS})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rows = []
    with (args.out / "rows.jsonl").open("x", encoding="utf8") as fp:
        for spec in cases(args.split):
            row = evaluate(spec)
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
    sources = {name: sha256((ROOT / name).read_bytes()).hexdigest()
               for name in ("vision/marker.py", "edge/task_control.py", "tools/tag_sweep.py")}
    report = dict(
        split=args.split, seed=SEEDS[args.split], synthetic_only=True,
        hardware_output=False, authorizes_motion=False, sources=sources,
        python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
        rows_sha256=sha256((args.out / "rows.jsonl").read_bytes()).hexdigest(),
        all=summarize(rows),
        families={k: summarize([r for r in rows if r["spec"]["family"] == k]) for k in FAMILIES},
    )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["all"]))


if __name__ == "__main__":
    main()

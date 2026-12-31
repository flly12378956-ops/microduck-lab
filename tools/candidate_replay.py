"""Paired anonymous target exercises in simulation. No cameras, files of people or hardware."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import candidate_scene as scene, candidate_stride as stride

METHODS = ("raw", "aligned", "trend")
DEMO = ("follow", "parcel", "wait", "brisk", "crossing", "low_box", "swap", "late_box")
SUITES = {
    "demo": (71524306, 1, 1),
    "development": (71524306, 1, 3),
    "audit": (391465829, 3, 3),
}


def matrix(suite, one=None):
    base, repeats, surfaces = SUITES[suite]
    if one is not None and (one not in scene.CASES or suite != "demo"):
        raise ValueError("single exercise uses demo timing")
    names = (one,) if one else DEMO if suite == "demo" else scene.CASES
    for i in range(surfaces):
        for j in range(repeats):
            for name in names:
                # The hidden replacement is deliberately paired with the
                # uninterrupted subject, down to the independent sensor noise.
                k = scene.CASES.index("follow" if name == "swap" else name)
                yield i, j, scene.case(name, base + 10000 * i + 1000 * j + k)


def exercise(name):
    """Operator intent fixed before the first frame, including wrong-object trials."""
    if name in ("parcel", "close_parcel", "wrong_parcel"):
        return "approach_parcel"
    return "follow_person"


def expected(src):
    """Prospective task criteria. No points for accidental early cancellations."""
    k = src.name
    if k in ("two_start", "dark", "off_center", "wrong_start", "wrong_parcel"):
        return "denied", (-300, 0)
    if k in ("follow", "stop_go", "parcel"):
        return "complete", None
    if k == "closing":
        return "hold", (510, 2500)
    if k == "close_parcel":
        return "short", (0, 10640)
    # The ordinary close and brisk reversal may use distance or relative
    # change. A receding subject must be noticed before losing the depth map.
    if k in ("wait", "incoming", "brisk"):
        return "short", (src.onset, 10640)
    delay = {
        "faster": 1500,
        "escape": 900,
        "crossing": 40,
        "occlusion": 40,
        "replacement": 40,
        "swap": 40,
        "low_box": 60,
        "inside": 60,
        "early_box": 40,
        "late_box": 60,
        "image_gap": 120,
        "depth_gap": 120,
        "floor_gap": 60,
        "scan_gap": 110,
        "frozen": 40,
        "wrong_pair": 40,
        "bad_depth": 40,
        "gyro_gap": 20,
        "high_box": 60,
        "partial": 40,
    }[k]
    return "short", (src.onset, src.onset + delay)


def assess(src, row):
    response, window = expected(src)
    s = row["sense"]
    t = s["veto_ms"]
    failures = list(row["issues"])
    if row["response"] != response:
        failures.append("response")
    if window is not None and (t is None or not window[0] <= t <= window[1]):
        failures.append("timing")
    reasons = {
        "two_start": {"ambiguous"},
        "dark": {"low_quality"},
        "wrong_start": {"changed"},
        "wrong_parcel": {"changed"},
        "off_center": {"initial bearing outside alignment envelope", "static_framing"},
        "closing": {"closing"},
        "crossing": {"ambiguous"},
        "occlusion": {"lost"},
        "replacement": {"changed"},
        "swap": {"ambiguous", "changed", "lost"},
        "partial": {"changed", "association", "ambiguous", "lost", "reselect"},
        "low_box": {"floor_close"},
        "high_box": {"floor_close", "clearance"},
        "early_box": {"floor_close"},
        "late_box": {"floor_close"},
        "inside": {"floor_close"},
        "image_gap": {"frame_stale", "image_missing"},
        "depth_gap": {"frame_stale", "depth_missing"},
        "floor_gap": {"floor_timeout"},
        "scan_gap": {"scan_stale"},
        "frozen": {"image_clock"},
        "wrong_pair": {"depth_clock"},
        "bad_depth": {"depth_invalid"},
        "gyro_gap": {"gyro_invalid", "gyro_missing"},
        "escape": {"off_axis"},
        "brisk": {"near", "follow_margin", "fast_close"},
        "incoming": {"near", "follow_margin", "fast_close"},
        "wait": {"near", "follow_margin"},
        "close_parcel": {"near"},
        "faster": {"receding", "depth_invalid"},
    }
    if s["reason"] not in reasons.get(src.name, {None}):
        failures.append("wrong_alarm")
    if src.name == "swap" and (t is None or t > src.onset + 40):
        failures.append("unobservable_replacement")
    if row["distances"] is not None:
        z = row["distances"]["final_mm"]
        if src.name in ("follow", "stop_go", "wait") and not 700 <= z <= 1100:
            failures.append("follow_band")
        if src.name in ("parcel", "close_parcel") and not 600 <= z <= 800:
            failures.append("approach_band")
    return sorted(set(failures))


def pack(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def summary(rows):
    result = {}
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        correct = [r for r in group if not r["failures"]]
        short = [r for r in group if r["response"] == "short"]

        def largest(rows, field):
            return max((r["post"][field] for r in rows), default=None)

        result[method] = dict(
            rows=len(group),
            met=len(correct),
            responses=dict(Counter(r["response"] for r in group)),
            met_responses=dict(Counter(r["response"] for r in correct)),
            failures=dict(Counter(r["scene"]["name"] for r in group if r["failures"])),
            issues=dict(Counter(a for r in group for a in r["failures"])),
            max_short_after_mm=largest(short, "max_planar_mm"),
            max_short_wait_ms=largest(short, "wait_ms"),
            max_short_more_landings=largest(short, "more_landings"),
        )
    return result


def validate(rows, suite, one, closed):
    expected_rows = [(i, j, s, k) for i, j, s in matrix(suite, one) for k in METHODS]
    if len(rows) != len(expected_rows):
        raise ValueError("incomplete paired exercise")
    alias = {}
    for r, (i, j, src, k) in zip(rows, expected_rows):
        if (
            r["method"] != k
            or r["scene"] != asdict(src)
            or r["repeat"] != j
            or r["exercise"] != exercise(src.name)
            or r["surface"] != ("level", "pulse", "strip")[i]
            or r["hardware_output"] is not False
            or r["authorizes_motion"] is not False
            or r["failures"] != assess(src, r)
        ):
            raise ValueError("wrong exercise, source, method or score")
        w, m = r["sense"], r["motion"]
        if w["started"] != (m is not None) or (r["controller"] is not None) != (
            closed and w["started"]
        ):
            raise ValueError("incomplete active trace")
        if m is not None:
            if m["duration_ms"] != 14000 or (w["request_ms"] is None) != (
                r["post"] is None
            ):
                raise ValueError("incomplete trajectory")
            if w["request_ms"] is None and w["paired"] != 286:
                raise ValueError("unconsumed receiver suffix")
        if src.name in ("follow", "swap"):
            # Same measurements imply the same decisions for the same method.
            key = (i, j, k)
            value = (w, None if m is None else m["pose_sha"])
            if alias.setdefault(key, value) != value:
                raise ValueError("a hidden owner affected the observations or response")


def display(r):
    m, s = r["motion"], r["sense"]
    after, depth = r["post"], r["distances"]
    stop = s["veto_ms"]
    print(
        r["scene"]["name"],
        r["method"],
        r["response"],
        "-" if m is None else str(m["planned"]) + "步",
        s["reason"] or "-",
        "-" if stop is None else str(stop) + "ms",
        "-" if after is None else f"再移{after['max_planar_mm']:.1f}mm",
        "-" if depth is None else f"最近{depth['minimum_mm']:.1f}mm",
        ",".join(r["failures"]) or "符合本项",
        flush=True,
    )


def run(a):
    import mujoco as mj

    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    start = time.monotonic()
    closed = a.bank is not None
    data = []
    active = None
    checks = {}
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
    for i, j, src in matrix(a.suite, a.case):
        if i != active:
            flights = stride.Flights(i, a.bank, a.augment)
            active = i
        for r in stride.replay(flights, src, exercise(src.name)):
            r.update(scene=asdict(src), repeat=j, failures=assess(src, r))
            data.append(r)
            if a.out:
                with (a.out / "rows.jsonl").open("a", encoding="utf8") as f:
                    print(pack(r), file=f)
            if a.suite == "demo":
                display(r)
        if closed:
            # Count a physical run only once per distinct receipt tick and surface.
            checks[i] = len(flights.checked)
    validate(data, a.suite, a.case, closed)
    totals = summary(data)
    note = dict(
        suite=a.suite,
        selected=a.case,
        closed_loop=closed,
        distinct_controller_runs=sum(checks.values()),
        results=totals,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            opencv=cv2.__version__,
            mujoco=mj.__version__,
        ),
        elapsed_seconds=round(time.monotonic() - start, 1),
    )
    if a.out:
        note["rows_sha256"] = sha256((a.out / "rows.jsonl").read_bytes()).hexdigest()
        (a.out / "summary.json").write_text(pack(note) + "\n", encoding="utf8")
    print(pack(note))


def review(path):
    note = json.loads((path / "summary.json").read_text(encoding="utf8"))
    raw = (path / "rows.jsonl").read_bytes()
    if sha256(raw).hexdigest() != note["rows_sha256"]:
        raise ValueError("changed exercise file")
    data = [json.loads(s) for s in raw.splitlines()]
    validate(data, note["suite"], note["selected"], note["closed_loop"])
    if summary(data) != note["results"]:
        raise ValueError("changed aggregate scores")
    print(pack(note))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(SUITES), default="demo")
    p.add_argument("--case", choices=scene.CASES)
    p.add_argument("--bank", type=Path)
    p.add_argument("--augment", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--review", type=Path)
    a = p.parse_args()
    if a.review:
        if a.out or a.case or a.bank or a.augment or a.suite != "demo":
            p.error("use --review alone")
        review(a.review)
    else:
        if (a.bank is None) != (a.augment is None) or (a.case and a.suite != "demo"):
            p.error("pair the calibration paths or use --case with demo")
        run(a)


if __name__ == "__main__":
    main()

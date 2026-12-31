"""Matched offline ArUco / IMU / front-sector trials on three M20 plants.

The observer can only cancel a precomputed straight attempt. No camera, bus,
robot or network is opened. Run with CPU math libraries set to one thread.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
import mujoco

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import sightline as s, stride_look as look, stride_stream as stream
from tools import stream_trial as t, stride_trial as p, stride_review as review

METHODS = ("raw", "gyro", "reactive", "reserve")
SUITES = ("demo", "paired", "challenge")
EXTRA = (
    "vision/marker.py",
    "vision/tag_watch.py",
    "vision/inertial_view.py",
    "sim/sightline.py",
    "sim/stride_look.py",
    "sim/stride_interrupt.py",
    "tools/vision_stride_trial.py",
)
_REFS = {}


@dataclass(frozen=True)
class Trial:
    surface: int
    portrait: bool
    name: str
    seed: int
    frame_delay: int
    scan_delay: int
    scan_period: int
    method: str

    def key(self):
        d = asdict(self)
        d.pop("method")
        return p.pack(d)


def matrix(suite):
    if suite not in SUITES:
        raise ValueError("unknown suite")
    blind = suite == "challenge"
    seed, frame, scan, period = (
        (738641957, 9, 35, 50) if blind else (40201132, 35, 15, 20)
    )
    return [
        Trial(i, portrait, name, seed + 101 * i + 17 * j, frame, scan, period, method)
        for i in range(1 if suite == "demo" else 3)
        for portrait in ((False,) if suite == "demo" else (False, True))
        for j, name in enumerate(s.SCENES)
        for method in (("reactive",) if suite == "demo" else METHODS)
    ]


def expected(case):
    """Prospective grading. No points for cancelling the wrong event."""
    name = case.name
    if name == "camera_only":
        return "denied", "preflight", None
    if name == "low_box":
        return "denied", "clearance", None
    if name in ("approach", "follow") or (
        name == "missed_scan" and case.scan_period == 20
    ):
        return "complete", None, None
    if name in ("crossing", "blind_corner"):
        return "short", "clearance", (5300, 5340)
    if name == "late":
        return "short", "clearance", (10600, 10640)
    if name == "near":
        return "hold", "closing", (510, 2500)
    if name in ("halted_range", "missed_scan"):
        return "short", "scan_stale", (5300, 5400)
    if name == "frozen_image":
        return "short", "frame_clock", (5300, 5340)
    if name == "side_exit":
        return "short", "off_axis", (5300, 5340)
    if name in ("lost", "substitution", "duplicate"):
        return "short", "identity", (5300, 5340)
    raise ValueError("ungraded scene")


def grade(case, row):
    action, reason, window = expected(case)
    flow = row["perception"]
    issues = list((row["replay"] or {}).get("issues", []))
    if row["outcome"] != action:
        issues.append("wrong_response")
    if flow["veto"] != reason:
        issues.append("wrong_trigger")
    when = flow["request_ms"]
    if (window is None and when is not None) or (
        window is not None
        and (type(when) is not int or not window[0] <= when <= window[1])
    ):
        issues.append("wrong_time")
    return sorted(set(issues))


def manifest(suite, workers):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 workers")
    cases = matrix(suite)
    sources = t.sources("m20")
    for f in EXTRA:
        sources[f] = sha256((p.ROOT / f).read_bytes()).hexdigest()
    return dict(
        schema=1,
        source="synthetic_aruco_and_sectors",
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
        policy="m20",
        suite=suite,
        workers=workers,
        bank=t.BANKS["m18"],
        auxiliary=t.AUXILIARY["m18"],
        jobs=[stream.identity(j) for j in t.select(["frames"], 1)],
        expected=len(cases),
        input_sha=sha256(p.pack([asdict(c) for c in cases]).encode()).hexdigest(),
        sources=sources,
        versions=dict(
            python=platform.python_version(),
            cv2=cv2.__version__,
            numpy=np.__version__,
            mujoco=mujoco.__version__,
        ),
    )


def flags(case):
    return dict(
        stabilize=case.method != "raw",
        reactive=case.method in ("reactive", "reserve"),
        rear=case.method == "reserve",
    )


def run_one(case):
    job, bank, aux, ref = _REFS[case.surface]
    r = look.outcome(
        s.Scene(case.name, case.seed),
        s.Camera(case.portrait),
        job,
        bank,
        aux,
        ref,
        frame_delay=case.frame_delay,
        scan_delay=case.scan_delay,
        scan_period=case.scan_period,
        **flags(case),
    )
    r.update(trial=asdict(case), task_issues=grade(case, r))
    return r


def check(case, r, job):
    req = review.require
    req(
        r["trial"] == asdict(case)
        and r["scene"] == case.name
        and r["id"] == stream.identity(job)
        and r["seed"] == case.seed
        and r["surface"] == job.run.case["terrain"],
        "case mismatch",
    )
    req(
        all(
            r[k] is False
            for k in ("hardware_output", "authorizes_motion", "real_gait_verified")
        ),
        "bad output flag",
    )
    f = r["perception"]
    v = r["replay"]
    mode = flags(case)
    req(
        r["reactive"] is mode["reactive"]
        and r["rear_free_assumed"] is mode["rear"]
        and f["inertial"] is mode["stabilize"],
        "observer mismatch",
    )
    req(
        r["frame"] == ([540, 960] if case.portrait else [960, 540]),
        "sensor orientation",
    )
    req(
        f["issued_frames"] == f["in_flight"] + f["received_frames"]
        and 0 <= f["depth_reads"] <= f["issued_frames"] <= 286
        and len(f["captured_sha"]) == 64,
        "frame accounting",
    )
    req(f["start"] is (v is not None), "startup mismatch")
    req(r["task_issues"] == grade(case, r), "task grading")
    stamp = f["request_ms"]
    if v is None:
        req(
            stamp is None and r["outcome"] == "denied" and f["veto"] is not None,
            "unsafe refusal",
        )
        return
    req((stamp is None) == (f["veto"] is None), "unreported veto")
    if stamp is not None:
        req(
            type(stamp) is int
            and 0 <= stamp < 14000
            and stamp % 10 == 0
            and (f["last_frame_ms"] is None or stamp >= f["last_frame_ms"]),
            "invalid event",
        )
        if v["alert"] == "visual_stop" and v["first_applied_ms"] is not None:
            req(stamp <= v["first_applied_ms"], "action before observation")
    actual = v["result"]
    issues = list(actual["errors"])
    if f["max_depth_error_mm"] > 35:
        issues.append("depth_bound")
    if v["minimum_box_gap_mm"] is not None and v["minimum_box_gap_mm"] <= 0:
        issues.append("front_envelope")
    if v["min_tag_z_mm"] < 450:
        issues.append("standoff")
    if stamp is not None and actual["outcome"] == "complete":
        issues.append("unhandled_request")
    req(
        sorted(set(issues)) == v["issues"]
        and r["outcome"] == ("failed" if issues else actual["outcome"]),
        "outcome mismatch",
    )
    if not issues:
        req(
            len(v["steps_mm"]) == actual["planned"]
            and v["saturation"] == 0
            and all(x >= 20 for x in v["steps_mm"])
            and (v["longest_gap_ms"] is None or v["longest_gap_ms"] <= 700),
            "physical screen",
        )


def summarize(rows):
    out = {}
    for method in METHODS:
        group = [r for r in rows if r["trial"]["method"] == method]
        if not group:
            continue
        active = [r["replay"] for r in group if r["replay"]]
        out[method] = dict(
            total=len(group),
            expected_response=sum(not r["task_issues"] for r in group),
            physical=dict(Counter(r["outcome"] for r in group)),
            task_failures=dict(Counter(r["scene"] for r in group if r["task_issues"])),
            issues=dict(Counter(e for r in group for e in r["task_issues"])),
            max_depth_error_mm=max(
                r["perception"]["max_depth_error_mm"] for r in group
            ),
            max_after_request_mm=max(
                (v["after_veto_mm"] or 0 for v in active), default=None
            ),
            max_after_request_landings=max(
                (v["after_veto_landings"] or 0 for v in active), default=None
            ),
            min_optical_depth_mm=min((v["min_tag_z_mm"] for v in active), default=None),
        )
    return out


def audit(folder):
    head, rows = review.read_log(folder)
    cases = matrix(head["suite"])
    jobs = t.select(["frames"], 1)
    want = manifest(head["suite"], head["workers"])
    # Report version/code drift rather than calling a new build a replay.
    stamps = {k: head[k] for k in ("sources", "versions")}
    review.require(p.pack(head) == p.pack(dict(want, **stamps)), "manifest mismatch")
    for case, r in zip(cases, rows, strict=True):
        p.pack(r)
        check(case, r, jobs[case.surface])
    return dict(
        suite=head["suite"],
        matches_sources=stamps["sources"] == want["sources"],
        matches_env=stamps["versions"] == want["versions"],
        summary=summarize(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--review", type=Path)
    choice.add_argument("--out", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="demo")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--augment", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    a = parser.parse_args()
    if a.review:
        print(p.pack(audit(a.review)))
        return
    if not a.bank or not a.augment or a.out.exists():
        parser.error("supply both M18 calibrations and a new output folder")
    cases = matrix(a.suite)
    header = manifest(a.suite, a.workers)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    t.engine.build()
    start = time.perf_counter()
    jobs = t.select(["frames"], 1)
    for i in sorted({c.surface for c in cases}):
        ref = look.physical(jobs[i], a.bank, a.augment)
        if ref[2]["outcome"] != "complete":
            raise ValueError("uninterrupted comparison not complete")
        _REFS[i] = (jobs[i], a.bank, a.augment, ref)
    with (
        p.Log(a.out, header) as log,
        ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool,
    ):
        for j, (c, row) in enumerate(
            zip(cases, pool.map(run_one, cases), strict=True), 1
        ):
            check(c, row, jobs[c.surface])
            log.append(row)
            if j == 1 or j % 20 == 0 or j == len(cases):
                print(
                    f"{j}/{len(cases)}  {time.perf_counter() - start:.1f} s", flush=True
                )
    print(p.pack(audit(a.out)))


if __name__ == "__main__":
    main()

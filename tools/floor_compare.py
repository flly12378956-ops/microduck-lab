"""Paired floor screen, old and extended windows on the same received packets.

No rear clearance assumption. No hardware access. The geometry is evaluated
after the observer's decision. Synthetic reference poses only build inputs.
"""

from collections import Counter
from hashlib import sha256
from itertools import islice
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sim import floor_probe as p, floor_return, stride_stream
from tools import floor_replay as f

METHODS = (*f.METHODS, "extended", "extended_timed")
LAST = 10640


def deadline(view, ms):
    """First of the actual veto and a fixed precautionary receiver tick."""
    t = view["request_ms"]
    if not view["started"] or (t is not None and t <= ms):
        return dict(view)
    return dict(started=True, fault="deadline", request_ms=ms)


def summary(rows, methods=METHODS):
    return {
        m: dict(
            total=len(rows),
            responses=dict(Counter(r[m]["outcome"] for r in rows)),
            failures=dict(Counter(e for r in rows for e in r[m]["issues"])),
            clear_steps=[r[m]["planned"] for r in rows if r["case"] == "clear"],
            problem_cases=dict(Counter(r["case"] for r in rows if r[m]["issues"])),
        )
        for m in methods
    }


def pairs(job):
    before = list(floor_return.branches(job))
    after = list(floor_return.branches(job, extended=True))
    base = before[0][1]
    if not np.array_equal(base.sim.qpos, after[0][1].sim.qpos) or not np.array_equal(
        base.readings(), after[0][1].readings()
    ):
        raise ValueError("reference mismatch")
    sig = stride_stream.signals(job)
    inertial = base.readings(), sig.channel, sig.stats.bias
    banks = [[(r, e.sim.qpos) for r, e in runs] for runs in (before, after)]
    for bank, last in zip(banks, (p.LAST_WINDOW_MS, LAST), strict=True):
        if max(r["last_ms"] for r, _ in bank if r["available"]) != last:
            raise ValueError("unverified deadline")
    caches = [{}, {}]
    out = []
    for portrait in (False, True):
        for case in f.CASES:
            view = p.observe(
                case, base.model.key_qpos[0], base.sim.qpos, portrait, inertial=inertial
            )
            if deadline(view["joint"], p.LAST_WINDOW_MS) != view["timed"]:
                raise ValueError("timer mismatch")
            response = {
                m: f.score(case, view[m], banks[0], caches[0]) for m in f.METHODS
            }
            response["extended"] = f.score(case, view["joint"], banks[1], caches[1])
            response["extended_timed"] = f.score(
                case, deadline(view["joint"], LAST), banks[1], caches[1]
            )
            out.append(
                dict(
                    surface=job.run.case["terrain"],
                    portrait=portrait,
                    case=case.name,
                    **response,
                )
            )
    return [[r for r, _ in bank] for bank in banks], out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new JSON file")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rows = []
    baseline = []
    candidate = []
    for job in islice(stride_stream.select("frames"), 3):
        (before, now), data = pairs(job)
        baseline.extend(before)
        candidate.extend(now)
        rows.extend(data)
        print(job.run.case["terrain"], len(data), flush=True)
    sources = {}
    for module in (f, p, floor_return, stride_stream):
        sources[Path(module.__file__).name] = sha256(
            Path(module.__file__).read_bytes()
        ).hexdigest()
    sources[Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(
        status="SYNTHETIC_ONLY",
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
        baseline=baseline,
        candidate=candidate,
        cases=rows,
        sources=sources,
        summary=summary(rows),
    )
    with args.out.open("x", encoding="utf-8") as out:
        print(json.dumps(result, sort_keys=True, allow_nan=False), file=out)
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()

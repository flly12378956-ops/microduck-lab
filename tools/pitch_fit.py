"""Offline calibration for M30. Keep M29's signed calibration files immutable."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from sim import stride_aug as aug, stride_pitch_window as motion
from tools import (
    takeoff_fit as baseline,
    stride_trial as protocol,
    stride_review as review,
)
from tools.stream_review import same_sources


def manifest(name, workers):
    meta = baseline.manifest(name, workers)
    meta.update(plan="m30", reference=motion.plans.digest(motion.full()))
    for fname in ("sim/stride_pitch_window.py", "tools/pitch_fit.py"):
        meta["sources"][fname] = sha256(
            (protocol.ROOT / fname).read_bytes()
        ).hexdigest()
    return meta


def signature(name, ids, curves):
    # Bind exactly the same physical calibration rows, order and gyro values
    # to a different trajectory. M29's routine checks shape and finiteness.
    if ids.ndim != 1 or len(ids) < 2 or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("invalid index order")
    source = baseline.signature(name, ids, curves)
    return sha256(
        (
            "pitch-m30:"
            + name
            + ":"
            + motion.plans.digest(motion.full())
            + ":"
            + source
        ).encode("ascii")
    ).hexdigest()


def sample(run):
    if run.name not in ("fit", "augment") or "seed" in run.case:
        raise ValueError("clean calibration rows only")
    silent = np.zeros((1400, 3))
    fixed = aug.score.Fixed(motion.full())
    obj = aug.fast.rollout(run, fixed, silent, silent, "r2")
    review.require(
        np.array_equal(obj.sim.controls, motion.full()[: len(obj.sim.controls)]),
        "wrong calibration motion",
    )
    metrics = aug.score.motion(obj, 12)
    errors = aug.routes.exact_errors(
        obj.audit["landing_exact_mm"], obj.audit["slip_exact_mm"], 12
    )
    ok = not (errors or metrics["duration_reasons"])
    trace = obj.readings() if ok else None
    digest = sha256(trace.astype("<f8").tobytes()).hexdigest() if ok else None
    return dict(
        **asdict(run),
        metrics=metrics,
        accepted=ok,
        exact_errors=errors,
        telemetry=obj.extra(),
        clean_sha=digest,
    ), trace


def read(root, name):
    folder = root / name
    head, rows = review.read_log(folder)
    expected = manifest(name, head["workers"])
    if same_sources(expected["sources"], head["sources"]):
        expected["sources"] = head["sources"]
    review.require(head == expected, "wrong M30 calibration source")
    with np.load(folder / "bank.npz", allow_pickle=False) as z:
        ids, x, stamp = z["ids"], z["curves"], str(z["stamp"].item())
    review.require(stamp == signature(name, ids, x), "M30 reference mismatch")
    aug.check_rows(baseline.grid(name), rows, ids, x)
    for r in rows:
        review.require(
            r["accepted"]
            is (not (r["exact_errors"] or aug.score.reasons(r["metrics"], 12))),
            "incorrect acceptance",
        )
    return x, ids, stamp


def create(root, name, pool, workers):
    begin = time.monotonic()
    ids, curves = [], []
    items = baseline.grid(name)
    folder = root / name
    with protocol.Log(folder, manifest(name, workers)) as log:
        for i, (item, x) in enumerate(pool.map(sample, items), 1):
            log.append(item)
            if x is not None:
                ids.append(i)
                curves.append(x)
            if i == 1 or i % 90 == 0 or i == len(items):
                print(name, i, len(ids), round(time.monotonic() - begin, 1), flush=True)
        idx = np.asarray(ids, dtype=np.int64)
        matrix = np.stack(curves)
        stamp = signature(name, idx, matrix)
        with (folder / "bank.npz").open("xb") as out:
            np.savez(out, ids=idx, curves=matrix, stamp=stamp)
    review.require(read(root, name)[2] == stamp, "M30 write verification failed")
    print(name, stamp, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    aug.fast.build()
    motion.full()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for name in ("basic", "broad"):
            create(args.out, name, pool, args.workers)


if __name__ == "__main__":
    main()

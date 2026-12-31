"""Generate clean M29 templates on the two original calibration grids only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from sim import stride_aug as aug, stride_takeoff as motion, stride_plans as plans
from tools import (
    stream_trial as trial,
    stride_trial as protocol,
    stride_review as review,
)


def grid(name):
    if name not in ("basic", "broad"):
        raise ValueError("not a calibration grid")
    return list(aug.grid(first=name == "basic"))


def manifest(name, workers):
    src = trial.sources("m26")
    for f in ("sim/stride_caution.py", "sim/stride_takeoff.py", "tools/takeoff_fit.py"):
        src[f] = sha256((protocol.ROOT / f).read_bytes()).hexdigest()
    return dict(
        plan="m29",
        grid=name,
        expected=len(grid(name)),
        reference=plans.digest(motion.full()),
        sources=src,
        workers=workers,
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
        seed=aug.cases.FIT_SEED if name == "basic" else aug.SEED,
        numpy=np.__version__,
        mujoco=aug.fast.mj.__version__,
    )


def signature(name, ids, curves):
    if (
        curves.shape != (len(ids), 2800, 3)
        or curves.dtype != np.float64
        or not np.isfinite(curves).all()
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < 2
        or ids[0] < 1
        or ids[-1] > len(grid(name))
        or not np.all(np.diff(ids.astype(np.int64)) > 0)
    ):
        raise ValueError("bad M29 curves")
    h = sha256(b"md-takeoff-1")
    h.update(plans.digest(motion.full()).encode("ascii"))
    h.update(protocol.pack([j.case for j in grid(name)]).encode("ascii"))
    h.update(ids.astype("<i8").tobytes())
    h.update(curves.astype("<f8").tobytes())
    return h.hexdigest()


def single(run):
    if run.name not in ("fit", "augment") or "seed" in run.case:
        raise ValueError("only clean fits accepted")
    quiet = np.zeros((1400, 3))
    fixed = aug.score.Fixed(motion.full())
    z = aug.fast.rollout(run, fixed, quiet, quiet, "r2")
    review.require(
        np.array_equal(z.sim.controls, motion.full()[: len(z.sim.controls)]),
        "wrong calibration prefix",
    )
    m = aug.score.motion(z, 12)
    tests = aug.routes.exact_errors(
        z.audit["landing_exact_mm"], z.audit["slip_exact_mm"], 12
    )
    ok = not (tests or m["duration_reasons"])
    trace = z.readings() if ok else None
    h = sha256(trace.astype("<f8").tobytes()).hexdigest() if ok else None
    return dict(
        **asdict(run),
        metrics=m,
        accepted=ok,
        exact_errors=tests,
        clean_sha=h,
        telemetry=z.extra(),
    ), trace


def read(folder, name):
    head, rows = review.read_log(folder)
    meta = manifest(name, head["workers"])
    # Raw source hashes can vary on LF/CRLF checkouts. The fixed calibration
    # signatures are checked separately when building the online policy.
    from tools.stream_review import same_sources

    if same_sources(meta["sources"], head["sources"]):
        meta["sources"] = head["sources"]
    review.require(meta == head, "wrong M29 grid or sources")
    with np.load(folder / "bank.npz", allow_pickle=False) as z:
        ids, curves, stamp = z["ids"], z["curves"], str(z["stamp"].item())
    review.require(stamp == signature(name, ids, curves), "different sensor bank")
    aug.check_rows(grid(name), rows, ids, curves)
    for r in rows:
        review.require(
            r["accepted"]
            is (not (r["exact_errors"] or aug.score.reasons(r["metrics"], 12))),
            "different fit criteria",
        )
    return curves, ids, stamp


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    aug.fast.build()
    for name in ("basic", "broad"):
        folder = a.out / name
        begin = time.monotonic()
        tasks = grid(name)
        ids, curves = [], []
        with (
            protocol.Log(folder, manifest(name, a.workers)) as log,
            ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool,
        ):
            for i, (row, raw) in enumerate(pool.map(single, tasks), 1):
                log.append(row)
                if raw is not None:
                    ids.append(i)
                    curves.append(raw)
                if i % 90 == 0 or i in (1, len(tasks)):
                    print(
                        name,
                        i,
                        len(ids),
                        round(time.monotonic() - begin, 2),
                        flush=True,
                    )
            idx = np.asarray(ids, dtype=np.int64)
            all_curves = np.stack(curves)
            stamp = signature(name, idx, all_curves)
            with (folder / "bank.npz").open("xb") as out:
                np.savez(out, ids=idx, curves=all_curves, stamp=stamp)
        review.require(read(folder, name)[2] == stamp, "calibration did not round-trip")
        print(name, stamp, flush=True)


if __name__ == "__main__":
    main()

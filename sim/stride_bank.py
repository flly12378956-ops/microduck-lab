"""Build and check a local-only bank of simulated R2 stationary-aligned gyro signals."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np

from sim import stride_cases as cases, stride_plans as plans, stride_eval as ev
from sim.stride_score import Fixed, motion
from tools import stride_trial as protocol

ROWS = 702
PLANS = {"s1": 4, "c3": 12, "e2": 12, "e3": 12}


def grid():
    rows = [cases.Run("fit", j + 1, c) for j, c in enumerate(cases.training())]
    if len(rows) != ROWS:
        raise ValueError("unexpected calibration size")
    return rows


def signature(w, curves, ids):
    if (
        curves.ndim != 3
        or curves.shape[1:] != (2800, 3)
        or not 2 <= len(curves) <= ROWS
        or curves.dtype != np.float64
        or not np.isfinite(curves).all()
        or ids.shape != (len(curves),)
        or not np.issubdtype(ids.dtype, np.integer)
        or ids[0] != 1
        or ids[-1] > ROWS
        or not np.all(ids[1:] > ids[:-1])
    ):
        raise ValueError("invalid R2 calibration subset")
    h = sha256(b"r2-gyro-200hz-v1")
    h.update(plans.digest(w).encode("ascii"))
    h.update(ev.r2_inertia.SOURCE_SHA256.encode("ascii"))
    h.update(protocol.pack([r.case for r in grid()]).encode("ascii"))
    h.update(ids.astype("<i8").tobytes())
    h.update(curves.astype("<f8").tobytes())
    return h.hexdigest()


def save(path, w, curves, ids):
    stamp = signature(w, curves, ids)
    with path.open("xb") as f:
        np.savez(f, curves=curves, ids=ids, stamp=stamp)


def read(path, w):
    with np.load(path, allow_pickle=False) as f:
        x, ids, stamp = f["curves"], f["ids"], str(f["stamp"].item())
    if signature(w, x, ids) != stamp:
        raise ValueError("curve, grid or profile mismatch")
    return x, ids


def single(run, *, plan):
    if run.name != "fit" or "seed" in run.case:
        raise ValueError("calibration rows only")
    w = plans.reference(plan)
    z = np.zeros((1400, 3), dtype=np.float64)
    trial = ev.rollout(run, Fixed(w), z, z, "r2")
    value = motion(trial, PLANS[plan])
    accepted = not value["duration_reasons"]
    if not np.array_equal(trial.sim.controls, w[: len(trial.sim.controls)]):
        raise RuntimeError("unexpected calibration commands")
    return dict(
        **asdict(run), metrics=value, telemetry=trial.extra(), accepted=accepted
    ), (trial.readings() if accepted else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", choices=PLANS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    job = partial(single, plan=a.plan)
    manifest = dict(
        expected=ROWS,
        plan=a.plan,
        reference=plans.digest(plans.reference(a.plan)),
        seed=cases.FIT_SEED,
        variant="r2",
        hardware_output=False,
        authorizes_motion=False,
        mujoco=protocol.mj.__version__,
        numpy=np.__version__,
        source="calibration_only",
        sources=protocol.sources("h"),
        workers=a.workers,
    )
    for f in ("stride_plans", "stride_score", "stride_bank"):
        name = "sim/" + f + ".py"
        manifest["sources"][name] = sha256(
            (protocol.ROOT / name).read_bytes()
        ).hexdigest()
    start = time.perf_counter()
    data = []
    ids = []
    with protocol.Log(a.out, manifest) as log, ProcessPoolExecutor(a.workers) as pool:
        for i, (row, x) in enumerate(pool.map(job, grid()), 1):
            log.append(row)
            if x is not None:
                data.append(x)
                ids.append(i)
            if i == 1 or i % 30 == 0 or i == ROWS:
                print(
                    f"{i}/{ROWS}   accepted {len(ids)}   {time.perf_counter() - start:.1f} s",
                    flush=True,
                )
        bank = a.out / "bank.npz"
        save(
            bank,
            plans.reference(a.plan),
            np.stack(data),
            np.asarray(ids, dtype=np.int64),
        )
        _, checked = read(bank, plans.reference(a.plan))
        if checked.tolist() != ids:
            raise RuntimeError("archive verification failed")
        print("bank", len(ids), sha256(bank.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

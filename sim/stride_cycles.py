"""Rebuild the synthetic training gyro data. No requested validation rows."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np

from sim import stride_distance as d, stride_stream as stream, stride_bank as bank
from sim import stride_heading as h
from tools import stride_trial as protocol


ROW = "020bdcc5f2cd2cf66e4f4620dbf37b7278153aa184d13cbde91ff64d496deda6"
MOVES = "f2a913d8f2da4ea020ca38b7b2226fb9a5575e40521b902738e5ca46cf98dbe8"
OBS = "852ec8526b47eb590cc3fcbbfaf4bf9302d0e069e0ce40080c7197b1e418a717"
FITS = {
    "corrected": OBS,
    "straight4": "fd89848a36e85ae77bd945bf7d04f6f5574b4883b889cddf631f3566f27c1e43",
    "straight6": "3a2fb4270dfc75d8a8dac7a3a1d666dd2361c795f2e554d1edead19252a1324f",
}


def sources():
    names = sorted(
        set(protocol.sources("h"))
        | {
            f"sim/stride_{p}.py"
            for p in (
                "heading",
                "distance",
                "fast",
                "bank",
                "routes",
                "plans",
                "cycles",
                "stream",
                "stops",
            )
        }
        | {"sim/stride_window.c", "tools/stride_run.py"}
    )
    return {
        name: sha256(
            (protocol.ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for name in names
    }


def environment():
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        mujoco=d.engine.mj.__version__,
    )


def design():
    subset = (0, 3, 5, 8, 11, 14, 16, 17, 19, 20, 21, 23, 25)
    return [j for j in bank.grid() if (j.row - 1) // 3 % 26 in subset]


def sequence(job):
    if job.name != "fit" or "seed" in job.case:
        raise ValueError("need synthetic calibration grid")
    gains = np.random.default_rng(14091 + job.row).integers(
        1, 4, size=16, dtype=np.int64
    )
    if job.row % 5 == 0:
        gains[:] = 2
    if job.row % 5 == 1:
        gains[::2] = 2
    return gains


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def run(job, *, profile="corrected"):
    gains = sequence(job).tolist()
    sample = d.simulate(
        stream.Job("cal", job), 40, gains=gains, profile=profile, settling=False
    )
    metrics = d.summarize(sample, 40)
    # Keep every trial. Landing count and saturation enforce the archived
    # training design only. All other errors remain visible in the log.
    obs = sample.gyro[h.PREFIX : h.PREFIX + h.WINDOW * 16].copy()
    row = dict(run=asdict(job), gains=gains, metrics=metrics, sensor_sha=digest(obs))
    if (
        sample.stop_s is not None
        or sample.warnings
        or sample.saturation
        or len(metrics["land"]) != 40
    ):
        return row, None
    return row, obs.reshape(16, h.WINDOW, 3)


def verify(moves, obs, row, *, profile="corrected"):
    if profile not in FITS:
        raise ValueError("unknown calibration")
    for x, shape, dtype, key in (
        (row, (351,), np.int64, ROW),
        (moves, (351, 16), np.int64, MOVES),
        (obs, (351, 16, h.WINDOW, 3), np.float64, FITS[profile]),
    ):
        if x.shape != shape or x.dtype != dtype or digest(x) != key:
            raise ValueError("cycle calibration mismatch")


def load(path, *, profile="corrected"):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"obs", "moves", "row"}:
            raise ValueError("unexpected arrays")
        moves, obs, row = data["moves"], data["obs"], data["row"]
    verify(moves, obs, row, profile=profile)
    return h.fit(obs, moves)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=d.PROFILES, default="corrected")
    args = parser.parse_args()
    jobs = design()
    stamp = dict(
        kind="cycle-cal-v1",
        sources=sources(),
        expected=len(jobs),
        env=environment(),
        hardware_output=False,
        steps=40,
        obs=FITS[args.profile],
        profile=args.profile,
        moves=MOVES,
        row=ROW,
        workers=args.workers,
    )
    d.engine.build()
    start = time.monotonic()
    obs = []
    moves = []
    failed = Counter()
    with (
        protocol.Log(args.out, stamp) as log,
        ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool,
    ):
        work = partial(run, profile=args.profile)
        for i, (record, z) in enumerate(pool.map(work, jobs), 1):
            log.append(record)
            failed.update(record["metrics"]["errors"])
            if z is not None:
                moves.append(record["gains"])
                obs.append(z)
            if i % 30 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}  {time.monotonic() - start:.1f} s", flush=True)
    print("training physical failures by reason", dict(failed), flush=True)
    moves, obs, row = (
        np.array(moves, dtype=np.int64),
        np.array(obs),
        np.array([j.row for j in jobs], dtype=np.int64),
    )
    verify(moves, obs, row, profile=args.profile)
    with (args.out / "cycles.npz").open("xb") as f:
        np.savez(f, moves=moves, obs=obs, row=row)
    print("verified gyro digest", digest(obs))


if __name__ == "__main__":
    main()

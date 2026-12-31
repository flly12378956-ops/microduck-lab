"""Freeze a new M26 baseline before comparing any new offline guards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time
from sim import stride_sealed as sealed, stride_stream as stream
from tools import relay_trial as relay, stream_trial as trial, stride_trial as protocol


def signature(jobs):
    return sha256(
        protocol.pack([stream.identity(j) for j in jobs]).encode("ascii")
    ).hexdigest()


def metadata(jobs, workers, clock):
    base = relay.manifest("m26", ["replica"], None, workers, clock, True)
    base.update(
        families=list(sealed.PANELS),
        source="offline_reserve_baseline",
        input_sha=signature(jobs),
        expected=len(jobs),
    )
    for name in ("tools/stride_reserve.py", "sim/stride_sealed.py"):
        base["sources"][name] = sha256((protocol.ROOT / name).read_bytes()).hexdigest()
    return base


def validated(folder):
    h, rows = relay.reader.read_log(folder)
    jobs = sealed.jobs()
    header = metadata(jobs, h["workers"], h["relay"])
    if relay.review.same_sources(header["sources"], h["sources"]):
        header["sources"] = h["sources"]
    relay.require(protocol.pack(header) == protocol.pack(h), "wrong baseline")
    return h, jobs, rows


def warmup(bank, augment):
    trial.engine.build()
    trial.learn(bank, augment, "m26")
    trial.assessor(bank, "m26")
    trial.local_prior(bank, augment, "m26")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--augment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clock", choices=("direct", "anchored"), required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=3)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("output must be new")
    jobs = sealed.jobs()
    header = metadata(jobs, a.workers, a.clock)
    print(header["input_sha"], flush=True)
    fn = partial(
        relay.process, policy="m26", bank=a.bank, augment=a.augment, kind=a.clock
    )
    t = time.monotonic()
    with protocol.Log(a.out, header) as log:
        warmup(a.bank, a.augment)
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
            for i, (job, row) in enumerate(
                zip(jobs, pool.map(fn, jobs), strict=True), 1
            ):
                check = relay.review.describe(job, "m26", row, relay_kind=a.clock)
                relay.reserve(check, row["metrics"], a.clock)
                log.append(row)
                if i == 1 or i % 50 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} {time.monotonic() - t:.1f} s", flush=True)
    validated(a.out)


if __name__ == "__main__":
    main()

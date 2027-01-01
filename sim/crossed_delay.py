"""Offline crossed timings. One physical draw and one packet trace per background.

Only the simulator sees the transport split. Reuse P0's publisher and its
two-slot commitment without letting a receive-side clock correct the link.
"""

from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256

import numpy as np

from sim import p0_panel as p

SEEDS = (370512017, 370512869)
KINDS = ("base", "host", "link", "mixed")


def background(seed, i, forward):
    # Separate RNG keys so adding a sensor draw cannot change mass or friction.
    body, imu = (np.random.default_rng([seed, i, key]) for key in (10, 20))
    shift = body.uniform(-0.55, 0.55, 3).round(6).tolist()
    if forward:
        shift[0] = round(float(body.uniform(0.4, 0.8)), 6)
    return dict(
        cluster=i,
        seed=seed + i,
        delta_g=round(
            float(body.uniform(32 if forward else -40, 60 if forward else 40)), 5
        ),
        trunk_shift_mm=shift,
        mu=round(float(body.uniform(0.74, 0.88)), 6),
        rho=round(float(imu.uniform(0.05, 0.40)), 5),
        bias=imu.uniform(-0.4, 0.4, 3).round(6).tolist(),
        ramp=imu.uniform(-0.08, 0.08, 3).round(6).tolist(),
    )


def make_case(source, index, name, block, cfg, drive, channel):
    run = p.cases.Run(source, index, cfg, drive)
    job = p.stream.Job(source, run, channel=channel, condition=name)
    return p.Case(source, index, name, block, job)


def panel():
    rows = []
    for b, seed in enumerate(SEEDS, 1):
        for i in range(4):
            j = (b - 1) * 4 + i
            cfg = background(seed, j, i == 3)
            cfg.update(
                terrain=("level", "pulse", "strip", "level")[i],
                noise_dps=(0.27, 0.32, 0.38, 0.51)[i],
            )
            drive = p.DriveMargin(0.95, 0.94, 3300, 5400) if i == 3 else p.DriveMargin()
            channel = p.stream.Channel(3, 1, 1)
            for delay in (4, 5, 6):
                for name in KINDS:
                    rows.append(
                        make_case(
                            "cross",
                            len(rows) + 1,
                            name,
                            b,
                            dict(cfg, delay_ms=delay),
                            drive,
                            channel,
                        )
                    )
    return rows


def noise(job):
    s = p.stream.signals(job)
    h = sha256(p.stream.protocol.pack(asdict(s.stats)).encode("ascii"))
    for z in (s.even, s.odd):
        h.update(np.asarray(z, dtype="<f8").tobytes())
    return h.hexdigest()


def split(case):
    """Assign each perturbation to exactly one side. No magnitude doubling."""
    cfg = case.job.run.case
    d = cfg["delay_ms"]
    if case.name not in KINDS or d not in (4, 5, 6) or case.source != "cross":
        raise ValueError("unknown crossed input")
    j = cfg["cluster"]
    width = 9 if (j % 2) == (j // 4) else 1
    rng = np.random.default_rng([cfg["seed"], 30])
    h = np.repeat(rng.integers(-1, 2, 1400, dtype=np.int64), width)[:1400]
    h[0] = 0
    if case.name == "base":
        h[:] = 0
    if case.name == "mixed":
        selector = (np.arange(1400) // width) % 2
        owner = h * selector
        if not owner.any() or not (h - owner).any():
            raise ValueError("not a mixed condition")
    elif case.name == "host":
        owner = h
    else:
        owner = np.zeros_like(h)
    return 2 + owner, np.zeros_like(h), (d - 2) + (h - owner)


def p99(times):
    """Nearest rank of the 1399 inter-packet intervals, in whole ms."""
    gaps = np.diff(times)
    if len(gaps) != 1399 or min(gaps) <= 0:
        raise ValueError("lost or reordered delivery")
    return int(np.sort(gaps)[(99 * len(gaps) + 99) // 100 - 1])


def clocks(case):
    if case.source == "cross":
        work, wake, link = split(case)
    else:
        work, wake, link = p.split(case)
    return _schedule(
        case.job.channel,
        tuple(work.tolist()),
        tuple(wake.tolist()),
        tuple(link.tolist()),
        noise(case.job),
    )


@lru_cache(maxsize=180)
def _schedule(channel, work, wake, link, signal_sha):
    cl = p._clocks(channel, work, wake, link)
    proof = dict(cl.proof, noise_sha=signal_sha)
    for key in ("direct", "host"):
        arrival = getattr(cl, key)
        tx = arrival - link
        if p._hash(tx) != proof[key + "_send_sha"]:
            raise ValueError("link was not applied exactly once")
        proof[key + "_send_p99_ms"] = p99(tx)
        proof[key + "_arrival_p99_ms"] = p99(arrival)
    return replace(cl, proof=proof)

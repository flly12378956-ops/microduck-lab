"""Synthetic arrival schedules and paired, reproducible, offline R2 trials.

The job object lives on the simulator side. Only a stationary estimate and
the samples released by the transport may cross the policy boundary.
"""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256

import numpy as np

from sim import stride_cases as cases
from tools import stride_trial as protocol

NEW_SEED = dict(fresh=78210451, wild=98401521, confirm=113240619, stress=142361811)
FAMILIES = cases.FAMILIES + ("bench", "rails", "timing", "frames", *NEW_SEED)


@dataclass(frozen=True)
class Channel:
    receive_ms: int = 0
    compute_ms: int = 0
    wobble: int = 0

    def __post_init__(self):
        if (
            not all(
                type(v) is int for v in (self.receive_ms, self.compute_ms, self.wobble)
            )
            or not 0 <= self.wobble <= 2
            or not self.wobble <= self.receive_ms <= 8 - self.wobble
            or not 0 <= self.compute_ms <= 2
        ):
            raise ValueError("invalid sensor scheduling range")

    def received(self, k):
        if type(k) is not int or not 0 <= k < 2800:
            raise ValueError("unknown sample")
        offset = (1, 0, 0, -1, 0, 1, -1)[(k // 3 + k % 2) % 7] * self.wobble
        return k * 5 + self.receive_ms + offset

    def ready(self, k):
        return self.received(k) + self.compute_ms


@dataclass(frozen=True)
class Job:
    family: str
    run: cases.Run
    variant: str = "r2"
    channel: Channel = Channel()
    jitter: int = 0
    condition: str = "base"


@dataclass(frozen=True)
class Stationary:
    bias: tuple
    sigma: float
    correlation: float
    lag_ticks: int


@dataclass(frozen=True)
class Signals:
    stats: Stationary
    even: np.ndarray
    odd: np.ndarray
    channel: Channel


def identity(job):
    return sha256(protocol.pack(asdict(job)).encode("ascii")).hexdigest()


def delivery(job):
    lag = job.run.case["delay_ms"]
    a = job.jitter
    if type(a) is not int or not 0 <= a <= min(4, lag, 100 - lag):
        raise ValueError("invalid transmit jitter")
    seq = np.arange(1400, dtype=np.int64)
    # Slowly changing delay plus occasional short bursts. No dependence on motion.
    offset = np.array([0, 1, -1, 0, 0, 1, 0, -1, -1, 0, 1])[(seq // 9 + seq // 37) % 11]
    return seq * 10 + lag + offset * a


def _draw(seed, noise, rho, n):
    trace = np.random.default_rng(seed).normal(0, noise, (n, 3))
    if rho:
        trace[1:] *= np.sqrt(1 - rho * rho)
        for i in range(1, n):
            trace[i] += rho * trace[i - 1]
    return trace


def stationary(samples, lag_ticks):
    x = np.asarray(samples, dtype=float)
    if (
        type(lag_ticks) is not int
        or lag_ticks not in (1, 2)
        or x.shape != (7000, 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("need 7000 finite static triples and a valid lag")
    b = x.mean(0)
    z = x - b
    v = float(np.mean(z * z))
    rho = float(np.mean(z[:-1] * z[1:]) / v) if v > 0 else 0.0
    return Stationary(
        tuple(map(float, b)),
        float(np.sqrt(np.mean(np.var(x, axis=0)))),
        float(np.clip(rho, -1.0, 1.0)),
        lag_ticks,
    )


@lru_cache(maxsize=24)
def _measure(seed, noise, rho, bias, drift, ramp, lag_ticks):
    if (
        not 0 <= rho < 1
        or not 0 <= noise <= 5
        or any(len(a) != 3 or not np.isfinite(a).all() for a in (bias, drift, ramp))
    ):
        raise ValueError("invalid signal source")
    main, cal, half = cases.seeds(seed)
    stats = stationary(_draw(cal, noise, rho, 7000) + bias, lag_ticks)

    def get(s, n):
        a = _draw(s, noise, rho, n) + bias + drift
        a += np.linspace(0, 1, n)[:, None] * ramp
        a.flags.writeable = False
        return a

    if lag_ticks == 2:
        # Historical tests interleaved two independent 100 Hz AR sequences.
        return stats, get(main, 1400), get(half, 1400)
    a = get(main, 2800)
    return stats, a[::2], a[1::2]


def signals(job):
    c = job.run.case
    arrays = _measure(
        c["seed"],
        c["noise_dps"],
        c.get("rho", 0),
        *(tuple(c.get(k, (0.0,) * 3)) for k in ("bias", "drift", "ramp")),
        2 if job.family in cases.FAMILIES else 1,
    )
    return Signals(*arrays, job.channel)


def _stream(family):
    wide = family in ("wild", "stress")
    seed = NEW_SEED[family]
    rng = np.random.default_rng(seed)
    g, offset = (60, 0.80) if wide else (48, 0.60)
    for group in range(30 if wide else 54):
        lag = group % 9
        fixed = dict(
            cluster=group,
            delay_ms=lag,
            delta_g=round(float(rng.uniform(-g, g)), 4),
            trunk_shift_mm=rng.uniform(-offset, offset, 3).round(5).tolist(),
            mu=round(float(rng.uniform(0.73, 0.89)), 6) if wide else 0.80,
        )
        span = 100 if wide else 70
        pulse = dict(
            pulse_mu=round(
                float(rng.uniform(*((0.555, 0.675) if wide else (0.58, 0.65)))), 6
            ),
            pulse_shift_ms=int(rng.integers(-span, span + 1)),
        )
        channel = Channel(
            int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2 if wide else 1
        )
        for rep in range(3):
            i = 3 * group + rep
            params = dict(
                fixed,
                seed=seed + 10000 + i,
                noise_dps=round(float(rng.uniform(0.22, 0.52 if wide else 0.42)), 5),
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                ramp=rng.uniform(-0.1, 0.1, 3).round(5).tolist(),
                rho=round(float(rng.uniform(0, 0.48 if wide else 0.30)), 5),
            )
            for j, t in enumerate(cases.SURFACES):
                row = dict(params, terrain=t, **(pulse if t == "pulse" else {}))
                yield Job(
                    family,
                    cases.Run(family, 3 * i + j + 1, row),
                    channel=channel,
                    jitter=min(lag, 2) if wide else 0,
                )


def _rails():
    for i, src in enumerate(list(cases.inputs("supply"))[::36]):
        for k, drive in enumerate(cases.margins()):
            for j, t in enumerate(cases.SURFACES):
                c = dict(src.case, cluster=i, seed=67740010 + i, terrain=t)
                yield Job(
                    "rails",
                    cases.Run("rails", 36 * i + 3 * k + j + 1, c, drive),
                    channel=Channel(4, 1, 1),
                    condition=f"scale-{k:02d}",
                )


def _sweep(family):
    yield "base", {}
    if family == "frames":
        for frame in ("r2_low", "r2_high", "legacy"):
            yield frame, dict(variant=frame)
    if family == "bench":
        for g in (-250, -150, -80, -50, -25, 25, 50, 80, 150, 250):
            yield f"mass{g:+}", dict(delta_g=g)
        for j, axis in enumerate("xyz"):
            for mm in (-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0):
                v = [0.0] * 3
                v[j] = mm
                yield f"{axis}{mm:+}", dict(trunk_shift_mm=v)
        for name, grid in dict(
            delay_ms=[0, 2, 6, 8, 10, 12, 15, 18],
            mu=[0.60, 0.65, 0.70, 0.73, 0.75, 0.78, 0.82, 0.85, 0.90, 0.95],
            noise_dps=[0.15, 0.22, 0.42, 0.50, 0.65, 0.80, 1.0],
            rho=[0, 0.3, 0.5, 0.7, 0.9],
        ).items():
            for v in grid:
                yield f"{name}={v}", {name: v}
        for d in (0.1, 0.2, 0.4, 0.8):
            yield f"ramp={d}", dict(ramp=[d, -d, d])
    if family == "timing":
        for r in (0, 2, 4, 6, 8):
            for m in (0, 1, 2):
                yield f"receive{r}_compute{m}", dict(channel=Channel(r, m))
        for a in (1, 2, 3, 4):
            yield f"send{a}", dict(jitter=a)
        for w in (1, 2):
            for a in (0, 2, 4):
                if w == 1 and a == 0:
                    continue
                yield f"rx{w}_send{a}", dict(channel=Channel(4, 1, w), jitter=a)


def select(family):
    if family in cases.FAMILIES:
        for r in cases.inputs(family):
            yield Job(family, r)
    elif family in NEW_SEED:
        yield from _stream(family)
    elif family == "rails":
        yield from _rails()
    elif family in ("frames", "bench", "timing"):
        for i, (condition, delta) in enumerate(_sweep(family)):
            for j, t in enumerate(cases.SURFACES):
                row = dict(
                    terrain=t,
                    seed=69120101,
                    delay_ms=4,
                    delta_g=0.0,
                    trunk_shift_mm=[0.0] * 3,
                    mu=0.8,
                    noise_dps=0.30,
                    rho=0.18,
                    bias=[0.2, 0.18, -0.35],
                    ramp=[0.0] * 3,
                )
                job = Job(
                    family,
                    cases.Run(family, 3 * i + j + 1, row),
                    channel=Channel(4, 1, 1),
                    condition=condition,
                )
                row.update({k: v for k, v in delta.items() if k in row})
                yield replace(job, **{k: v for k, v in delta.items() if k not in row})
    else:
        raise ValueError("unknown family")

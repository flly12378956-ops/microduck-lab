"""Frozen 96-row P0 development panel. All sources and link delays are synthetic.

Only the published channel and existing noisy gyro queue reach the M34 policy.
Delay decomposition is a simulator hypothesis, not a signal to the scheduler.
"""

from dataclasses import dataclass, asdict
from functools import lru_cache
from hashlib import sha256
import numpy as np

from timing.p0_clock import Sample, MS
from timing.p0_replay import replay
from sim import stride_stream as stream, stride_relay as relay, stride_cases as cases
from sim.drive_margin import DriveMargin
from tools import r2_causality as prior

SEEDS = (360120071, 360120953)
VARIANTS = (
    "base",
    "host",
    "link",
    "pulse",
    "strip",
    "slow",
    "noisy",
    "weak",
    "mixed",
    "wake",
    "mixed_strip",
    "combined",
)
HISTORY = (
    ("clock-a", (25, 27, 29)),
    ("clock-b", (37, 39, 41)),
    ("fresh", tuple(range(529, 541))),
    ("edge", (94, 95, 96)),
    ("priority", (44,)),
    ("timing", (50, 51)),
)
SLOTS = np.arange(1400, dtype=np.int64) * 10
SLOTS.flags.writeable = False


@dataclass(frozen=True)
class Case:
    source: str
    row: int
    name: str
    block: int
    job: stream.Job


def panel():
    out = []
    for label, ids in HISTORY:
        if label in prior.SUITES:
            jobs = prior.sample(label)
        elif label == "timing":
            jobs = list(stream.select(label))
        else:
            jobs = prior.t.panel(label)
        out.extend(Case(label, i, "archive", 0, jobs[i - 1]) for i in ids)
    for b, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        for i in range(3):
            cluster = (b - 1) * 3 + i
            shift = rng.uniform(-0.55, 0.55, 3).round(5).tolist()
            mass = round(float(rng.uniform(-40, 40)), 4)
            if i == 2:
                shift[0] = round(float(rng.uniform(0.40, 0.80)), 5)
                mass = round(float(rng.uniform(32, 60)), 4)
            fixed = dict(
                seed=seed + 30 + i,
                cluster=cluster,
                delay_ms=4 + i,
                delta_g=mass,
                trunk_shift_mm=shift,
                mu=round(float(rng.uniform(0.74, 0.88)), 5),
                bias=rng.uniform(-0.4, 0.4, 3).round(6).tolist(),
                rho=0.20,
                ramp=rng.uniform(-0.08, 0.08, 3).round(6).tolist(),
            )
            for name in VARIANTS:
                terrain = (
                    "pulse"
                    if name == "pulse"
                    else (
                        "strip"
                        if name in ("strip", "mixed_strip", "combined")
                        else "level"
                    )
                )
                channel = (
                    stream.Channel(6, 2, 2)
                    if name in ("slow", "combined")
                    else stream.Channel(3, 1, 1)
                )
                drive = (
                    DriveMargin(0.95, 0.94, 3300, 5400)
                    if name in ("weak", "combined")
                    else DriveMargin()
                )
                cfg = dict(
                    fixed,
                    terrain=terrain,
                    noise_dps=0.51 if name in ("noisy", "combined") else 0.30,
                )
                run = cases.Run("p0", len(out) + 1, cfg, drive)
                out.append(
                    Case(
                        "p0",
                        run.row,
                        name,
                        b,
                        stream.Job("p0", run, channel=channel, condition=name),
                    )
                )
    return out


@dataclass(frozen=True)
class Published:
    times: tuple

    def ready(self, i):
        if type(i) is not int or not 0 <= i < len(self.times):
            raise ValueError("bad source index")
        return self.times[i]


@dataclass(frozen=True)
class Clocks:
    direct: np.ndarray
    host: np.ndarray
    anchored: np.ndarray
    channel: Published
    proof: dict
    ready_ms: np.ndarray


def _noise(seed, kind):
    rng = np.random.default_rng(np.random.SeedSequence([seed, kind]))
    size = 9 if kind == 1 else 1
    values = np.repeat(rng.integers(-1, 2, 1400), size)[:1400]
    values[0] = 0
    return values


def split(case):
    """Generate independent virtual clocks. Only the plant sees 'link'."""
    job = case.job
    n = case.name
    zero = np.zeros(1400, dtype=np.int64)
    if case.block == 0:
        # Unknown ownership of historic jitter. Assign *all* to the link.
        return zero, zero, stream.delivery(job) - SLOTS
    if n not in VARIANTS:
        raise ValueError("unknown case")
    cfg = job.run.case
    h = _noise(cfg["seed"], 1 if cfg["cluster"] % 3 == 0 else 2)
    host = zero + 2 if n in ("base", "link") else 2 + h
    link = zero + cfg["delay_ms"] - 2
    if n == "link":
        link += h
    if n in ("mixed", "mixed_strip", "combined", "wake"):
        link += _noise(cfg["seed"], 3)
    wake = (
        (_noise(cfg["seed"], 4) == 1).astype(np.int64)
        if n in ("wake", "combined")
        else zero
    )
    return host, wake, link


def _source(ch, i):
    # Metadata only. Actual noisy values pass separately through dispatch.Queue.
    read = ch.received(i) * MS
    pub = ch.ready(i) * MS
    return Sample(i, 5 * i * MS, read, (read + pub) // 2, pub, (0.0, 0.0, 0.0))


def events(case):
    work, wake, link = split(case)
    packets = [_source(case.job.channel, i) for i in range(2800)]
    beats = list(replay(packets, (work * MS).tolist(), (wake * MS).tolist()))
    return packets, beats, link


def detail(case):
    packets, beats, link = events(case)
    return dict(
        samples=[{k: v for k, v in asdict(x).items() if k != "gyro"} for x in packets],
        host_beats=[asdict(x) for x in beats],
        simulated_link_ms=link.tolist(),
        hardware_output=False,
    )


def _hash(seq):
    return sha256(np.asarray(seq, dtype="<i8").tobytes()).hexdigest()


def clocks(case):
    work, wake, link = split(case)
    # Cache key contains only timings. Neither the policy nor Host sees the case.
    return _clocks(
        case.job.channel,
        tuple(work.tolist()),
        tuple(wake.tolist()),
        tuple(link.tolist()),
    )


@lru_cache(maxsize=88)
def _clocks(channel, work, wake, link):
    packets = [_source(channel, i) for i in range(2800)]
    beats = list(replay(packets, [v * MS for v in work], [v * MS for v in wake]))
    tx_a = np.array([v.direct_send // MS for v in beats], dtype=np.int64)
    tx_b = np.array([v.host_send // MS for v in beats], dtype=np.int64)
    a, b = tx_a + link, tx_b + link
    if min(link) < 0:
        raise ValueError("negative downstream time")
    # Check the original transport window and retain the existing ideal comparison.
    c, _ = relay.timeline(a, "anchored")
    relay.timeline(b, "direct")
    prepared = np.array(work, dtype=np.int64)
    for v in (a, b, c, prepared):
        v.flags.writeable = False
    ready = Published(tuple(x.published // MS for x in packets))
    if any(v.prepared_by != (v.slot - 2 if v.slot >= 2 else None) for v in beats):
        raise ValueError("uncommitted host slot")
    proof = dict(
        publication_sha=_hash(
            [(p.seq, p.capture, p.read_done, p.decoded, p.published) for p in packets]
        ),
        plans_sha=_hash(
            [
                (
                    v.plan_start,
                    v.plan_end,
                    v.queued,
                    v.chosen_sample if v.chosen_sample is not None else -1,
                    v.samples,
                )
                for v in beats
            ]
        ),
        direct_send_sha=_hash(tx_a),
        host_send_sha=_hash(tx_b),
        link_sha=_hash(link),
        host_moves=int(np.count_nonzero(a != b)),
        last_visible=beats[-1].chosen_sample,
        consumed_at_decisions=sum(v.samples for v in beats),
        queue_peak=beats[-1].queue_peak,
        initial_phase_ms=int(tx_b[0]),
        max_age_ms=max(
            v.slot * 10 - v.chosen_sample * 5
            for v in beats
            if v.chosen_sample is not None
        ),
        max_late_ms=max((v.host_send - v.host_due) // MS for v in beats),
        feedback_observed=False,
    )
    for kind, t in (("direct", a), ("host", b), ("anchored", c)):
        proof[kind + "_arrival_sha"] = _hash(t)
        proof[kind + "_period_err_ms"] = int(abs(np.diff(t) - 10).max())
    return Clocks(a, b, c, ready, proof, prepared)

"""Offline fixed integer target edits with immediate packet delivery."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import itertools
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import plant, stride_plans as plans, stride_routes as routes
from tools import stride_jitter as clock
from tools import stride_review, stride_trial as protocol
from tools.stride_review import require

SEEDS = tuple(range(170431001, 170431021))
PROFILES = ("s43", "m17b", "host")
SETS = ("controls", "development", "validation")
DIGEST = {
    "s43": clock.FIXED,
    "m17b": {
        12: "61d72681daea363d68c017643168b0b7ace1f1018d046e14ee042ccc00de2ff6",
        6: "d1b2dce9ba8e38041cd1c3c35ecaeffffa0cafc6e215ec1cc3a2422d17854fb7",
    },
    "host": {
        12: "5e33f25258ebc9cf6b7bac61d3be8c2170fe7f7d939d54a8ad16c13c1b425ccd",
        6: "559ca8ba1b1b13d3f75a4805364062cce6cdc647407325c9e3b961457890b25d",
    },
}


@lru_cache(maxsize=12, typed=True)
def table(profile, n, quantized=False):
    """Fixed tables only, using simulated axis order and zero-based 10 ms slots."""
    if (
        profile not in PROFILES
        or type(n) is not int
        or n not in (6, 12)
        or type(quantized) is not bool
    ):
        raise ValueError("unknown simulation table")
    w = routes.plan("m17b" if profile == "m17b" else "s43", n).copy()
    tick = plant.TICK
    if profile == "host":
        w[400:402, 6] += tick
        w[519:522, 3] -= tick
        w[552:564, 6] -= np.array([1, 2] + [3] * 8 + [2, 1]) * tick
        w[554:564, 8] -= np.array([1] + [2] * 8 + [1]) * tick
        w[574:584, 7] -= tick
        w[608:616, 1] -= np.array([1] + [2] * 6 + [1]) * tick
        if n == 6:
            w[710:715, 9] += tick
    require(plans.digest(w) == DIGEST[profile][n], "unexpected reference")
    # The first two samples are the model key pose. Leave them untouched.
    q = np.rint(w[2:] / tick)
    require(np.max(abs(w[2:] / tick - q)) < 1e-10, "off-grid target")
    if quantized:
        w[2:] = q * tick
    return plans.check(w)


def cases(group):
    if group == "controls":
        return [("zero", 0, 0), ("standard", 1, 0), ("standard", 2, 0)]
    if group == "development":
        return list(itertools.product(clock.KINDS, (1, 2), clock.SEEDS))
    if group != "validation":
        raise ValueError("unknown experiment")
    return [
        (k, a, s)
        for k in clock.KINDS
        for a in (1, 2)
        for s in (SEEDS if k == "random" else SEEDS[:4])
    ]


@lru_cache(maxsize=132, typed=True)
def times(kind, amp, seed):
    """The simulation environment, not the player, owns arrival times."""
    if type(amp) is not int or type(seed) is not int:
        raise ValueError("expected integer generator parameters")
    if seed not in SEEDS:
        return clock.arrivals(kind, amp, seed)
    require((kind, amp, seed) in cases("validation"), "unknown input")
    child = np.random.SeedSequence([seed, 101 + clock.KINDS.index(kind)])
    rng = np.random.Generator(np.random.PCG64(child))
    if kind == "slow":
        q = (np.arange(1400) + int(rng.integers(0, 200))) % 200
        delta = np.rint(amp * (np.minimum(q, 200 - q) / 50 - 1)).astype(np.int64)
    elif kind == "burst":
        delta = np.zeros(1400, dtype=np.int64)
        for block in range(14):
            t = 100 * block + int(rng.integers(2, 93))
            delta[t : t + 3] = amp
            delta[t + 3 : t + 6] = -amp
    else:
        delta = (rng.random(1400) * (2 * amp + 1)).astype(np.int64) - amp
    stamps = clock.TICKS + 4 + delta
    stamps.flags.writeable = False
    return stamps


class Player(clock.Prescribed):
    """A predetermined request and sample index are the only command inputs."""

    def __init__(self, profile, n, quantized=False):
        super().__init__(12)
        self.walk = table(profile, 12, quantized)
        self.request = n
        self.alternate = table(profile, n, quantized)
        self.fork = plans.first(self.alternate, self.walk)
        expect = (6300 if quantized else 6260, 6300) if n == 6 else (None, None)
        require(self.fork == expect, "unexpected branch timing")

    def decide(self, k):
        if self.request == 6 and k == 540:
            self.walk = self.alternate
            self.sw = (5400, *self.fork)
        return super().decide(k)


def evaluate(item, metrics, quantized=False):
    profile, requested, c, terrain = item
    sw = metrics["switch"]
    n = sw["planned_steps"]
    count = metrics["samples"]
    expected = table(profile, requested, quantized)[:count]
    normal = table(profile, 12, quantized)
    first, sent = plans.first(expected, normal)
    trigger = 5400 if requested == 6 and count > 540 else None
    require(
        1 <= count <= 1400
        and sw["issued"] == count
        and sw["trigger_ms"] == trigger
        and sw["switched"] == (trigger is not None)
        and n == (6 if trigger is not None else 12)
        and 0 <= sw["consumed_samples"] <= sw["generated_samples"] <= 2800
        and 0 <= sw["max_sample_age_ms"] <= 10
        and 1 <= sw["queue_depth"] <= 3
        and (
            metrics["stop_s"] is not None
            or (count == 1400 and sw["consumed_samples"] == 2800)
        )
        and sw["protected"] is metrics["hardware_output"] is False,
        "unexpected controller or sensor evidence",
    )
    stop = metrics["stop_s"]
    limit = stop * 1000 if stop is not None else count * 10
    timing, raw, applied = clock.evaluator.timing(
        sw, first, sent, times(*c), limit, None
    )
    physical = sorted(
        set(
            clock.score.reasons(metrics, n)
            + routes.exact_errors(
                metrics["landing_exact_mm"], metrics["slip_exact_mm"], n
            )
        )
    )
    require(
        metrics["duration_reasons"] == clock.score.reasons(metrics, n)
        and metrics["steps_mm"] == [round(d, 5) for d in metrics["landing_exact_mm"]],
        "inconsistent physical measurements",
    )
    return dict(
        item=[profile, requested, list(c), terrain],
        delivery_sha=clock.digest(times(*c)),
        commands_sha=plans.digest(expected),
        first_float_goal_ms=first,
        first_changed_goal_ms=sent,
        first_float_applied_ms=raw,
        first_applied_ms=applied,
        physical=physical,
        timing=timing,
        errors=sorted(set(physical + timing)),
        metrics=metrics,
        hardware_output=False,
        authorizes_motion=False,
    )


def simulate(item, quantized=False):
    profile, n, c, terrain = item
    job = clock.jobs()[49 + clock.TERRAINS.index(terrain)]
    signals = clock.stream.signals(job)
    queue = clock.dispatch.Queue(Player(profile, n, quantized), signals.channel)
    trial = clock.engine.rollout(
        job.run, queue, signals.even, signals.odd, job.variant, arrivals=times(*c)
    )
    if trial.sim.stop_time is None:
        queue.finish()
    state = queue.status()
    metrics = clock.score.motion(trial, state["planned_steps"])
    metrics.update(
        switch=state,
        landing_exact_mm=trial.audit["landing_exact_mm"],
        slip_exact_mm=trial.audit["slip_exact_mm"],
    )
    row = evaluate(item, metrics, quantized)
    require(
        row["commands_sha"] == plans.digest(trial.sim.controls), "unexpected targets"
    )
    return row


def inputs(group):
    return list(itertools.product(PROFILES, (12, 6), cases(group), clock.TERRAINS))


def manifest(group, quantized):
    items = inputs(group)
    body = clock.manifest([], {})
    body["sources"]["sim/stride_margin.py"] = sha256(
        (protocol.ROOT / "sim/stride_margin.py").read_bytes()
    ).hexdigest()
    body.pop("matrix")
    body.pop("matrix_sha")
    body["sources"]["tools/stride_host.py"] = sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    body.update(
        expected=len(items),
        group=group,
        quantized=quantized,
        item_sha=clock.key(items),
        trajectories={
            p: {str(n): plans.digest(table(p, n, quantized)) for n in (6, 12)}
            for p in PROFILES
        },
        input_sha=clock.key([(*c, clock.digest(times(*c))) for c in cases(group)]),
    )
    return body


def summarize(rows):
    paired = {}
    details = []
    lookup = {}
    for row in rows:
        profile, n, (kind, amp, seed), terrain = row["item"]
        key = (n, kind, amp, seed, terrain)
        require(profile not in lookup.setdefault(key, {}), "duplicate record")
        lookup[key][profile] = bool(row["errors"])
        if row["errors"]:
            stamp = (
                clock.twist_time(row["metrics"]) if "twist" in row["errors"] else None
            )
            details.append([row["item"], row["errors"], stamp])
    for (n, kind, amp, seed, terrain), flags in lookup.items():
        require(set(flags) == set(PROFILES), "missing reference")
        counts = paired.setdefault(f"{n} steps, {kind}, +/-{amp} ms", Counter())
        counts["pairs"] += 1
        for profile in PROFILES:
            counts[profile] += int(flags[profile])
        counts["recovered"] += int(flags["s43"] and not flags["host"])
        counts["lost"] += int(not flags["s43"] and flags["host"])
    return dict(
        errors_per_profile=paired,
        failures=details,
        hardware_output=False,
        authorizes_motion=False,
    )


def review(folder):
    header, rows = stride_review.read_log(folder)
    group, quantized = header["group"], header["quantized"]
    require(
        type(quantized) is bool
        and protocol.pack(header) == protocol.pack(manifest(group, quantized)),
        "different recipe or source",
    )
    for item, row in zip(inputs(group), rows, strict=True):
        expected = evaluate(item, row["metrics"], quantized)
        require(protocol.pack(row) == protocol.pack(expected), "inconsistent verdict")
    return summarize(rows)


def main():
    from functools import partial

    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--review", type=Path)
    p.add_argument("--group", choices=SETS)
    p.add_argument("--workers", choices=(1, 2, 3), type=int)
    p.add_argument("--quantized", action="store_true")
    args = p.parse_args()
    if args.review:
        if args.workers or args.group or args.quantized:
            p.error("review only accepts the saved directory")
        print(protocol.pack(review(args.review)))
        return
    if args.out.exists():
        p.error("choose a new output folder")
    group = args.group or "validation"
    clock.engine.build()
    with (
        protocol.Log(args.out, manifest(group, args.quantized)) as log,
        ProcessPoolExecutor(
            max_workers=args.workers or 1, mp_context=mp.get_context("fork")
        ) as pool,
    ):
        run = partial(simulate, quantized=args.quantized)
        for k, row in enumerate(pool.map(run, inputs(group)), 1):
            log.append(row)
            if k % 100 == 0:
                print(k, log.manifest["expected"], flush=True)
    print(protocol.pack(review(args.out)))


if __name__ == "__main__":
    main()

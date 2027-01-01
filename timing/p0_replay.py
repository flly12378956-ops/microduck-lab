"""Synthetic P0 clocks in ns. No devices, wall-clock sleeps or link timing input."""

from dataclasses import dataclass
from itertools import pairwise
import json
from random import Random
from timing.p0_clock import Latched, MS, TICK, Pipeline, Sample


@dataclass(frozen=True)
class Beat:
    slot: int
    plan_start: int
    plan_end: int
    queued: int
    direct_send: int
    host_due: int
    host_send: int
    prepared_by: int | None
    chosen_sample: int | None
    published: int | None
    samples: int
    queue_peak: int
    reply_received: None = None
    position_feedback: None = None


def replay(packets, work, wake):
    """Drive two schedulers with identical observed planner and dispatch costs.

    work is simulated time to queue, from a slot's sampling boundary.
    The last quarter represents enqueuing cost. Link timing is not an input.
    Remaining observations at the horizon are checked but issue no slot.
    """
    if not work or len(work) != len(wake):
        raise Latched("slot_count")
    inp = iter(packets)
    packet = next(inp, None)
    session = Pipeline(0)
    for i, (cost, lag) in enumerate(zip(work, wake, strict=True)):
        at = i * TICK
        while packet is not None:
            if type(packet) is not Sample or type(packet.published) is not int:
                raise Latched("bad publish clock")
            if packet.published > at:
                break
            session.put(packet)
            packet = next(inp, None)
        batch = session.plan(i, at)
        if (
            type(cost) is not int
            or type(lag) is not int
            or min(cost, lag) < 0
            or cost + lag >= TICK
        ):
            raise Latched("expired_direct_slot")
        end = at + cost * 3 // 4
        queued = at + cost
        tx = session.cycle(i, end, queued, lag)
        yield Beat(
            i,
            at,
            end,
            queued,
            queued + lag,
            tx.due,
            tx.sent,
            tx.prepared_by,
            batch[-1].seq if batch else None,
            batch[-1].published if batch else None,
            len(batch),
            session.visibility.peak,
        )
    while packet is not None:
        session.put(packet)
        packet = next(inp, None)
    if session.visibility.source != 2 * len(work) or next(inp, None) is not None:
        raise Latched("source_count")


def stats(data):
    a = sorted(data)
    if not a:
        raise ValueError("empty distribution")
    return {
        **{"p" + str(p): a[(p * len(a) - 1) // 100] for p in (50, 95, 99)},
        "max": a[-1],
    }


def virtual(seed, load):
    """60 s of synthetic processing delays, never Jetson or inference timings."""
    rng = Random(seed)
    packets = []
    for i in range(12000):
        t = i * 5 * MS
        read = t + rng.randint(200_000, 800_000)
        decoded = read + rng.randint(100_000, 400_000)
        publish = decoded + rng.randint(200_000, 3 * MS if load else 500_000)
        packets.append(Sample(i, t, read, decoded, publish, (0.0, 0.0, 0.0)))
    cost = [2 * MS] + [
        rng.randint(900_000, 3 * MS if load else 1_400_000) for _ in range(5999)
    ]
    lag = [rng.randint(0, 700_000 if load else 100_000) for _ in cost]
    beats = list(replay(packets, cost, lag))
    a = [x.direct_send for x in beats]
    b = [x.host_send for x in beats]
    return dict(
        seed=seed,
        source="virtual_load" if load else "virtual_idle",
        slots=len(beats),
        frames=len(packets),
        queue_peak=beats[-1].queue_peak,
        hardware_output=False,
        real_measurements=False,
        authorizes_motion=False,
        missed=sum(x.host_send >= x.plan_start + TICK for x in beats),
        expired=sum(x.published - x.capture > TICK for x in packets),
        publish_delay_ns=stats(p.published - p.capture for p in packets),
        direct_period_ns=stats(y - x for x, y in pairwise(a)),
        host_period_ns=stats(y - x for x, y in pairwise(b)),
        plan_queue_ns=stats(cost),
        dispatch_late_ns=stats(lag),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            [
                virtual(seed, load)
                for seed in (36101, 36102, 36103)
                for load in (False, True)
            ],
            indent=2,
            allow_nan=False,
        )
    )

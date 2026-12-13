"""Unprivileged, read-only clock probe. Does not access robot or any external device."""

import argparse
import json
import math
import time
from jetson_queue import PERIOD


def summary(late, slots):
    if not late:
        raise ValueError("empty sample")
    ordered = sorted(late)

    def at(q):
        return round(ordered[math.ceil(len(late) * q) - 1] / 1e3, 3)

    return dict(
        planned_slots=slots,
        wakeups=len(ordered),
        skipped_slots=slots - len(ordered),
        period_us=PERIOD,
        lateness_us=dict(p50=at(0.50), p95=at(0.95), p99=at(0.99), maximum=at(1.0)),
        over_500us=sum(x > 500_000 for x in late),
        at_or_over_1us=sum(x >= 1_000 for x in late),
    )


def probe(slots):
    if not 10 <= slots <= 100000:
        raise ValueError("choose between 10 and 100000 slots")
    ns = PERIOD * 1000
    start = time.monotonic_ns() + ns
    index, late = 0, []
    while index < slots:
        due = start + index * ns
        now = time.monotonic_ns()
        while now < due:
            time.sleep((due - now) / 1e9)
            now = time.monotonic_ns()
        late.append(now - due)
        # Never loop rapidly to catch up after a delay longer than a full period.
        index += 1 + (now - due) // ns
    return summary(late, slots)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=3000)
    args = p.parse_args()
    print(json.dumps(probe(args.slots), indent=2))

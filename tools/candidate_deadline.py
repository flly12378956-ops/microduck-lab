"""Single-process counterexamples for the anonymous candidate exercise. Offline only."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from sim import candidate_scene as scene, candidate_stride as stride
from sim import stride_interrupt as cuts, stride_plans as plans, stride_stops as stops
from tools import candidate_replay as replay
from vision.tag_watch import PREVIEW

FORK = 1069
RECEIPTS_MS = (10650, 10660, 10670)
LATER_MS = (10680, 10690, 10700)
FOCUS = ("early_box", "late_box", "closing")


@lru_cache(maxsize=1)
def extra():
    """Apply the M23 timing formula to the original M20 full table."""
    a, b, *shape = stops.PARAMS[542]
    shift = FORK - 542 - 3
    y = stops.recenter(cuts.full(), FORK, (a + shift, b + shift, *shape))
    if plans.first(y, cuts.full()) != (10690, 10690):
        raise ValueError("wrong return prefix")
    return plans.check(y)


@lru_cache(maxsize=1)
def latest():
    """Only for a receipt too late to take the 1069 branch."""
    params = (
        1071,
        1065,
        60,
        1,
        8,
        (4, -5, 1, 0, 0, -2, 0, 0, 4, -5),
        (0, 0, -1, 0, 0, 0, 0, 0, 0, 0),
    )
    y = stops.recenter(cuts.full(), 1072, params)
    if plans.first(y, cuts.full()) != (10720, 10720):
        raise ValueError("wrong final return prefix")
    return plans.check(y)


@contextmanager
def single_process_trial(*, extended=False):
    """Scope the same choice to the fixed evaluator and the visual-stop controller.

    Both call cuts.choice dynamically. Never enter this context concurrently.
    No changes to automatic gyro alarms or to an already available response.
    """
    original = cuts.choice
    additional = RECEIPTS_MS + (LATER_MS if extended else ())

    def choose(sample, *, rear=False):
        n, table = original(sample, rear=rear)
        if not rear and 10 * sample in additional:
            if n != 12 or table is not None:
                raise ValueError("cannot displace an existing return")
            return 11, extra() if 10 * sample in RECEIPTS_MS else latest()
        return n, table

    with patch.object(cuts, "choice", choose):
        yield


def focus(suite):
    for i, j, src in replay.matrix(suite):
        if src.name in FOCUS:
            yield i, j, src


def ceiling(target, origin):
    """Best possible final optical Z even allowing any rotation at the given origin."""
    return float(1000 * (np.linalg.norm(target - origin) - scene.OFFSET[0]))


def preview(f, src):
    e = f.base.evaluation
    delivered = scene.delivered(
        src, e.model.key_qpos[0], e.sim.qpos, e.readings(), f.sig.channel
    )
    h = sha256()
    for now, batch in islice(delivered, PREVIEW // 10 + 1):
        stride.record_packets(h, now, batch)
    return h.hexdigest()


def closing_bounds(f, src):
    """Post hoc only. A time-zero hold is an intentionally optimistic counterfactual."""
    if preview(f, src) != preview(f, replace(src, name="follow")):
        raise ValueError("unmatched preview")
    target = np.array([*src.path(14000), 0.335])
    values = {}
    for slot in (0, 51):
        n, table = cuts.choice(slot)
        if n != 0 or table is None:
            raise ValueError("missing non-reversing hold")
        flight = f._flight(table, n)
        q = flight.dense
        z = stride._depth(src, q, np.arange(len(q)) * 0.5)
        upper = ceiling(target, q[-1, :3])
        if upper + 1e-8 < z[-1] * 1000:
            raise ValueError("invalid geometric bound")
        crossed = np.flatnonzero(z < 0.450)
        values[str(flight.summary["first_integer_ms"])] = dict(
            first_below_ms=float(0.5 * crossed[0]) if len(crossed) else None,
            final_mm=float(1000 * z[-1]),
            any_rotation_upper_mm=upper,
            min_origin_change_mm=max(0.0, 450 - upper),
            errors=flight.summary["errors"],
            table_sha=flight.summary["table_sha"],
        )
    return values


def replay_case(flights, src, j):
    rows = stride.replay(flights, src, replay.exercise(src.name))
    for row in rows:
        row.update(scene=asdict(src), repeat=j, failures=replay.assess(src, row))
    return rows


def changed(base, src, j, old, *, extended):
    alt = copy(base)
    # Keep immutable trajectories by table hash. An old closed-loop result at
    # the same receipt tick could mask a different decision. Never reuse it.
    additional = RECEIPTS_MS + (LATER_MS if extended else ())
    alt.checked = {k: v for k, v in base.checked.items() if k not in additional}
    with single_process_trial(extended=extended):
        new = replay_case(alt, src, j)
    for a, b in zip(old, new, strict=True):
        if a["sense"] != b["sense"] or a["method"] != b["method"]:
            raise ValueError("different incoming measurements or alerts")
        if a["sense"]["request_ms"] not in additional and a != b:
            raise ValueError("unrelated result changed")
    return new


def excludes(request, lower):
    """Diagnostic only. No moving observer consults this optimistic exclusion."""
    return request == "follow_person" and lower is not None and lower <= 1.080


def preview_cost(base, src, suite, j):
    e = base.base.evaluation
    delivery = scene.delivered(
        src, e.model.key_qpos[0], e.sim.qpos[:1], e.readings()[:2], base.sig.channel
    )
    request = replay.exercise(src.name)
    _, watcher, _ = stride.observe(request, delivery, base.sig.stats.bias)[-1]
    lower = watcher.initial_floor if watcher.started else None
    return dict(
        suite=suite,
        repeat=j,
        surface=base.job.run.case["terrain"],
        name=src.name,
        request=request,
        started=watcher.started,
        lower_mm=None if lower is None else 1000 * lower,
        veto=excludes(request, lower),
    )


def timing_probe(base):
    """Additional dynamical checks at alert boundaries, outside task counts."""
    alt = copy(base)
    alt.checked = {}
    with single_process_trial(extended=True):
        checked = {}
        for t in (10640, *RECEIPTS_MS, *LATER_MS, 10710):
            motion, ctl = alt.after(t)
            checked[str(t)] = dict(motion=motion.summary, controller=ctl)
    return checked


def run(bank, augment):
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    data, probes, previews = [], [], []
    for surface in range(3):
        f = stride.Flights(surface, bank, augment)
        probes.append(timing_probe(f))
        for suite in ("development", "audit"):
            for i, j, src in replay.matrix(suite):
                if i == surface:
                    previews.append(preview_cost(f, src, suite, j))
            for i, j, src in focus(suite):
                if i != surface:
                    continue
                old = replay_case(f, src, j)
                a = changed(f, src, j, old, extended=False)
                b = changed(f, src, j, old, extended=True)
                for early, later in zip(a, b, strict=True):
                    if early["sense"]["request_ms"] not in LATER_MS and early != later:
                        raise ValueError("a later option displaced an earlier return")
                row = dict(suite=suite, original=old, through1067=a, through1070=b)
                if src.name == "closing":
                    row["bounds"] = closing_bounds(f, src)
                data.append(row)
    return data, probes, previews


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path)
    p.add_argument("--augment", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (a.bank is None) != (a.augment is None):
        p.error("supply both calibration paths together")
    a.out.mkdir(parents=True, exist_ok=False)
    pairs, probes, previews = run(a.bank, a.augment)
    for name, rows in (("paired", pairs), ("clock", probes), ("preview", previews)):
        payload = "".join(replay.pack(r) + "\n" for r in rows).encode("utf8")
        (a.out / (name + ".jsonl")).write_bytes(payload)
        print(name, len(rows), sha256(payload).hexdigest())
    for suite in ("development", "audit"):
        print(
            suite,
            "additional preview exclusions",
            sum(r["veto"] for r in previews if r["suite"] == suite),
        )
        for variant in ("original", "through1067", "through1070"):
            g = [r for p in pairs if p["suite"] == suite for r in p[variant]]
            for method in replay.METHODS:
                group = [r for r in g if r["method"] == method]
                solved = Counter(r["scene"]["name"] for r in group if not r["failures"])
                print(suite, variant, method, len(group), replay.pack(dict(solved)))


if __name__ == "__main__":
    main()

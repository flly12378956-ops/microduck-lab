"""Test a one-way extra decision before the fourth step, offline only.

Only simulated command histories are produced, never real servo writes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import sys
import json

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import gait_shape as g, landing_check as model, step_review as review

DECISION = 540
LIMIT = 0.40
NEW_SEED = 7319258


class LastWindow:
    """Use the past 80 readings on one additional tick. Do not cancel any alarm."""

    def __init__(self, inner):
        self.inner = inner
        self.extra = False
        self.value = None
        self.due = False

    def tick(self, sample, gyro, nominal):
        # Check the monitor state before the current sample, not after updating it.
        if sample == DECISION:
            prior = self.inner.status()
            self.due = (
                prior["baseline_first_ms"] is not None
                and prior["baseline_first_ms"] < 10 * sample
                and prior["trigger_ms"] is None
                and prior["planned_steps"] == 4
            )
            if self.due:
                ref = self.inner.inner
                self.value = g.gv.unexplained(ref.history, ref.noise)
        ordinary = self.inner.tick(sample, gyro, nominal)
        if sample == DECISION and self.due and self.value > LIMIT:
            # If the existing rule requested a stop this tick it takes precedence.
            self.extra = self.inner.status()["trigger_ms"] is None
        if self.extra:
            return self.inner.plans[g.EXTRA_FORK][sample].copy()
        return ordinary

    def status(self):
        s = self.inner.status()
        if self.extra:
            s.update(
                trigger_ms=DECISION * 10,
                planned_steps=3,
                switched=True,
                too_late=False,
                late_recovery=True,
                missed_earlier_window=True,
                fork_ms=10 * g.EXTRA_FORK,
            )
        return s


def independent():
    """Cross all nine delays with all nine pulse settings exactly once."""
    rng = np.random.default_rng(NEW_SEED)
    for delay in range(9):
        pairs = rng.permutation(9)
        for rank, variant in enumerate(pairs):
            k = 9 * delay + rank
            mass = round(float(rng.uniform(-38, 38)), 3)
            offset = rng.uniform(-0.60, 0.60, 3).round(5)
            name = ("mass", "axis", "both")[rank % 3]
            if name == "mass":
                offset[:] = 0
            elif name == "axis":
                mass = 0.0
                offset[(delay + rank // 3) % 3] = 0.0
                offset[(delay + rank // 3 + 1) % 3] = 0.0
            base = dict(
                group=name,
                cluster=k,
                seed=NEW_SEED + 10000 + k,
                delay_ms=delay,
                trunk_shift_mm=offset.tolist(),
                delta_g=mass,
                noise_dps=round(float(rng.uniform(0.22, 0.42)), 4),
                bias=rng.uniform(-0.4, 0.4, 3).round(4).tolist(),
                ramp=rng.uniform(-0.1, 0.1, 3).round(4).tolist(),
                rho=round(float(rng.uniform(0, 0.33)), 4),
            )
            for j, terrain in enumerate(review.TERRAINS):
                row = dict(base, terrain=terrain)
                if j == 1:
                    row.update(
                        pulse_mu=(0.58, 0.619401, 0.65)[int(variant) % 3],
                        pulse_shift_ms=(-70, 0, 70)[int(variant) // 3],
                    )
                yield "cross", 3 * k + j + 1, row


def tasks(name):
    if name == "quick":
        for e in [*model.tests("quick"), *list(model.tests("new"))[:3]]:
            yield e
    elif name == "cross":
        yield from independent()
    else:
        yield from model.tests(name)


def check_profiles():
    original, other = (g.gm.frozen.plans(g.plant.model())[0] for _ in range(2))
    g.shape(original)
    g.shape(other, model.EVENTS)
    if (
        g.plant.model().actuator(9).name != "right_ankle"
        or g.lab.exact_departure(original, other) != 5640
        or g.lab.first_difference(original, other, 0)[0] != 5640
    ):
        raise ValueError("model order or rounding differs")
    q = np.rint(other / g.plant.TICK)
    if np.max(abs(np.diff(q, axis=0))) > 8 or np.max(abs(np.diff(q, n=2, axis=0))) > 3:
        raise ValueError("motion differences out of bounds")
    if DECISION + g.late.NOTICE != g.EXTRA_FORK or g.gv.HISTORY != 80:
        raise ValueError("unexpected time grid")
    for fork in (g.LAST_FORK, g.EXTRA_FORK):
        if not np.array_equal(
            g.recover_three(original, fork), g.recover_three(other, fork)
        ):
            raise ValueError("recovery changed")


def run(arg):
    (name, k, c), paths, cut = arg
    _, lib = model.libraries(*paths)
    b, sigma, noise = g.fs.inputs(c)

    def ctrl():
        return g.LateRecovery(g.alternative(lib, b, sigma, model.EVENTS))

    plain = ctrl()
    guard = LastWindow(ctrl())
    ref = plain.matched.first.walk
    x, ca, ga = g.lab.run_one(c, plain, noise, ref)
    y, cb, gb = g.lab.run_one(c, guard, noise, ref)
    if guard.extra:
        if x["switch"]["planned_steps"] != 4 or y["switch"]["planned_steps"] != 3:
            raise RuntimeError("unexpected recovery transition")
        due = 10 * g.EXTRA_FORK
        d = c["delay_ms"]
        same = (due + d) // 10 + 1
        if (
            g.lab.exact_departure(ca, cb) != due
            or g.lab.first_difference(ca, cb, d) != (due, due + d)
            or not np.array_equal(ga[:same], gb[:same])
        ):
            raise RuntimeError("recovery changed history")
    elif x != y or not np.array_equal(ca, cb) or not np.array_equal(ga, gb):
        raise RuntimeError("unrequested change")
    for score in (x, y):
        review.condensed(score, c["delay_ms"])

    def digest(a):
        return hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()

    return dict(
        suite=name,
        row=k,
        case=c,
        before=x,
        after=y,
        active=guard.extra,
        excess=guard.value,
        noise_sha=digest(noise),
        signatures=[
            digest(np.hstack([t[:cut], gyro[:cut]])) for t, gyro in ((ca, ga), (cb, gb))
        ],
    )


def work(name, paths):
    seq = list(tasks(name))
    for start in range(0, len(seq), 3):
        rows = seq[start : start + 3]
        cut = (4735 + rows[1][2].get("pulse_shift_ms", 0) + 9) // 10
        for r in rows:
            yield r, paths, cut


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite", choices=("quick", "cross", "all", "new", "mass"), required=True
    )
    for key in ("bank", "shape", "landing", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new directory")
    check_profiles()
    paths = a.bank, a.shape, a.landing
    model.libraries(*paths)
    a.out.mkdir(parents=True)
    jobs = list(work(a.suite, paths))
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(run, jobs):
            rows.append(r)
            if len(rows) % 3 == 0:
                model.verify_triple(rows[-3:])
            if len(rows) % 30 == 0 or len(rows) == len(jobs):
                print(len(rows), "/", len(jobs), flush=True)
    data = dict(
        suite=a.suite,
        source="offline_last_window",
        hardware_output=False,
        authorizes_motion=False,
        numpy=np.__version__,
        mujoco=g.mj.__version__,
        events=model.EVENTS,
        source_sha={
            **review.hashes(),
            "landing_check.py": g.lab.digest(Path(model.__file__)),
            "last_window.py": g.lab.digest(Path(__file__)),
        },
        reference_sha=[
            g.lab.digest(v / n)
            for v, n in zip(paths, ("reference.npy", "shaped.npy", "shaped.npy"))
        ],
        decision_ms=DECISION * 10,
        limit=LIMIT,
        records=rows,
    )
    g.lab.write_data(a.out, data)
    for ground in review.TERRAINS:
        result = []
        for m in ("before", "after"):
            selected = [v[m] for v in rows if v["case"]["terrain"] == ground]
            result.append(
                dict(
                    four=sum(v["four_clean"] for v in selected),
                    late=sum(v["switch"]["too_late"] for v in selected),
                    failed=sum(not v["branch_ok"] for v in selected),
                )
            )
        print(ground, json.dumps(result))
    print(
        "额外三步", sum(v["active"] for v in rows), "仅软件。失败项保留，不授权实物。"
    )


if __name__ == "__main__":
    main()

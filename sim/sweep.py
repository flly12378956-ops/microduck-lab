"""One predeclared sensitivity matrix. No optimization or automatic retuning."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from .plant import model, run
from .controller import BranchGuard
from .study import summary

# case / floor / second friction / onset shift / extra command lag / reference lag / gyro noise
CASES = [
    ("flat", "level", 0.619401, 0, 0, 0, 0.25),
    ("band", "strip", 0.619401, 0, 0, 0, 0.25),
    ("tuned_0", "pulse", 0.619401, 0, 0, 0, 0.0),
    ("tuned_8", "pulse", 0.619401, 0, 8, 8, 0.25),
    ("mid_4", "pulse", 0.619401, 0, 4, 4, 0.25),
    ("delay_12", "pulse", 0.619401, 0, 12, 12, 0.25),
    ("unexpected_8", "level", 0.619401, 0, 8, 0, 0.25),
    ("early_25", "pulse", 0.619401, -25, 0, 0, 0.25),
    ("late_25", "pulse", 0.619401, 25, 0, 0, 0.25),
    ("early_80", "pulse", 0.619401, -80, 0, 0, 0.25),
    ("late_80", "pulse", 0.619401, 80, 0, 0, 0.25),
    ("mu_58", "pulse", 0.58, 0, 0, 0, 0.25),
    ("mu_66", "pulse", 0.66, 0, 0, 0, 0.25),
    ("noisy", "level", 0.619401, 0, 0, 0, 0.8),
    ("mixed_1", "pulse", 0.57, -60, 6, 6, 0.35),
    ("mixed_2", "pulse", 0.68, 40, 6, 4, 0.35),
]


@lru_cache(maxsize=6)
def flat_reference(delay):
    return run(delay_ms=delay).gyro


def pair(job):
    index, case = job
    name, terrain, mu, shift, extra, ref_delay, noise = case
    rows = []
    seed = 800 + index
    for mode in ("nominal", "trim"):
        guard = None
        if mode == "trim":
            guard = BranchGuard(model(), flat_reference(ref_delay), trim=True)
        output = run(
            terrain,
            "level",
            guard,
            delay_ms=extra,
            noise_dps=noise,
            seed=seed,
            pulse_mu=mu,
            pulse_shift_ms=shift,
        )
        stats = summary(output)
        events = stats["landings"]
        rows.append(
            dict(
                case=name,
                terrain=terrain,
                mode=mode,
                after_mu=mu if terrain == "pulse" else "",
                onset_shift_ms=shift,
                delay_ms=extra,
                reference_delay_ms=ref_delay,
                noise_dps=noise,
                seed=seed,
                branch=guard.branch if guard and guard.branch else "level",
                trigger_ms=guard.status()["trigger_ms"] if guard else None,
                landings="".join(x["side"] for x in events),
                min_mm=min((x["length_mm"] for x in events), default=None),
                max_interval_ms=max(stats["intervals_ms"], default=None),
                twist_deg=stats["peak_twist_deg"],
                slip_mm=stats["peak_slip_mm"],
                dx_mm=stats["dx_mm"],
                dy_mm=stats["dy_mm"],
                checks=stats["all_listed_checks"],
                failed="|".join(k for k, v in stats["screen"].items() if not v),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for before, after in pool.map(pair, enumerate(CASES)):
            rows.extend((before, after))
            print(
                before["case"],
                "nominal",
                before["checks"],
                "trim",
                after["checks"],
                after["failed"],
                flush=True,
            )
    with (a.out / "sensitivity.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Completed", len(rows), "simulations. Cases include the development conditions.")


if __name__ == "__main__":
    main()

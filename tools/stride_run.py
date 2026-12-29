"""R2 offline simulation. No hardware backends and no motion authorization."""

import argparse
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import stride_cases, stride_controller as ctrl, stride_eval as ev
from sim import stride_plans as plans, stride_bank, stride_score as score
from tools import stride_trial as protocol

PROFILES = ("s1", "e3")
POLICIES = PROFILES + tuple(name + "_fixed" for name in PROFILES)
FILES = tuple(
    f"sim/{part}.py"
    for part in (
        "stride_bank",
        "stride_plans",
        "stride_stops",
        "stride_controller",
        "stride_score",
        "innovation",
        "phase_kernel",
    )
) + ("tools/stride_run.py",)

BANK_STAMP = {
    "s1": "0d97f004ba27c0ddbc46387421f8c9a4641c9d23b3c85cd586f75a44946b3aab",
    "e3": "6bac308b9f23f106ab7de388b83f671967b21c44c6fd95ed0cd244f203a6ee43",
}


def split(policy):
    if policy not in POLICIES:
        raise ValueError("unknown offline mode")
    return policy.removesuffix("_fixed"), not policy.endswith("_fixed")


@lru_cache(maxsize=1)
def learn(profile, path):
    w = plans.reference(profile)
    curves, ids = stride_bank.read(path, w)
    if stride_bank.signature(w, curves, ids) != BANK_STAMP.get(profile):
        raise ValueError("calibration differs from the fixed reference")
    return ctrl.library(curves)


class Diagnostic(score.Fixed):
    """Compare the same unprotected command plan mechanically, not as a guarded success."""

    def __init__(self, name):
        super().__init__(plans.reference(name))
        self.n = stride_bank.PLANS[name]

    def status(self):
        return dict(
            planned_steps=self.n,
            trigger_ms=None,
            baseline_first_ms=None,
            switched=False,
            fork_ms=None,
            tick_fork_ms=None,
            too_late=False,
            reason=None,
            late_recovery=False,
            missed_earlier_window=False,
            used_veto=False,
            history_checks=[],
            protected=False,
        )


def process(run, *, policy, variant, bank):
    name, protected = split(policy)
    requested = stride_bank.PLANS[name]
    b, s, x, half = stride_cases.noise(run)
    if protected:
        control = ctrl.Guard(name, learn(name, bank), b, s)
    else:
        control = Diagnostic(name)
    trial = ev.rollout(run, control, x, half, variant)
    if requested == 4 and control.status()["planned_steps"] > 0:
        value, summary = trial.score(control, control.walk)
        summary.update(hold_ok=False, full=value["four_clean"])
    else:
        value, summary = score.extended(trial, control, control.walk, requested)
    value.update(protected=protected, requested=requested)
    summary.update(requested=requested, protected=protected)
    return dict(
        **asdict(run),
        id=protocol.identity(run),
        metrics=value,
        summary=summary,
        telemetry=trial.extra(),
        hardware_output=False,
    )


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--bank", type=Path)
    pre.add_argument("--policy", choices=POLICIES)
    pre.add_argument("--out", type=Path)
    a, _ = pre.parse_known_args()
    if (
        a.bank
        and a.policy
        and a.out
        and not a.out.exists()
        and not any(s in sys.argv for s in ["--help", "-h"])
    ):
        name, protected = split(a.policy)
        if protected:
            start = time.perf_counter()
            fit = learn(name, a.bank)
            print(
                f"CPU fit {time.perf_counter() - start:.1f} s, max linear system residual {fit.fitted.residual:.3g}",
                flush=True,
            )
        else:
            print("Unprotected reference only. No sensor decisions.", flush=True)
    protocol.main(POLICIES, process, FILES)


if __name__ == "__main__":
    main()

"""Deterministic, append-only offline comparisons for the Microduck simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import platform
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from sim import stride_cases as cases  # noqa: E402
from sim import stride_eval as ev  # noqa: E402

VARIANTS = ("r2", "legacy", "r2_low", "r2_high")
POLICIES = ("h",)


def pack(row):
    return json.dumps(
        row, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )


def identity(run):
    return sha256(pack(asdict(run)).encode("ascii")).hexdigest()


def select(tags, groups):
    if (
        not tags
        or len(tags) != len(set(tags))
        or (groups is not None and (type(groups) is not int or groups < 1))
    ):
        raise ValueError("choose distinct families and a positive number of triples")
    rows = []
    for tag in tags:
        block = list(cases.inputs(tag))
        if groups is not None:
            if 3 * groups > len(block):
                raise ValueError("too few groups")
            block = block[: 3 * groups]
        rows.extend(block)
    return rows


def sources(policy):
    names = [
        "sim/models/f00.xml",
        "sim/profiles/level.csv",
        "sim/profiles/strip.csv",
        "sim/footprint.py",
        "sim/plant.py",
        "sim/study.py",
        "sim/drive_margin.py",
        "sim/stride_cases.py",
        "sim/stride_eval.py",
        "sim/r2_inertia.py",
        "tools/stride_trial.py",
        "tools/step_review.py",
        "tools/check_loaded_f00.py",
        "tools/gait_shape.py",
        "tools/gait_candidate.py",
        "tools/gyro_forecast.py",
        "tools/gyro_veto.py",
        "tools/gyro_match.py",
        "tools/forecast_scenarios.py",
        "tools/last_window.py",
        "tools/late_settle.py",
        "tools/landing_check.py",
    ]
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in names}


class Log:
    """An interrupted or short job keeps raw rows but never a completion mark."""

    def __init__(self, folder, manifest):
        self.folder = folder
        self.manifest = manifest
        self.count = 0
        self.digest = sha256()

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        self.header = (pack(self.manifest) + "\n").encode("ascii")
        (self.folder / "manifest.json").write_bytes(self.header)
        self.f = (self.folder / "rows.jsonl").open("xb")
        return self

    def append(self, row):
        buf = (pack(row) + "\n").encode("ascii")
        self.f.write(buf)
        self.f.flush()
        self.digest.update(buf)
        self.count += 1

    def __exit__(self, kind, value, tb):
        self.f.close()
        if kind is not None:
            return
        if self.count != self.manifest["expected"]:
            raise ValueError("short or overlong run")
        footer = dict(
            rows=self.count,
            rows_sha256=self.digest.hexdigest(),
            manifest_sha256=sha256(self.header).hexdigest(),
        )
        (self.folder / "complete.json").write_bytes(
            (pack(footer) + "\n").encode("ascii")
        )


def process(run, *, policy, variant, bank):
    if policy == "h":
        value, summary, telemetry = ev.historical(run, variant, bank)
    else:
        raise ValueError("unrecognized policy")
    return dict(
        **asdict(run),
        id=identity(run),
        metrics=value,
        summary=summary,
        telemetry=telemetry,
        hardware_output=False,
    )


def main(policies=POLICIES, evaluate=process, additional_sources=()):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--policy", choices=policies, required=True)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--suite", nargs="+", choices=cases.FAMILIES, required=True)
    p.add_argument(
        "--groups", type=int, help="first N complete triples of EACH requested suite"
    )
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    if a.policy == "h":
        ev.h_bank(a.bank)
    runs = select(a.suite, a.groups)
    manifest = dict(
        schema=1,
        source="offline_simulation",
        authorizes_motion=False,
        hardware_output=False,
        policy=a.policy,
        variant=a.variant,
        families=a.suite,
        groups=a.groups,
        expected=len(runs),
        input_sha=sha256(pack([identity(r) for r in runs]).encode()).hexdigest(),
        sources=sources(a.policy),
        workers=a.workers,
        bank_sha=sha256(a.bank.read_bytes()).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        mujoco=mj.__version__,
    )
    for name in additional_sources:
        manifest["sources"][name] = sha256((ROOT / name).read_bytes()).hexdigest()
    job = partial(evaluate, policy=a.policy, variant=a.variant, bank=a.bank)
    start = time.perf_counter()
    with Log(a.out, manifest) as report, ProcessPoolExecutor(a.workers) as pool:
        for i, row in enumerate(pool.map(job, runs), 1):
            report.append(row)
            if i == 1 or i % 30 == 0 or i == len(runs):
                print(
                    f"{i}/{len(runs)}   {time.perf_counter() - start:.1f} s", flush=True
                )


if __name__ == "__main__":
    main()

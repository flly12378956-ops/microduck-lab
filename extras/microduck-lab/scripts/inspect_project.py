"""Read-only orientation for a Microduck Lab checkout. No imports from the target."""

import argparse
import csv
import json
from pathlib import Path


def read_csv(root, filename):
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or path.stat().st_size > 2_000_000:
        raise ValueError("unexpected asset")
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    a = cli.parse_args()
    root = a.root.resolve()
    needed = [
        "README.md",
        "microduck_lab/__main__.py",
        "sim/study.py",
        "s6/duck.py",
        "jetson/rehearse.py",
        "tools/verify.py",
    ]
    if not all((root / name).is_file() for name in needed):
        cli.error("choose the Microduck Lab checkout with --root")
    axes = read_csv(root, "bench/records/axes.csv")
    wave = read_csv(root, "examples/simulation/waves.csv")
    matrix = read_csv(root, "examples/simulation/sensitivity.csv")
    print(
        json.dumps(
            {
                "hardware_access": False,
                "template_rows": len(axes),
                "template_safety": "blank"
                if all(not r.get("ID") for r in axes)
                else "check_before_sharing",
                "wave_summary_count": len(wave),
                "sweep_cases": len({r["case"] for r in matrix}),
                "next_offline_check": "python tools/verify.py",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Offline CLI. All subcommands are independent of USB, I2C, networking and GPUs."""

import argparse
import csv
import json
from pathlib import Path
import sys

from .metrics import metrics, WAVES
from .shadow import SCENARIOS
from .recording import record, replay


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    demo = actions.add_parser("demo", help="generate deterministic synthetic frames")
    demo.add_argument("--scenario", choices=SCENARIOS, default="tilt")
    demo.add_argument("--out", type=Path, required=True)
    inspect = actions.add_parser("inspect", help="review a local shadow frame stream")
    inspect.add_argument("input", type=Path)
    inspect.add_argument("--out", type=Path, required=True)
    view = actions.add_parser("replay", help="rerun the monitor and compare run files")
    view.add_argument("folder", type=Path)
    waves = actions.add_parser("waves", help="recompute statistics on 54 simulated cases")
    waves.add_argument("--csv", type=Path, default=WAVES)
    cfg = cli.parse_args(argv)
    try:
        if cfg.action == "demo":
            data = record(cfg.out, scenario=cfg.scenario)
        elif cfg.action == "inspect":
            data = record(cfg.out, input_file=cfg.input)
        elif cfg.action == "replay":
            data = replay(cfg.folder)
        else:
            data = metrics(cfg.csv)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"未完成 | {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data.get("summary", data), ensure_ascii=False, indent=2))
    if cfg.action == "replay":
        print("REPLAY MATCH | 复算结果与记录一致。")
    if cfg.action in ("inspect", "demo"):
        print("报告 |", cfg.out / "report.html")
    print("OFFLINE | 无舵机输出。返回码 0 仅表示处理成功。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

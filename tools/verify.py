"""Single offline entry point. Never auto-discover sensors, cameras or serial ports."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def execute(args, env, tests, *, seconds=120):
    name = " ".join(map(str, args))
    print(f"\n> {name}", flush=True)
    result = subprocess.run(
        [sys.executable, "-B", *map(str, args)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=seconds,
    )
    if result.returncode:
        print(result.stdout[-2800:])
        raise RuntimeError(f"failed ({result.returncode}) {args[0]}")
    print(
        result.stdout.strip()[-250:]
        if args[0] == "-m" and args[1] == "unittest"
        else "OK"
    )
    tests.append(str(args[2] if args[0] == "-m" and args[1] == "unittest" else args[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Linux with the optional lab dependencies"
    )
    parser.add_argument(
        "--timed-s6", action="store_true", help="also run the 78 second virtual test"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run tests with assertions enabled")
    if (args.full or args.timed_s6) and not sys.platform.startswith("linux"):
        parser.error("use Linux for --full or --timed-s6")
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    checked = []

    def run(*args, seconds=120):
        execute(args, env, checked, seconds=seconds)

    print("Python", platform.python_version(), platform.system(), "| offline")
    with tempfile.TemporaryDirectory(prefix="microduck_verify_") as d:
        temp = Path(d)
        for suite in ["tests", "timing"]:
            run("-m", "unittest", "discover", "-s", suite)
        run("-m", "microduck_lab", "demo", "--out", temp / "demo")
        run("-m", "microduck_lab", "replay", temp / "demo")
        run("-m", "microduck_lab", "waves")
        if sys.platform.startswith("linux"):
            run("-m", "unittest", "discover", "-s", "s6")
        run("edge/test_tasks.py")
        run("-m", "unittest", "discover", "-s", "edge", "-p", "test_decision_replay.py")
        run("edge/test_recorder.py")
        run("vision/test_blackbox.py")
        run("vision/test_timing_audit.py")
        if sys.platform.startswith("linux"):
            run("edge/test_safety.py", "--out", temp / "stops.json")
            if not json.loads((temp / "stops.json").read_text())["all_pass"]:
                raise RuntimeError("failed safety assertions")
        if args.full:
            run("bench/tools/test_read_sts.py")
            run("bench/tools/test_sts_loopback.py", temp / "sts-pty.json")
            run("bench/tools/test_head_health_pty.py", temp / "loopback.json")
            run("bench/tools/test_commissioning_pty.py")
            run("vision/camera_source.py", "--build")
            run("vision/test_camera_source.py")
            run("vision/test_marker.py")
            run("jetson/station_cards.py", "--out", temp / "cards")
            run("jetson/rehearse.py", "--out", temp / "inspection")
            if not json.loads((temp / "inspection/checks.json").read_text())[
                "all_pass"
            ]:
                raise RuntimeError("inspection check failure")
            run("jetson/test_live_path.py", "--out", temp / "watch.json")
            run(
                "-m",
                "unittest",
                "discover",
                "-s",
                "sim",
                "-p",
                "test_*.py",
                seconds=220,
            )
        if args.timed_s6:
            run("s6/cli_flow_test.py", temp, seconds=180)
            (file,) = temp.glob("S6_DEMO_*.zip")
            run("s6/back.py", "--test-fixture", file, "--out", temp / "checked")
            if args.full:
                run(
                    "s6/gyro_study.py",
                    file,
                    "--test-fixture",
                    "--axes=x,y,z",
                    "--out",
                    temp / "gyro-study",
                )
    print(f"\nPASS | {len(checked)} stages | software only, no real device tested")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        print(error, file=sys.stderr)
        sys.exit(1)

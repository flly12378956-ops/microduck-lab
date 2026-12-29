"""Validate a local S6 package and replay stationary gyro noise in a simulation.

This script imports the compact model in this checkout, never code in the input.
No motor writes, no bus timing claims, no publication of the source capture.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import back
import duck

ROOT = Path(__file__).resolve().parents[1]


def extract(path, axes, fixture):
    report, csv_bytes = back.validation(back.readzip(path), fixture)
    if (report["source"] == "fixture") != fixture:
        raise ValueError("data origin differs from selected mode")
    if csv_bytes is None or report["mode"] != "fifo" or report["imu"]["blocked"]:
        raise ValueError(
            "need a complete stationary FIFO trace that passed the time checks"
        )
    g = back.rotate(report["imu"]["gravity_g"], axes)
    if g[2] <= 0.8 or max(abs(g[0]), abs(g[1])) >= 0.25:
        raise ValueError("gravity direction does not agree with selected body axes")
    import numpy as np

    data = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    t = np.asarray([float(r["sample_ms"]) for r in data])
    t -= t[0]
    v = np.asarray(
        [
            back.rotate([float(r[c]) for c in ("gx_dps", "gy_dps", "gz_dps")], axes)
            for r in data
        ]
    )
    if (
        len(t) < 6001
        or t[-1] < 17000
        or not np.isfinite(v).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("invalid sample times or rates")
    # First three seconds for bias only. Then use the most recent past sample
    # at 100 Hz. This estimates residual injection, not a physical sensor link.
    bias = np.mean(v[t < 3000.0], axis=0)
    tick = np.arange(1400) * 10 + 3000
    k = np.searchsorted(t, tick, side="right") - 1
    if np.any(tick - t[k] > 6.0) or np.any(k < 0):
        raise ValueError("insufficient coverage in the replay interval")
    trace = v[k] - bias
    info = dict(
        capture_source=report["source"],
        noise_only=True,
        static_warnings=report["imu"]["warnings"],
        axes=axes,
        estimate_sha256=hashlib.sha256(csv_bytes).hexdigest(),
        simulated_bus_delay_unmodified=True,
        hardware_output=False,
        bias_dps=bias.tolist(),
        noise_std_dps=np.std(trace, axis=0).tolist(),
    )
    return trace, info


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package", type=Path)
    cli.add_argument(
        "--axes", type=back.axes, required=True, help="confirmed mapping, front/left/up"
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--test-fixture", action="store_true")
    cli.add_argument("--terrain", choices=("level", "strip", "pulse"), default="level")
    cli.add_argument("--mode", choices=("guarded", "trim"), default="guarded")
    a = cli.parse_args(argv)
    try:
        if a.out.exists():
            raise ValueError("use a new output directory")
        trace, info = extract(a.package, a.axes, a.test_fixture)
        sys.path.insert(0, str(ROOT))
        from sim.plant import run
        from sim.study import study

        baseline = run()
        info["controller"] = a.mode
        info["terrain"] = a.terrain
        a.out.mkdir(parents=True, exist_ok=False)
        for key, noise in (("control", None), ("stationary_residual", trace)):
            res = study(a.terrain, a.mode, a.out / key, baseline, gyro_trace=noise)
            info[key] = dict(guard=res["guard"], outcome=res["outcome"])
        (a.out / "summary.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )
        print("OFFLINE", info["capture_source"], "复算完成 · 只注入静置角速度残差")
        for key in ("control", "stationary_residual"):
            print(key, info[key]["guard"], info[key]["outcome"]["twist_screen"])
        return 0
    except (
        ImportError,
        duck.Stop,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        RuntimeError,
        csv.Error,
        zipfile.BadZipFile,
        OverflowError,
    ) as e:
        print(f"拒绝本次复算 | {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

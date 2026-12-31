"""Additional R2 exercises for the offline laptop kit. No device I/O."""

import argparse
import sys
from pathlib import Path
from tools import stride_visit as visit

MODES = ("guard", "balance", "coverage", "light")


def guard_line(label, surface, drive, arm):
    outcome = arm["outcome"]
    if (
        outcome == "failed"
        and not arm["errors"]
        and arm["req"] is not None
        and arm["planned"] == 12
    ):
        arm = dict(arm, errors=["unhandled_alarm"])
    steps, intervals = arm["dist"], arm["intervals"]
    if arm["hardware_output"] is not False or outcome not in (
        "complete",
        "short",
        "hold",
        "failed",
        "damped",
    ):
        raise ValueError("only offline scores are supported")
    if (outcome == "failed") != bool(arm["errors"]) or (
        outcome != "failed" and (arm["sat"] or arm["twist"] > 0.5 or arm["slip"] > 2)
    ):
        raise ValueError("invalid trial outcome")
    if outcome == "complete" and (
        arm["req"] is not None
        or arm["planned"] != 12
        or len(steps) != 12
        or min(steps) < 20
        or len(intervals) != 11
        or max(intervals) > 700
    ):
        raise ValueError("cannot label a shortened or alerted run complete")
    if outcome == "short" and not 0 < arm["planned"] < 12:
        raise ValueError("invalid short return")
    if outcome == "hold" and arm["planned"] != 0:
        raise ValueError("invalid hold")
    m = arm["physical"]
    return dict(
        exercise=label,
        terrain=surface,
        control=arm["arm"].upper(),
        torque_scale=drive,
        landings=len(steps),
        steps_mm=steps,
        intervals_ms=intervals,
        twist_deg=arm["twist"],
        slip_mm=arm["slip"],
        dx_mm=m["dx_mm"],
        dy_mm=m["dy_mm"],
        saturation_substeps=arm["sat"],
        first_sat_ms=arm["first_sat"],
        veto_ms=arm["req"],
        reason=arm["reason"],
        failures=arm["errors"],
        outcome=outcome,
    )


def examples(mode, folder):
    if mode == "light":
        from tools import effort_challenge as t

        for i, job in zip((53, 54, 87, 88), t.inputs("examples"), strict=True):
            row = t.pair(job, kind="direct")
            for key, a in row["arms"].items():
                yield dict(
                    exercise=f"固定动作 #{i}",
                    control=key.upper(),
                    torque_scale=job.run.drive.torque_scale,
                    landings=len(a["steps"]),
                    steps_mm=a["steps"],
                    intervals_ms=a["intervals"],
                    twist_deg=a["twist"],
                    slip_mm=a["slip"],
                    dx_mm=a["dx_mm"],
                    dy_mm=a["dy_mm"],
                    saturation_substeps=a["saturation"],
                    first_sat_ms=a["first_sat_ms"],
                    failures=a["errors"],
                    outcome="complete" if a["complete"] else "failed",
                    peak_Nm=a["peak_Nm"],
                    protective_return=False,
                    uses_gyro=False,
                )
        return
    if mode == "guard":
        from tools import takeoff_trial as t

        bank, aux, fit, _ = visit.presets(
            folder,
            "cal26_basic/bank.npz",
            "cal26_broad/bank.npz",
            "cal29/basic/bank.npz",
            "cal29/broad/bank.npz",
        )
        for i, j in zip((1, 698, 715, 734), t.panel("examples"), strict=True):
            r = t.process(
                j,
                bank=bank,
                augment=aux.parent,
                templates=fit.parent.parent,
                kind="direct",
            )
            for item in r["arms"].values():
                yield guard_line(
                    f"复核组 #{i}",
                    j.run.case["terrain"],
                    j.run.drive.torque_scale,
                    item,
                )
        return
    if mode == "balance":
        from tools import distance_follow as experiment

        cycles, fit = visit.presets(folder, "cycles.npz", "gyro_fit.json")
        model = experiment.t.training.load(cycles, profile=experiment.base.D1)
        weights = experiment.gyro.estimates(fit)
        for family, i in (("turn20", 50), ("clock18", 74)):
            job = experiment.jobs(family)[i - 1]
            pair = experiment.compare((job, None), model, weights, True)
            now = experiment.check(pair, job, weights, False, True)
            prior = (
                pair["previous"]["changed"]
                or pair["previous"]["original"]["arms"]["response"]
            )
            for label, a in (("原小幅修正", prior), ("带条件的修正", now)):
                m = a["metrics"]
                out = visit.result(
                    f"{family} #{i}",
                    job.run.case["terrain"],
                    84,
                    m,
                    list(m["errors"]),
                    label,
                )
                out["extra_correction"] = (
                    a is now and pair["changed"] is not None and label == "带条件的修正"
                )
                yield out
        return
    if mode == "coverage":
        from tools import body_coverage as p

        one = p.corner()
        missed = one["rigid_veto"] is None
        yield dict(
            exercise="165 束边角反例",
            detail=one,
            outcome="failed" if missed else "veto",
            failures=["blind_corner"] if missed else [],
        )
        for label, opts in (
            ("水平", {}),
            ("姿态变化", dict(varied=True, seed=48101799)),
        ):
            batch = p.coverage(**opts)
            for height, missed in zip(
                batch["heights_mm"], batch["rigid_misses"], strict=True
            ):
                yield dict(
                    exercise=label,
                    height_mm=height,
                    missed=missed,
                    per_height=batch["per_height"],
                    empty_veto=batch["rigid_clear_vetoes"],
                    outcome="failed"
                    if missed or batch["rigid_clear_vetoes"]
                    else "clear_test",
                    failures=(["missed_box"] if missed else [])
                    + (["empty_veto"] if batch["rigid_clear_vetoes"] else []),
                )
        return
    raise ValueError("unknown offline exercise")


def describe(item):
    if "detail" in item:
        msg = "漏检" if item["failures"] else "否决"
        joint = item["detail"]["joint_veto"] or "也未发现"
        return f"165 束单独使用  {msg}  障碍距前缘 {item['detail']['front_gap_mm']:.1f} mm  与 1880 束联合  {joint}"
    if "missed" in item:
        return f"{item['exercise']}  {item['height_mm']} mm 箱体  漏检 {item['missed']}/{item['per_height']}  空地误报 {item['empty_veto']}"
    line = visit.line(item)
    if item.get("protective_return") is False:
        line += f"  需求峰值 {item['peak_Nm']:.4f} N·m  无收步保护"
    if item.get("first_sat_ms") is not None:
        line += f"  首次饱和 {item['first_sat_ms']:g} ms"
    if "extra_correction" in item and item["landings"] == 84:
        line += f"  第 83 / 84 步 {item['steps_mm'][-2]:.3f} / {item['steps_mm'][-1]:.3f} mm"
        if item["extra_correction"]:
            line += "  触发补偿"
    return line


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("mode", choices=MODES)
    p.add_argument("--calibration", type=Path, default=Path("calibration"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("请选择新的输出文件。")
    print("只做离线复算。载入和拟合参考曲线可能需要几分钟。", flush=True)
    try:
        rows = []
        for item in examples(a.mode, a.calibration):
            rows.append(item)
            print(describe(item), flush=True)
        visit.save(a.out, a.mode, rows)
    except (ValueError, RuntimeError, OSError, ImportError) as e:
        print(f"没有完成，请保留报错。{e}", file=sys.stderr)
        return 2
    unit = "组" if a.mode == "coverage" else "条"
    print(f"已复算 {len(rows)} {unit}。请看各行结果，结束不等于通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

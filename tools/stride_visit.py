"""Four small, offline Microduck experiments. No device, network or motor output."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

MODES = ("quick", "walk", "long", "vision")
TERRAIN = {"level": "平地", "strip": "低摩擦条带", "pulse": "短时降摩擦"}
NAMES = {
    "complete": "完整通过",
    "short": "提前收步",
    "hold": "保持",
    "denied": "未起步",
    "failed": "未通过",
    "late": "错过收步窗口",
}


def kind(n, total, errors):
    if type(n) is not int or type(total) is not int or total < 1 or not 0 <= n <= total:
        raise ValueError("bad count")
    return (
        "failed" if errors else "complete" if n == total else "short" if n else "hold"
    )


def save(path, mode, rows):
    data = dict(
        task=mode,
        source="offline_simulation",
        rows=rows,
        counts=dict(Counter(r["outcome"] for r in rows)),
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
    )
    text = json.dumps(
        data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    )
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text + "\n")


def result(label, surface, n, m, failures, mode):
    long = n == 84
    d = m["dist"] if long else m["landing_exact_mm"]
    timing = (
        [b - a for a, b in zip(m["land"], m["land"][1:])] if long else m["intervals_ms"]
    )
    return dict(
        exercise=label,
        terrain=surface,
        control=mode,
        landings=len(d),
        outcome=kind(len(d), n, failures) if len(d) <= n else "failed",
        failures=failures,
        steps_mm=list(d),
        intervals_ms=list(timing),
        dx_mm=m["dx_mm"],
        dy_mm=m["dy_mm"],
        twist_deg=max(m["twist"])
        if long
        else max(m["peak_twist_deg"], m["joined_twist_deg"], m["filled"]["twist_deg"]),
        slip_mm=max(m["slip"])
        if long
        else max(m["peak_slip_mm"], m["slip_exact_mm"], m["filled"]["slip_mm"]),
        saturation_substeps=m["saturation"] if long else m["saturation_substeps"],
    )


def presets(folder, *names):
    paths = tuple(folder / name for name in names)
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"缺少离线标定文件 {p}，请检查解压位置。")
    return paths


def exercises(mode, folder):
    if mode not in MODES:
        raise ValueError("unknown task")
    if mode == "long":
        cycles, fit = presets(folder, "cycles.npz", "gyro_fit.json")
        from tools import distance_response as d

        model = d.t.training.load(cycles, profile=d.D1)
        weights = d.response.estimates(fit)
        jobs = d.jobs("mirror24")
        for i in (9, 24):
            job = jobs[i - 1]
            pair = d.compare(job, model, weights)
            for label, a in pair["arms"].items():
                m = a["metrics"]
                yield result(
                    f"mirror24 #{i}",
                    job.run.case["terrain"],
                    84,
                    m,
                    list(m["errors"]),
                    label,
                )
        return
    if mode == "vision":
        bank, aux = presets(folder, "cal18_basic/bank.npz", "cal18_broad/bank.npz")
        from tools import candidate_deadline as late

        late.cv2.ocl.setUseOpenCL(False)
        late.cv2.setNumThreads(1)
        with late.single_process_trial(extended=True):
            flights = late.stride.Flights(0, bank, aux.parent)
            for _, j, src in late.replay.matrix("demo"):
                row = late.replay_case(flights, src, j)[-1]
                if row["method"] != "trend":
                    raise ValueError("unexpected visual policy")
                yield dict(
                    exercise=src.name,
                    control="trend",
                    action=row["response"],
                    outcome="failed" if row["failures"] else row["response"],
                    failures=row["failures"],
                    reason=row["sense"]["reason"],
                    veto_ms=row["sense"]["veto_ms"],
                    distances=row["distances"],
                    motion=row["motion"],
                    controller=row["controller"],
                )
        return
    if mode == "walk":
        bank, aux = presets(folder, "cal26_basic/bank.npz", "cal26_broad/bank.npz")
    from tools import stream_trial as t

    if mode == "walk":
        for j in t.select(["frames"], 1, mixed_drive=True):
            row = t.process(j, policy="m26", bank=bank, augment=aux.parent)
            detail = result(
                "M26",
                j.run.case["terrain"],
                12,
                row["metrics"],
                row["summary"]["errors"],
                "gyro",
            )
            if detail["outcome"] != row["summary"]["outcome"]:
                raise ValueError("score mismatch")
            detail["torque_scale"] = j.run.drive.torque_scale
            yield detail
        return
    from sim import stride_trim as m25, stride_focus as m26
    import numpy as np

    zeros = np.zeros((1400, 3))
    for tags, i in (
        (["confirm", "stress"], 161),
        (["frames", "timing", "bench", "blind", "past"], 320),
    ):
        j = t.select(tags, None, mixed_drive=True)[i]
        for label, table in (("M25", m25.full()), ("M26", m26.full())):
            e = t.engine.rollout(
                j.run,
                t.score.Fixed(table),
                zeros,
                zeros,
                j.variant,
                arrivals=t.stream.delivery(j),
            )
            m = t.score.motion(e, 12)
            m.update(
                landing_exact_mm=e.audit["landing_exact_mm"],
                slip_exact_mm=e.audit["slip_exact_mm"],
            )
            faults = list(m["duration_reasons"]) + t.routes.exact_errors(
                m["landing_exact_mm"], m["slip_exact_mm"], 12
            )
            yield result(
                f"{label} / {j.family} (联合组第 {i + 1} 条)",
                j.run.case["terrain"],
                12,
                m,
                sorted(set(faults)),
                "fixed",
            )


def line(r):
    text = f"{r['exercise']}  {r['control']}  "
    if "terrain" in r:
        text += TERRAIN.get(r["terrain"], r["terrain"]) + "  "
    if "torque_scale" in r:
        text += f"力矩系数 {r['torque_scale']:.2f}  "
    text += NAMES.get(r["outcome"], r["outcome"])
    if "landings" in r:
        text += f"  {r['landings']} 步  扭转 {r['twist_deg']:.4f}°  滑移 {r['slip_mm']:.3f} mm  饱和 {r['saturation_substeps']}"
        if r["steps_mm"]:
            text += f"  最短 {min(r['steps_mm']):.3f} mm"
        if r["intervals_ms"]:
            text += f"  最长 {max(r['intervals_ms'])} ms"
    if r.get("veto_ms") is not None:
        text += f"  {r['veto_ms']} ms  {r['reason']}"
    if r["failures"]:
        text += "  " + ", ".join(r["failures"])
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("task", choices=MODES)
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration"))
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        parser.error("请指定已有文件夹内未使用的文件名。")
    print("仅离线仿真，结果不授权真机动作。首次载入可能需要数分钟。", flush=True)
    try:
        rows = []
        for row in exercises(a.task, a.calibration):
            rows.append(row)
            print(line(row), flush=True)
        save(a.out, a.task, rows)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"本次未完成，请保留错误信息。{exc}", file=sys.stderr)
        return 2
    print(
        f"已复算 {len(rows)} 条。原始结果保存在 {a.out}。程序正常退出只表示复算完成。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

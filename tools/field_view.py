"""Self-contained HTML comparison of the 18 F00 field_trial rows. Standard library only."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = 2824.2147182673993
MODEL = "58882fcc1d9d50b1ba8a4cc0fbf0efa937ea95cb87551d73341406628e0ddafc"
DEMO_DIGESTS = {
    "A": "de02e428e826da620cda96b75f475241832b740e9bdf21ee9894b322af51ba45",
    "B": "bc2bc78821ceb85693791372f561194b70e4584f52d88541daceeb79a186654e",
}
SCOPE = (
    "静态断电记录。未验证秤、支点或实物状态，不能推出重心高度、动态稳定性或运动许可。"
)
DEMO_WARNING = "FIFO 可见时刻的范围较宽，接收时间的估计误差可能较大。"
TERRAINS = ("level", "pulse", "strip")
MASSES = ("stock", "input")
NOISE = ("none", "A", "B")


def expect(ok, message="字段、状态或数值不一致。请用 field_trial.py 重新生成原报告。"):
    if not ok:
        raise ValueError(message)


def keys(obj, names):
    expect(
        type(obj) is dict and set(obj) == set(names.split()),
        "缺少预期字段或含未知字段。",
    )


def unique(pairs):
    expect(len(dict(pairs)) == len(pairs), "JSON 中有重复字段。")
    return dict(pairs)


def number(x, low=-1e8, high=1e8):
    expect(type(x) in (float, int) and math.isfinite(x) and low <= x <= high)
    return x


def count(x, low, high):
    expect(type(x) is int and low <= x <= high)
    return x


def vector(values, n, low=-1e8, high=1e8):
    expect(type(values) is list and len(values) == n)
    return [number(v, low, high) for v in values]


def digest(s):
    expect(type(s) is str and re.fullmatch("[a-f0-9]{64}", s))
    return s


def close(a, b):
    return abs(number(a) - b) < 1e-7


def mass(w, demo):
    four = w.get("mode") == "four"
    keys(
        w,
        "source scope mode display_increment_g rounds_g mean_g range_g notes status"
        + (" plate" if four else ""),
    )
    expect(w["scope"] == SCOPE and w["notes"] == [] and w["mode"] in ("single", "four"))
    expect(
        (w["source"], w["status"])
        == (
            ("synthetic_demo", "DEMO_ONLY")
            if demo
            else ("unverified_manual", "RECORDED")
        )
    )
    step = number(w["display_increment_g"], 1e-6, 2000)
    rounds = vector(w["rounds_g"], 3, 500, 20000)
    avg = number(w["mean_g"], 1800, 4000)
    expect(
        close(avg, math.fsum(rounds) / 3)
        and close(w["range_g"], max(rounds) - min(rounds))
    )
    expect(w["range_g"] <= step * (4 if four else 1) + 1e-8)
    if demo:
        expect(not four and rounds == [2850, 2851, 2850] and step == 1)
    readings = rounds
    if four:
        p = w["plate"]
        keys(
            p,
            "reference support_spacing_xy_mm corner_order net_readings_g xy_mm mean_xy_mm range_xy_mm max_pair_distance_mm",
        )
        expect(
            p["reference"]
            == "矩形支点中心为原点。+X 机身前，+Y 机身左。仅限此次固定姿态。"
        )
        expect(p["corner_order"] == ["前左", "前右", "后左", "后右"])
        sizes = vector(p["support_spacing_xy_mm"], 2, 1, 2000)
        loads = p["net_readings_g"]
        xy = p["xy_mm"]
        expect(
            isinstance(loads, list)
            and isinstance(xy, list)
            and len(loads) == len(xy) == 3
        )
        readings = []
        for row, pos, total in zip(loads, xy, rounds):
            a, b, c, d = vector(row, 4, step, 20000)
            readings.extend(row)
            expect(close(math.fsum(row), total))
            x, y = vector(pos, 2)
            expect(
                close(x, sizes[0] * (a + b - c - d) / (2 * total))
                and close(y, sizes[1] * (a + c - b - d) / (2 * total))
            )
        for axis, v in enumerate(zip(*xy)):
            expect(close(vector(p["mean_xy_mm"], 2)[axis], math.fsum(v) / 3))
            expect(close(vector(p["range_xy_mm"], 2)[axis], max(v) - min(v)))
            errors = [sizes[axis] * step / m for m in rounds]
            expect(
                max(a - e for a, e in zip(v, errors))
                <= min(a + e for a, e in zip(v, errors)) + 1e-8
            )
        expect(
            close(
                p["max_pair_distance_mm"], max(math.dist(x, y) for x in xy for y in xy)
            )
        )
    expect(all(v >= step and abs(v / step - round(v / step)) <= 1e-5 for v in readings))
    return avg


def inputs(info, axes, demo):
    keys(
        info,
        "residuals independent_capture_check " + ("demo_seeds" if demo else "sha256"),
    )
    if demo:
        expect(
            info["independent_capture_check"] == "not_applicable"
            and info["demo_seeds"] == [1234, 2309]
            and axes == "x,y,z"
        )
    else:
        expect(info["independent_capture_check"] == "format_and_consistency_only")
        keys(info["sha256"], "mass01.csv imu01.zip imu02.zip")
        expect(len({digest(v) for v in info["sha256"].values()}) == 3)
    expect(
        isinstance(axes, str)
        and re.fullmatch(r"[+-]?[xyz](,[+-]?[xyz]){2}", axes.lower())
    )
    mapped = [
        ["xyz".index(t[-1]), -1 if t.startswith("-") else 1]
        for t in axes.lower().split(",")
    ]
    order = [a for a, _ in mapped]
    inversions = sum(a > b for i, a in enumerate(order) for b in order[i + 1 :])
    expect(
        len(set(order)) == 3
        and (-1) ** inversions * math.prod(s for _, s in mapped) == 1
    )
    keys(info["residuals"], "A B")
    seen = set()
    for key, v in info["residuals"].items():
        keys(
            v,
            "capture_source noise_only static_warnings axes estimate_sha256 simulated_bus_delay_unmodified hardware_output bias_dps noise_std_dps",
        )
        expect(v["capture_source"] == ("fixture" if demo else "jetson-i2c"))
        expect(
            v["noise_only"] is True
            and v["hardware_output"] is False
            and v["simulated_bus_delay_unmodified"] is True
        )
        expect(v["static_warnings"] == ([DEMO_WARNING] if demo else []))
        expect(
            v["axes"] == mapped
            and all(type(i) is int for pair in v["axes"] for i in pair)
        )
        vector(v["bias_dps"], 3, -12, 12)
        vector(v["noise_std_dps"], 3, 0, 12)
        stamp = digest(v["estimate_sha256"])
        expect(stamp not in seen)
        expect(
            stamp == DEMO_DIGESTS[key] if demo else stamp not in DEMO_DIGESTS.values()
        )
        seen.add(stamp)


def guard(g, last):
    keys(g, "trigger_ms branch fork_ms too_late dwell threshold_dps")
    expect(g["dwell"] == 5 and g["threshold_dps"] == 1.2)
    time = g["trigger_ms"]
    branch = fork = None
    if time is not None:
        expect(count(time, 40, last) % 10 == 0)
        for name, t in (("strip", 4350), ("trim", 5060), ("pulse", 6140)):
            if time + 20 <= t:
                branch, fork = name, t
                break
    expect(g["branch"] == branch and g["fork_ms"] == fork)
    expect(g["too_late"] is (time is not None and fork is None))


def tail(t, complete):
    if not complete:
        expect(t is None)
        return None
    upper = {
        "max_xy_from_first_mm": 1,
        "peak_com_speed_mm_s": 5,
        "tilt_span_deg": 0.5,
        "yaw_span_deg": 0.5,
    }
    keys(t, " ".join(upper) + " min_load_left_N min_load_right_N quiet_diagnostic")
    limits = [limit - number(t[k], 0) for k, limit in upper.items()]
    limits += [number(t[k], 0) - 1 for k in ("min_load_left_N", "min_load_right_N")]
    # The diagnostic was computed before six-place rounding. At a boundary keep it indeterminate.
    valid = t["quiet_diagnostic"]
    expect(type(valid) is bool and (min(limits) >= 0 if valid else min(limits) <= 0))
    return valid if min(limits) != 0 else None


def validate_row(r, avg):
    keys(
        r,
        "feedback_sha256 mass_case mass_g residual terrain checks_pass screen failed landings sides steps_mm intervals_ms peak_twist_deg first_over_ms peak_slip_mm peak_tilt_deg dx_mm dy_mm saturation_substeps peak_abs_motor_Nm peak_axis stop_s warnings samples guard rest_tail",
    )
    terrain, case, noise = r["terrain"], r["mass_case"], r["residual"]
    expect(terrain in TERRAINS and case in MASSES and noise in NOISE)
    expect(close(r["mass_g"], BASE if case == "stock" else avg))
    digest(r["feedback_sha256"])
    for k in ("dx_mm", "dy_mm"):
        number(r[k])
    number(r["peak_tilt_deg"], 0, 180)
    number(r["peak_abs_motor_Nm"], 0)
    expect(
        re.fullmatch(r"(left|right)_(knee|ankle|hip_(roll|pitch|yaw))", r["peak_axis"])
    )
    n = count(r["samples"], 1, 1400)
    warnings = count(r["warnings"], 0, 10**8)
    stop = r["stop_s"]
    tick = (n - 1) * 10
    expect(
        (n == 1400 and r["peak_tilt_deg"] <= 30)
        if stop is None
        else close(stop, (tick + 0.5) / 1000)
    )
    if (terrain, case, noise) == ("level", "stock", "none"):
        expect(r["guard"]["trigger_ms"] is None and stop is None and not warnings)
    complete = stop is None and not warnings
    quiet = tail(r["rest_tail"], complete)
    guard(r["guard"], tick)
    last = tick if stop is not None else 13999
    events = r["landings"]
    expect(isinstance(events, list) and len(events) <= 350)
    sides, steps, times = "", [], []
    for e in events:
        keys(e, "ms side length_mm")
        expect(e["side"] in ("L", "R"))
        sides += e["side"]
        steps.append(number(e["length_mm"]))
        times.append(count(e["ms"], 80, last))
    gaps = [b - a for a, b in zip(times, times[1:])]
    expect(
        times == sorted(times)
        and sides == r["sides"]
        and len(set(zip(times, sides))) == len(times)
    )
    expect(
        vector(r["steps_mm"], len(steps)) == steps
        and vector(r["intervals_ms"], len(gaps)) == gaps
    )
    twist, over, slip = r["peak_twist_deg"], r["first_over_ms"], r["peak_slip_mm"]
    if twist is None:
        expect(slip is None and over is None)
    else:
        number(slip, 0)
        number(twist, 0)
        if over is None:
            expect(twist <= 0.5)
        else:
            count(over, 0, last)
            expect(twist >= 0.5)
    saturated = count(
        r["saturation_substeps"], 0, (n - 1) * 20 + 1 if stop is not None else n * 20
    )
    screen = dict(
        completed_14s=complete,
        four_alternating=sides in ("RLRL", "LRLR"),
        every_step_20mm=bool(steps) and min(steps) >= 20,
        interval_max_700ms=len(gaps) == 3 and max(gaps) <= 700,
        twist_max_half_degree=twist is not None and over is None,
        slip_max_2mm=slip is not None and slip <= 2,
        no_saturation=saturated == 0,
    )
    keys(r["screen"], " ".join(screen))
    expect(all(r["screen"][k] is v for k, v in screen.items()))
    failed = [k for k, v in screen.items() if not v]
    expect(r["failed"] == failed and r["checks_pass"] is (not failed))
    return dict(
        terrain=terrain,
        mass=case,
        noise=noise,
        land=events,
        gaps=gaps,
        twist=twist,
        slip=slip,
        over=over,
        stop=stop,
        warnings=warnings,
        sat=saturated,
        quiet=quiet,
        failed=failed,
        trigger=r["guard"]["trigger_ms"],
        branch=r["guard"]["branch"],
        fork=r["guard"]["fork_ms"],
    )


def validate(d):
    keys(
        d,
        "demo source axes weight inputs stock_mass_g applied_trunk_delta_g archive_check controller reference hardware_output hardware_validated motion_permitted measured_servo_delay_ms fixed_upper_body model_sha256 python mujoco numpy workers rows",
    )
    demo = d["demo"]
    expect(
        type(demo) is bool
        and d["source"]
        == ("synthetic_demo" if demo else "manual_and_s6_format_checked")
    )
    expect(
        all(
            d[k] is False
            for k in ("hardware_output", "hardware_validated", "motion_permitted")
        )
    )
    expect(d["fixed_upper_body"] is True and d["measured_servo_delay_ms"] is None)
    expect(
        d["controller"] == "trim"
        and d["reference"] == "stock_level"
        and d["model_sha256"] == MODEL
    )
    count(d["workers"], 1, 8)
    for key in ("python", "numpy", "mujoco"):
        expect(re.fullmatch(r"\d{1,3}(\.\d{1,3}){1,3}", d[key]))
    a = d["archive_check"]
    keys(a, "match max_coordinate_difference samples tolerance")
    expect(a["match"] is True and a["samples"] == 1400 and a["tolerance"] == 1e-6)
    number(a["max_coordinate_difference"], 0, 1e-6)
    avg = mass(d["weight"], demo)
    expect(
        close(d["stock_mass_g"], BASE) and close(d["applied_trunk_delta_g"], avg - BASE)
    )
    inputs(d["inputs"], d["axes"], demo)
    expect(isinstance(d["rows"], list) and len(d["rows"]) == 18)
    groups = {}
    for row in d["rows"]:
        v = validate_row(row, avg)
        key = v["terrain"], v["mass"], v["noise"]
        expect(key not in groups)
        groups[key] = (v, row)
    rows = []
    for (terrain, case, noise), (v, row) in sorted(groups.items()):
        baseline = groups[terrain, case, "none"][1]
        v["feedbackChanged"] = row["feedback_sha256"] != baseline["feedback_sha256"]
        v["sameEvents"] = all(
            row[k] == baseline[k]
            for k in ("landings", "guard", "stop_s", "failed", "saturation_substeps")
        )
        rows.append(v)
    return dict(demo=demo, stock=BASE, input=avg, rows=rows)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Microduck · 18 组步态对照</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#152e3e;background:#f1f4f4;font:15px/1.65 "Segoe UI","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
:root{--ink:#152e3e;--muted:#506875;--line:#d9e3e5;--green:#08695d;--warm:#944307;--rose:#a13536}
h1,h2,h3,p{margin:0}h1{text-wrap:balance;font-size:clamp(25px,3.1vw,38px);letter-spacing:-.03em;line-height:1.4}h2{font-size:20px;line-height:1.45}h3{font-size:16px}
button{font:inherit;color:inherit;cursor:pointer;touch-action:manipulation}button:focus-visible,summary:focus-visible{outline:3px solid #1370a4;outline-offset:3px}
small,.hint{font-size:13px;color:var(--muted)}small{display:block}header{background:#102c3b;color:white}
.wrap{width:min(1230px,94%);margin:auto}header .wrap{padding:21px 0 30px}header p{color:#c7dbdf;margin-top:7px}
.brand,.bar,.top,.stats,.weights,.compare,.numbers,.labels{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.brand{font-weight:700;letter-spacing:.08em;font-size:13px;color:#bfe5e1}
.top,.bar,.compare{justify-content:space-between}.top{margin-bottom:21px}.brand svg{width:35px;height:30px}
.source{color:#ffd696;background:#3d4140;border-radius:5px;padding:3px 10px;font-size:13px}
.ratio{color:#8cdec9;font-size:33px;font-weight:700;line-height:1.15}.ratio span{font-size:20px;color:#d7e7e9}.ratio small{color:white;font-weight:400;text-align:right;margin-top:4px}
main{display:grid;grid-template-columns:minmax(320px,.83fr) minmax(470px,1.63fr);align-items:start;gap:18px;padding:20px 0}
.panel{min-width:0;background:white;border:1px solid var(--line);border-radius:15px;padding:22px;box-shadow:0 3px 10px #142b3906}
label,.counter{color:var(--green);font-weight:700;font-size:12px;letter-spacing:.08em}
.hint{margin:6px 0 14px}.weights,.numbers{gap:10px}.weights>div,.numbers>div{flex:1;padding:10px 12px;background:#f2f6f7;border-radius:8px}
.weights b,.numbers b{font-size:20px;line-height:1.45}.weights b{font-size:18px}.weights>div:last-child{background:#eef6f4}
.grid{display:grid;grid-template-columns:.85fr repeat(3,1fr);gap:6px;align-items:center;margin:5px 0}
.grid span,.grid small{text-align:center;font-size:13px}.terra{font-size:14px;margin-top:15px;padding-top:12px;border-top:1px solid var(--line)}
.terra small{display:inline;margin-left:6px;font-weight:400;font-size:12px}
.cell{border:1px solid transparent;border-radius:7px;padding:7px 0;font-size:13px;font-weight:700;line-height:1.4;min-height:50px}.cell span{display:block;font-size:11px;font-weight:500}
.good{color:var(--green);background:#dff4ec}.warn{color:var(--warm);background:#fff0d8}.bad{color:var(--rose);background:#fce6e5}
.cell:hover{filter:brightness(.97)}.cell[aria-pressed="true"]{outline:2px solid var(--ink);outline-offset:1px}
.foot{margin-top:16px;font-size:13px;color:var(--muted);line-height:1.7}
.badge{display:inline-block;padding:4px 10px;border-radius:6px;font-weight:700;font-size:13px}
.detail h2{margin:2px 0 8px}.note{border-left:3px solid #399587;background:#f0f7f6;padding:12px 14px;margin:7px 0 18px;font-size:14px}
.note p+p{margin-top:5px}.note small{margin-top:5px}section+section{margin-top:18px;padding-top:16px;border-top:1px solid var(--line)}
.compare{margin-bottom:7px}button.minor{background:white;font-size:13px;padding:5px 10px;border:1px solid #bacfd4;border-radius:6px;font-weight:600}
.timeline{display:grid;grid-template-columns:54px 1fr;gap:10px;align-items:center;border-radius:7px;padding:8px;margin:5px 0;background:#f6f8f9}.active{background:#eaf4f2}
.track{position:relative;height:16px;margin:7px 2px;background:repeating-linear-gradient(90deg,#bed0d5 0 1px,transparent 1px 25%);border-right:1px solid #bed0d5}
.track:before{content:"";position:absolute;top:7px;right:0;left:0;background:#a4bbc2;height:2px}
.track i{position:absolute;left:var(--x);top:8px;transform:translate(-50%,-50%);z-index:1;border-radius:50%;width:10px;height:10px;background:var(--green);border:1px solid white}
.track i.trigger{width:3px;height:17px;background:#ad530c;border:none;border-radius:0}.track i.fork{width:3px;height:17px;background:#395a9c;border:none;border-radius:0}
.track i.halt{width:10px;height:10px;background:var(--rose);border-radius:1px;transform:translate(-50%,-50%) rotate(45deg)}
.labels{justify-content:space-between;font-size:12px;color:var(--muted);gap:0}.timeline b{font-size:13px}
.scale{margin-left:72px;padding-right:8px}.legend{font-size:12px;color:#475f6b;margin:7px 0}.legend b{font-size:16px;vertical-align:middle}
.evt{display:grid;grid-template-columns:78px 1fr;gap:10px;padding:5px 0;border-bottom:1px dashed var(--line);font-size:14px}
.evt:last-child{border-bottom:none}.evt b{text-align:right}.evts{max-height:275px;overflow:auto}.evts strong{color:var(--warm)}
.numbers{margin:11px 0 10px;display:grid;grid-template-columns:repeat(4,1fr)}
.numbers>div{padding:10px}.numbers small{font-size:12px}.numbers b{font-size:18px}.numbers .alert b{color:var(--rose)}
#issues{font-size:14px;margin:6px 0}.safe{background:#e6edf0;padding:15px;border-radius:10px;font-size:14px}
details{margin:8px 0 28px;padding:18px 22px;background:#fff;border:1px solid var(--line);border-radius:12px}
summary{cursor:pointer;font-weight:700}details p{margin-top:9px}footer{text-align:center;padding-bottom:28px;color:var(--muted);font-size:13px}
@media(max-width:940px){main{grid-template-columns:1fr}.cell{font-size:14px}.cell span{display:inline;margin-left:4px}.panel{padding:18px}.weights>div{flex:1}.hint{margin:4px 0 10px}.terra{margin-top:9px;padding-top:7px}.grid{margin:3px 0}}
@media(max-width:620px){.wrap{width:94%}.top{gap:10px;margin-bottom:15px}.bar{display:block}.ratio{display:flex;align-items:baseline;gap:9px;font-size:25px;margin-top:12px}.brand{font-size:12px}.source{font-size:12px}.numbers{grid-template-columns:1fr 1fr;gap:6px}header .wrap{padding:16px 0}
.cell{padding:5px 1px;min-height:45px}.cell span{display:block;margin:0}.panel{padding:14px}.weights b{font-size:16px}main{padding:12px 0;gap:12px}h2{font-size:18px}
.grid{gap:5px;grid-template-columns:.74fr repeat(3,1fr)}.grid small{font-size:12px}.hint,.foot{font-size:13px}
.evt{grid-template-columns:65px 1fr;font-size:13px;gap:8px}.timeline{grid-template-columns:41px 1fr;gap:7px;padding:6px}
.scale{margin-left:54px}.legend{line-height:1.9}.timeline small{font-size:11px}.top svg{width:27px}.note{padding:10px}.safe{font-size:13px}
}
</style></head><body>
<header><div class="wrap"><div class="top"><div class="brand">
<svg viewBox="0 0 44 34" aria-hidden="true"><path d="M4 14h19V6q0-5 6-5h4q5 0 5 5v8h-5v7q0 9-12 9h-4Q4 30 4 14" fill="#8cdec9"/><circle cx="32" cy="7" r="2" fill="#102c3b"/><path d="M37 10h7l-2 4h-5zM12 31h9v3h-9zM25 31h9v3h-9z" fill="#f3b368"/></svg>
MICRODUCK &nbsp; / &nbsp; F00 离线实验</div><div id="source" class="source"></div></div>
<div class="bar"><div><h1>质量和静置扰动，哪个改变了步态？</h1><p>固定上身 · 3 种地面 · 2 种质量 · 3 种角速度输入</p></div><div class="ratio" id="score"></div></div></div></header>
<noscript>需要启用浏览器本地脚本。也可以打开同目录的 readout.md 查看对照表。</noscript>
<main class="wrap"><article class="panel">
<div class="counter">01　选择工况</div><h2>点一格，看这一组怎么走</h2>
<p class="hint">先点同地面的两个「无」，看质量影响。再沿一行切到 A、B，看两轮静置扰动改变了什么。</p>
<div id="weights" class="weights"></div>
<div id="matrix"></div><div class="foot">黑框表示当前选择。数字是有效落地次数。即使走完四步，也还要检查间隔、扭转、滑移和限矩。</div>
</article><article id="detail" class="panel detail">
<div class="compare"><div class="counter">02　查看本组</div><div><button id="back" type="button" class="minor">返回选组</button> <button id="switch" type="button" class="minor"></button></div></div>
<div class="bar"><h2 id="heading"></h2><span id="outcome" class="badge"></span></div>
<div class="note" aria-live="polite" id="finding"></div>
<section><h3>两种质量的事件时间线</h3><div class="legend"><b style="color:#08695d">●</b> 落地　<b style="color:#ad530c">│</b> 触发　<b style="color:#395a9c">│</b> 指令分叉　<b style="color:#a13536">◆</b> 越界停算</div>
<div id="ticks"></div><div id="timescale" class="labels scale"></div>
<small>同一时间刻度，仅覆盖本组两行已记录的关键事件。后续是否安静另看尾段检查。</small>
</section><section><h3>按时间读这一组</h3><div class="evts" id="events"></div></section>
<section><h3>分清限矩和停算</h3><div id="numbers" class="numbers"></div>
<p id="issues"></p><small>限矩只给累计子步数，每个子步 0.5 ms。不能还原第一次限矩的时刻、持续时长或具体关节。</small></section>
<section><div class="safe" id="next"></div></section></article></main>
<div class="wrap"><details><summary>读图规则与七项筛查</summary>
<p>固定上身模型把输入质量与原质量之差全部加在躯干，不调整躯干局部质心。A、B 分别表示去掉前三秒估计偏置后，按时间取最近过去样本得到的静置角速度残余。「无」不增加这一扰动。</p>
<p>七项要求为完整 14 秒且无仿真警告和越界、四步左右交替、每步至少 20 mm、三个间隔均不超过 700 ms、最大扭转不超过 0.5°、最大滑移不超过 2 mm、从未限矩。步距取落地时两脚参考点的前后差，首步无间隔。</p>
<p>角速度偏差连续 5 拍超过 1.2°/s 后，控制器选择仍有共同历史的分支。触发时刻和指令第一次不同的时刻分开标记。提前收步可能保住直立，但不能算完成四步。尾静只评估最后一秒的双脚载荷和姿态，独立于七项。</p>
<p>这张图读取摘要并重核字段和状态之间的一致性，不能验证文件来源、原始运动轨迹、动态噪声、通信延迟或实物重心。不包含实机动作或放行指令。</p></details>
<footer>离线分析专用　·　未验证真实 R2　·　不可据此通电或行走</footer></div>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const $=id=>document.getElementById(id),d=JSON.parse($("data").textContent);
const labels={level:"平地",pulse:"W28",strip:"低摩擦带",stock:"原质量",input:"输入质量",none:"无",A:"A 轮",B:"B 轮"};
const notes={level:"均匀地面",pulse:"短时摩擦下降",strip:"局部较滑"};
const branches={strip:"两步收步",trim:"微调",pulse:"备用动作"};
const issues={completed_14s:"未完整运行或有警告",four_alternating:"未完成交替四步",every_step_20mm:"步距不足或缺失",interval_max_700ms:"间隔超时或不足三个",twist_max_half_degree:"扭转超限或未计分",slip_max_2mm:"滑移超限或未计分",no_saturation:"触及力矩上限"};
const fmt=(v,n=3)=>v==null?"未计分":v.toFixed(n);
const txt=(id,v)=>$(id).textContent=v;
const get=(t,m,n)=>d.rows.find(r=>r.terrain===t&&r.mass===m&&r.noise===n);
const alt=m=>m==="stock"?"input":"stock";
const key=r=>r.terrain+"-"+r.mass+"-"+r.noise;
const outcome=r=>r.stop!==null?["bad","越界停算"]:r.warnings?["bad","有警告"]:!r.failed.length?["good","七项通过"]:r.sat?["bad","触及限矩"]:r.branch==="strip"&&r.land.length<4?["warn","收步"]:["warn","需复查"];
const selected=()=>get(state.terrain,state.mass,state.noise);
let state=get("level","input","none");
txt("source",d.demo?"全为模拟练习 · 禁止当作实测":"手填质量 + 静置记录 · 仅文件检查");
$("score").innerHTML=`${d.rows.filter(r=>!r.failed.length).length}<span> / 18</span><small>满足七项的组数</small>`;
$("weights").innerHTML=["stock","input"].map(m=>`<div><small>${labels[m]}</small><b>${fmt(d[m])} g</b></div>`).join("");
for(const terrain of ["level","pulse","strip"]){
 const group=document.createElement("div");
 group.innerHTML=`<h3 class="terra">${labels[terrain]}<small>${notes[terrain]}</small></h3><div class="grid"><span>残余</span><span>无</span><span>A</span><span>B</span></div>`;
 for(const mass of ["stock","input"]){
  const line=document.createElement("div");line.className="grid";
  line.innerHTML=`<small>${mass==="stock"?"原":"输入"}</small>`;
  for(const noise of ["none","A","B"]){
   const r=get(terrain,mass,noise),btn=document.createElement("button"),[tone,summary]=outcome(r);
   btn.className="cell "+tone;btn.type="button";btn.id=key(r);
   btn.setAttribute("aria-label",`${labels[terrain]}，${labels[mass]}，残余${labels[noise]}，${r.land.length}步，${summary}`);
   btn.innerHTML=`${r.land.length} 步<span>${summary}</span>`;
   btn.onclick=()=>{state=r;render();if(matchMedia("(max-width:940px)").matches)$("detail").scrollIntoView({block:"start"})};
   line.append(btn);
  }group.append(line);
 }$("matrix").append(group);
}
$("back").onclick=()=>{$(key(state)).focus();$(key(state)).scrollIntoView({block:"center"})};
$("switch").onclick=()=>{state=get(state.terrain,alt(state.mass),state.noise);render()};


function events(r){
 const v=r.land.map((e,i)=>{
  const gap=i===0?"首步":`间隔 ${r.gaps[i-1]} ms`;
  const fail=e.length_mm<20||r.gaps[i-1]>700||(i>0&&r.land[i-1].side===e.side);
  return {type:"land",ms:e.ms,notice:fail,msg:`第 ${i+1} 步　${e.side==="R"?"右":"左"}脚 ${fmt(e.length_mm,5)} mm · ${gap}`};
 });
 if(r.trigger!==null)v.push({type:"trigger",ms:r.trigger,notice:true,msg:r.branch?"偏差已连续超过阈值，选择"+branches[r.branch]+"分支":"偏差已触发，但错过全部分支窗口"});
 if(r.fork!==null&&(!r.stop||r.fork<r.stop*1000))v.push({type:"fork",ms:r.fork,msg:"指令从此时起与原轨迹不同"});
 if(r.over!==null)v.push({type:"over",ms:r.over,notice:true,msg:"首次扭转超过 0.5°"});
 if(r.stop!==null)v.push({type:"halt",ms:Math.round(r.stop*10000)/10,notice:true,msg:"模型越界，仿真提前终止"});
 return v.sort((a,b)=>a.ms-b.ms);
}
function timeline(a,b){
 const group=[a,b],ev=group.map(events),times=ev.flat().map(e=>e.ms);
 const start=times.length?Math.max(0,Math.floor((Math.min(...times)-100)/500)*500):0;
 const end=times.length?Math.max(start+500,Math.ceil((Math.max(...times)+100)/500)*500):14000;
 $("ticks").innerHTML=group.map((r,i)=>{
  const marks=ev[i].filter(e=>e.type!=="over").map(e=>`<i aria-hidden="true" class="${e.type}" style="--x:${100*(e.ms-start)/(end-start)}%" title="${e.ms} ms · ${e.msg}"></i>`).join("");
  return `<div class="timeline ${r===state?"active":""}"><div><b>${i?"输入":"原"}</b><small>${r.land.length} 步</small></div><div><div class="track">${marks}</div><small>${r.trigger===null?"未触发":"触发 "+r.trigger+" ms"}　${r.stop===null?"未越界停算":"停算 "+r.stop+" s"}</small></div></div>`;
 }).join("");
 $("timescale").innerHTML=[0,.25,.5,.75,1].map(k=>`<span>${(start+k*(end-start))/1000} s</span>`).join("");
}
function render(){
 const r=selected(),peer=get(r.terrain,alt(r.mass),r.noise),now=events(r);
 for(const row of d.rows)$(key(row)).setAttribute("aria-pressed",String(row===r));
 txt("switch","切到"+labels[peer.mass]);
 txt("heading",labels[r.terrain]+" · "+labels[r.mass]+" · "+(r.noise==="none"?"无残余":labels[r.noise]));
 const [tone,summary]=outcome(r);$("outcome").className="badge "+tone;txt("outcome",summary);
 const first=now.find(e=>e.notice);
 const noNoise=get(r.terrain,r.mass,"none");
 const observed=first?`${first.ms} ms，${first.msg}。`:"没有带时间戳的触发、越界或落地异常。";
 const compare=`同一角速度条件下，${labels[r.mass]}落地 ${r.land.length} 次，${labels[peer.mass]} ${peer.land.length} 次。`;
 const variants=r.noise==="none"?["A","B"].map(n=>get(r.terrain,r.mass,n)):[r];
 const same=variants.every(v=>v.sameEvents),changed=variants.every(v=>v.feedbackChanged);
 let residual=(r.noise==="none"?"A、B":labels[r.noise])+"与无残余对照";
 residual+=same?(changed?"的反馈序列不同，分支、落地摘要和限矩计数一致。":"的分支、落地摘要和限矩计数一致。"):"存在分支、落地或筛查结果差异。";
 $("finding").innerHTML=`<p><b>最早可定位的信号</b>　${observed}</p><p>${compare}${residual}</p><small>先后顺序不能证明因果。摘要一致也无法证明每一帧都相同。</small>`;
 timeline(get(r.terrain,"stock",r.noise),get(r.terrain,"input",r.noise));
 $("events").innerHTML=now.length?now.map(e=>`<div class="evt"><b>${e.ms} ms</b><span>${e.notice?"<strong>"+e.msg+"</strong>":e.msg}</span></div>`).join(""):"没有可定位的事件。";
 $("events").scrollTop=0;
 const metrics=[["最大扭转 °",fmt(r.twist,6),r.failed.includes("twist_max_half_degree")],
 ["最大滑移 mm",fmt(r.slip,6),r.failed.includes("slip_max_2mm")],
 ["限矩子步",r.sat,r.sat>0],["末秒静止筛查",r.quiet===null?"未判定":r.quiet?"通过":"未通过",r.quiet===false]];
 $("numbers").innerHTML=metrics.map(([label,value,bad])=>`<div class="${bad?"alert":""}"><small>${label}</small><b>${value}</b></div>`).join("");
 const msg=r.failed.length?r.failed.map(k=>issues[k]).join("，")+"。":"本组满足七项，不等于可持续行走。";
 txt("issues",msg+(r.warnings?"仿真出现 "+r.warnings+" 条警告。":"")+(r.stop!==null?"仿真越界提前终止，不是主动停车。":r.sat?"未因越界提前停算。":"没有发生越界停算。"));
 let next=r.stop!==null||r.warnings?"先检查越界或警告，保留失败记录。不能把后续缺失的数据补成成功。":
 r.noise!=="none"&&!same?"先回看相同质量下的无残余组，再核对两轮静置记录和传感器固定。":
 noNoise.failed.length&&r.mass==="input"&&!get(r.terrain,"stock","none").failed.length?"无残余时改变质量就能复现失败。优先核对整机称重和躯干惯量假设，勿先放宽保护阈值。":
 r.branch==="strip"?"收步是保护性动作。检查是否需要更低风险的轨迹，不要把两步停住算成完成四步。":
 "换另一种质量和地面复查。即使本组过关，也不能说明真实机器人允许走动。";
 txt("next","接下来　"+next+(d.demo?" 当前为模拟练习，虚拟时钟警告只在练习中保留。":" 记录仅做一致性检查。"));
}
render();
</script></body></html>"""


def safe_file(path, suffix, existing):
    path = path.absolute()
    expect(
        path.suffix.lower() == suffix and path.is_relative_to(ROOT),
        "路径或扩展名不符合约定。",
    )
    rel = path.relative_to(ROOT)
    expect(
        len(rel.parts) >= 2
        and rel.parts[0] in ("runs", "private")
        and ".." not in rel.parts,
        "只接受本仓库 runs/ 或 private/ 下的报告和页面。",
    )
    here = ROOT
    for bit in rel.parts:
        here = here / bit
        expect(
            not here.is_symlink() and not getattr(here, "is_junction", lambda: False)(),
            "拒绝符号链接或目录联接。",
        )
    expect(path.resolve() == path and path.parent.is_dir(), "请使用既有的真实目录。")
    if existing:
        expect(
            path.is_file()
            and path.stat().st_nlink == 1
            and 0 < path.stat().st_size <= 2_000_000,
            "报告文件无效或过大。",
        )
    else:
        expect(not path.exists(), "目标已存在，请另选文件名。")
    return rel.parts[0]


def build(report, out):
    scope = safe_file(report, ".json", True)
    expect(
        safe_file(out, ".html", False) == scope, "输入与输出不能跨越练习和实测目录。"
    )
    data = validate(
        json.loads(report.read_text(encoding="utf8"), object_pairs_hook=unique)
    )
    expect(
        scope == ("runs" if data["demo"] else "private"),
        "报告来源和目录不一致。实测严禁离开 private/。",
    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    with out.open("x", encoding="utf8") as stream:
        stream.write(PAGE.replace("__DATA__", payload))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="把 field_trial 的 18 组结果生成离线对照页。", allow_abbrev=False
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        build(args.report, args.out)
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        ArithmeticError,
        IndexError,
        RuntimeError,
    ) as e:
        message = (
            str(e)
            if type(e) is ValueError
            else "文件或格式异常，请核对输入、版本和权限。"
        )
        print("STOP  未生成有效对照页。" + message, file=sys.stderr)
        return 2
    print("离线对照页已生成。请在浏览器本地打开。此页不提供实机运动许可。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

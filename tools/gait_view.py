"""Create a local, self-contained HTML viewer for sim.study results. No devices."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

TERRAINS = ("level", "pulse", "strip")
MODES = (
    "trim",
    "guarded",
    "nominal",
    "archive",
    "candidate",
    "settle",
    "protected",
    "third",
)
CHECKS = (
    "completed_14s",
    "four_alternating",
    "every_step_20mm",
    "interval_max_700ms",
    "twist_max_half_degree",
    "slip_max_2mm",
    "no_saturation",
)
COLUMNS = (
    "state_ms contact_and_gyro_ms x_mm y_mm z_mm tilt_deg left_N right_N "
    "gyro_x_dps gyro_y_dps gyro_z_dps max_abs_motor_Nm com_x_mm com_y_mm com_z_mm"
).split()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def number(x, nullable=False):
    if nullable and x is None:
        return None
    require(type(x) in (float, int) and math.isfinite(x) and abs(x) < 1e10, "无效数值")
    return x


def count(x):
    require(type(x) is int and x >= 0, "计数必须是非负整数")
    return x


def read_csv(folder, source):
    csv_path = folder / "motion.csv"
    require(csv_path.stat().st_size < 2_000_000, "轨迹过大")
    raw = csv_path.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == source["trace_sha256"],
        "轨迹校验值不匹配，重新导出",
    )
    reader = csv.reader(io.StringIO(raw.decode("utf8")), strict=True)
    require(next(reader, None) == COLUMNS, "motion.csv 表头不匹配")
    data = []
    for i, row in enumerate(reader):
        require(len(row) == len(COLUMNS) and i < 1400, "轨迹行列数不匹配")
        v = [number(float(x)) for x in row]
        require(v[0] == i * 10 + 0.5 and v[1] == i * 10, "采样时标不连续")
        require(min(v[5], v[6], v[7], v[11]) >= 0, "负载或力矩数据无效")
        if i == 0:
            x0, y0 = v[2], v[3]
        data.append(
            [
                round(v[2] - x0, 6),
                round(v[3] - y0, 6),
                v[6],
                v[7],
                v[5],
                v[11],
                v[4],
                v[14],
            ]
        )
    require(bool(data), "没有轨迹帧")
    return data


def validate_result(out, data):
    n = count(out["samples"])
    require(n == len(data), "帧数与报告不符")
    duration = (n - 1) * 10 + 0.5
    stop = number(out["stop_s"], True)
    require(
        (stop is None and n == 1400)
        or (stop is not None and abs(stop * 1000 - duration) < 0.051),
        "提前退出时标不符",
    )
    fields = ("dx_mm", "dy_mm", "peak_abs_motor_Nm", "peak_tilt_deg", "mass_kg")
    stats = {k: number(out[k]) for k in fields}
    for name, val in (
        ("dx_mm", data[-1][0]),
        ("dy_mm", data[-1][1]),
        ("peak_abs_motor_Nm", max(r[5] for r in data)),
        ("peak_tilt_deg", max(r[4] for r in data)),
    ):
        require(abs(stats[name] - val) < 0.00002, "报告数值与轨迹不符")
    require(stats["mass_kg"] > 0, "质量无效")
    require(count(out["saturation_substeps"]) <= 20 * n, "饱和计数错误")
    stats.update(
        stop_s=stop,
        warnings=count(out["warnings"]),
        saturation_substeps=count(out["saturation_substeps"]),
    )
    stats["first_twist_over_ms"] = number(out["first_twist_over_ms"], True)
    for k in ("peak_twist_deg", "peak_slip_mm"):
        stats[k] = number(out[k], True)
        require(stats[k] is None or stats[k] >= 0, "支撑数据无效")
    events = []
    for event in out["landings"]:
        t, side = count(event["ms"]), event["side"]
        require(
            side in ("R", "L")
            and t < (n * 10 if stop is None else duration + 0.5)
            and (not events or events[-1][0] <= t),
            "落脚时标或方向错误",
        )
        events.append([t, side, number(event["length_mm"])])
    gaps = [b[0] - a[0] for a, b in zip(events, events[1:])]
    require(gaps == out["intervals_ms"], "步间隔与落脚时标不符")
    twist = out["twist_screen"]
    require(
        twist in ("within", "over", "unscored")
        and ((twist == "unscored") == (stats["peak_twist_deg"] is None)),
        "扭转状态不符",
    )
    peak = stats["peak_twist_deg"]
    require(
        peak is None or (peak <= 0.5 if twist == "within" else peak >= 0.5),
        "扭转判据与峰值不匹配",
    )
    t = stats["first_twist_over_ms"]
    require(
        (t is not None) == (twist == "over") and (t is None or 0 <= t < n * 10),
        "扭转超限时标不符",
    )
    slip = stats["peak_slip_mm"]
    derived = [
        n == 1400 and stop is None and stats["warnings"] == 0,
        "".join(e[1] for e in events) in ("RLRL", "LRLR"),
        bool(events) and all(e[2] >= 20 for e in events),
        len(gaps) == 3 and max(gaps) <= 700,
        twist == "within",
        slip is not None and slip <= 2,
        stats["saturation_substeps"] == 0,
    ]
    require(
        all(out["screen"][k] is v for k, v in zip(CHECKS, derived))
        and out["all_listed_checks"] is all(derived),
        "七项判据与报告不符",
    )
    stats.update(events=events, checks=derived, frames=data)
    return stats


def read_case(folder):
    p = folder / "result.json"
    require(p.stat().st_size < 256_000, "结果文件过大")
    src = json.loads(p.read_text(encoding="utf8"))
    require(
        src["source"] == "offline_simulation" and src["hardware_output"] is False,
        "只接受 sim.study 离线仿真",
    )
    require(src["terrain"] in TERRAINS and src["mode"] in MODES, "不支持的场景或模式")
    data = read_csv(folder, src)
    result = validate_result(src["outcome"], data)
    result.update(
        mode=src["mode"],
        terrain=src["terrain"],
        mu=number(src.get("mu", 0.8)),
        noise=number(src.get("noise_dps", 0.0)),
        pulse_mu=number(src.get("pulse_mu", 0.619401)),
        pulse_shift_ms=number(src.get("pulse_shift_ms", 0)),
        delay=count(src.get("delay_ms", 0)),
        reference=count(src.get("reference_delay_ms", 0)),
        seed=count(src.get("seed", 7)),
    )
    require(
        isinstance(src["mujoco"], str)
        and re.fullmatch("[0-9A-Za-z.+-]{1,30}", src["mujoco"]),
        "版本格式不符",
    )
    result.update(mujoco=src["mujoco"], trace=src["trace_sha256"])
    if src["mode"] in ("guarded", "trim"):
        guard = src["guard"]
        require(
            guard["branch"] in (None, "trim", "pulse", "strip")
            and type(guard["too_late"]) is bool,
            "分支无效",
        )
        result.update(
            branch=guard["branch"],
            too_late=guard["too_late"],
            trigger=number(guard["trigger_ms"], True),
            fork=number(guard["fork_ms"], True),
        )
    if src["mode"] in ("protected", "settle", "third"):
        guard = src["switch"]
        trigger = number(guard["trigger_ms"], True)
        fork = number(guard["fork_ms"], True)
        switched = guard["switched"]
        late = guard["too_late"]
        require(
            type(switched) is bool
            and type(late) is bool
            and (trigger is not None) == (switched or late)
            and not (switched and late)
            and switched == (fork is not None)
            and (trigger is None or 0 <= trigger < len(data) * 10)
            and (fork is None or trigger <= fork < 14000),
            "收步请求与切换时标无法对应",
        )
        if trigger is not None:
            last = 5210 if src["mode"] == "third" else 4330
            require(
                trigger % 10 == 0
                and late == (trigger > last)
                and fork == (None if late else 4350 if trigger <= 4330 else 5230),
                "触发时标不属于所选收步窗口",
            )
        if src["mode"] == "third":
            require(
                guard["planned_steps"] in (2, 3, 4)
                and guard["planned_steps"] == ({4350: 2, 5230: 3, None: 4}.get(fork))
                and trigger == number(src["request_ms"], True),
                "第二收步窗口和落脚数不对应",
            )
        result.update(
            trigger=trigger,
            fork=fork,
            branch=("third" if fork == 5230 else "strip") if switched else None,
            too_late=late,
        )
    if src["mode"] == "archive":
        match = src["comparison"]["match"]
        require(type(match) is bool, "无法读取历史复算状态")
        result.update(archive_match=match)
    return result


def collect(roots):
    groups = []
    require(1 <= len(roots) <= 36, "请选择 1 到 36 个输入目录")
    for idx, root in enumerate(roots, 1):
        leaves = (
            [root]
            if (root / "result.json").is_file() or (root / "motion.csv").is_file()
            else [root / k for k in TERRAINS if (root / k).is_dir()]
        )
        require(leaves, f"第 {idx} 个目录下没有 sim.study 输出")
        for folder in leaves:
            try:
                case = read_case(folder)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                csv.Error,
                OverflowError,
            ) as e:
                raise ValueError(f"第 {idx} 个目录的仿真记录不完整或不一致。{e}") from e
            require(
                folder == root or folder.name == case["terrain"],
                "地面子目录与记录不一致",
            )
            groups.append(dict(source_no=idx, **case))
    require(1 <= len(groups) <= 36, "每页请选 1 到 36 组仿真")
    return groups


def make(roots, dest):
    require(dest.suffix.lower() == ".html", "输出请用 .html 文件")
    if dest.exists():
        raise FileExistsError("请选择新的输出文件名，保留旧报告")
    groups = collect(roots)
    payload = json.dumps(
        groups, allow_nan=False, ensure_ascii=True, separators=(",", ":")
    ).replace("<", r"\u003c")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(PAGE.replace("__CASES__", payload))
    return len(groups)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "inputs", nargs="+", type=Path, help="sim.study 输出目录，可附对照目录"
    )
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args(argv)
    try:
        n = make(a.inputs, a.out)
    except (OSError, ValueError) as error:
        cli.error(str(error))
    print(f"已生成 {n} 组离线轨迹。用浏览器打开 HTML，逐组查看七项结果。")


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Microduck · 四步回放</title>
<style>
:root{--ink:#112c43;--muted:#51687a;--line:#d6e0e4;--paper:#f1f5f6;--sea:#007568;--blue:#235bb0;--rust:#a53c22;--pale:#def4eb;--warn:#fff0e7;--yellow:#e4ab37}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0}h1{font-size:26px;letter-spacing:.02em}h2{font-size:18px;line-height:1.5}
button,select{border:1px solid #bacbd2;border-radius:7px;background:white;color:var(--ink);padding:7px 11px;font:inherit;font-size:14px;cursor:pointer}
button:hover:not(:disabled),select:hover{background:#e7f2f3;border-color:#70a2aa}button:disabled{cursor:default;color:#899ba6;border-color:#e1e8eb}
button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid var(--yellow);outline-offset:2px}
button[aria-pressed=true],button.primary{background:var(--ink);color:white;border-color:var(--ink)}button[aria-pressed=true]:hover:not(:disabled),button.primary:hover:not(:disabled){background:#265074}
header{background:var(--ink);color:white}.width{max-width:1300px;margin:auto;padding:0 24px}
header .width,nav,.line,.row,.wrap{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header .width{min-height:88px;padding-top:14px;padding-bottom:14px;gap:15px}
.brand{font-size:12px;letter-spacing:.19em;color:#92e1d4;font-weight:700;display:block;line-height:1.3}
.off{margin-left:auto;color:#d0e4eb;text-align:right;font-size:13px}
.off strong{color:white;display:block}
.logo{width:48px;height:48px}
main{padding-bottom:24px}nav{justify-content:space-between;padding:18px 0 12px;gap:12px}
#terrains{display:flex;flex-wrap:wrap;gap:8px}#terrains button{font-weight:600}
#terrains .lamp{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--sea);margin-right:7px}
#terrains .lamp.bad{background:#ce5b31}#terrains [aria-pressed=true] .lamp{background:#85e4c5}
#terrains [aria-pressed=true] .lamp.bad{background:#ffae77}
label{color:var(--muted);font-size:14px}#modes{max-width:100%;margin-left:6px;min-width:160px}
.verdict{display:flex;align-items:center;gap:14px;border:1px solid #b1d9cc;border-left:4px solid var(--sea);background:var(--pale);padding:11px 16px;border-radius:7px;margin:0 0 12px}
.verdict.bad{border-color:#efc7b3;border-left-color:var(--rust);background:var(--warn)}
#verdict{color:var(--sea);font-size:17px;flex-shrink:0}.bad #verdict{color:var(--rust)}#reason{font-size:14px}
.sheet,.metric{border:1px solid var(--line);border-radius:11px;background:white}
.metric{padding:12px 18px}.metric b{display:block;font-size:27px;letter-spacing:-.02em;font-weight:650;line-height:1.3}.unit{font-size:14px;font-weight:500;color:var(--muted);margin-left:4px}
.sub,.micro{font-size:13px;color:var(--muted)}.micro{font-size:12px}
.metricgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:14px}
.board{display:grid;grid-template-columns:minmax(0,2.2fr) minmax(315px,1fr);gap:14px;align-items:stretch}
.sheet{padding:18px 20px;min-width:0}.line{justify-content:space-between}
#graph{width:100%;height:249px;display:block;cursor:crosshair;touch-action:pan-y}
#slider{display:block;margin:4px 0 12px;width:100%;accent-color:var(--sea)}
#view{max-width:100%}
.readout{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:7px;padding:10px 0 2px;font-size:14px;font-weight:600}
#clock{font:600 15px/1.4 Consolas,monospace}#legend{display:flex;flex-wrap:wrap;gap:12px}
.keys{display:flex;flex-wrap:wrap;gap:7px}.keys button,.keys select{font-size:13px;padding:6px 10px;min-height:34px}
#notice{margin-top:12px;font-size:13px;color:var(--muted);min-height:21px}
.footline{display:flex;align-items:center;gap:6px}
#events{display:grid;gap:7px;margin:12px 0}.event{display:grid;gap:10px;align-items:center;grid-template-columns:35px 1fr auto;width:100%;text-align:left;padding:9px 10px;border-color:var(--line)}
.event[aria-pressed=true]{color:var(--ink);border-color:var(--sea);background:#ebf8f4;box-shadow:inset 3px 0 var(--sea)}
.event[aria-pressed=true]:hover:not(:disabled){background:#daf0ed}
.event b{font-size:15px}.event .distance{text-align:right;font-weight:650;font-size:16px}.event .sub{display:block;font-weight:400}.foot{display:grid;place-items:center;width:32px;height:40px;border-radius:15px 15px 9px 9px;color:white;font-weight:700;background:var(--blue)}.foot.L{background:var(--sea)}
.badtext{color:var(--rust)!important}.oktext{color:var(--sea)}
#events:empty:after{content:'没有满足离地与接触判据的落脚。查看下方提前退出与力矩项。';font-size:14px;padding:17px;background:var(--warn);color:var(--rust);border-radius:8px}
.explain{border-top:1px solid var(--line);padding-top:10px;font-size:13px;color:var(--muted)}
#branch{margin:6px 0 0}
#checks{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:8px;margin-top:12px}
.judge{padding:11px;background:#eff8f5;border-radius:8px;min-height:88px;overflow-wrap:anywhere}
.judge.bad{background:var(--warn)}.judge span{display:block;font-size:13px;font-weight:500}
.judge b{display:block;font-size:16px;font-weight:650;line-height:1.6;color:var(--sea)}.judge.bad b{color:var(--rust)}
.judge small{display:block;font-size:12px;color:var(--muted)}.panel{margin-top:14px}
.jump{font-size:13px;color:var(--blue);background:none;border:none;padding:3px;text-decoration:underline;text-underline-offset:3px}
details{margin:14px 0 24px}summary{cursor:pointer;font-weight:650}details p{font-size:14px;max-width:100ch;margin:9px 0;color:#365568}
#trace{font:12px/1.5 Consolas,monospace;word-break:break-all;color:var(--muted)}
#provenance{margin-top:12px}
@media(max-width:990px){.board{grid-template-columns:1fr}#events{grid-template-columns:repeat(auto-fit,minmax(230px,1fr))}.metricgrid{gap:7px}.metric{padding:10px}.metric b{font-size:23px}#graph{height:230px}}
@media(max-width:650px){body{font-size:14px}.width{padding-left:12px;padding-right:12px}
 h1{font-size:21px}h2{font-size:17px}.off{font-size:12px;max-width:141px}.logo{display:none}.brand{font-size:10px}header .width{gap:7px}
 .sheet{padding:14px}.metricgrid{grid-template-columns:1fr 1fr}.verdict{align-items:start;flex-direction:column;gap:2px;padding:10px}
 #terrains{gap:6px}#terrains button{font-size:13px;padding:7px 9px}#graph{height:195px}#legend{font-size:13px;gap:7px}
 #modes{max-width:75vw}.keys{gap:5px}#events{grid-template-columns:1fr}.metric b{font-size:22px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style>
</head>
<body>
<header><div class="width">
<svg class="logo" aria-hidden="true" viewBox="0 0 48 48"><g fill="none" stroke="#82dfc9" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 27h8l4-12 6 19 5-12 4 5h12"/><rect x="2" y="3" width="44" height="42" rx="11"/></g></svg>
<div><span class="brand">MICRODUCK  /  F00</span><h1>四步回放</h1></div>
<div class="off"><strong>离线仿真 · 无硬件输出</strong>固定上身，十个腿轴</div>
</div></header>
<main class="width">
<noscript>此页需要浏览器允许本地 JavaScript，无需网络连接。</noscript>
<nav><div id="terrains" aria-label="选择地面"></div><label>参考方式<select id="modes"></select></label></nav>
<div class="verdict" id="banner" role="status"><b id="verdict"></b><span id="reason"></span></div>
<div class="metricgrid" id="metrics"></div>
<div class="board">
<section class="sheet">
<div class="line"><h2>动作时间轴</h2><select id="view" aria-label="选曲线"><option value="0">机身前移与侧移 / mm</option><option value="1">左右足底载荷 / N</option><option value="2">机身倾角 / °</option><option value="3">十轴力矩峰值 / N·m</option><option value="4">机身与质心高度 / mm</option></select></div>
<div class="readout"><span id="clock"></span><div id="legend"></div></div>
<canvas id="graph" aria-label="时序数据。下方滑块与按钮可逐帧读取。"></canvas>
<input type="range" min="0" step="1" value="0" id="slider" aria-label="选择轨迹帧">
<div class="keys">
<button id="play" class="primary">播放</button><select id="speed" aria-label="播放速度"><option value=".25">0.25×</option><option value=".5" selected>0.5×</option><option value="1">1×</option><option value="2">2×</option></select>
<button id="prev">上一帧</button><button id="next">下一帧</button>
<button id="first">回到开头</button><button id="focus">放大落脚段</button>
</div>
<div id="notice" aria-live="off"></div>
</section>
<section class="sheet">
<div class="line"><h2>落脚记录</h2><div class="footline"><button id="back" aria-label="上次落脚">上一步</button><button id="forward" aria-label="下次落脚">下一步</button></div></div>
<p class="sub">点任一步，跳到最近采样帧。</p><div id="events"></div>
<div class="explain">左右按机器人自身方向。步距是落地脚在前进方向领先另一脚的距离。第一步不算间隔。图上的数字标记只表示顺序。<p id="branch"></p></div>
</section>
</div>
<section class="sheet panel"><div class="line"><h2>整段筛查</h2><span class="sub">七项均满足时才计四步达标。</span></div>
<div id="checks"></div>
<div id="provenance" class="sub"></div>
</section>
<details class="sheet"><summary>怎么看这张图？展开查看手册与记录来源</summary>
<p><b>先选地面，再看红色项。</b> 如果有多组参考，可选同一地面逐个对照。彩色虚线和上方数字指向实际落脚时刻，竖直实线是当前采样帧。下拉菜单末尾显示对应的输入目录序号。用滑块或点曲线跳转，聚焦滑块后可用左右方向键逐帧检查。</p>
<p><b>时间有两种精度。</b> 每 10 ms 保存一条轨迹，机身状态取该时刻后 0.5 ms，载荷取该时刻。落脚和支撑段以 1 ms 样本判读。落脚时刻与界面最近轨迹帧可能相差约 5 ms。图中的折线仅连接已有采样点。末帧在 13.9905 s 的完整试验共解算 14 s。</p>
<p><b>观察载荷。</b> 模型中，足底最低点离地至少 2 mm 且该脚载荷低于 1 N 连续至少 80 ms，之后 400 ms 内再次超过 1 N 才记落脚。载荷曲线本身不足以复算离地高度。四个落脚应当左右交替，只有三个相邻间隔。</p>
<p><b>不用位移代替步距。</b> 机身移动按首条状态作差，曲线和汇总可能因输出位数有微小差别。支撑扭转、滑移只显示整段峰值，原记录未提供逐帧值。力矩曲线是每个控制区间内十轴绝对力矩峰值，不能仅从峰值推算饱和。饱和计数是至少一个轴需求超限的 0.5 ms 子步数。</p>
<p><b>区分三件事。</b> 切入短参考，只表示转到预先记录的两步动作。提前退出，表示倾角大于 30° 或机身高度低于 145 mm 时中断模型。两者都不证明实机能急停。只做仿真回放，未测真实脚垫、轴向、限位、关节碰撞、线束、温升或电源。</p>
<p><b>参考方式。</b> archive 复放归档轨迹，nominal 固定平地参考，guarded 用角速度残差切换备用分支，trim 加入在 W28 上选定的局部修正。candidate 是无反馈的离线四步，绕过原有收步切换，仅作对照。settle 是指定窗口的短参考试验。protected 用当前与过去的角速度尝试保护性收步。third 以指定请求时刻验证第二收步窗口。都不能控制实物。复现历史失败也可能是有效的复算。</p>
<p id="origin"></p><div id="trace"></div>
</details>
</main>
<script id="data" type="application/json">__CASES__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), data=JSON.parse($("data").textContent);
const terrainNames={level:"平地",pulse:"摩擦突降",strip:"低摩擦条带"}, modes={third:"第二收步窗口",protected:"带收步保护试验",candidate:"定时四步对照",settle:"定时收步对照",trim:"局部修正",archive:"历史复放",guarded:"反馈切换",nominal:"固定参考"};
const checks=["完成 14 秒","交替落脚","最短一步","最长间隔","支撑扭转","支撑滑移","力矩饱和"];
const c1="#007568",c2="#235bb0",ink="#112c43",sub="#526b7d";
const views=[
 [[0,"前移","mm",c1,2],[1,"侧移","mm",c2,2]],
 [[2,"左脚","N",c1,2],[3,"右脚","N",c2,2]],
 [[4,"倾角","°",c2,3]], [[5,"力矩","N·m",c1,4]],
 [[6,"机身","mm",c2,2],[7,"质心","mm",c1,2]]
];
let g,frame=0,from=0,to=0,selected=-1,playing=false,raf=null,focused=false,start=0,base=0;
const fmt=(n,k=2)=>n==null?"无数据":n.toFixed(k), evtime=t=>fmt(t/1000,3)+" s";
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v)), at=(t)=>clamp(Math.round((t-.5)/10),0,g.frames.length-1);
const ok=h=>h.archive_match!==false&&h.checks.every(Boolean), gap=i=>i>0?g.events[i][0]-g.events[i-1][0]:null;
const mk=(tag,cls="",txt="")=>{let e=document.createElement(tag);e.className=cls;e.textContent=txt;return e};
const press=(node,on)=>node.setAttribute("aria-pressed",String(on));
function selectTrial(i){
 pause();g=data[i];frame=0;selected=-1;focusWindow(false);
 const allT=$("terrains"),sel=$("modes");
 allT.replaceChildren();sel.replaceChildren();
 for(const key of Object.keys(terrainNames)){
  let same=data.findIndex(q=>q.terrain===key&&q.mode===g.mode&&q.source_no===g.source_no);
  if(same<0)same=data.findIndex(q=>q.terrain===key&&q.mode===g.mode);
  if(same<0)same=data.findIndex(q=>q.terrain===key);
  if(same<0)continue;
  const btn=mk("button");
  btn.append(mk("span","lamp"+(ok(data[same])?"":" bad")),document.createTextNode(terrainNames[key]));
  btn.title=terrainNames[key]+" · "+(ok(data[same])?"四步满足":"有未达标项");
  press(btn,key===g.terrain);btn.onclick=()=>selectTrial(same);allT.append(btn);
 }
 data.forEach((q,j)=>{
  if(q.terrain!==g.terrain)return;
  let opt=mk("option","",modes[q.mode]+" · "+ q.mode+"  /  "+q.source_no);
  opt.value=j;opt.selected=i===j;sel.append(opt);
 });
 sel.disabled=sel.options.length===1;
 const n=g.events.length, stop=g.stop_s!=null, minStep=n?Math.min(...g.events.map(e=>e[2])):null;
 const maxGap=n>1?Math.max(...g.events.slice(1).map((e,j)=>gap(j+1))):null;
 const fine=ok(g),realFail=g.checks.map((x,k)=>x?"":checks[k]).filter(Boolean);
 $("banner").classList.toggle("bad",!fine);
 $("verdict").textContent=fine?"四步筛查通过":g.archive_match===false?"复算序列不一致":stop?"试验提前退出":n<4?"未走完四步":"四步筛查未通过";
 let why=fine?"仅覆盖这一段离线动作。还要单独检查低摩擦、载荷变化与停止能力。":
  (realFail.length?"需复核 "+realFail.join("、")+"。":"请复核模型和参考文件。");
 if(stop)why+="在 "+fmt(g.stop_s,4)+" s 触发模型退出条件。";
 else if((g.branch==="strip"||g.branch==="third")&&n<4)why+="转入短参考，只检测到 "+n+" 次落脚。";
 else if(!g.checks[4]&&g.peak_twist_deg!=null)why+="峰值扭转 "+fmt(g.peak_twist_deg,3)+"°，超过 0.50°。";
 if(g.archive_match!==undefined)why+=" 历史状态序列"+(g.archive_match?"复现一致。":"未能复现。");
 $("reason").textContent=why;
 let meta=g.terrain==="strip"?"接触块中心到达前方 x = 53–80 mm 区段时，摩擦系数切到 0.41。":
  g.terrain==="pulse"?evtime(4735+g.pulse_shift_ms)+"–"+evtime(5555+g.pulse_shift_ms)+" 内摩擦系数切到 "+g.pulse_mu+"，之后恢复。":"全程采用同一摩擦系数。";
 $("origin").textContent="MuJoCo "+g.mujoco+" · "+g.mode+" / "+g.terrain+" · 随机种子 "+g.seed+"。 "+meta+
   " 参考延迟为 "+g.reference+" ms。文件经过 motion.csv 校验值和结果一致性检查，未验证数据采集来源。";
 $("trace").textContent="motion.csv  SHA-256  "+g.trace;
 const cards=[
  ["机身净前移",fmt(g.dx_mm),"mm","净侧移 "+fmt(g.dy_mm)+" mm"],
  ["确认落脚",String(n),"次",n?g.events.map(e=>e[1]==="L"?"左":"右").join(" · "):"未检出"],
  ["最短一步",fmt(minStep),minStep==null?"":"mm","目标 ≥ 20 mm"],
  ["最长相邻间隔",fmt(maxGap,0),maxGap==null?"":"ms",(n>1?n-1:0)+" / 3 个间隔，目标 ≤ 700 ms"]
 ];
 $("metrics").replaceChildren(...cards.map(([label,v,u,d],k)=>{
   const tile=mk("div","metric"),val=mk("b",k&&!g.checks[k]?"badtext":"",v);
   val.append(mk("span","unit",u));tile.append(mk("div","sub",label),val,mk("div","sub",d));return tile
 }));
 const values=[
  [stop?fmt(g.stop_s,4)+" s":g.frames.length+" 帧",g.warnings+" 个模型警告"],
  [g.events.map(e=>e[1]).join("")||"无落脚","左右交替四步"],
  [minStep==null?"无落脚":fmt(minStep,3)+" mm","每步 ≥ 20 mm"],
  [maxGap==null?"无间隔":maxGap+" ms","三个间隔 ≤ 700 ms"],
  [g.peak_twist_deg==null?"无评分":fmt(g.peak_twist_deg,4)+"°","峰值 ≤ 0.50°"],
  [g.peak_slip_mm==null?"无评分":fmt(g.peak_slip_mm,3)+" mm","峰值 ≤ 2 mm"],
  [g.saturation_substeps+" 子步","目标 0 子步"]
 ];
 $("checks").replaceChildren(...values.map(([v,d],k)=>{
   const tile=mk("div","judge"+(g.checks[k]?"":" bad"));
   tile.append(mk("span","",(g.checks[k]?"满足 · ":"复核 · ")+checks[k]),mk("b","",v),mk("small","",d));return tile;
 }));
 const prov=$("provenance");
 prov.textContent="模型 "+fmt(g.mass_kg,4)+" kg  ·  初始 μ "+g.mu+"  ·  附加延时 "+g.delay+" ms  ·  陀螺噪声 "+g.noise+" °/s  ·  力矩峰值 "+fmt(g.peak_abs_motor_Nm,6)+" N·m  ·  倾角峰值 "+fmt(g.peak_tilt_deg,3)+"°";
 if(g.first_twist_over_ms!=null){
    const b=mk("button","jump","到扭转首次超线 "+evtime(g.first_twist_over_ms));
    b.onclick=()=>{jumpAt(g.first_twist_over_ms);$("slider").focus()};prov.append(b)
 }
 $("events").replaceChildren(...g.events.map(([t,side,L],k)=>{
    const b=mk("button","event"), num=mk("div",""),val=mk("div","distance"+(L<20?" badtext":""),fmt(L,2)+" mm");
    num.append(mk("b","","第 "+(k+1)+" 步"),mk("span","sub",evtime(t)));
    val.append(mk("span","sub"+(gap(k)>700?" badtext":""),k?"间隔 "+gap(k)+" ms":"首步"));
    b.append(mk("span","foot "+side,side==="L"?"左":"右"),num,val);
    b.onclick=()=>jump(k);return b
 }));
 const branch=$("branch");branch.replaceChildren();
 if(g.trigger!=null){
   const b=mk("button","jump",evtime(g.trigger)+((g.mode==="settle"||g.mode==="third")?" 请求收步":" 检测到偏差"));b.onclick=()=>jumpAt(g.trigger);branch.append(b);
   let plan=g.fork!=null?"从 "+evtime(g.fork)+" 起改用"+({third:"三步收步",strip:"短参考",trim:"局部修正",pulse:"归档突降参考"}[g.branch])+"。":"已错过分支窗口。";
   if(g.fork!=null&&g.fork>(g.frames.length-1)*10)plan="计划切换时已经提前退出。";
   branch.append(document.createTextNode(plan));
 }else branch.textContent=(g.mode==="trim"||g.mode==="guarded")?"没有触发反馈切换。":"当前模式没有反馈切换。";
 refresh()
}
function pause(){playing=false;if(raf!=null)cancelAnimationFrame(raf);raf=null;$("play").textContent="播放"}
function focusWindow(active){
 focused=active&&g.events.length>0;
 const n=g.events.length;
 from=focused?at(g.events[0][0]-500):0;to=focused?at(g.events[n-1][0]+500):g.frames.length-1;
 frame=clamp(frame,from,to);
 $("slider").min=from;$("slider").max=to;$("focus").disabled=n===0;
 $("focus").textContent=focused?"看完整段":"放大落脚段";press($("focus"),focused)
}
function jump(k){if(k<0||k>=g.events.length)return; jumpAt(g.events[k][0],k)}
function jumpAt(t,k=-1){
 pause();const p=at(t);
 if(p<from||p>to)focusWindow(false);
 frame=p;selected=k;refresh()
}
function setFrame(i){pause();frame=clamp(i,from,to);selected=-1;refresh()}
function stepIndex(sign){
 if(selected>=0)return selected+sign;
 if(sign>0)return g.events.findIndex(e=>at(e[0])>frame);
 for(let k=g.events.length-1;k>=0;k--)if(at(g.events[k][0])<frame)return k;
 return -1
}
function refresh(){
 const r=g.frames[frame],view=views[Number($("view").value)],t=frame*10+.5;
 $("slider").value=frame;$("clock").textContent=fmt(t/1000,4)+" s · "+(frame+1)+"/"+g.frames.length;
 $("slider").setAttribute("aria-valuetext",$("clock").textContent);
 $("legend").replaceChildren(...view.map(([k,l,u,color,dec])=>{
   const span=mk("span","","● "+l+" "+fmt(r[k],dec)+" "+u);span.style.color=color;return span
 }));
 $("prev").disabled=frame===from;$("next").disabled=frame===to;$("play").disabled=to===from;
 $("back").disabled=stepIndex(-1)<0;$("forward").disabled=stepIndex(1)<0||stepIndex(1)>=g.events.length;
 [...$("events").children].forEach((b,k)=>press(b,selected===k));
 let source="当前状态时标 "+fmt(t,1)+" ms。";
 if($("view").value==="1")source="足底载荷取 "+(frame*10)+" ms，状态时间晚 0.5 ms。";
 if($("view").value==="3")source="力矩取从 "+(frame*10)+" ms 开始的控制区间峰值。";
 if(selected>=0)source="第 "+(selected+1)+" 步落在 "+g.events[selected][0]+" ms。"+source;
 else source+=" 点击曲线或拖动滑块，可逐帧检查。";
 $("notice").textContent=source;draw()
}
function geometry(){
 const graph=$("graph"),w=graph.clientWidth,h=graph.clientHeight,pixel=Math.min(window.devicePixelRatio||1,3);
 const left=w<415?43:55,right=w-25,bottom=h-28;
 const offset=["1","3"].includes($("view").value)?0:.5;
 const t0=from*10,t1=g.stop_s!=null&&to===g.frames.length-1?g.stop_s*1000:(to+1)*10;
 const dense=g.events.length>1 && (right-left)*580/(t1-t0)<18,top=dense?45:26;
 return {graph,w,h,pixel,left,right,top,bottom,t0,t1,offset}
}
function draw(){
 if(!g)return;
 const {graph,w,h,pixel,left,right,top,bottom,t0,t1,offset}=geometry(),view=views[Number($("view").value)];
 if(w<100||h<60)return;
 if(graph.width!==Math.round(w*pixel)||graph.height!==Math.round(h*pixel)){
   graph.width=Math.round(w*pixel);graph.height=Math.round(h*pixel)
 }
 const c=graph.getContext("2d");c.setTransform(pixel,0,0,pixel,0,0);c.clearRect(0,0,w,h);
 const xpos=t=>left+(t-t0)/(t1-t0)*(right-left);
 let low=Infinity,high=-Infinity;
 for(const [key] of view)for(let i=from;i<=to;i++){const a=g.frames[i][key];low=Math.min(low,a);high=Math.max(high,a)}
 if($("view").value!=="4"){low=Math.min(0,low);high=Math.max(0,high)}
 if(high-low<.0001){high+=.5;low-=.5}
 const dy=(high-low)*.09;high+=dy;if(low!==0)low-=dy;
 const ypos=y=>bottom-(y-low)/(high-low)*(bottom-top);
 function line(x,y,a,b,color,width,dash=[]){c.beginPath();c.setLineDash(dash);c.lineWidth=width;c.strokeStyle=color;c.moveTo(x,y);c.lineTo(a,b);c.stroke();c.setLineDash([])}
 c.font='12px "Segoe UI",sans-serif'; c.fillStyle=sub;c.textAlign="right";c.textBaseline="middle";
 for(let j=0;j<=4;j++){
  const k=low+(high-low)*j/4,y=ypos(k);
  line(left,y,right,y,"#e1e8ec",1);
  c.fillText(fmt(k,high-low>12?1:2),left-6,y,left-7)
 }
 if(low<0&&high>0)line(left,ypos(0),right,ypos(0),"#b6c8ce",1);
 c.textAlign="center";
 let ticks=Math.max(2,Math.min(7,Math.floor((right-left)/77)));
 for(let j=0;j<=ticks;j++){
  const tm=t0+(t1-t0)*j/ticks, x=xpos(tm);c.fillStyle=sub;
  c.fillText(fmt(tm/1000,t1-t0<100?3:(t1-t0<5000?2:1))+"s",x,bottom+16,57)
 }
 let prev=[-1e6,-1e6];
 g.events.forEach(([t,side],k)=>{
    if(t<t0||t>t1)return;
    const x=xpos(t), color=side==="L"?c1:c2;
    line(x,top,x,bottom,color,selected===k?2:1,[3,4]);
    const lane=top>30?k%2:0,band=13+lane*18;
    if(x-prev[lane]>17){
      c.beginPath();c.arc(x,band,8,0,2*Math.PI);c.fillStyle=color;c.fill();
      c.fillStyle="white";c.fillText(String(k+1),x,band,13);prev[lane]=x
    }
 });
 for(const [key,,,color] of view){
  c.beginPath();c.lineWidth=2;c.strokeStyle=color;
  for(let i=from;i<=to;i++){
    const x=xpos(i*10+offset),y=ypos(g.frames[i][key]);
    if(i===from)c.moveTo(x,y);else c.lineTo(x,y);
  }c.stroke()
 }
 const x=xpos(frame*10+offset);
 line(x,top,x,bottom,ink,1.3);
 for(const [key,,,color] of view){
   c.beginPath();c.arc(x,ypos(g.frames[frame][key]),4,0,2*Math.PI);c.fillStyle=color;c.fill();c.lineWidth=1.5;c.strokeStyle="white";c.stroke()
 }
}
function animate(t){
 if(!playing)return;
 const i=Math.min(to,base+Math.floor(Math.max(0,t-start)*Number($("speed").value)/10));
 if(i!==frame){frame=i;selected=-1;refresh()}
 if(frame>=to)pause();else raf=requestAnimationFrame(animate)
}
$("play").onclick=()=>{
 if(playing){pause();return}
 if(frame===to)frame=from;
 playing=true;base=frame;start=performance.now();selected=-1;$("play").textContent="暂停";refresh();raf=requestAnimationFrame(animate)
};
$("speed").onchange=()=>{start=performance.now();base=frame};
$("prev").onclick=()=>setFrame(frame-1);$("next").onclick=()=>setFrame(frame+1);
$("first").onclick=()=>{focusWindow(false);setFrame(0)};
$("slider").oninput=e=>setFrame(Number(e.target.value));
$("graph").onclick=e=>{
 const {left,right,t0,t1,offset}=geometry();
 const t=t0+clamp((e.clientX-e.currentTarget.getBoundingClientRect().left-left)/(right-left),0,1)*(t1-t0);
 setFrame(Math.round((t-offset)/10))
};
$("view").onchange=refresh;
$("focus").onclick=()=>{pause();focusWindow(!focused);refresh()};
$("modes").onchange=e=>selectTrial(Number(e.target.value));
$("back").onclick=()=>jump(stepIndex(-1));$("forward").onclick=()=>jump(stepIndex(1));
window.addEventListener("resize",draw);document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
selectTrial(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()

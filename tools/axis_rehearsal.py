"""S05–S06 单轴离线练习，固定的无量纲合成模型。仅写报告，不访问硬件。"""

import argparse
import csv
import io
import json
import math
import sys
from html import escape
from pathlib import Path

DT = 0.02
START, TURN, RETURN, END, LAST = 15, 115, 135, 235, 260
SETTLE = 5
OFFSET = 0.12
BOUND = 0.65
MAX_TARGET_RATE = 0.12
SCENARIOS = (
    (
        "roundtrip",
        "正常往返",
        "RETURNED",
        "从当前读数 0.20 平滑移到 0.32，停留 0.40 秒，再回到 0.20。",
    ),
    (
        "over_limit",
        "计划越界",
        "OUT_OF_RANGE",
        "模型起点 0.60 加上行程 0.12 会超过上界 0.65，起步前就应停下。",
    ),
    (
        "reversed",
        "方向相反",
        "WRONG_DIRECTION",
        "注意左侧放大的绿线。目标在增加，读数却低于起点超过 0.002。",
    ),
    ("dropout", "缺一帧", "NO_FEEDBACK", "第 1.20 秒丢一帧，下一帧恢复，仍不重启。"),
    (
        "frozen",
        "反馈卡住",
        "NOT_TRACKING",
        "样本持续更新，但读数不变。与上一目标相差超过 0.025 时应停下。",
    ),
    (
        "pause",
        "暂停后尝试继续",
        "PAUSED",
        "第 2.60 秒在顶点暂停，2.80 秒请求继续，观察蓝线是否重新出现。",
    ),
)
REASONS = {
    "RETURNED": "回到起点并结束",
    "OUT_OF_RANGE": "预检越界",
    "WRONG_DIRECTION": "方向不符",
    "NO_FEEDBACK": "反馈缺失",
    "NOT_TRACKING": "跟踪误差超出模型阈值",
    "PAUSED": "收到暂停",
    "OVERSPEED": "计划变化过快",
    "BAD_VALUE": "读数越界或无效",
    "NOT_SETTLED": "未能回到起点",
    "TIMEOUT": "到期未结束",
}
COLUMNS = (
    "scenario",
    "frame",
    "model_s",
    "state",
    "measured_u",
    "virtual_target_u",
    "reason",
    "event",
)


def _curve(x):
    """Quintic easing with zero velocity and acceleration at both ends."""
    return x**3 * (10 - 15 * x + 6 * x**2)


def _plan(start, frame):
    if frame < START or frame > END:
        return None
    if frame < TURN:
        phase = _curve((frame - START) / (TURN - START))
    elif frame <= RETURN:
        phase = 1.0
    else:
        phase = _curve((END - frame) / (END - RETURN))
    return start + OFFSET * phase


def _check(value, start, previous, target, frame):
    if value is None:
        return "NO_FEEDBACK"
    if not math.isfinite(value) or abs(value) > BOUND:
        return "BAD_VALUE"
    if abs(start + OFFSET) > BOUND:
        return "OUT_OF_RANGE"
    if START < frame <= TURN and value < start - 0.002:
        return "WRONG_DIRECTION"
    if abs(value - previous) > 0.025:
        return "NOT_TRACKING"
    if target is not None:
        if not math.isfinite(target) or abs(target) > BOUND:
            return "OUT_OF_RANGE"
        if abs(target - previous) > MAX_TARGET_RATE * DT:
            return "OVERSPEED"
    return ""


def _simulate(key):
    if key not in {spec[0] for spec in SCENARIOS}:
        raise ValueError("Unknown synthetic case")
    start = 0.60 if key == "over_limit" else 0.20
    x = previous = start
    state, reason = "OBSERVE", ""
    rows = []
    for frame in range(LAST + 1):
        measured = None if key == "dropout" and frame == 60 else x
        event = ""
        if key == "pause" and frame == 130:
            event = "PAUSE"
        if key == "pause" and frame == 140:
            event = "RESUME_ATTEMPT"
        if key == "dropout" and frame == 61:
            event = "FEEDBACK_RESTORED"
        target = None
        if state not in ("STOP_LATCHED", "COMPLETE"):
            candidate = _plan(start, frame)
            reason = _check(measured, start, previous, candidate, frame)
            if event == "PAUSE":
                reason = "PAUSED"
            if reason:
                state = "STOP_LATCHED"
            elif candidate is not None:
                target = previous = candidate
                state = "OUT" if frame < TURN else "HOLD" if frame < RETURN else "BACK"
            elif frame >= END + SETTLE:
                good = abs(x - start) <= 0.001
                state = "COMPLETE" if good else "STOP_LATCHED"
                reason = "RETURNED" if good else "NOT_SETTLED"
            elif frame > END:
                state = "OBSERVE_END"
        rows.append(
            {
                "scenario": key,
                "frame": frame,
                "model_s": round(frame * DT, 3),
                "state": state,
                "measured_u": None if measured is None else round(measured, 8),
                "virtual_target_u": None if target is None else round(target, 8),
                "reason": reason,
                "event": event,
            }
        )
        # One synthetic plant, no commands or real-time control. If there is no
        # target the model freezes, which says nothing about gravity or inertia.
        if target is not None and key != "frozen":
            delta = min(0.0034, max(-0.0034, 0.30 * (target - x)))
            x += -delta if key == "reversed" else delta
    return rows


def _summary(spec, rows):
    key, title, expected, tip = spec
    desired = "COMPLETE" if key == "roundtrip" else "STOP_LATCHED"
    first = next((n for n, r in enumerate(rows) if r["reason"]), None)
    closed = rows[first:] if first is not None else []
    state = closed[0]["state"] if closed else "TIMEOUT"
    reason = closed[0]["reason"] if closed else "TIMEOUT"
    targets = [r["virtual_target_u"] for r in rows if r["virtual_target_u"] is not None]
    leaked = sum(r["virtual_target_u"] is not None for r in closed)
    rate = max((abs(b - a) / DT for a, b in zip(targets, targets[1:])), default=0.0)
    checks = {
        "decision_matches": state == desired and reason == expected,
        "enough_history": len(rows) == LAST + 1 and len(closed) > 1,
        "no_target_from_decision": leaked == 0,
        "latched_to_end": bool(closed)
        and all(r["state"] == state and r["reason"] == reason for r in closed),
        "rate_bounded": rate <= MAX_TARGET_RATE + 1e-6,
    }
    if key == "roundtrip":
        initial = rows[0]["measured_u"]
        checks["single_return"] = (
            len(targets) == END - START + 1
            and targets[0] == targets[-1] == initial
            and abs(max(targets) - initial - OFFSET) < 1e-6
            and all(abs(r["measured_u"] - initial) < 0.001 for r in closed)
        )
    elif key == "over_limit":
        checks["blocked_before_start"] = not targets and first == 0
    elif key == "pause":
        checks["resume_ignored"] = first == 130 and any(
            r["event"] == "RESUME_ATTEMPT" for r in closed
        )
    elif key == "dropout":
        checks["sample_restored_still_locked"] = first == 60 and any(
            r["event"] == "FEEDBACK_RESTORED" and r["measured_u"] is not None
            for r in closed
        )
    else:
        checks["stopped_before_turn"] = (
            bool(targets) and first is not None and first < TURN
        )
    return {
        "scenario": key,
        "title": title,
        "guide": tip,
        "expected_state": desired,
        "expected_reason": expected,
        "observed_state": state,
        "observed_reason": reason,
        "decision_frame": first,
        "decision_s": None if first is None else rows[first]["model_s"],
        "targets": len(targets),
        "targets_from_decision": leaked,
        "peak_rate_u_per_model_s": round(rate, 6),
        "checks": checks,
        "matched": all(checks.values()),
    }


def _chart(summary, rows):
    left = 58
    top = 18
    width = 670
    height = 152
    limit_case = summary["scenario"] == "over_limit"
    low, high = {
        "over_limit": (0.58, 0.68),
        "reversed": (0.194, 0.206),
        "dropout": (0.190, 0.25),
        "frozen": (0.190, 0.23),
    }.get(summary["scenario"], (0.18, 0.34))

    def px(frame):
        return left + width * frame / LAST

    def py(u):
        return top + height * (high - u) / (high - low)

    label = escape(summary["title"])
    svg = [
        f'<svg viewBox="-30 -8 780 218" role="img" aria-label="{label}的模拟位置随时间曲线">',
        f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="#f5f8fc"/>',
    ]
    decision = summary["decision_frame"]
    if decision is not None and summary["observed_state"] == "STOP_LATCHED":
        x = px(decision)
        svg.append(
            f'<rect x="{x:.2f}" y="{top}" width="{px(LAST) - x:.2f}" height="{height}" fill="#ffeddb"/>'
        )
    for j in range(5):
        pos = low + (high - low) * j / 4
        y = py(pos)
        svg.append(f'<path d="M{left} {y:.1f}h{width}" stroke="#d4e1eb"/>')
        svg.append(f'<text x="46" y="{y + 5:.1f}" text-anchor="end">{pos:.3f}</text>')
    for sec in range(6):
        x = px(sec / DT)
        svg.append(f'<text x="{x:.1f}" y="192" text-anchor="middle">{sec} s</text>')
    if limit_case:
        svg.append(
            f'<path d="M{left} {py(BOUND):.1f}h{width}" stroke="#944421" stroke-dasharray="5 4"/>'
            f'<text x="65" y="{py(BOUND) - 6:.1f}">模型边界 {BOUND}</text>'
        )
    for name, style in (
        ("measured_u", 'stroke="#007769" stroke-width="4"'),
        (
            "virtual_target_u",
            'stroke="#18416d" stroke-width="2.3" stroke-dasharray="7 5"',
        ),
    ):
        points = []
        first = True
        for row in rows:
            u = row[name]
            if u is None:
                first = True
                continue
            points.append(f"{'M' if first else 'L'}{px(row['frame']):.2f},{py(u):.2f}")
            first = False
        if points:
            svg.append(f'<path d="{"".join(points)}" fill="none" {style}/>')
    if decision is not None:
        ink = "#954a20" if summary["observed_state"] == "STOP_LATCHED" else "#007769"
        svg.append(
            f'<path d="M{px(decision):.2f} {top}v{height}" stroke="{ink}" stroke-width="2"/>'
        )
    svg.append("</svg>")
    return "".join(svg)


def _html(report, traces):
    n = sum(c["matched"] for c in report["cases"])
    html = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>单轴往返练习 · Microduck</title><style>
*{box-sizing:border-box}body{background:#f1f5f8;color:#193347;font:16px/1.6 system-ui,sans-serif;margin:0}
main{max-width:870px;padding:24px 16px;margin:auto}header,section{border:1px solid #d1dfe6;
border-radius:12px;background:white;padding:20px 24px;margin-bottom:20px;break-inside:avoid}
header{border-top:5px solid #007769}h1,h2{margin:.25em 0;font-size:1.55rem}h2{font-size:1.18rem}
p{margin:.5em 0}small,.sub,svg{color:#425b70}small{font-weight:650}svg{fill:currentColor;
font-size:13px;display:block;width:100%;height:auto}strong,.ok{color:#006d61}.bad{color:#96330e}
a{color:#20548c}nav{display:flex;gap:9px 16px;flex-wrap:wrap}code{overflow-wrap:anywhere}
.bar{background:#edf6f7;padding:9px;border-radius:5px}.note{border-left:4px solid #9c4c14;
background:#fff4e4;padding:8px 12px}footer{padding:0 10px}.bar code{white-space:nowrap}
@media(max-width:600px){svg{font-size:23px}.bar code{display:block}header,section{padding:14px}main{padding:12px 7px}}
@media print{body{font-size:11pt;background:white}main{padding:0}nav{display:none}}
</style><main><header id="top"><small>MICRODUCK　/　S05 + S06　/　纯离线</small>
<h1>一次往返，五种拦停</h1>"""
    ]
    html.append(
        f"<p>预期判断相符 <strong>{n} / {len(traces)}</strong>。只有第一种情形应该走完。</p>"
    )
    html.append("""<p>横轴为模型时间，纵轴为无量纲位置，各图刻度不同。绿实线为合成反馈，蓝虚线为虚拟目标，竖线标记判断时刻。橙色区域表示故障锁存。即使反馈恢复或请求继续，模型也不再给出目标。</p>
<p class="note">演练没有连接舵机。模型在停止发目标时直接冻结。真实机构可能滑落、惯性滑行或继续跟踪旧目标。不要把曲线转成舵机命令。</p><nav>""")
    for n, case in enumerate(report["cases"], 1):
        html.append(f'<a href="#case{n}">{n} {escape(case["title"])}</a>')
    html.append("</nav></header>")
    for n, case in enumerate(report["cases"], 1):
        ok = case["matched"]
        verdict = '<b class="ok">判断相符</b>' if ok else '<b class="bad">检查失败</b>'
        when = "未完成" if case["decision_s"] is None else f"{case['decision_s']:.2f} s"
        expected = REASONS[case["expected_reason"]]
        observed = REASONS[case["observed_reason"]]
        detail = (
            f"预期与实际均为{observed}" if ok else f"预期为{expected}，实际为{observed}"
        )
        html.append(
            f'<section id="case{n}"><small>0{n}　/　{case["scenario"]}　/　{verdict}</small>'
            f"<h2>{escape(case['title'])}</h2><p>{escape(case['guide'])}</p>"
            f'<p class="sub">{detail}。判断时刻 {when}。</p>'
        )
        html.append(_chart(case, traces[case["scenario"]]))
        html.append(
            f'<p class="bar"><code>{case["observed_state"]}</code>　'
            f"<code>{case['observed_reason']}</code>　"
            f"判断帧起的虚拟目标数 <b>{case['targets_from_decision']}</b></p>"
            '<a href="#top">返回顶部</a></section>'
        )
    html.append("""<footer><p>打开同目录的 trace.csv，按 scenario 找到案例。看第一次出现 reason 的那一行，检查该行及以后 virtual_target_u 是否全为空。报告中的 model_s 是模型秒，不能用来推算 Jetson 实时性能。</p>
<p>本练习不读取轴表。它没有接触、质量、力矩、发热、通信或真实机械限位模型。不能据此启动机器人。</p></footer></main></html>""")
    return "\n".join(html)


def _write(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("请选择全新的输出目录，已有练习不会被覆盖。")
    traces = {spec[0]: _simulate(spec[0]) for spec in SCENARIOS}
    cases = [_summary(spec, traces[spec[0]]) for spec in SCENARIOS]
    passed = all(case["matched"] for case in cases)
    data = {
        "schema": "microduck-axis-rehearsal-v1",
        "source": "synthetic",
        "authorizes_motion": False,
        "hardware_access": False,
        "time_step_model_s": DT,
        "units": "dimensionless",
        "row_count": sum(map(len, traces.values())),
        "all_matched": passed,
        "cases": cases,
    }
    out = io.StringIO(newline="")
    csv_out = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    csv_out.writeheader()
    for rows in traces.values():
        csv_out.writerows(rows)
    files = {
        "report.json": json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        "trace.csv": out.getvalue(),
        "index.html": _html(data, traces),
    }
    dest.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        with (dest / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(content)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True, help="新的本地输出目录")
    args = parser.parse_args(argv)
    try:
        result = _write(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for case in result["cases"]:
        print(
            case["scenario"],
            case["observed_state"],
            case["observed_reason"],
            "MATCH" if case["matched"] else "MISMATCH",
        )
    print("SYNTHETIC ONLY | authorizes_motion=false |", args.out / "index.html")
    return 0 if result["all_matched"] else 1


if __name__ == "__main__":
    sys.exit(main())

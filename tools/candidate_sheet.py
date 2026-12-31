"""Offline figure with synthetic exposures and measured M20 stopping motion."""

import argparse
from html import escape
from pathlib import Path
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import candidate_scene as scene, candidate_stride as stride
from tools import candidate_replay as replay
from vision.candidate_watch import proposals

TITLES = {
    "crossing": "同色轮廓交叉，还会走几步？",
    "occlusion": "目标重现后，为什么仍要收步？",
    "brisk": "目标突然迎面走来，何时请求收步？",
    "wait": "前方目标停下，还会接近多少？",
}
INK = "#143248"
MUTED = "#456172"
BLUE = "#3469a3"
GREEN = "#087866"
RED = "#b63f26"
GRID = "#d9e5e7"


def page(src, ref, paths, rows):
    """A static SVG with no scripts, remote resources or post-veto observations sent back."""
    best = rows[-1]
    if best["method"] != "trend" or best["response"] != "short":
        raise ValueError("this report illustrates a received stop with a valid branch")
    active = paths[-1]
    capture = best["sense"]["last_image_ms"]
    alert = best["sense"]["request_ms"]
    applied = best["motion"]["effective_ms"]
    post = best["post"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 1110" width="1320" height="1110">',
        f"<title>{TITLES[src.name]}</title>",
        "<desc>合成轮廓与虚拟测距。左图是躯干前移，右图是事后核对的目标光轴深度。下表含误停和未通过结果。</desc>",
        '<rect width="1320" height="1110" fill="#f3f7f7"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def text(x, y, value, size=18, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def card(x, y, w, h):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="white" stroke="{GRID}"/>'
        )

    def line(x, y, x2, y2, color=GRID, dash="none"):
        svg.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-dasharray="{dash}"/>'
        )

    text(35, 38, "MICRODUCK     /     M20     /     离线合成回放", 17, GREEN, 700)
    text(35, 88, TITLES[src.name], 34, INK, 700)
    text(
        1285, 42, "名义平地   ·   固定头   ·   模拟画面 20 Hz", 17, MUTED, anchor="end"
    )
    text(1285, 82, "只检测自绘轮廓，没有识别人或授权移动", 18, RED, 600, "end")

    for j, t in enumerate((capture - 250, capture, capture + 1000)):
        left = 36 + 420 * j
        im, _ = scene.expose(src, active[2 * t + 1], t)
        boxes = proposals(im)
        # Column runs give the exact mono pixels as SVG primitives. This
        # report requires neither binary payloads nor external image files.
        svg.append(
            f'<g class="exposure" transform="translate({left},115) scale(0.85)" shape-rendering="crispEdges">'
        )
        for x, col in enumerate(im.T):
            top = 0
            for bottom in (*np.flatnonzero(np.diff(col)) + 1, len(col)):
                shade = f"{col[top]:02x}" * 3
                svg.append(
                    f'<rect x="{x}" y="{top}" width="1" height="{bottom - top}" fill="#{shade}"/>'
                )
                top = bottom
        svg.append("</g>")
        line(left + 204, 115, left + 204, 344, "#d1dedf", "4 5")
        color = ("#6ce2cb", "#ff9c77", "#b5c7d6")[j]
        for b in boxes:
            lft, top, right, bottom = b["xyxy"]
            svg.append(
                f'<rect x="{left + 0.85 * lft:.1f}" y="{115 + 0.85 * top:.1f}" width="{0.85 * (right - lft):.1f}" height="{0.85 * (bottom - top):.1f}" stroke="{color}" stroke-width="2.5" fill="none"/>'
            )
        caption = ("较早曝光", "报警所用曝光", "锁定后复核")[j]
        text(left, 374, f"{caption}    {t / 1000:.3f} s", 18, INK, 600)
        text(left + 400, 374, f"{len(boxes)} 个区域", 16, MUTED, anchor="end")

    for j, (key, value) in enumerate(
        (
            ("收到否决", f"{alert:,} ms"),
            ("首个变化目标生效", f"{applied:,} ms"),
            ("否决后额外落脚", f"{post['more_landings']} 次"),
            ("否决后最大平面位移", f"{post['max_planar_mm']:.2f} mm"),
        )
    ):
        x = 36 + 315 * j
        card(x, 400, 302, 99)
        text(x + 20, 432, key, 17, MUTED)
        text(x + 20, 476, value, 30, GREEN if j == 3 else INK, 700)

    times = np.arange(0, 28001, 20)

    def chart(left, title, subtitle, traces, hline=None):
        card(left, 522, 616, 283)
        text(left + 20, 554, title, 19, INK, 700)
        text(left + 20, 579, subtitle, 15, MUTED)
        lower = min(float(np.min(v)) for v, _, _ in traces)
        upper = max(float(np.max(v)) for v, _, _ in traces)
        if hline is not None:
            lower = min(lower, hline - 100)
        step = 100 if hline is None else 200
        lo = np.floor(lower / step) * step
        hi = np.ceil(upper / step) * step
        if hi == lo:
            hi += step
        x0 = left + 69
        xs = x0 + times * 516 / 28000

        def y(v):
            return 758 - (v - lo) / (hi - lo) * 150

        for n in np.arange(lo, hi + 1, step):
            line(x0, y(n), x0 + 516, y(n))
            text(x0 - 9, y(n) + 5, f"{n:.0f}", 14, MUTED, anchor="end")
        for t in range(0, 15, 2):
            x = x0 + 516 * t / 14
            text(x, 782, f"{t}s", 14, MUTED, anchor="middle")
        if hline is not None:
            line(x0, y(hline), x0 + 516, y(hline), RED, "5 3")
        trigger = x0 + 516 * alert / 14000
        line(trigger, 601, trigger, 758, RED, "4 3")
        for values, color, dashed in traces:
            points = " ".join(f"{x:.1f},{z:.1f}" for x, z in zip(xs, y(values[times])))
            svg.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="2.7" fill="none" stroke-dasharray="{dashed}"/>'
            )

    chart(
        36,
        "躯干沿初始世界 X 轴前移，mm",
        "蓝虚线为未取消的参考，绿线为加趋势后的实际收尾",
        [
            ((ref[:, 0] - ref[0, 0]) * 1000, BLUE, "5 4"),
            ((active[:, 0] - active[0, 0]) * 1000, GREEN, "none"),
        ],
    )
    zt = np.arange(28001) * 0.5
    chart(
        680,
        "目标光轴深度，mm   ·   仅事后评分",
        "蓝虚线只补偿摆动，绿线再加趋势，红水平线为 450 mm",
        [
            (1000 * stride._depth(src, paths[1], zt), BLUE, "5 4"),
            (1000 * stride._depth(src, active, zt), GREEN, "none"),
        ],
        450,
    )

    card(36, 825, 1247, 201)
    cols = (58, 365, 650, 827, 1032, 1238)
    for x, v in zip(
        cols,
        (
            "同一输入的判断方法",
            "报警原因",
            "最终步数",
            "最近深度",
            "额外落脚",
            "任务结果",
        ),
    ):
        text(x, 860, v, 16, MUTED, anchor="end" if x >= 650 else "start")
    reasons = {
        "off_axis": "偏离中心",
        "near": "达到接近界限",
        "follow_margin": "跟随余量",
        "fast_close": "光轴深度迅速缩短",
        "lost": "轮廓消失",
        "ambiguous": "同时出现多个区域",
    }
    for j, (r, method) in enumerate(
        zip(rows, ("原始图像", "补偿机身摆动", "补偿并检查距离趋势与余量"))
    ):
        yy = 906 + j * 43
        line(56, yy - 29, 1260, yy - 29)
        reason = r["sense"]["reason"]
        values = (
            method,
            reasons.get(reason, reason or "无报警"),
            r["motion"]["planned"],
            f"{r['distances']['minimum_mm']:.1f} mm",
            "—" if r["post"] is None else r["post"]["more_landings"],
            "未通过" if r["failures"] else "符合本项",
        )
        for x, v in zip(cols, values):
            color = (RED if r["failures"] else GREEN) if x == cols[-1] else INK
            text(
                x,
                yy,
                v,
                18,
                color,
                600 if x == cols[-1] else 400,
                "end" if x >= 650 else "start",
            )
    text(
        38,
        1060,
        "红竖线为加趋势后收到否决的时刻。位移从该时刻算到 14 秒末，含摆动。图线每 10 ms 绘一点，极值按 0.5 ms 统计。",
        16,
        MUTED,
    )
    text(
        38,
        1088,
        "第三张图只用于事后复核，锁定后不重新选人。理想针孔、对准的深度栅格和近地回波均为假设，未验证实物。",
        16,
        MUTED,
    )
    return "\n".join(svg + ["</g></svg>", ""])


def make(name):
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    i, _, src = next(replay.matrix("demo", name))
    flights = stride.Flights(i)
    rows = stride.replay(flights, src, replay.exercise(name))
    paths = []
    for row in rows:
        row["failures"] = replay.assess(src, row)
        if not row["sense"]["started"]:
            raise ValueError("unexpected preflight refusal")
        paths.append(flights.after(row["sense"]["request_ms"])[0].dense)
    return page(src, flights.base.dense, paths, rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=TITLES, default="crossing")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.out.suffix.lower() != ".svg" or args.out.exists():
        cli.error("use a new .svg path")
    image = make(args.case)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as out:
        out.write(image)


if __name__ == "__main__":
    main()

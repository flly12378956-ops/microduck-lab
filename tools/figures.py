"""Rebuild the README charts from the public scenario tables, using the standard library."""

import csv
from html import escape
import json
from pathlib import Path
import re
from xml.etree.ElementTree import fromstring

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"


def label(x, y, s, color="#18363c", size=18, weight=400, align="start", spacing=0):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
        f'text-anchor="{align}" letter-spacing="{spacing}">{escape(str(s))}</text>'
    )


def path(d, c, width=1, dash="", fill="none"):
    return f'<path d="{d}" stroke="{c}" stroke-width="{width}" fill="{fill}" stroke-dasharray="{dash}"/>'


def box(x, y, w, h, c, r=12):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>'


def svg(name, title, height, content):
    s = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {height}" width="1200" height="{height}" role="img">
<title>{escape(title)}</title>
<g font-family="Segoe UI, Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" stroke-linejoin="round" stroke-linecap="round">
{content}
</g></svg>
'''
    fromstring(s)
    (OUT / name).write_text(s, encoding="utf8")


def hero():
    bg = "#0c2933"
    cyan = "#53dcba"
    gold = "#ffbc67"
    fog = "#adcbd1"
    view = (ROOT / "docs/waves.html").read_text(encoding="utf8")
    data = json.loads(re.search(r'<script [^>]*id="samples"[^>]*>(.*?)</script>', view, re.S)[1])
    r = next(x for x in data if x["code"] == "W28")
    lo, hi = r["lo"], r["hi"]

    def x(t):
        return 548 + (t - lo) / (hi - lo) * 605

    def y(theta):
        return 251 - theta * 190

    def trace(points, color):
        parts = [f"{x(lo + i * 5 + 2):.2f} {y(q / 10000):.2f}" for i, q in enumerate(points)]
        return path("M" + " L".join(parts), color, 2.6)

    s = box(0, 0, 1200, 338, bg, 24)
    s += label(44, 46, "BIPED ROBOTICS    /    V23.4", cyan, 16, 700, spacing=2)
    s += label(41, 115, "Microduck Lab", "white", 55, 700, spacing=-1.2)
    s += label(44, 155, "Jetson 采集   ·   步态仿真   ·   视觉巡检", fog, 21, 500)
    s += path("M44 193 H455", "#2d4f58")
    for i, (a, b) in enumerate([("10", "腿部关节"), ("54", "仿真案例"), ("16", "配对工况")]):
        u = 44 + 144 * i
        s += label(u, 253, a, "white", 37, 700) + label(u, 287, b, fog, 17)
    s += path("M495 36 V301", "#2d4f58")
    s += label(547, 48, "W28   /   支撑脚扭转", "white", 21, 700)
    s += label(1154, 47, "R15.1  旧版仿真", fog, 15, 500, "end")
    for v in [0, 0.25, 0.5, 0.75]:
        c = "#92afb2" if v == 0.5 else "#294a53"
        s += path(f"M548 {y(v)}H1153", c, 1.2, "5 5" if v == 0.5 else "")
        s += label(539, y(v) + 5, ("%g" % v) + "°", fog, 13, 400, "end")
    for k in range(5):
        t = lo + (hi - lo) * k / 4
        s += label(x(t), 270, f"{t / 1000:.2f} s", fog, 13, 400, "middle")
    s += trace(r["control"]["line"], cyan) + trace(r["line"], gold)
    s += label(1153, 76, f"峰值 {r['peak']:.3f}°", gold, 16, 600, "end")
    s += path("M550 306H580", gold, 3) + label(591, 312, "摩擦突降", fog, 16, 500)
    s += path("M757 306H787", cyan, 3) + label(798, 312, "摩擦不变对照", fog, 16, 500)
    s += path("M985 306H1016", "#92afb2", 2, "4 4") + label(1027, 312, "筛查线 0.50°", fog, 16)
    svg("overview.svg", "Microduck Lab · W28 历史模拟记录，摩擦突降与对照", 338, s)


def comparison():
    with (ROOT / "examples/simulation/sensitivity.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = [
        "平地",
        "条带",
        "基准",
        "延迟8",
        "延迟4",
        "延迟12",
        "未预估",
        "早25",
        "晚25",
        "早80",
        "晚80",
        "μ.58",
        "μ.66",
        "高噪声",
        "混合1",
        "混合2",
    ]
    if len(rows) != 32:
        raise ValueError("matrix changed")
    s = box(0, 0, 1200, 293, "#f3f7f7", 20)
    s += label(34, 43, "同一组输入，两种控制方式", size=25, weight=700)
    s += label(1166, 42, "16 组配对   /   32 次仿真", "#586c73", 16, 500, "end")
    colors = ["#137867", "#b86136", "#485f84"]
    for i, title in enumerate(["固定参考", "局部调整"]):
        y = 101 + i * 56
        passed = 0
        s += label(34, y + 27, title, size=18, weight=600)
        for j, r in enumerate(rows[i::2]):
            if r["case"] != rows[2 * j]["case"]:
                raise ValueError("inputs not paired")
            if i == 0:
                s += label(184 + j * 60, 87, labels[j], "#48636a", 14, 500, "middle")
            ok = r["checks"] == "True"
            incomplete = len(r["landings"]) != 4
            passed += int(ok)
            s += box(158 + j * 60, y, 52, 40, colors[0 if ok else 2 if incomplete else 1], 6)
            s += label(
                184 + j * 60,
                y + 27,
                "✓" if ok else "2" if incomplete else "×",
                "white",
                20,
                700,
                "middle",
            )
        s += label(1172, y + 27, f"{passed}/16", size=19, weight=700, align="end")
    for x, color, line in zip([35, 258, 485], colors, ["通过全部筛查", "四步有指标超限", "仅两步"]):
        s += box(x, 226, 16, 16, color, 4) + label(x + 26, 240, line, "#36515c", 16, 500)
    s += label(
        35, 273, "时间变化以 ms 计。包含调参案例，结果不能外推为真实环境成功概率。", "#526c72", 15
    )
    svg("sensitivity.svg", "配对实验，固定参考通过 3 组，局部调整通过 8 组", 293, s)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    hero()
    comparison()

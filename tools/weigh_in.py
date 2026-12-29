"""Three repeat weighings. Static plate coordinates only. No hardware I/O."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

HEADER = ["项目", "第1轮", "第2轮", "第3轮", "填写说明"]
CHECKS = [
    ("整机配置", "含已固定且断开的电池和全部在机部件。三轮装配、姿态和位置相同。"),
    ("断电支承", "整机断电、无舵机保持力。台上支具独立支承，无人手、线缆或吊绳分担。"),
    (
        "量程和去皮",
        "已核总载荷不超量程。秤放平，托板和全部支具原位去皮，逐轮等示值稳定。",
    ),
]
FOUR_CHECKS = [
    ("四点同时", "四个独立反力通道同时采样且分别去皮。严禁拿一台秤轮流称。"),
    (
        "矩形和朝向",
        "四个竖向支点构成等高矩形，平台水平。机器人的前和左对应托板前和左。",
    ),
]
DISTANCES = [
    ("前后距_mm", "量前排至后排的支点中心距，单位 mm。不能用托板外长。"),
    ("左右距_mm", "量左列至右列的支点中心距，单位 mm。不能用托板外宽。"),
]
CORNERS = ("前左", "前右", "后左", "后右")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def template(mode):
    require(mode in ("single", "four"), "请选择 single 或 four。")
    four = mode == "four"
    rows = [
        HEADER.copy(),
        ["方式", mode, "", "", "保留本行。只填第 1 轮下的条件、参数和三轮净读数。"],
    ]
    for name, note in CHECKS + (FOUR_CHECKS if four else []):
        rows.append([name, "", "", "", "属实才在第1轮填“确认”。" + note])
    for name, note in [
        ("显示步进_g", "单通道最小显示增量，单位 g。四通道须同分度。")
    ] + (DISTANCES if four else []):
        rows.append([name, "", "", "", "只填第1轮。" + note])
    for name in CORNERS if four else ("整机",):
        rows.append(
            [
                name + "_g",
                "",
                "",
                "",
                "三轮各填去皮后的净读数，单位 g。小数点用英文句点。",
            ]
        )
    return rows


def read_number(text, name, high=20000):
    require(
        re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6})?", text),
        f"请检查 {name}，只填十进制正数，不带单位。",
    )
    v = float(text)
    require(0 < v <= high, f"请核对 {name} 数值、单位、去皮和支点接触。")
    return v


def read_sheet(path):
    require(
        path.is_file()
        and path.suffix.lower() == ".csv"
        and 0 < path.stat().st_size <= 65536,
        "请选择已填写的 UTF-8 小型 CSV。",
    )
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [[s.strip() for s in row] for row in csv.reader(f, strict=True)]
    require(
        len(rows) >= 2 and all(len(row) == 5 for row in rows),
        "请保留五列，使用 UTF-8 逗号分隔 CSV。",
    )
    mode = rows[1][1]
    layout = template(mode)
    require(
        rows[:2] == layout[:2] and len(rows) == len(layout),
        "模板标识、列名或行数不符。请用本版空表。",
    )
    count = 4 if mode == "four" else 1
    numbers, loads = [], []
    for i, (row, expected) in enumerate(zip(rows[2:], layout[2:]), start=2):
        key = row[0]
        require(
            key == expected[0] and row[4] == expected[4],
            "项目名称、顺序或说明被改动，请重新取模板。",
        )
        if i >= len(rows) - count:
            loads.append(
                [read_number(v, f"{key} 第{j}轮") for j, v in enumerate(row[1:4], 1)]
            )
            continue
        require(row[2:4] == ["", ""], f"{key} 只填第1轮一格。")
        if key.endswith(("_g", "_mm")):
            numbers.append(read_number(row[1], key, 2000))
        else:
            require(row[1] == "确认", f"未确认“{key}”。先满足表中条件，不可代填。")
    return mode, numbers, list(zip(*loads))


def measure(mode, setup, readings, *, demo=False):
    four = mode == "four"
    require(
        mode in ("single", "four") and len(setup) == (3 if four else 1),
        "参数数量与所选模式不符。",
    )
    channels = 4 if four else 1
    require(
        len(readings) == 3 and all(len(row) == channels for row in readings),
        "需要三轮同步完整记录。",
    )
    values = [*setup, *(v for row in readings for v in row)]
    require(
        all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values),
        "数值必须为有限正数。",
    )
    step = setup[0]
    require(
        all(1 <= length <= 2000 for length in setup[1:]),
        "支点中心距使用毫米，复查录入的单位。",
    )
    for row in readings:
        for v in row:
            require(
                math.isclose(v / step, round(v / step), rel_tol=0, abs_tol=1e-5)
                and v >= step,
                "读数与显示步进不符，核实单位、小数点和通道分度。不要修约凑结果。",
            )
    mass = [math.fsum(row) for row in readings]
    require(
        all(500 <= m <= 20000 for m in mass),
        "超出本项目的整机克数输入范围 500–20000 g。核对单位、去皮及整机配置。",
    )
    span = max(mass) - min(mass)
    notes = []
    if span > channels * step + 1e-8:
        notes.append(
            "三轮质量极差超过通道数乘显示步进。检查归零、外力与姿态，重新称量。"
        )
    result = {
        "source": "synthetic_demo" if demo else "unverified_manual",
        "scope": "静态断电记录。未验证秤、支点或实物状态，不能推出重心高度、动态稳定性或运动许可。",
        "mode": mode,
        "display_increment_g": step,
        "rounds_g": mass,
        "mean_g": statistics.fmean(mass),
        "range_g": span,
        "notes": notes,
    }
    if four:
        length, width = setup[1:]
        xy = []
        for (fl, fr, rl, rr), m in zip(readings, mass):
            x = length * ((fl + fr) - (rl + rr)) / (2 * m)
            y = width * ((fl + rl) - (fr + rr)) / (2 * m)
            xy.append((x, y))
        means, spans = [], []
        for dim, axis, positions in zip((length, width), "XY", zip(*xy)):
            means.append(statistics.fmean(positions))
            spans.append(max(positions) - min(positions))
            # With display rounding alone, each row sum differs by at most one step.
            # A front/back or left/right group has two channels. The extreme pair
            # uses opposite signs, holding the denominator constant.
            lower = max(v - dim * step / m for v, m in zip(positions, mass))
            upper = min(v + dim * step / m for v, m in zip(positions, mass))
            if lower > upper + 1e-8:
                notes.append(
                    f"{axis} 投影位置差异无法只用显示末位舍入解释。核对同姿态、同步、支具和四角标签。"
                )
        result["plate"] = {
            "reference": "矩形支点中心为原点。+X 机身前，+Y 机身左。仅限此次固定姿态。",
            "support_spacing_xy_mm": [length, width],
            "corner_order": list(CORNERS),
            "net_readings_g": readings,
            "xy_mm": xy,
            "mean_xy_mm": means,
            "range_xy_mm": spans,
            "max_pair_distance_mm": max(math.dist(a, b) for a in xy for b in xy),
        }
    result["status"] = "DEMO_ONLY" if demo else ("RECHECK" if notes else "RECORDED")
    return result


def show(report):
    print(
        "模拟数据，勿填实测表。"
        if report["source"] == "synthetic_demo"
        else "手填数据，实物状态需自行核查。"
    )
    print(
        "三次净重 g   "
        + " / ".join(f"{v:.6f}".rstrip("0").rstrip(".") for v in report["rounds_g"])
    )
    decimals = len(f"{report['display_increment_g']:.6f}".rstrip("0").split(".")[1])
    print(
        f"平均 {report['mean_g']:.{decimals + 1}f} g，极差 {report['range_g']:.{decimals}f} g。"
    )
    if report["mode"] == "four":
        p = report["plate"]
        print(p["reference"])
        for i, (x, y) in enumerate(p["xy_mm"], 1):
            print(f"第{i}轮   X {x:+.3f} mm   Y {y:+.3f} mm")
        x, y = p["mean_xy_mm"]
        dx, dy = p["range_xy_mm"]
        print(f"平均投影   X {x:+.3f} mm   Y {y:+.3f} mm")
        print(
            f"极差   X {dx:.3f} mm   Y {dy:.3f} mm，最远两次相距 {p['max_pair_distance_mm']:.3f} mm。"
        )
    else:
        print("单秤只记总质量，不能用轮流称四角的方法求投影。")
    if report["notes"]:
        print(*report["notes"], sep="\n")
    print("显示位数不代表仪器精度。" + report["scope"])
    print(report["status"])


def main(argv=None):
    p = argparse.ArgumentParser(description="离线整机称重记录。优先用单秤。")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--demo", action="store_true", help="演示两种模式，不写入文件")
    action.add_argument(
        "--template",
        choices=("single", "four"),
        help="生成空白 CSV。four 仅供现成四点同步平台",
    )
    action.add_argument("file", nargs="?", type=Path, help="已填 CSV 文件")
    p.add_argument(
        "--out", type=Path, help="空白表用 .csv，记录结果用 .json。不会覆盖旧文件"
    )
    args = p.parse_args(argv)
    if args.demo:
        if args.out:
            p.error("演示仅显示，不保存为实测记录。")
        show(measure("single", [1], [(2700,), (2701,), (2700,)], demo=True))
        show(
            measure(
                "four",
                [1, 240, 160],
                [(900, 600, 700, 500), (900, 601, 700, 500), (901, 600, 699, 500)],
                demo=True,
            )
        )
        return 0
    try:
        if args.out:
            ext = ".csv" if args.template else ".json"
            require(args.out.suffix.lower() == ext, "输出扩展名须为 " + ext)
        if args.template:
            require(args.out is not None, "创建空表需要指定 --out private/文件名.csv。")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(template(args.template))
            print("已建空表，保留表头和说明。先断电、核对条件，再填三轮净读数。")
            return 0
        report = measure(*read_sheet(args.file))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf8") as f:
                json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        show(report)
        return int(bool(report["notes"]))
    except FileExistsError:
        print("STOP  输出已存在。保留旧记录，换一个新文件名。")
    except (OSError, csv.Error, UnicodeError):
        print("STOP  文件读写失败。检查目录、编码、权限和是否被表格程序占用。")
    except ValueError as e:
        print("STOP  " + str(e))
    return 2


if __name__ == "__main__":
    sys.exit(main())

"""Offline consistency checks for Microduck. Never opens hardware. Never approves motion."""

import csv
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
TABLE = BASE / "records" / "axes.csv"
AXES = [
    (s + str(j), side + name, "STS3250", "LEG")
    for s, side in [("L", "左"), ("R", "右")]
    for j, name in enumerate(["髋偏航", "髋侧摆", "髋俯仰", "膝", "踝"])
] + [
    ("N0", "颈根俯仰", "XL430", "DXL"),
    ("N1", "头俯仰", "XL430", "DXL"),
    ("H0", "头偏航", "XL330", "DXL"),
    ("H1", "头横滚", "XL330", "DXL"),
    ("H2", "下喙", "XL330", "DXL"),
]
HEADER = [
    "位置代号",
    "关节",
    "系列",
    "总线",
    "ID",
    "波特率",
    "零点q0",
    "正向符号",
    "下限计数",
    "上限计数",
    "每圈计数",
    "基准照片编号",
    "第二点日志编号",
    "型号全称",
    "备注",
]


def check(file):
    with Path(file).open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f, strict=True) if any(s.strip() for s in r)]
    if not rows or rows[0] != HEADER:
        return ["CSV 表头不匹配，请保留原列和 UTF-8 逗号分隔格式。"]
    expected = {r[0]: list(r) for r in AXES}
    errors = []
    ids = {}
    axes = set()
    rates = {}
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(HEADER):
            errors.append(f"第 {i} 行列数不同")
            continue
        r = [s.strip() for s in r]
        key = r[0]
        bus = r[3]
        prefix = f"第 {i} 行 {key} "
        if r[:4] != expected.get(key):
            errors.append(prefix + "代号、关节、系列或总线错误。")
            continue
        if key in axes:
            errors.append(prefix + "位置重复。")
        axes.add(key)
        # Report duplicate IDs and inconsistent rates even before pairing or calibration.
        if re.fullmatch(r"[+-]?[0-9]{1,9}", r[4]):
            ident = int(r[4])
            if not 0 <= ident <= (253 if bus == "LEG" else 252):
                errors.append(prefix + "ID 超出范围。")
            if (bus, ident) in ids:
                errors.append(prefix + f"与 {ids[bus, ident]} 同总线重号。")
            ids[bus, ident] = key
        if re.fullmatch(r"[+-]?[0-9]{1,9}", r[5]):
            baud = int(r[5])
            if baud <= 0 or rates.setdefault(bus, baud) != baud:
                errors.append(prefix + "总线波特率无效或不一致。")
            if bus == "DXL" and baud not in (
                9600,
                57600,
                115200,
                1000000,
                2000000,
                3000000,
                4000000,
            ):
                errors.append(prefix + "头颈读数工具不支持此波特率，请核实。")
        missing = [
            HEADER[j]
            for j in range(4, 14)
            if not r[j] or r[j] in ("待定", "待测", "未知", "?", "-")
        ]
        if missing:
            errors.append(prefix + "缺 " + "、".join(missing) + "。")
            continue
        if not all(re.fullmatch(r"[+-]?[0-9]{1,9}", v) for v in r[4:11]):
            errors.append(prefix + "ID 到每圈计数都填整数，方向写 1 或 -1。")
            continue
        baud, q0, sgn, lo, hi, n = map(int, r[5:11])
        if bus == "LEG" and baud not in (
            38400,
            57600,
            76800,
            115200,
            128000,
            250000,
            500000,
            1000000,
        ):
            errors.append(prefix + "腿部读数工具不支持此波特率，请核实。")
        if sgn not in (-1, 1):
            errors.append(prefix + "方向只能写 1 或 -1。")
        if n != 4096:
            errors.append(prefix + "每圈计数需核实。")
        if not lo < q0 < hi or hi - lo >= n:
            errors.append(
                prefix + "本表只核对单圈且零点两侧有余量的关节，跨圈或端点请单独复核。"
            )
        if not (0 <= lo <= hi < 4096):
            errors.append(prefix + "仅支持单圈位置模式 0-4095。")
        compact = re.sub(r"[- _]", "", r[13].upper())
        if bus == "LEG" and not compact.startswith("STS3250"):
            errors.append(prefix + "型号与位置不一致。")
        if bus == "DXL" and compact != (
            "XL330M288T" if r[2] == "XL330" else "XL430W250T"
        ):
            errors.append(prefix + "请核对完整型号，含 TTL 后缀 T。")
    if set(expected) - axes:
        errors.append("缺少 " + ",".join(sorted(set(expected) - axes)))
    return errors


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path, nargs="?", default=TABLE)
    args = cli.parse_args()
    try:
        errors = check(args.file)
    except (OSError, ValueError, csv.Error) as e:
        errors = ["读取失败，请核对原始 CSV 文件。" + str(e)]
    if errors:
        print("未完成。仅核对表格，不发任何硬件请求。")
        print(*errors, sep="\n")
        sys.exit(1)
    print("15/15 | 仅表内格式和逻辑一致，未核实实物、照片、转向或碰撞，不能据此使能。")

"""表格复核 R2 的 D3 独立裸线束。绝不向设备发送信号。"""

import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

NODES = {
    "N1-B/1": "G",
    "N1-B/2": "isolated",
    "N1-B/3": "D",
    "H0-A/1": "G",
    "H0-A/2": "V5",
    "H0-A/3": "D",
    "PH0/负": "G",
    "PH0/正": "V5",
}
HEADER = ["第一端", "第二端", "第一次", "轻弯后", "备注"]
PAIRS = list(combinations(NODES, 2))


def template():
    yield HEADER
    for a, b in PAIRS:
        yield [a, b, "", "", ""]


def inspect(rows):
    if not rows or rows[0] != HEADER or len(rows) != len(PAIRS) + 1:
        raise ValueError("保留原表头与 28 个组合，不要合并或删除行。")
    issues = []
    for num, (line, (a, b)) in enumerate(zip(rows[1:], PAIRS), 2):
        if len(line) != 5 or line[:2] != [a, b]:
            raise ValueError(f"第 {num} 行标签、顺序或列数不符。")
        expected = "通" if NODES[a] == NODES[b] else "断"
        readings = [cell.strip() for cell in line[2:4]]
        if readings != [expected] * 2:
            if any(cell not in ("通", "断") for cell in readings):
                kind = "记录不完整或存疑"
            elif readings[0] != readings[1]:
                kind = "两次不一致"
            elif expected == "通":
                kind = "应有连接却开路"
            else:
                kind = "不同节点误通"
            issues.append(f"第 {num} 行 {a} ↔ {b}  {kind}")
    return issues


def demo():
    rows = list(template())
    for line, (a, b) in zip(rows[1:], PAIRS):
        line[2:4] = ["通" if NODES[a] == NODES[b] else "断"] * 2
    if inspect(rows):
        raise ValueError("演练基准异常")
    rows[PAIRS.index(("N1-B/2", "H0-A/2")) + 1][2:4] = ["通", "通"]
    issues = inspect(rows)
    if len(issues) != 1:
        raise ValueError("未识别正极直通错误")
    print("SYNTHETIC |", issues[0])
    print("DEMO MATCH | 已拦下假设的跨电压直通。没有测量线束。")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    op = ap.add_mutually_exclusive_group(required=True)
    op.add_argument("--demo", action="store_true")
    op.add_argument("--check", type=Path)
    op.add_argument("--new", type=Path)
    a = ap.parse_args()
    try:
        if a.demo:
            demo()
        elif a.new:
            if a.new.suffix.lower() != ".csv":
                raise ValueError("请用新 CSV 文件。")
            a.new.parent.mkdir(parents=True, exist_ok=True)
            with a.new.open("x", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(template())
            print("D3 | 仅限已完全断开所有端口的无电、无器件裸线。存疑留空。")
        else:
            with a.check.open(encoding="utf-8-sig", newline="") as f:
                issues = inspect(list(csv.reader(f, strict=True)))
            if issues:
                print("STOP | D3 保持离线。")
                print(*issues, sep="\n")
                return 1
            print(
                "TABLE_ONLY | 28 对记录吻合。不证明端子方向、绝缘、线径、载流或实装情况。不能据此上电。"
            )
        return 0
    except (OSError, ValueError, csv.Error) as e:
        print("STOP |", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())

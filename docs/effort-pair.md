# 两个驱动系数同时变化时的十二步边界

[固定表对照](stride-effort-combo.md)记录了力矩和电压系数一起取 0.90 的结果。这里把两个系数同时设为同一个数 `x`，分别测试 0.890、0.895、0.898、0.899、0.900、0.901、0.905、0.910，并对每条轨迹单独验证预测分界的上下两侧。所有系数都来自[模拟驱动包络](drive-margin.md)。它们没有经过实物标定，不能转换为设备的电压、额定力矩、供电设置或允许运动的条件。

## 计算口径

先以额定模拟包络完整回放同一张固定十二步表，记录 28,000 个 0.5 ms 物理子步上十个模拟轴的带符号 PD 需求和角速度。程序拒绝已限幅、不完整、有警告或命令不一致的轨迹。数据只用于离线诊断，不能回流到发令逻辑。

按 `DriveMargin().envelope()` 取平坦上限 C、力矩截距 B 和空载角速度 W。令 d 是需求绝对值，s 为角速度绝对值除以 W。两个系数均为 x 时，平坦上限为 Cx²。只有需求与角速度同号且 d 大于零时，还要满足速度斜率约束 d ≤ Bx(x − s)。因此每个子步、每个轴都要求

- 平坦上限给出 x ≥ √(d/C)。
- 同向驱动还要求 x ≥ s/2 + √((s/2)² + d/B)。
- 对所有适用项取最大值，得到名义轨迹恰好不被限幅的共同系数 `bounds.unclipped.required_scale`。不能把单独降低某一个系数时的界限直接当成共同系数。

`bounds.counted` 只在计算时把 d 换成 max(0, d − 10⁻⁶ N·m)，沿用现有饱和计数的容差。小于计数容差的实际限幅仍可能改变后续轨迹。`nominal_first_counted_ms` 是原轨迹上的预测时间，`first_saturation_ms` 是重新积分后的实际仿真时间。每个测试点都从初始姿态重新回放。低于边界按 `counted − 0.0001` 取值，高于边界按 `unclipped + 0.0001` 取值。最终只按原有的完整动作判据统计 `twelve_complete`，保留 `reasons` 中的所有故障。

## 复算

在仓库根目录使用已有仿真环境。每组 12 行，每行含 1 次名义回放结果、8 个固定系数及 2 个分界对照。退出码 0 表示程序完成。代码没有设备后端，记录始终保持禁止动作授权和硬件输出。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_effort_pair.py'
mkdir -p runs
out=$(mktemp -d runs/effort-pair.XXXXXX) || exit 1
python -m tools.effort_pair --profile j3 --group rails > "$out/rails.jsonl"
python -m tools.effort_pair --profile j3 --group frames > "$out/frames.jsonl"
python - "$out" <<'PY'
from collections import Counter
from pathlib import Path
import json
import sys

for group in ("rails", "frames"):
    rows = [json.loads(s) for s in Path(sys.argv[1], group + ".jsonl").read_text().splitlines()]
    assert len(rows) == len({r["nominal_job_id"] for r in rows}) == 12
    assert len({r["commands_sha"] for r in rows}) == 1
    runs = [item for row in rows for item in row["runs"]]
    assert len(runs) == 120
    assert not any(r["hardware_output"] or r["authorizes_motion"] for r in rows + runs)
    print(group, max(row["bounds"]["unclipped"]["required_scale"] for row in rows))
    print(Counter((r["role"], bool(r["saturated_substeps"])) for r in runs))
    for x in sorted({r["scale"] for r in runs if r["role"] == "grid"}):
        a = [r for r in runs if r["role"] == "grid" and r["scale"] == x]
        assert len(a) == 12
        print(x, sum(r["twelve_complete"] for r in a), sum(r["saturated_substeps"] for r in a),
              Counter(reason for r in a for reason in r["reasons"]))
PY
```

## J3 回放结果

J3 命令表的 SHA-256 为 `d28f8d5d654b40b8ec6500de99c3e80ba677f118be5699295a5813aebe09802b`。在标称驱动下，两组各 12 条均完成。下表分开列出动作通过数和全部 12 条中累计的饱和物理子步数。

| 共同系数 | rails 通过 / 12 | rails 饱和子步 | frames 通过 / 12 | frames 饱和子步 |
| ---: | ---: | ---: | ---: | ---: |
| 0.890 | 0 | 214 | 0 | 92 |
| 0.895 | 3 | 49 | 2 | 26 |
| 0.898 | 6 | 7 | 3 | 15 |
| 0.899 | 12 | 0 | 9 | 4 |
| 0.900 | 12 | 0 | 10 | 2 |
| 0.901 | 12 | 0 | 10 | 2 |
| 0.905 | 12 | 0 | 12 | 0 |
| 0.910 | 12 | 0 | 12 | 0 |

- `rails` 的最紧共同系数为 0.898979600，对应第 73 行的 11018 ms。在 0.890 档另有 3 条同时扭转超限。
- `frames` 的最紧共同系数为 0.902550121，对应第 10 行的 9734 ms。第 10、11 行在 0.900 时各饱和 1 个子步。0.890、0.895、0.898 三档各有 2 条同时扭转超限。
- 24 条名义轨迹中，最紧点均来自模拟轴 8 的平坦力矩上限。速度斜率仍逐子步计算，单元测试另有速度斜率主导的输入。
- 对 24 条输入各做 8 档和边界两侧的完整回放，合计 240 次。边界下方 24 次均发生饱和，上方 24 次均未饱和。240 次的首次计数时间都与名义轨迹预测一致，包括双方均为空的情形。其他轨迹仍可能因先发生容差以内的限幅而出现分歧。

两组都复用了开发阶段的背景。相邻系数是对同一输入的配对试验，不能按独立样本估计可靠率。即使不饱和，足底扭转、滑移和其他动作判据仍需单独复核。

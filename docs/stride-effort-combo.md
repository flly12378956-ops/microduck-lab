# 同时降低两个驱动系数的十二步对照

[上一轮 H8 和 H9](stride-effort-mild.md) 在四档单项降额下均通过 48 条，但力矩和电压系数同时取 0.90 后，12 个组合都饱和。**J2 在同一组 12 个组合中全部通过，最小模拟力矩余量只有 0.001974 N·m。** 单独把力矩系数降到 0.80 时，J2 只有 1 个组合通过。两个系数来自[假设驱动模型](drive-margin.md)，不能换算为实际电池电压、驱动电流或舵机能力。

三条新表均按 100 Hz 规划拍号顺序取值，没有地面识别、姿态反馈、在线切表、收步分支或设备输出。没有用预知延迟、未来传感器读数或模拟器状态来决定发令。仿真真值只用于离线诊断和选参数。原始的默认表、收步对照及验收条件不变。固定十二步结果不能代替闭环触发和提前收步验证。

## 从失败定位改动

- **H89** 在 H8 上叠加 H9 独有的 `[517:520, 1]` 减一格，等价于在 H9 上叠加 H8 的 `[513:518, 6]` 减一格。效果没有简单相加，标称驱动的一组背景重新出现扭转超限。
- **J1** 从 H9 出发，利用离线记录的逐子步需求定位局部峰值，修改 21 处短脉冲。沿用每两步 131 拍的节律，在相似支撑相位重复部分调整。J1 与 H9 首次差异在零基第 334 拍，最后差异在第 1107 拍。每个命令最多偏移 6 格，速度和加速度仍分别受每拍 8 格和二阶差 3 格的约束。
- **J2** 在 J1 上修正 3 处。第 467–470 拍对轴 0 加两格，第 470 拍开始对轴 1 施加幅度三格、上升和回落各四拍的取整脉冲，第 967–972 拍对轴 8 加两格。前两处降低右脚结束支撑时的扭转和滑移，却导致 9.71 秒附近出现新的力矩峰值，最后一处专门针对这次回退。轴号均为仿真数组索引。

所有改动都在固定表生成时完成。下列入表候选均从初始姿态重跑完整动作。报告保留了原始的失败表，避免把一组的最佳值拼成一条虚构轨迹。

## 复算

使用已有仿真环境，从仓库根目录运行。下列命令新建一个空目录保存输出，目录已存在时应换名，避免覆盖旧报告。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_*effort*.py'
mkdir -p runs
out=$(mktemp -d runs/effort-combo.XXXXXX) || exit 1
python -m tools.effort_scan --profile h89 j1 j2 --group frames > "$out/frames.jsonl"
python -m tools.effort_scan --profile h89 j1 j2 --group capacity > "$out/capacity.jsonl"
python -m tools.effort_scan --profile h89 j1 j2 > "$out/development.jsonl"
python -m tools.effort_scan --profile h89 j1 j2 --bounds > "$out/bounds.jsonl"
python - "$out" <<'PY'
from collections import Counter
from pathlib import Path
import json
import sys

for group, n in (("frames", 12), ("capacity", 72), ("development", 288), ("bounds", 12)):
    f = Path(sys.argv[1], group + ".jsonl")
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    assert len(rows) == 3 * n
    assert not any(r["authorizes_motion"] or r["hardware_output"] for r in rows)
    for name in ("h89", "j1", "j2"):
        a = [r for r in rows if r["profile"] == name]
        assert len({r["job_id"] for r in a}) == len(a) == n
        assert len({r["commands_sha"] for r in a}) == 1
        if group == "bounds":
            for slot in ("7", "9", "10", "11"):
                print(group, name, slot, min(r["bounds"][slot]["min_margin_Nm"] for r in a))
            continue
        print(group, name, sum(r["twelve_complete"] for r in a), len(a),
              Counter(s for r in a for s in r["reasons"]),
              sum(r["saturated_substeps"] for r in a))
        if group == "capacity":
            print(Counter((r["torque_scale"], r["voltage_scale"], r["twelve_complete"]) for r in a))
        if group == "development":
            print(Counter(r["slot"] for r in a if not r["twelve_complete"]))
PY
```

退出码 0 表示报告生成完成。请同时检查 `twelve_complete` 和 `reasons`，单个首次超限时间为空不能排除拼接支撑区间上的超限。表摘要见 `tests/test_stride_effort_combo.py`。十二步以外的步数或提前收步参数均不适用。

## 固定表回放

下表的数字是完成全部十二步且满足原判据的记录数。单项四档分别只将力矩或电压系数降至 0.85、0.86。机架组、六档全程包络和原供电开发组分别计数，使用重复背景，不能相加估计独立样本通过率。

| 表 | 单项四档 / 48 | 两项 0.90 / 12 | 力矩 0.80 / 12 | 机架组 / 12 | 供电开发组 / 288 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H89 | 44 | 0 | 0 | 10 | 220 |
| J1 | 48 | 12 | 3 | 10 | 270 |
| J2 | 48 | 12 | 1 | 12 | 266 |

H89 的单项四档全部未饱和，但原 `rails` 第 39 行每档都扭转 0.511328°，机架组第 7 和 12 行也超过 0.50°。在全程 0.80 力矩和 0.90 联合降额下分别出现 1689 与 728 个饱和子步。原供电开发组共 68 条失败，其中 48 条饱和，22 条扭转超限，2 条同时出现两种失败。

- J1 的机架组第 6 和 7 行分别扭转 0.501780° 和 0.560744°。在全程 0.80 力矩档的 12 条回放中累计饱和 52 个物理子步。原供电开发组 18 条失败全部在第 7 档，累计饱和 104 个子步。
- J2 的机架组最大扭转 0.484849°。全程 0.80 力矩档累计饱和 57 个子步，11 条失败里有 1 条也超过扭转限值。原供电开发组的 `supply` 和 `rails` 各通过 133/144，22 条失败均在第 7 档，累计饱和 114 个子步。其中 2 条同时扭转超限。第 9 档和两段局部降额均通过。
- 联合降额下，J2 最大需求为 1.163009 N·m，最大扭转 0.466307°，最大滑移 1.879223 mm，最短步长 21.209606 mm，最大间隔 681 ms，饱和子步为零。标称机架、无附加载荷与质心偏移时，平地、脉冲和条带三种地面 0 ms 延迟下分别扭转 0.427501°、0.438967°、0.445085°，4 ms 延迟下分别为 0.423351°、0.432475°、0.445831°。0.46° 只作优化目标，验收线仍为 0.50°。

逐 0.5 ms 子步的 `--bounds` 诊断在未饱和的名义轨迹上同时考虑力矩上限和速度斜率。按第 9 档估算，J1 最小余量为 0.000335419 N·m，J2 为 0.001973622 N·m。J2 最紧点在原 `rails` 第 3 行条带背景的 5510 ms、模拟轴 8。按第 7 档估算，J2 最小余量为 −0.012409 N·m。发生限幅后，实际仿真轨迹会改变，完成数一律来自重新积分的回放。

## 仍存在的回退

另有 272 条已经用于调参的历史开发输入，组内混合了载荷、地面、时延和驱动条件。这里只列配对统计，与上面的公开命令行分开。E8 的原始通过数为 159，H9 为 261，J1 为 251，J2 为 263。J1 使 E8 原来通过的 6 条失败，J2 保住了 E8 原来通过的 159 条。J2 恢复了 H9 的 11 条失败，却又让 H9 原来通过的 9 条失效，其中 8 条超扭转、1 条超滑移。不能据此认为 J2 在所有原有输入上更优，也不能用这批调参数据替代独立验证。

# 全程降额与足底扭转的折中

接着看[力矩和电压系数同时下降时的复算](stride-effort-combo.md)。J2 在同一批联合降额 0.90 的十二条记录都走满，但全程力矩系数仅 0.80 时仍有十一条失败。

这些是 [低力矩固定表对照](stride-effort.md) 的补充实验。所有表都从已有十二步表离线生成，只按 100 Hz 规划拍号取行，不根据模拟器中的姿态、地面、力矩余量或将来的信号选表。没有接入提前收步、实机发令、在线估计或异常触发器。原来的三个默认对照和 E8 收步表保持原样。

**H3、H8 和 H9 的开发目标是全程单独降至 0.85 或 0.86。** 三条表在 12 个预设背景与地面组合的这四档中都是零饱和。把力矩系数改到 0.80，或两个系数同时改到 0.90，十二步都没有通过。另一个机架组合也会扭转超限。这里的系数只适用于[假设驱动包络](drive-margin.md)，没有量到电压、堵转力矩或实物运行余量。

## 复算同一批成功和失败

使用原仿真环境，在仓库根目录执行。每条命令只向标准输出打印结果。重定向前请使用空目录，保留之前的报告。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_*effort*.py'
mkdir -p runs/effort-mild
python -m tools.effort_scan --group frames --profile d0 h1 h2 h3 h4 h5 h6 h7 h8 h9 > runs/effort-mild/frames.jsonl
python -m tools.effort_scan --group capacity --profile d0 h1 h2 h3 h4 h5 h6 h7 h8 h9 > runs/effort-mild/capacity.jsonl
python -m tools.effort_scan --profile h3 > runs/effort-mild/h3.jsonl
```

三份报告应有 120、720、288 行。退出码 0 只表示程序完成。以下脚本统计完成数、各项失败及峰值。保留所有失败行，避免把一次未饱和等同于完整动作通过。

```sh
python - <<'PY'
from collections import Counter
from pathlib import Path
import json

for name, count in (("frames", 120), ("capacity", 720), ("h3", 288)):
    rows = [json.loads(s) for s in Path("runs/effort-mild", name + ".jsonl").read_text().splitlines()]
    assert len(rows) == count
    assert not any(x["authorizes_motion"] or x["hardware_output"] for x in rows)
    keys = ("profile", "torque_scale", "voltage_scale") if name == "capacity" else ("profile", "slot")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for key, batch in groups.items():
        failures = Counter(reason for row in batch for reason in row["reasons"])
        print(name, key, sum(r["twelve_complete"] for r in batch), len(batch),
              max(r["peak_twist_deg"] for r in batch), failures)
PY
```

`capacity` 以 `rails` 的四种标称背景与三种地面为底，每种组合都从初始姿态重跑六档全程包络。前四档为力矩和速度相关系数分别单独降至 0.85 或 0.86，另一系数保持 1。后两档为原第 7、9 档。报告把新档的 `slot` 写成 `null`，用 `torque_scale` 和 `voltage_scale` 区分。六档重用了相同的背景，不能按独立样本估计可靠率。固定十二步表不支持 `--returns` 或较短的 `--steps`。

## 试验结果

| 固定表 | 四档单独降额，48 条 | 0.80 与 0.90×0.90，24 条 | 机架组，12 条 | 机架组最大扭转 ° |
| --- | ---: | ---: | ---: | ---: |
| D0 | 48 | 24 | 7 | 0.603832 |
| H1 | 48 | 0 | 10 | 0.566999 |
| H2 | 40 | 0 | 11 | 0.529082 |
| H3 | 48 | 0 | 11 | 0.515389 |
| H4 | 48 | 0 | 7 | 0.604205 |
| H5 | 48 | 0 | 11 | 0.575472 |
| H6 | 44 | 0 | 10 | 0.552729 |
| H7 | 44 | 0 | 10 | 0.537852 |
| H8 | 48 | 0 | 11 | 0.524934 |
| H9 | 48 | 0 | 11 | 0.520970 |

D0 在 E8 上叠加五处调整，以保留低力矩能力。H1 则从 M18 出发，第 265–345 拍逐步抬高双髋俯仰各 35 格，第 400–442 拍过渡到各 36 格，配合膝、踝和髋部横向小调整，第 1020–1136 拍回正。按原始命令格检查幅度、速度及二阶差。H2–H9 是 H1 相邻的整数格试验。每次改变后都重跑整个动作，局部指标改善仍有可能造成后续失败。

H3 只在 H1 的零基索引 `[396:401, 5]` 减一格、`[518:521, 9]` 加两格。小端 float64 命令 SHA-256 为 `9d90fea936641bed5666db5f12899f6594ac79aa0a004f049526298ea53cbf4d`。

- 四档单独降额的最大需求为 1.217205 N·m，最大扭转 0.495015°，最大滑移 1.832026 mm，最短步长 20.7582 mm，最大间隔 676 ms，最大倾角 9.70758°。0.85 时平坦力矩上限是 1.2225125 N·m，剩余约 0.00531 N·m。这个差值仅反映该项模拟上限。
- 零附加质量、零质心改动、固定 0 ms 时，平地、脉冲、条带的最大扭转分别为 0.422098°、0.448074°、0.446486°。固定 4 ms 的标称机架分别为 0.429689°、0.451235°、0.474686°。0.46° 是优化目标，验收线始终为 0.50°。
- 机架组第 9 行扭转 0.515389°。完整支撑记录的原始首次超限字段可以为空，仍要看拼接后的支撑角及失败列表。
- 0.80 与 0.90×0.90 的十二个组合累计分别出现 1684 和 752 个饱和子步，24 条全部失败。原有 `supply` 和 `rails` 开发组共 288 条，H3 通过 240 条。失败的 48 条保留原始饱和记录和其他动作失败原因。

## 再降低标称扭转

H8 在 H3 的 `[513:518, 6]` 减一格。H9 从 H3 出发，仅在 `[517:520, 1]` 减一格。两者均在标称机架、零额外质量与零质心改动的六个组合中达到 0.46° 优化目标。下表按平地、脉冲、条带的顺序给出角度。

| 表 | 0 ms 时扭转 ° | 4 ms 时扭转 ° | 四档单独降额最大需求 N·m | 四档单独降额最大扭转 ° | 最大滑移 mm | 最短步长 mm | 最大间隔 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| H8 | 0.419669、0.442197、0.424600 | 0.413871、0.447881、0.453823 | 1.217006 | 0.486091 | 1.825209 | 20.9665 | 676 |
| H9 | 0.431130、0.449687、0.451182 | 0.410242、0.447122、0.459899 | 1.217205 | 0.484977 | 1.823209 | 20.7151 | 675 |

六档全程降额共 720 行，无警告或提前退出。H8 的机架组第 12 行和 H9 的第 8 行仍扭转失败。0.80 和 0.90×0.90 两档中，H8 累计饱和 1710 和 728 个子步，H9 累计饱和 1685 和 715 个子步。两者均未恢复这 24 条。全部试验的命令摘要保存在 `tests/test_stride_effort_mild.py`。

测试只验证确定性固定表和指定仿真条件。没有由上述对照推出设备能提供某一驱动包络，也没有用表间切换规避失败。不同载荷、延迟和接触条件仍需独立复核。

# 在 84 步末段减小右脚修正

**小幅右脚修正恢复了原陀螺误修正的两条已知轨迹，也保住了完全不干预会丢失的一条短步。** 冻结后另测 20 个新背景，额定扭矩和九成扭矩共 240 条，仅有 1 条使用了小幅动作。它在 4.204 s 已经饱和，减小右脚修正后又多了一次短步违规。相对原陀螺策略，这 240 条输入中没有轨迹由失败变成通过，也没有轨迹由通过变成失败。这次证据支持保留实验选项，尚不足以更换默认策略。

这是合成数据和离线动力学试验。没有设备接入、运动输出、实机误差验证或通信失效时的保护动作。小幅修正只能处理部分末段误判，早已发生的扭转和饱和仍是失败。

## 决策和计分

沿用[原陀螺策略](stride-response.md)的首包时钟、20 ms 预发、38 次航向修正和已冻结的三个预测器。控制器读取带噪三轴陀螺、时间戳以及已算出的航向。假设 200 Hz 观测按序到达，采样后 10 ms 内可用。扭矩档位、接触状态、真实步长、场景和编号都不参与动作选择。两种驱动上限使用同一套规则。

只允许原本会做右脚修正的轨迹减小幅度。起步与中段都没有额外修正，记起步分数为 P，中段左步预测为 L，末段右步预测为 R。复用[不干预实验](stride-selective.md)的两个条件。

- R 在 [19.50, 20.50) mm 内。
- L + R < 41 + 6 × (P − 0.33)。

条件只作用于预测结果。它们来自开发数据的经验筛选，没有校准成概率。两项同时成立时，`Response(weights, taper=True)` 给零基关节 8、9 各加一个峰值 3 格、中心 5760、半宽 20 的平滑脉冲，省去原修正中心 5808 的反向脉冲。原方案中心 5760 时两轴各加 6 格，中心 5808 时零基轴 8 减 2 格。其他情况下沿用全部原决策，默认行为保持不变。计数和索引仅供仿真复算。

末段使用截至 56.030 s 的观测，56.040 s 作出选择，首次变化在零基目标 5746。距离该目标预发还有 1,400 ms。这是仿真时序上的余量，未测实体设备的计算时延。

沿用 `sim.stride_distance.reasons`。每次连续积分 61.16 s，6,116 个目标，0.5 ms 动力学子步、1 ms 接触审计。全程必须从右脚开始交替走完 84 步，每一步至少前进 20 mm，相邻落脚间隔至多 700 ms。原始、合并和填补三种口径的支撑扭转都不超过 0.50°，原始和填补两种口径的滑移都不超过 2 mm，目标及一、二阶差分合规，全程零饱和、无仿真警告、最后 1 s 通过原静止检查。提前退出不计通过。

## 如何选定脉冲

先在已触发不干预的 6 条开发输入上比较 59 种末段动作，包含原修正和不干预。再用其中 8 种动作检验另外 15 条已知短步。后 15 条在实际策略中不会改用小幅修正，强制替换只用于比较候选的步长余量。从同一完整前缀分支复算末段时，先用原修正与不干预两个端点对照已有完整积分。筛选考虑既有通过是否丢失、饱和是否增加、短步恢复情况、扭转和峰值需求。最终选中的是按枚举顺序排在并列首位的编号 12 的方案。

旧 11 组包含 1,479 条输入，已知的 `pairs36` 第 114 行短步促成本次设计。虽然候选排序没有用到 `pairs36`，本表仍将其和 `pairs36low` 作为开发回归。旧记录先按输入、源码、预测和动作摘要核验，实际改动轨迹的每条输入均从零开始完整复算，未改变动作的输入复用原结果。`probe6` 有 54 条首包放行后等效的输入，`calibration216` 参与模型拟合，不能将所有行当成相互独立的样本。

冻结后用种子 1680086751 生成 20 个新背景，每个背景有两份测量噪声和三种地面。质量偏差 ±60 g，躯干各轴偏移 ±0.8 mm，常态摩擦系数 0.73–0.89，基准延迟 2–6 ms，传输抖动 ±2 ms。`turn20` 和 `turn20low` 分别按额定和全程九成扭矩复算，除上限外逐项配对。每一行都执行完整的新控制器仿真，并与重建的选择、时刻和目标摘要比对。原陀螺没有动作时与首包 D1 共用一次积分，不干预的结果由两者中对应的一条原轨迹给出。复算后这两组也属于已使用的数据。

## 完整通过数

下文的通过数均要求完整走完 84 步。四种策略共用全部物理判据。

- **首包 D1** 只使用原航向控制。
- **原陀螺** 可额外调整起步、中段或末段。
- **不干预** 只在末段右修正和较早的预测不一致时，保留未修正的末段。
- **小幅修正** 在同一情形改用幅度较小的右脚动作。

开发组合计包含 demo、local、range、clock18、probe6 和 power。表中“原右修正”统计原陀螺选择右脚修正的次数，“缩小”统计其中真正改变动作的次数。后两列是逐行成对变化。

| 组别 | 输入 | 首包 D1 | 原陀螺 | 不干预 | 小幅修正 | 原右修正 | 缩小 | 相对原陀螺恢复 | 相对原陀螺新增失败 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 开发组合计 | 543 | 325 | 405 | 405 | 405 | 130 | 1 | 0 | 0 |
| calibration216 | 216 | 112 | 153 | 153 | 153 | 58 | 0 | 0 | 0 |
| mirror24 | 144 | 81 | 106 | 107 | 107 | 27 | 3 | 1 | 0 |
| mirror24low | 144 | 41 | 48 | 49 | 49 | 29 | 2 | 1 | 0 |
| pairs36 | 216 | 109 | 135 | 134 | 135 | 44 | 2 | 0 | 0 |
| pairs36low | 216 | 62 | 84 | 84 | 84 | 39 | 0 | 0 | 0 |
| turn20 | 120 | 70 | 80 | 80 | 80 | 43 | 0 | 0 | 0 |
| turn20low | 120 | 47 | 51 | 51 | 51 | 42 | 1 | 0 | 0 |

共记录 1,719 条输入，小幅修正通过 1,064 条，未通过 655 条。原陀螺共选中右脚修正 412 次，实际缩小 9 次。旧 11 组中缩小了 8 次，逐条重新积分。新两组共 612 次完整动力学积分。全部组别中四种策略均无仿真警告或提前退出。

### 新背景的分层结果

| 组别 | 地面 | 输入 | 首包 D1 | 原陀螺 | 不干预 | 小幅修正 | 缩小 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| turn20 | level | 40 | 24 | 30 | 30 | 30 | 0 |
| turn20 | pulse | 40 | 22 | 24 | 24 | 24 | 0 |
| turn20 | strip | 40 | 24 | 26 | 26 | 26 | 0 |
| turn20low | level | 40 | 21 | 25 | 25 | 25 | 0 |
| turn20low | pulse | 40 | 18 | 18 | 18 | 18 | 0 |
| turn20low | strip | 40 | 8 | 8 | 8 | 8 | 1 |

以 20 个背景为单位配对重抽样，每次保留同一背景下的两份噪声和三种地面，种子 314870179，20,000 次。表中改善和退化指每个背景六行的净变化。

| 新组 | 对照 | 改善背景 | 退化背景 | 通过率差，百分点 | 95% 区间，百分点 |
| --- | --- | --- | --- | --- | --- |
| turn20 | 首包 D1 | 5 | 2 | +8.33 | -4.17 至 +23.33 |
| turn20 | 原陀螺 | 0 | 0 | 0.00 | 0.00 至 0.00 |
| turn20 | 不干预 | 0 | 0 | 0.00 | 0.00 至 0.00 |
| turn20low | 首包 D1 | 3 | 1 | +3.33 | -5.00 至 +12.50 |
| turn20low | 原陀螺 | 0 | 0 | 0.00 | 0.00 至 0.00 |
| turn20low | 不干预 | 0 | 0 | 0.00 | 0.00 至 0.00 |

相对首包 D1 的两个区间均跨过零。其余对照中的零差值来自本批样本每一行通过与失败完全一致。尤其是额定组从未改变动作，不能用零宽区间证明其他场景也不会退化。

两档逐项配对后，首次饱和前的 120 次起步、64 次中段和 64 次末段决策分别一致。两档都完全没有饱和的 63 对，目标、角速度、位姿摘要和全部判据相同。

## 三个已知问题和保留的失败

下表列出全部实际缩小的动作。预测和三列实测都是第 83 步右脚前进量。错误按完整轨迹记录，可同时出现几种。

| 组别 | 行号 | 预测 mm | 原表实际 mm | 原修正 mm | 小幅修正 mm | 原修正违规 | 小幅修正违规 | 小幅修正首次违规 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| range | 103 | 19.5165 | 20.6542 | 21.8318 | 21.2824 | 无 | 无 | — |
| mirror24 | 24 | 19.9742 | 21.1370 | 22.1298 | 21.6768 | twist | 无 | — |
| mirror24 | 37 | 20.1457 | 20.6349 | 21.8107 | 21.2687 | 无 | 无 | — |
| mirror24 | 38 | 20.1786 | 20.6175 | 21.7926 | 21.2518 | 无 | 无 | — |
| mirror24low | 37 | 20.1457 | 20.6349 | 21.8107 | 21.2687 | saturation | 无 | — |
| mirror24low | 89 | 20.2941 | 21.1959 | 22.4930 | 21.7316 | saturation+twist | saturation+twist | 3840 |
| pairs36 | 109 | 19.5409 | 19.8514 | 20.9320 | 20.5164 | twist | twist | 9109 |
| pairs36 | 114 | 19.9850 | 19.9367 | 21.0180 | 20.6019 | 无 | 无 | — |
| turn20low | 24 | 19.5109 | 19.2683 | 20.4486 | 19.8848 | saturation+twist | saturation+step_length+twist | 4204 |

- `mirror24` 第 24 行，原表第 83 步实际已达 21.1370 mm。完整修正导致左脚按填补口径在 58.490 s 首次扭转超限，峰值 0.508876°。小幅修正后的扭转峰值为 0.476595°。
- `mirror24low` 第 37 行，完整修正在 57.955 s 有一个 0.5 ms 子步饱和。小幅修正后无饱和，记录的需求峰值从 1.298418 降到 1.292876 N·m。最大需求按原采样口径统计，零饱和则核对每个动力学子步。
- `pairs36` 第 114 行，完全不干预使第 83 步仅有 19.93668 mm，小幅修正使其达到 20.60191 mm，保住了原陀螺修正下的通过。
- `mirror24low` 第 89 行在 3.840 s 就出现饱和，`pairs36` 第 109 行在 9.109 s 已经发生左脚扭转超限。后者的小幅修正消除了末段短步，整条依然计失败。
- `pairs36` 第 69 行的首包 D1 通过，起步修正后却在 49.723 s 出现左脚原始扭转超限。该行采用起步与左脚末段修正，右脚规则没有介入。任何 56.040 s 作出的新选择也无法挽回更早的违规。
- `turn20low` 第 24 行，控制器从右脚预测值 19.51091 mm 选择小幅修正。这是两组新数据唯一一次缩小动作。饱和子步从 10 次降至 9 次，实测第 83 步从 20.44863 降至 19.88483 mm。尽管整条仍判失败，短步这一项出现了新的违规。

### 首包 D1 通过而小幅修正策略失败的每一行

| 组别 | 行号 | 地面 | 选择 | 首因 | 脚 | 首次时刻 ms | 第 83 步 mm | 峰值扭转 ° |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pairs36 | 69 | strip | launch+left | raw_twist | L | 49723 | 20.47635 | 0.524072 |
| turn20 | 50 | pulse | launch+balance_left | short | R | 57566 | 19.93745 | 0.452007 |
| turn20 | 52 | level | launch+balance_left | short | R | 57566 | 19.93735 | 0.435340 |
| turn20 | 53 | pulse | launch+balance_left | short | R | 57566 | 19.93745 | 0.452007 |
| turn20 | 109 | level | launch+left | raw_twist | L | 9112 | 21.21782 | 0.534576 |
| turn20 | 111 | strip | launch+left | raw_twist | L | 11721 | 21.31251 | 0.592656 |
| turn20low | 50 | pulse | launch+balance_left | short | R | 57566 | 19.93745 | 0.452007 |
| turn20low | 52 | level | launch+balance_left | short | R | 57566 | 19.93735 | 0.435340 |
| turn20low | 53 | pulse | launch+balance_left | short | R | 57566 | 19.93745 | 0.452007 |

额定新组相对首包 D1 恢复 15 条、损失 5 条，九成扭矩组恢复 7 条、损失 3 条。第 50、52、53 行在两档都有起步与中段左髋修正，第 83 步实际不满 20 mm。其余退化都发生在末段选择之前。这些退化在原陀螺中已经存在，上表没有一行使用本次小幅动作。

### 剩余风险

以下为小幅修正策略。饱和、扭转、短步、滑移按输入计数，可重叠。步长、间隔、峰值和需求上界只统计完整通过样本。

| 组别 | 失败 | 饱和 | 扭转 | 短步 | 滑移 | 最短 mm | 最长间隔 ms | 峰值扭转 ° | 峰值滑移 mm | 最大需求 N·m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 开发组合计 | 138 | 64 | 93 | 28 | 12 | 20.00822 | 675 | 0.499645 | 1.83017 | 1.35470 |
| calibration216 | 63 | 0 | 54 | 21 | 0 | 20.07903 | 675 | 0.499712 | 1.90146 | 1.36075 |
| mirror24 | 37 | 0 | 34 | 10 | 0 | 20.07948 | 674 | 0.499458 | 1.91698 | 1.34550 |
| mirror24low | 95 | 79 | 41 | 10 | 0 | 20.08205 | 673 | 0.499458 | 1.57367 | 1.29288 |
| pairs36 | 81 | 0 | 65 | 27 | 0 | 20.07469 | 674 | 0.499910 | 1.64750 | 1.33165 |
| pairs36low | 132 | 96 | 65 | 27 | 0 | 20.07469 | 674 | 0.492329 | 1.64750 | 1.29388 |
| turn20 | 40 | 0 | 34 | 11 | 0 | 20.03875 | 674 | 0.498974 | 1.65342 | 1.32790 |
| turn20low | 69 | 57 | 34 | 11 | 0 | 20.15169 | 672 | 0.498974 | 1.65342 | 1.29294 |

九成扭矩新组中，首包 D1 有 56 条出现饱和，原陀螺和小幅修正均有 57 条。饱和子步数依次为 3,301、3,377 和 3,376。小幅修正没有解决低扭矩运行的主要限制，临界通过项的扭转和步长余量仍很小。

## 复算

在仓库根目录的 Linux 或 WSL 环境执行，依赖与[原实验](stride-response.md)一致。下列命令在新目录重建两份拟合文件、运行回归测试，并直接从头积分两组新背景。已有拟合文件时可以沿用校验通过的相同文件。

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p runs
e=$(mktemp -d runs/taper84.XXXXXXXX)
printf '%s\n' "$e"
nice -n 12 python -m sim.stride_cycles --profile corrected --workers 2 --out "$e/d1"
export MICRODUCK_D1_FIT="$e/d1/cycles.npz"
export MICRODUCK_RESPONSE_FIT="$e/gyro_fit.json"
nice -n 12 python -m tools.fit_distance_response --cycles "$MICRODUCK_D1_FIT" \
    --workers 2 --out "$MICRODUCK_RESPONSE_FIT"
export MICRODUCK_NATIVE_PARITY=1
for name in distance playout phase probeclock response selective taper
do
    nice -n 12 python -m unittest discover -s tests -p "test_stride_${name}.py" -v
done
for group in turn20 turn20low
do
    nice -n 12 python -m tools.distance_taper --family "$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --cycles "$MICRODUCK_D1_FIT" \
        --workers 2 --out "$e/$group"
    nice -n 12 python -m tools.distance_taper --review "$e/$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --out "$e/$group.json"
done
~~~

复算旧组时，可在上一个循环的组名中加入所需的旧组，或采用下方的加速复核。后者要求同一 shell 的 `w` 已指向[不干预实验](stride-selective.md)产生的完整 11 组输出，`e` 下尚没有对应组。旧数据来自不干预版本或当前版本的 `tools.distance_selective`。

~~~bash
for group in demo range clock18 probe6 local power calibration216 mirror24 mirror24low pairs36 pairs36low
do
    nice -n 12 python -m tools.distance_taper --prior "$w/$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --cycles "$MICRODUCK_D1_FIT" \
        --workers 2 --out "$e/$group"
    nice -n 12 python -m tools.distance_taper --review "$e/$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --out "$e/$group.json"
done
~~~

每组的 `manifest.json` 固定输入和源码摘要，`rows.jsonl` 的 `original` 保存两条原对照，`events` 保存本轮决策。仅在改用小幅修正时，`changed` 保存新物理记录。其余行与原陀螺结果一致。`rerun` 表示本轮是否专门执行了一次完整物理积分。相邻的复核 JSON 列出各臂首次违规和错误类型。以下脚本在同一 shell 中复算两组配对差，输出的四列通过数按首包 D1、原陀螺、不干预、小幅修正排列，后三项比较均以小幅修正减去各对照。

~~~bash
python - "$e" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np

for family in ("turn20", "turn20low"):
    effects = {}
    passed = np.zeros(4, dtype=int)
    gained = np.zeros(3, dtype=int)
    lost = np.zeros(3, dtype=int)
    changed = []
    logs = Path(sys.argv[1]) / family / "rows.jsonl"
    for i, line in enumerate(logs.read_text().splitlines(), 1):
        row = json.loads(line)
        pair = row["original"]
        group = pair["job"]["run"]["case"]["cluster"]
        clock = pair["arms"]["anchored"]
        gyro = pair["arms"]["response"]
        final = row["changed"]
        if final:
            changed.append(i)
        arms = [clock, gyro, clock if final else gyro, final or gyro]
        ok = np.array([int(not a["metrics"]["errors"]) for a in arms])
        delta = ok[-1] - ok[:-1]
        passed += ok
        gained += (delta > 0)
        lost += (delta < 0)
        effects.setdefault(group, []).append(delta)
    assert len(effects) == 20 and all(len(v) == 6 for v in effects.values())
    x = np.array([np.mean(v, axis=0) for v in effects.values()])
    rng = np.random.default_rng(314870179)
    samples = x[rng.integers(0, len(x), (20000, len(x)))].mean(axis=1)
    print(family, "passed", passed, "changed", changed)
    print("gained", gained, "lost", lost, "delta (pp)", 100 * x.mean(axis=0))
    print("95% (pp)", 100 * np.percentile(samples, [2.5, 97.5], axis=0))
PY
~~~

## 核对漏检

另用四个已知母本开展局部敏感性检查，详细结果不并入上表。每个母本先按两档重放原条件，再用六份噪声重抽和六份匹配噪声的小幅扰动，各跑两档。扰动包含有效首包时刻 ±1 ms、质量 ±6 g、三轴躯干位置各 ±0.08 mm 和摩擦系数 ±0.006。这组采用固定的首包延迟和等间隔放行，不能用来评价其他通信故障。

扣除 8 条原条件，96 条扰动中，首包 D1、原陀螺、不干预、小幅修正分别通过 30、50、52、52 条。小幅修正触发 4 次，较原陀螺恢复 2 条，无新增失败。相对首包 D1 仍漏掉一条。它的预测为 20.48625 mm，原表实测 20.43047 mm。控制器保留了完整右修正，原始扭转从 0.451735° 升至 0.520734°，57.842 s 首次越界。下面的命令沿用上节环境变量，单独重现该输入。

~~~bash
nice -n 12 python - <<'PY'
import os
from pathlib import Path
from dataclasses import replace
from tools import distance_taper as t

reference = t.jobs("mirror24")[23]
physical = dict(
    reference.run.case, seed=388730891, delay_ms=2, delta_g=-23.854483,
    trunk_shift_mm=[-0.34979, 0.050985, -0.578195], mu=0.774908,
)
job = replace(
    reference, family="adjacent", condition="local", jitter=0,
    run=t.t.cases.Run("adjacent", 15, physical, t.t.cases.DriveMargin(1.0)),
)
model = t.t.training.load(Path(os.environ["MICRODUCK_D1_FIT"]), profile=t.base.D1)
weights = t.gyro.estimates(os.environ["MICRODUCK_RESPONSE_FIT"])
t.t.d.engine.build()
row = t.compare((job, None), model, weights)
result = t.check(row, job, weights, False)
clock = row["original"]["arms"]["anchored"]
print(row["events"][-1]["command"], row["events"][-1]["score"])
print(clock["metrics"]["errors"], max(clock["metrics"]["twist"]))
print(result["first"], max(result["metrics"]["twist"]))
assert not clock["metrics"]["errors"] and row["changed"] is None
assert result["first"]["ms"] == 57842 and result["metrics"]["errors"] == ["twist"]
PY
~~~

可选的附加回归文件 `tests/test_stride_taper_replays.py` 对应这次漏检、`pairs36` 第 69 行早期扭转和第 114 行短步恢复。前两个反例的测试检查失败能否如实报告。

~~~bash
nice -n 12 python -m unittest discover -s tests -p test_stride_taper_replays.py -v
~~~

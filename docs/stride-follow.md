# 左脚中段调整后，右脚末步是否需要额外补偿

**1,719 条开发输入中，追加右脚动作 57 次，6 条由失败转为通过，未新增整段失败。** 这 6 条来自同一个已知背景的 3 条输入，各测了两档扭矩。冻结后另测 16 个新背景，两档共 192 条，均未触发追加动作。新数据能核对未触发时的行为，无法据此判断补偿效果。

以下是离线模拟实验。额外动作必须显式选择。没有连接设备，没有实机指令、功耗验证、跌倒保护或通信失效时的安全退回。

## 控制器可使用的历史

[此前的试验](stride-taper.md)限制了末段错误增加的右脚动作。仍有另一种右脚短步。走到 56.040 s 时，如果已在起步和中段分别执行过 `launch` 和 `balance_left`，原策略会保留最后两步。开发组 `turn20` 的第 50、52、53 行在两档扭矩下都由此走出约 19.937 mm 的第 83 步。

第一次尝试让这类历史都追加相同的右脚小修正。在 1,719 条旧输入中触发 83 次，恢复 6 条，也损失 1 条。`clock18` 第 74 行的右脚第 83 步从 22.86805 增至 23.40209 mm，而左脚第 84 步从 20.13681 减至 19.92774 mm，58.232 s 首次出现短步。中段左脚预测值为 18.51377 mm。

本次复用既有预测区间的 19.50 mm 下界。只有先后触发起步和中段左髋修正，而且当时的中段左脚预测在 [19.50, 20.50) mm 内，才追加右脚小修正。更低的左脚预测沿用原表，给左脚保留步长余量。这个条件来自已看到的开发反例，不能把上述数据视为独立检验。

通过 `Response(weights, taper=True, follow=True)` 启用。额定与九成扭矩的规则完全一致。仍采用 200 Hz 已到达的陀螺数据、已有的航向估计和本轮控制器的决策历史，控制器拿不到地面、驱动上限、真实姿态、接触、步长和样例编号。控制器在 56.040 s 决定，使用原有的两个小脉冲，零基轴 8 和 9 各加 3 格，中心 5760，半宽 20。首个改变的目标是 5746，在预发前留出 1,400 ms。所有计数只描述离线仿真。

原程序的 38 次航向调节、首包时钟和评分条件不变。每个模拟过程执行 6,116 个目标，共 61.16 s。必须从右脚开始交替走完 84 步，每步至少前进 20 mm，间隔至多 700 ms。原始、合并、填补三种口径的扭转都不超过 0.50°，原始和填补口径的滑移都不超过 2 mm。还需全程无饱和和仿真警告，目标及一、二阶差分合法，最后 1 s 满足原静止条件。提前退出不计通过。

追加动作的条件只依赖较早的起步与中段选择。末段谐波预测器按原流程记录分数，但不使用该分数决定是否追加。原末段预测器来自未作中段修改的参考步态。

## 对照与数据来源

- 首包 D1 只进行原航向调节。原陀螺另有起步、中段与末段选项。小幅修正是[上一版](stride-taper.md)的右脚冲突处理。本次在小幅修正基础上加入上述左脚条件。
- 旧 13 组都是开发回归。逐条核验上次记录并对实际改动的 57 条重新从初始状态积分。先前无条件补右脚会改变的 83 条中，有 26 条保留原末段。`probe6` 有 54 行首包定时后等效，`calibration216` 参与拟合。
- 新输入生成器使用种子 1066187157。每个独立背景配两种噪声和三种地面。质量偏差 ±60 g，躯干各轴偏移 ±0.8 mm，常态摩擦系数 0.73–0.89，基准延迟 2–6 ms，传输抖动 ±2 ms。`follow16` 是额定扭矩，`follow16low` 是全程九成扭矩。二者按背景、地面、噪声和通信记录配对，没有按驱动档位分流。该组在冻结前没有运行过，此后也应作为已用数据。
- 新两组共执行 506 次完整动力学积分。每条输入都实际运行新增选项的反馈控制器，旧策略动作一致时共享对照结果。新两组当前策略中，仿真警告共 0 次、未完成全部积分共 0 条。

| 组别 | 输入 | 首包 D1 | 原陀螺 | 小幅修正 | 本次 | 新动作数 | 恢复 | 新增失败 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demo | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 0 |
| local | 108 | 108 | 108 | 108 | 108 | 0 | 0 | 0 |
| range | 108 | 40 | 77 | 77 | 77 | 1 | 0 | 0 |
| clock18 | 108 | 62 | 81 | 81 | 81 | 4 | 0 | 0 |
| probe6 | 72 | 32 | 56 | 56 | 56 | 0 | 0 | 0 |
| power | 144 | 80 | 80 | 80 | 80 | 0 | 0 | 0 |
| calibration216 | 216 | 112 | 153 | 153 | 153 | 6 | 0 | 0 |
| mirror24 | 144 | 81 | 106 | 107 | 107 | 11 | 0 | 0 |
| mirror24low | 144 | 41 | 48 | 49 | 49 | 11 | 0 | 0 |
| pairs36 | 216 | 109 | 135 | 135 | 135 | 4 | 0 | 0 |
| pairs36low | 216 | 62 | 84 | 84 | 84 | 1 | 0 | 0 |
| turn20 | 120 | 70 | 80 | 80 | 83 | 10 | 3 | 0 |
| turn20low | 120 | 47 | 51 | 51 | 54 | 9 | 3 | 0 |
| 开发组合计 | 1719 | 847 | 1062 | 1064 | 1070 | 57 | 6 | 0 |
| follow16 | 96 | 39 | 49 | 49 | 49 | 0 | 0 | 0 |
| follow16low | 96 | 24 | 32 | 32 | 32 | 0 | 0 | 0 |

1,911 条记录中本次通过 1,151 条，其余 760 条均保留失败记录。不同分组的采样方法不同，总计不代表真实环境的成功概率。

“新动作数”表示相对小幅修正实际追加动作的输入数，后两列是逐条配对增减。开发组中的 `clock18` 第 74 行在条件限制后仍使用原表，第 84 步回到 20.13681 mm。开发组中段左步预测最接近分界的已恢复输入为 `turn20` 第 52 行，只有 19.50763 mm，距条件边界约 0.00763 mm。不可由此推断实际传感器重复性足够。

### 哪些输入的整段判定改变

| 组别 | 行号 | 中段左步预测 mm | 原第 83 步 mm | 新第 83 步 mm | 原判定 | 本次判定 |
| --- | --- | --- | --- | --- | --- | --- |
| turn20 | 50 | 20.14672 | 19.93745 | 20.51835 | step_length | 通过 |
| turn20 | 52 | 19.50763 | 19.93735 | 20.51795 | step_length | 通过 |
| turn20 | 53 | 19.86373 | 19.93745 | 20.51835 | step_length | 通过 |
| turn20low | 50 | 20.14672 | 19.93745 | 20.51835 | step_length | 通过 |
| turn20low | 52 | 19.50763 | 19.93735 | 20.51795 | step_length | 通过 |
| turn20low | 53 | 19.86373 | 19.93745 | 20.51835 | step_length | 通过 |

## 新组的复核

每种地面在每档各有 32 条输入。

| 组别 | 地面 | 首包 D1 | 原陀螺 | 小幅修正 | 本次 | 新动作数 |
| --- | --- | --- | --- | --- | --- | --- |
| follow16 | level | 15 | 19 | 19 | 19 | 0 |
| follow16 | pulse | 11 | 13 | 13 | 13 | 0 |
| follow16 | strip | 13 | 17 | 17 | 17 | 0 |
| follow16low | level | 11 | 15 | 15 | 15 | 0 |
| follow16low | pulse | 8 | 10 | 10 | 10 | 0 |
| follow16low | strip | 5 | 7 | 7 | 7 | 0 |

按 16 个背景配对重抽样，保留同一背景内全部六条记录，种子 314870179，20,000 次。差值为本次通过率减各对照。零宽区间只说明本批背景的净变化一致。

| 组别 | 对照 | 恢复输入 | 损失输入 | 净改善背景 | 净退化背景 | 通过率差，百分点 | 95% 区间，百分点 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| follow16 | 首包 D1 | 10 | 0 | 3 | 0 | 10.42 | 0.00 至 22.92 |
| follow16 | 原陀螺 | 0 | 0 | 0 | 0 | 0.00 | 0.00 至 0.00 |
| follow16 | 小幅修正 | 0 | 0 | 0 | 0 | 0.00 | 0.00 至 0.00 |
| follow16low | 首包 D1 | 8 | 0 | 3 | 0 | 8.33 | 0.00 至 19.79 |
| follow16low | 原陀螺 | 0 | 0 | 0 | 0 | 0.00 | 0.00 至 0.00 |
| follow16low | 小幅修正 | 0 | 0 | 0 | 0 | 0.00 | 0.00 至 0.00 |

在两档中任一档首次饱和之前，起步、中段、末段分别有 96、52、50 对已完成的观测，其选择逐项一致。两档都没有饱和的 50 对中，50 对的目标、陀螺、位姿摘要和物理判据完全一致。

新额定组 96 条中首包 D1 通过 39 条，原陀螺和后续两个版本均通过 49 条。九成扭矩组分别为 24 和 32 条。这些净改善在原陀螺策略中就已出现。

### 首包 D1 原本通过而本次失败的轨迹

| 组别 | 行号 | 先前动作与末段选择 | 首次时刻 ms | 脚 | 原因 | 峰值扭转 ° | 第 83 步 mm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| turn20 | 109 | launch+left | 9112 | L | raw_twist | 0.534576 | 21.21782 |
| turn20 | 111 | launch+left | 11721 | L | raw_twist | 0.592656 | 21.31251 |
| pairs36 | 69 | launch+left | 49723 | L | raw_twist | 0.524072 | 20.47635 |

在开发组，`pairs36` 第 69 行与 `turn20` 第 109、111 行的左脚扭转都早于末段选择。另有 `turn20low` 第 24 行已在 4.204 s 饱和，上一版减小右脚动作后第 83 步从 20.44863 降为 19.88483 mm，这一已知短步仍然存在。

### 通过余量与未解问题

各类失败可以重叠。后五列只统计完整通过的输入，需求峰值按原采样口径记录，子步饱和单独检查。

| 组别 | 饱和 | 短步 | 扭转 | 滑移 | 最短步 mm | 最长间隔 ms | 扭转峰值 ° | 滑移峰值 mm | 最大需求 N·m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 开发组合计 | 296 | 138 | 417 | 12 | 20.00822 | 675 | 0.499910 | 1.91698 | 1.36075 |
| follow16 | 0 | 10 | 43 | 0 | 20.02688 | 674 | 0.499902 | 1.63247 | 1.32428 |
| follow16low | 46 | 10 | 43 | 0 | 20.02688 | 674 | 0.499902 | 1.63247 | 1.29383 |

九成扭矩新组中，首包 D1、原陀螺、小幅修正和本次有过饱和的输入数依次为 46、46、46、46。增加末段动作无法改变更早的饱和。

## 复算

按[上一步实验](stride-taper.md)在仓库根目录准备两份拟合文件，使用同一个 Linux 或 WSL 环境。先运行附加回归，随后为两个新组分别从初始状态积分并复核结果。

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MICRODUCK_NATIVE_PARITY=1
mkdir -p runs
p=$(mktemp -d runs/follow84.XXXXXXXX)
printf '%s\n' "$p"
nice -n 12 python -m unittest discover -s tests -p test_stride_follow.py -v
for group in follow16 follow16low
do
    nice -n 12 python -m tools.distance_follow --family "$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --cycles "$MICRODUCK_D1_FIT" \
        --workers 3 --out "$p/$group"
    nice -n 12 python -m tools.distance_follow --review "$p/$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --out "$p/$group.json"
done
~~~

复算旧组也可以用上面的 `--family`。已有 `tools.distance_taper` 的完整日志时，令 `e` 指向上一步的输出根目录，下面的命令逐条复核旧日志并从零积分每条新增动作。两种途径选其一，输出目录不得重用。

~~~bash
for group in demo range clock18 probe6 local power calibration216 mirror24 mirror24low \
    pairs36 pairs36low turn20 turn20low
do
    nice -n 12 python -m tools.distance_follow --prior "$e/$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --cycles "$MICRODUCK_D1_FIT" \
        --workers 3 --out "$p/$group"
    nice -n 12 python -m tools.distance_follow --review "$p/$group" \
        --fit "$MICRODUCK_RESPONSE_FIT" --out "$p/$group.json"
done
~~~

复核报告的 `gains` 和 `losses` 相对上一版小幅修正，`failures` 保留各策略失败行和首次违规。每条 `rows.jsonl` 中，`previous` 保留原对照，`events` 是本次控制器决策，`changed` 只在追加动作时包含新物理记录。使用 `--family` 时，本版本的控制器在每一行都实际运行，并核对未改动分支与前一策略完全一致。

以下脚本在同一 shell 中复算新背景的配对区间。四个通过数依次对应首包 D1、原陀螺、小幅修正和本次。差值按前三种对照的顺序输出。

~~~bash
python - "$p" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np

for family in ("follow16", "follow16low"):
    data = {}
    counts = np.zeros(4, dtype=int)
    gained = np.zeros(3, dtype=int)
    lost = np.zeros(3, dtype=int)
    active = []
    path = Path(sys.argv[1]) / family / "rows.jsonl"
    for i, line in enumerate(path.read_text().splitlines(), 1):
        item = json.loads(line)
        old = item["previous"]
        before = old["original"]
        cluster = before["job"]["run"]["case"]["cluster"]
        clock = before["arms"]["anchored"]
        gyro = before["arms"]["response"]
        low = old["changed"] or gyro
        current = item["changed"] or low
        if item["changed"]:
            active.append(i)
        ok = np.array([int(not x["metrics"]["errors"])
                       for x in (clock, gyro, low, current)])
        diff = ok[-1] - ok[:-1]
        counts += ok
        gained += (diff > 0)
        lost += (diff < 0)
        data.setdefault(cluster, []).append(diff)
    assert len(data) == 16 and all(len(v) == 6 for v in data.values())
    values = np.array([np.mean(v, axis=0) for v in data.values()])
    rng = np.random.default_rng(314870179)
    index = rng.integers(0, len(values), size=(20000, len(values)))
    sampled = values[index].mean(axis=1)
    print(family, "passed", counts, "triggered", active)
    print("gains", gained, "losses", lost, "delta (pp)", 100 * values.mean(axis=0))
    print("95% (pp)", 100 * np.percentile(sampled, [2.5, 97.5], axis=0))
PY
~~~

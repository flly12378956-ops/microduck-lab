# 84 步的横向偏移与代价

[原始 D1 和物理判据](stride-distance.md) · [装配余量](r2-m17b-clearance.md) · [连续仿真](../sim/stride_distance.py) · [校准](../sim/stride_cycles.py)

机器人从静止走出 84 步再停稳。三条演示地面上，D2 的第二种调整把最大末端横移从 68.91 mm 降至 6.77 mm，前进约 1.80 m。但换成驱动变化组后，比 D1 少通过了 20 条。**继续保留 D1 作为对照。两种 D2 仅供离线研究，都没有短程保护器。** 姿态、足底反力、真实摩擦和力矩上限不传给控制器。

## 先读数字

每条 61.16 秒。每一步至少 20 mm、相邻落脚不超过 700 ms，保持三种支撑扭转上限 0.5°、滑移上限 2 mm、零饱和、稳定收尾等要求。一个场景若第 83 步太短，整条都判失败。这里只核对开发输入。不得将表中比例当成实机概率。

| 组别 | 数量 | D1 通过 | 4b 通过 | 6b 通过 | 观察 |
|---|---:|---:|---:|---:|---|
| demo 三地面 | 3 | 3 | 3 | 3 | 相同静置及运动噪声 |
| dev 偏置漂移 | 75 | 75 | 75 | 75 | 末端横移上界从 70.08 到 25.45 或 13.67 mm |
| local 小扰动 | 108 | 108 | 108 | 108 | 同 18 组物理背景，各 2 个种子和 3 种地面 |
| range 摩擦变化及发送抖动 | 108 | 6 | 0 | 0 | 两版均失去原有的 6 个通过项 |
| power 驱动变化 | 144 | 80 | 69 | 60 | 4b 和 6b 分别新增 11 和 20 条失败，均未恢复旧失败 |

横向偏移量相对初始机身位置计算。终点横移小也可能在途中偏离较多。下表的两个横移量都取绝对值，给出组内最大值。最大力矩指模型中已施加的峰值。

| 组和方案 | 终点横移 mm | 途中最大横移 mm | 最短步 mm | 最大间隔 ms | 最大扭转 ° | 最大滑移 mm | 最大力矩 N·m |
|---|---:|---:|---:|---:|---:|---:|---:|
| demo D1 | 68.91 | 78.35 | 20.872 | 669 | 0.41882 | 1.42333 | 1.30814 |
| demo 4b | 19.36 | 28.80 | 21.137 | 669 | 0.46533 | 1.74908 | 1.30814 |
| demo 6b | 6.77 | 16.25 | 21.316 | 669 | 0.42746 | 1.42333 | 1.33903 |
| local D1 | 74.65 | 84.08 | 20.121 | 671 | 0.48355 | 1.70204 | 1.32874 |
| local 4b | 37.52 | 46.94 | 20.139 | 671 | 0.48406 | 1.80602 | 1.33619 |
| local 6b | 23.53 | 34.12 | 20.048 | 671 | 0.48014 | 1.70204 | 1.34730 |

- 6b 在 local 中的最短步只比阈值多约 0.048 mm，不应据此推断实物有足够余量。
- range 的三种方案各有 102 条扭转超限，步长不足分别 28、43、69 条，滑移超限分别 3、4、1 条。单条可能同时失败多项。两种 D2 在 D1 唯一通过的背景都出现第 83 步不足。
- power 中饱和条数为 64、75、84。三种方案各有 12 条支撑顺序、间隔和滑移失败。模拟电压和力矩系数仅作为扰动。它们不能替代真实的供电及热测试。
- 较早尝试仅改变周期波形，不补偿收步。两版在 local 分别通过 104 和 92 条。保留原始失败，用独立于反馈值的终端修正复核。没有改变落脚定义或使用真值动态切换路线。

## 在自己电脑复算

使用 [Linux 或 WSL 环境](stride-engine.md)，本次为 Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0 和 Linux C 编译器。所有步骤只在项目根目录执行。以下代码在同一个 Bash 终端逐段执行。目录必须为空或尚不存在。这个实验不需要电源、串口或摄像头。

**第一步**　验证核心并建立一个新目录。测试应通过。资源有限时把下文所有的 `--workers 3` 改成 `--workers 2`。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
MICRODUCK_NATIVE_PARITY=1 python -m unittest discover -s tests -p 'test_stride_straight.py'
mkdir -p runs
r=$(mktemp -d runs/drift.XXXXXXXX)
echo "$r"
~~~

**第二步**　分别校准。仅运行 3 个演示也需要各自的训练库，不能相互替换。每次输出 `verified gyro digest` 后核对表格中的开头。若出现 `cycle calibration mismatch`，先核实依赖和编译器版本，保留原始目录。

~~~bash
for p in corrected straight4 straight6
do
  python -m sim.stride_cycles --profile "$p" --workers 3 --out "$r/$p-fit" || break
done
~~~

| 昵称 | 命令参数 | 训练数据摘要开头 | 训练时的物理失败原因计数 |
|---|---|---|---|
| D1 | corrected | 852ec8526b47 | 步长 57，扭转 6 |
| 4b | straight4 | fd89848a36e8 | 步长 45，扭转 5，滑移 1 |
| 6b | straight6 | 3a2fb4270dfc | 步长 127，扭转 13 |

**第三步**　先跑演示。三个方案各输出三条结果。第一列检查 `physical`，按顺序应为 3、3、3。看见进程结束仍需检查这个字段。

~~~bash
for p in corrected straight4 straight6
do
  python -m tools.distance_trial --family demo --mode "$p" --steps 84 --workers 3 --cycles "$r/$p-fit/cycles.npz" --out "$r/$p-demo" || break
done
python -m tools.distance_trial --review "$r/straight6-demo" --pair "$r/corrected-demo" --out "$r/check.json"
~~~

**第四步**　再做四组对照。每组第一次命令产生原始记录，第二部分复核每条的输入、目标序列、时刻、物理判定和环境版本。复核本身不重复积分。保留 `rows.jsonl`、`manifest.json` 和 `complete.json`。

~~~bash
for f in dev local range power
do
  for p in corrected straight4 straight6
  do
    python -m tools.distance_trial --family "$f" --mode "$p" --steps 84 --workers 3 --cycles "$r/$p-fit/cycles.npz" --out "$r/$p-$f" || break 2
  done
  for p in straight4 straight6
  do
    python -m tools.distance_trial --review "$r/$p-$f" --pair "$r/corrected-$f" --out "$r/$p-$f.json" || break 2
  done
done
~~~

**第五步**　从文件直接找第一次不达标及最短的落脚。下面选择 6b 在 range 的第 55 行，序号从 1 开始。预期 `step_length` 并看到第 83 步不足。

~~~bash
python - "$r/straight6-range/rows.jsonl" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    m = json.loads(f.readlines()[54])["metrics"]
print(m["errors"], m["first_over_ms"], m["sat_ms"])
i = min(range(len(m["dist"])), key=m["dist"].__getitem__)
print("step", i+1, "side", m["sides"][i], "mm", m["dist"][i], "time_ms", m["land"][i])
PY
~~~

`first_over_ms` 指原始连续支撑检查的首个超扭时刻，`sat_ms` 指首次力矩饱和。两者为空时仍需检查逐步长度、合并后的接触区间、末段稳定性等。程序使用完整精度判定。

## 如何生成 D2

先选好路线，再从起点运行。两版都从 S42 表生成，保留前 757 拍和 D1 的陀螺决策规则。每 131 拍叠加一次固定的整数格余弦修正。两段脉冲分别四舍六入五取偶，再相加。仅在仿真的十轴顺序中，从 0 数起，参数为轴、相位、半宽、幅度。终端修正的位置从总拍数减 360 起算。

| 方案 | 第一段 | 第二段 | 末段修正 |
|---|---|---|---|
| 4b | 6, 22, 38, +6 | 6, 110, 36, −3 | 2, +54, 24, −2 和 8, −10, 24, +2 |
| 6b | 6, 22, 38, +6 | 1, 83, 20, −3 | 2, +54, 24, −2 和 3, +6, 24, −4 |

每种校准用同一批 351 条 40 步模拟和同样的幅度序列，保留训练失败。模型学习连续周期内三轴角速度的均值。训练时去掉收步补偿，避免将收步当成持续行走。真实评估中收步补偿位于最后一次反馈决定之后，重新参加全部力学检查。三套训练输入逐字节校验。旧 783 条结果逐字节复现，D2 的 876 条逐行对齐开发时的完整指标和命令摘要。模型没有电机输出。

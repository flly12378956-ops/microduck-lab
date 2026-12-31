# 连走 84 步时，最短一步还能有 20 毫米吗

[短程保护对照](stream-s43.md) · [装配余量](r2-s43-clearance.md) · [时间扰动](stride-jitter.md) · [完整代码](../tools/distance_trial.py)

在固定头颈、名义驱动、4 ms 交付延迟的三种地面上，同一个 R2 模型从静止起步、走 84 步、再回稳。D1 连走 61.16 秒，三次都达到每步至少 20 mm、相邻落脚至多 700 ms 的物理筛查线，最短 20.87156 mm，最长间隔 669 ms。机身前进 1.798–1.799 m，末端横向偏移 62.89–68.91 mm。三次使用同一噪声种子。**这条长程分支没有 S43 的传感器预警和主动收步，仅用于研究。** 环境扩大后仍有大量失败。

## 新手复算

用已按[仿真环境](stride-engine.md)准备的 Linux 或 WSL 终端，进入仓库根目录。实际运行使用 Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0、Linux x86-64。CPU 执行原来的 0.5 ms 接触积分。下面每行都在同一终端执行。不要连接舵机。

1. 先做 3 条无反馈回放，保留反例。命令中的 `r` 是新目录。新开终端后需要重新设置这个变量。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/distance.XXXXXXXX)
echo "$r"
MICRODUCK_NATIVE_PARITY=1 python -m unittest discover -s tests -p 'test_stride*.py'
python -m tools.distance_trial --family demo --steps 84 --mode raw --workers 2 --out "$r/raw"
~~~

2. 确认控制台显示 `physical` 为 0、`step_length` 为 3。这是要复现的失败。再从代码重建仿真训练波形。若没有 `cycles.npz` 或摘要不符，先核对版本和编译器。不得删除验签或改放行标准。

~~~bash
python -m sim.stride_cycles --workers 4 --out "$r/train"
~~~

3. 看到 `verified gyro digest` 后再运行下列两行。第二行会按输入逐条核对，重建动作方案，并在屏幕显示原版和新版的配对结果。每次创建新目录和文件，避免覆盖失败记录。

~~~bash
python -m tools.distance_trial --family demo --steps 84 --mode corrected --cycles "$r/train/cycles.npz" --workers 2 --out "$r/corrected"
python -m tools.distance_trial --review "$r/corrected" --pair "$r/raw" --out "$r/comparison.json"
~~~

4. 看到 `physical` 为 3、`gain` 为 3 才算复现这三条。每个目录下的 `manifest.json` 记录代码摘要、输入摘要与环境。`rows.jsonl` 的每行有 `metrics.dist` 各步长度、`land` 落脚毫秒、`sides` 左右顺序、`twist` 三种扭转、`slip` 两种滑移、`sat_ms` 首次饱和、`tail` 回稳和 `errors`。只在行数完整时写入 `complete.json`。复核时若有任何文件缺失，回到前一步更换输出名重跑。

5. 用下面的命令复算其余开发组。`power` 特别容易触发驱动饱和。若只想先看难例，可只运行 `range` 和最后两行。

~~~bash
for steps in 12 24 48
do
  python -m tools.distance_trial --family demo --steps "$steps" --mode raw --workers 3 --out "$r/raw_$steps"
done
for mode in raw trim integral
do
  python -m tools.distance_trial --family dev --steps 84 --mode "$mode" --workers 4 --out "$r/dev_$mode"
done
for family in dev local range power
do
  python -m tools.distance_trial --family "$family" --steps 84 --mode corrected --cycles "$r/train/cycles.npz" --workers 4 --out "$r/$family"
done
python -m tools.distance_trial --family local --steps 84 --mode raw --workers 4 --out "$r/local_raw"
python -m tools.distance_trial --review "$r/local" --pair "$r/local_raw" --out "$r/local.json"
python -m tools.distance_factors --cycles "$r/train/cycles.npz" --reference "$r/range" --workers 4 --out "$r/factors"
python -m tools.distance_factors --review "$r/factors" --reference "$r/range" --out "$r/factors.json"
~~~

## 怎样公平比较

基准是 S42 的 12 步固定参考。原表第 757 至 887 拍和下一对完全一致。复制这 131 拍，保留原起步和回稳。原循环在平地 12、24、48、84 步时，最短步依次为 21.082、19.774、17.206、13.269 mm。三地面通过数依次是 3、1、0、0。第 84 步结束时，平地横向偏移约 172 mm。仅仅延长原表就会把小误差逐渐积累起来。

| 开发组 | 物理通过 / 总条数 | 未通过或限制 |
|---|---:|---|
| dev 原始循环 raw | 0 / 75 | 75 条步长不足 |
| dev 固定每周期加两格 trim | 50 / 75 | 25 条步长不足 |
| dev 对减去静置偏置的陀螺积分 integral | 40 / 75 | 35 条步长不足 |
| dev 分周期估计偏置 corrected | 75 / 75 | 末端横移最大 70.09 mm |
| local 原始循环 | 0 / 108 | 108 条步长不足 |
| local 分周期估计偏置 | 108 / 108 | 最短 20.12078 mm，最长间隔 671 ms，末端横移最大 74.66 mm |
| range 分周期估计偏置 | 6 / 108 | 102 条扭转超限，其中 28 条步长不足，3 条滑移超限 |
| power 分周期估计偏置 | 80 / 144 | 64 条饱和，12 条落脚顺序或数量不符 |

各失败原因可能重叠。这里的通过包括原始精度的落脚距离和时序、左右交替、三种扭转均不超过 0.5°、两种滑移均不超过 2 mm、目标幅度和一二阶差分分别不超过 512、8、3 格、无提前截断、无警告、零饱和、最后一秒双脚各自载荷全程超过 1 N、机身相对尾段首帧水平位移不超过 1 mm、质心速度不超过 5 mm/s、倾斜与偏航变化各不超过 0.5°。步长为**落脚时两足参考点沿前进轴的差**，机身净位移另列。两脚抬起的判定沿用至少 2 mm、卸载至少 80 ms。此处没有把横向偏移当成新增成功条件，单独量化它供后续优化。

- `dev` 使用 15 种地面与延迟组合重复 5 种漂移斜率。5 种斜率共用原噪声，不能当成 75 个独立样本。
- `local` 用种子 561903401，`range` 用 720850291。每组 18 个背景，各有 2 个传感器重复及 3 个地面。前者质量偏差 ±48 g、躯干坐标偏移各轴 ±0.6 mm、基础摩擦 0.8、命令延迟 0–8 ms。后者分别为 ±60 g、±0.8 mm、0.73–0.89、另有不超过 ±2 ms 的周期抖动。陀螺噪声分别为 0.22–0.42 和 0.22–0.52 °/s，相关系数上界分别为 0.30 和 0.48，静态偏置各轴 ±0.4 °/s，末端额外漂移各轴 ±0.1 °/s。三地面分别为平地、W28 与低摩擦条带。W28 摩擦突降只发生一次。
- `power` 含 12 档各 12 条。同一动作对名义、单项扭矩或电压系数 0.97 和 0.95 均过 12 条，单项 0.90 均过 6 条，扭矩 0.80 为零，两项同时 0.95 过 8 条、同时 0.90 为零。两种一秒的电压系数 0.85 暂降各过零条。使用无量纲模型，不能外推到电池或稳压器端电压。全程降额覆盖整个 61.16 秒，瞬态仍按原窗口。

## 尝试把原因分开

同一个 `range` 输入上，只切换基础摩擦和发送抖动。W28、条带、质量、重心、传感器、命令基础延迟不变。共 432 项，用相同输入合并后有 408 条实际积分。双因素逐行复算与上表的原始 108 条一致。

| 基础摩擦 | 发送抖动 | 通过 / 108 | 扭转超限 | 步长不足 | 滑移超限 |
|---|---|---:|---:|---:|---:|
| 0.8 | 无 | 105 | 1 | 2 | 0 |
| 变化 | 无 | 40 | 50 | 33 | 0 |
| 0.8 | 有 | 15 | 93 | 18 | 0 |
| 变化 | 有 | 6 | 102 | 28 | 3 |

仅改变发送抖动就使原本达标的 90 条失效。仅改变基础摩擦有 65 条失效。这个结果适用于给定的试验设计。没有实机时序记录，不能推定现场故障比例。

## 反馈为什么没有用到未来

1. 从 35 秒静置仿真得到零偏。每 5 ms 模拟一次陀螺读数。接收、计算完成后，决策侧固定滞后 10 ms 取样。缺帧、重复、乱序或超时都会使本轮无效。这个检查是离线断言，没有失联制动能力。
2. 只用第 1,513 个样本及之前的角速度，首次在 7.57 秒作决定。此后每 1.31 秒使用已到达的 262 个样本。模型看去均值的三轴波形和前两次自己选的幅度，估计本周期的运动均值。把测得均值减去该预测作为偏差，再积分。偏航目标 5.50° 指步态固定相位在起始坐标下的角度，最终机身方向另计。
3. 用 0.65/0.35 平滑误差，按 `round(2 + 2 × 误差)` 限制在 1–3 格。改变模拟第六轴将来的一段余弦脉冲。脉冲中心距决定 90 拍，半宽 30 拍。没有直接使用地面、相位真值、位置、接触、受力或驱动系数。
4. 校准只用固定训练网格中的 351 条 40 步无噪声模拟，16 个周期一条，岭系数 0.15。训练记录中 57 条步长不足、6 条扭转超限，均保留。训练的目标是角速度，落脚成绩不作为反馈。重建原始波形摘要 `852ec8526b47eb590cc3fcbbfaf4bf9302d0e069e0ce40080c7197b1e418a717`。
5. 积分时复用同一套模型、状态和接触历史，窗口边界不重启。测试对 12 步三地面做逐元素核验。前 14 秒的比较使用同一 12 步计划，长动作则本来就有不同的收尾。

后续保留 `held` 和 `wide` 两组用于冻结后评分，每组 27 个背景。把此页开发数值与首次外留结果分开记录。

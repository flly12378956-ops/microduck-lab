# J5 固定动作的脚底扭转对照

[J4](stride-effort-knee.md) · [J5 动作](../sim/stride_compact.py) · [配对试验](../tools/effort_challenge.py)

**先说明范围。** 这条路线解决的是固定动作在模拟负载下的物理表现。它不读取陀螺，不会遇到故障就提前收步，也不处理摄像头、避障和跟人。禁止把这张表发给实机。闭环复核另看 [M29](stride-takeoff.md)。

## 先诊断再修改

1. 旧 M28 前移挑战有 27 个物理背景。每个背景的两次观测噪声对固定命令没有作用，去掉重复的一次。三种地面、两档力矩共 162 条。从初始状态重放，J4 完整通过 148 条，其余 14 条全为脚底扭转。异常集中在约 5.89 s 和 9.13 s。
2. 用局部仿真筛查。围绕第一个峰值的 1,453 组近端候选，没有找到能把开发反例降到 0.5° 以下的改法。将搜索移至上一个落脚前后，另看 4,209 组，其中 1,292 组进入下一轮。第二个峰值附近筛选了 1,251 组。中途重复候选、截断和原表也在这些计数里。局部检查不计作完整动作。
3. 选择 8 对组合加上原表，各自从零模拟 81 组地面与背景。按标称需求再检查低档平坦包络，两组均符合初筛。选择滑移和力矩需求较小的第 4 组。零基第 514 至 516 拍在仿真列 5 分别减 1、2、1 格。第 907 至 911 拍在仿真列 0 依次改变 −1、−1、0、+1、+1 格。其余目标和驱动参数保持原样。轨迹 SHA-256 为 `3b926f4f21ddfa4e307a895191bc758479685364a616c3efdca31a76469ba749`。
4. 重放 162 条开发输入，两档各自从零积分，J5 均通过。开发组最差扭转还有约 0.00437° 余量。此项不足以证明换地面、换机器能通过。禁止从多个试验中对每条挑表现较好的版本拼成成功率。

## 冻结后复核

独立的 `new` 组在修改动作后才生成。使用种子 1349064419，预先固定输入签名 `727c17f1bcd9fdbecbf1ccbd2dfb90c94e2da3551bb17e416727e04adaa3281d`。共 36 个不同背景，各 3 种地面、2 档驱动，共 216 条。常规、加重前移、加重同时短时供电降额、摩擦和到包抖动，各 9 个背景。供电降额按 3.3–5.4 s 力矩系数 0.95、电压系数 0.94，其余组为九成力矩，均与标称对照。指令每 10 ms 一拍。到包即执行与按首包定时分别测试，按首包定时需要额外的接收端能力。

`repeat` 和 `reserve` 分别沿用此前两轮已看过结果的场景，按物理条件去掉重复的陀螺样本，各 324 和 378 条。`edge` 复查 load、supply 和 rails 共 360 条，包含超出目标的低驱动。不能将这几组和新组相加当作独立样本。

## 复算

在已有仿真环境的仓库根目录运行。脚本对每条输入都从初始姿态分别执行 J4、J5。默认不访问设备。输出保留落脚侧别、每步距离和间隔、扭转、滑移、饱和、静止和未通过原因。

~~~bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
x=$(mktemp -d runs/effort-check.XXXXXXXX)
python -B -m unittest discover -s tests -p 'test_stride_compact.py'
for group in forward repeat reserve edge new; do
  python -B -m tools.effort_challenge --suite "$group" --clock direct --workers 4 --out "$x/$group"
done
python -B -m tools.effort_challenge --suite new --clock anchored --workers 4 --out "$x/new-anchored"
~~~

先看 `summary.json` 的 `all` 再看各组。gain 和 loss 分别表示恢复和新增失败。单条结果在 `rows.jsonl` 的 `arms`。各版本均须完成 12 步交替，每一步至少 20 mm、每一间隔至多 700 ms、扭转不超过 0.5°、滑移不超过 2 mm、全程无饱和，还需通过原静止和警告检查。

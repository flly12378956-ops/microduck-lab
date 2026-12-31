# M34 仅改变四步收回

[原始协议](stride-protocol.md) · [M33 的三处改变](stride-return-trim.md) · [轨迹](../sim/stride_landing.py) · [对照程序](../tools/landing_trial.py)

## 选择依据和预先约定

M33 使用三个有针对性的修改。最先关注的 45 条旧案例中，M32 的 9 条失败变成了 9 条正常提前收回，完整次数仍为 22。但是换成独立的 648 条后，失败只从 6 条降到 4 条，完整次数仍为 164。第 461、462、467、468 条的支撑脚扭转从 0.52316° 增到 0.64141°。这四条同属一个背景，在第 5.32 秒已决定收回。即使早停决定正确，落地后的回正动作也会拉动仍在支撑的脚。

此时已经看过 M33 独立组，因此对 M34 只能计为旧数据回归。从上一轮通过两个开发背景的 281 个局部变化里，232 个在第 461 条预选路径上通过。再检查原来的五种简单方案。在前次未饱和的 97 个四步背景和新抽取的 27 个四步子例中，第 4 个方案没有超限。原来采用的第 3 个方案在后者中有一条失败。候选筛查使用固定返回分支，不计为传感器闭环结果。

**保留先前的全部状态估计、保护、提前量与评分。** M34 只替换 M33 选定的四步返回表。相对同分支 M31，仿真列 5 第 569–571 拍减一格，第 572–582 拍减两格，第 583–585 拍减一格，之后恢复。每拍 10 ms，下标从 0 开始，列号与舵机 ID 无对应关系。四步分叉仍在 5,670 ms，与 M33 首次不同在 5,690 ms。完整轨迹和其他返回仍逐元素相同。

- M34 四步表签名 `7d1b9678e4b6d6a97a4ec7fe5783f8c65d47de00a8be15acb7969141073d4348`。对照代码使用 `1ce1024` 的 M33。此前修复了已存结果的数组与内存中的元组不能直接比较的问题。修复只将双方按同一日志写法规范化，保留所有数值精度。数字有差异仍拒绝。
- 新组 `fresh` 使用种子 `1087535227`，签名 `76e7ff52ebbc6cec62a751762d0e8288d3ae9af87a5b0e343644abfe561ae54b`。在六个组块内各自打乱 0–8 ms 延迟的顺序。质量、三轴质心、摩擦和摩擦突降时刻、两档驱动、陀螺噪声、相关性与偏置均与以前分开生成。54 个背景各有 12 个变体，共 648 条。两版必须独立从静止开始，不允许复用这组的旧结果。
- 主实验按指令到达生效。额外接收时钟假设单列。不得借用模拟地面、接触力、未来信号、真实载荷或驱动系数决策。只需 M31 标定库。额外硬件与机身装配未知量仍需实测。
- 对旧日志先重建输入和源版本、查每条轨迹和决策证据。若有归档，只有不可能受影响的原分支可复用，并在结果中保留 `integrated_m34=false`。凡原来选定四步，必须从零积分重算。复用发生在评估器，控制器没有任何旧结果输入。若未提供归档，两版所有行都重新积分。每条记录必须验证触发时刻、判定证据、计划步数相同，其他分支还须输出完全匹配。

## 复算

WSL Linux x86-64，Python 3.12.3，MuJoCo 3.10.0，NumPy 2.4.1。准备[编译环境](stride-engine.md)后，在仓库根目录的 Bash 中执行。

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
d=$(mktemp -d runs/landing.XXXXXXXX)
python -B -m unittest discover -s tests -p 'test_stride_landing.py'
python -B -m tools.hold_fit --workers 4 --out "$d/cal31"
python -B -m tools.landing_trial run --fit "$d/cal31" --workers 4 --suite fresh --out "$d/new"
python -B -m tools.landing_trial review "$d/new"
~~~

要复核之前的第 461 条，可在同一终端继续。若已有同版的 M33 配对结果，第一步可以跳过，第二步改用对应目录。不使用 `--reference` 时会重新计算所有行。

~~~bash
python -B -m tools.return_trial run --suite independent --workers 4 --fit "$d/cal31" --out "$d/m33"
python -B -m tools.landing_trial run --suite independent --workers 4 --fit "$d/cal31" --reference "$d/m33" --out "$d/m34"
python -B -m tools.landing_trial review "$d/m34"
~~~

复核命令检查输入、版本、摘要、触发逻辑、步态结果。每组保存 `manifest.json`、`rows.jsonl`、`complete.json`、`summary.json`。统计核对一致不会改变试验失败结果。

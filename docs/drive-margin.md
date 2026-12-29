# 降低驱动力矩和供电比例，四次落脚还能过筛吗

[接触仿真](../sim/README.md) · [限幅模型](../sim/drive_margin.py) · [回归测试](../tests/test_drive_margin.py)

平地的归档目标保持不变，十轴可用力矩一起降到原来的 90% 后，模型仍确认四次落脚。第一步从 21.78 mm 缩到 15.42 mm，第一段步间隔由 628 ms 增到 747 ms，另有 872 个物理子步限幅。只数落脚次数会漏掉这三项失败。

这里的 90% 是人为设置的压力条件。所有结果都是 F00 离线复算，未采集电压、电流或转子扭矩，不能据此确定实际供电范围、选电池或下发动作。

## 模型里改了什么

[原模型](../sim/models/f00.xml)以十个传动比为 1 的位置执行器近似腿轴。[原限幅函数](../sim/plant.py)规定力矩上限与转速的关系。新实验只在指定时间段内缩小这条曲线，十轴共用两个系数。

- `torque_scale` 记作 `t`，代表额外的可用力矩损失。它只缩放力矩。
- `voltage_scale` 记作 `u`，代表假设的相对供电水平。这里假设力矩和零驱动力矩对应的速度都随它同比例降低。两个系数均取大于 0、至多 1 的数。不要把同一次压降重复计入两个系数。
- `start_ms` 和 `end_ms` 用整数毫秒，默认覆盖 0 至 14000 ms。物理子步从 0 编号，`2 × start_ms ≤ i < 2 × end_ms` 时生效。区间外或两个系数都为 1 时，直接调用原限幅函数。结束后恢复原曲线，机体状态延续，不会重置。

`DriveMargin.envelope()` 返回生效时的三项参数。设 `k = t × u`，`ω` 为当前模拟关节速度，单位 rad/s，`q` 与送达的目标 `goal` 均用 rad。

~~~text
低速力矩上限 C = 1.43825 × k                      N·m
直线力矩截距 B = 4.0425 × k                       N·m
零驱动力矩转速 S = 6.5633333333 × u              rad/s
力矩需求 D = 40 × (goal − q) − 0.6 × ω           N·m

D × ω > 0 时，限值 L = min(C, B × max(0, 1 − |ω| / S))
其余情况，包括制动和静止，限值 L = C
~~~

每个 0.5 ms 子步在 `mj_step` 前调用 `drive.force_limit(m, d, goal, i)`，将每轴力矩范围设为 `[−L, L]`。只要任一轴 `|D| > L + 0.000001 N·m`，该子步就计一次饱和。达到或超过 S 时，同向驱动力矩为零，外力仍可能带动关节，制动仍有限幅。代码不改角速度、不改目标、不施加外部稳定力。策略不接收降额参数、真实姿态、接触力或地面标签。

F00 没有独立的电机转子和传动系统，这里的力矩指仿真执行器输出。模型没有依据实测电池内阻、负载电流、温升、控制器限流或减速器效率拟合，也没有模拟完全断电、过压和单轴故障。

## 三组归档输入的结果

基线取 `16a0128`。每种地面各用自己的[归档目标](../sim/profiles/)，没有额外延迟、陀螺噪声或反馈切换。每种地面先跑一次原模型，再跑下面五种条件。对同一地面，全部目标序列相同，名义条件下七组数组逐字节等同于新跑的原模型，其余字段也相同。和保留有限位数的旧状态表比对时沿用原来的 1e-6 容差。

| 条件 | t | u | 生效时间 |
|---|---:|---:|---|
| nominal 原曲线 | 1 | 1 | 全程 |
| torque 仅降力矩 | 0.90 | 1 | 全程 |
| supply 仅降供电比例 | 1 | 0.90 | 全程 |
| dip 短时下降 | 1 | 0.90 | 4600 ms 起，5400 ms 恢复 |
| both 两项叠加 | 0.90 | 0.90 | 全程，低速上限为原来的 81% |

同一地面的 torque 和 supply 各跑一次，`motion.csv` 的 SHA-256 相同，表中合并为一行。两组的低速上限同为 1.294425 N·m。供电比例 0.90 时，转速高于 `S × (1 − C/B)`，约 3.8054 rad/s，同向驱动才会额外受限。这六次仿真逐子步记录的最大绝对轴速为 1.5492 rad/s。因此仅凭这些目标无法区分两种损失。测试另用合成的高速初态核对了正反转、超速和制动行为。

| 地面 | 条件 | 落脚顺序与每步长度，mm | 间隔，ms | 峰值扭转，° | 峰值滑移，mm | 饱和子步 |
|---|---|---|---|---:|---:|---:|
| 平地 | nominal | RLRL 21.78/22.10/21.29/21.68 | 628/640/641 | 0.463 | 0.885 | 0 |
| 平地 | torque、supply | RLRL 15.42/22.75/20.67/22.30 | 747/639/641 | 0.447 | 1.021 | 872 |
| 平地 | dip | RLRL 21.78/22.10/21.34/21.70 | 628/640/641 | 0.404 | 1.063 | 269 |
| 平地 | both | 未确认落脚 | — | 31.618 | 13.086 | 2604 |
| 条带 A07 | nominal | RL 21.78/22.08 | 628 | 0.411 | 0.852 | 0 |
| 条带 A07 | torque、supply | RL 15.42/22.61 | 743 | 0.433 | 0.851 | 672 |
| 条带 A07 | dip | RL 21.78/22.08 | 628 | 0.415 | 0.861 | 104 |
| 条带 A07 | both | 未确认落脚 | — | 31.621 | 13.133 | 2791 |
| 突降 W28 | nominal | RLRL 21.78/22.10/22.35/21.36 | 628/652/631 | 0.768 | 1.301 | 0 |
| 突降 W28 | torque、supply | RLRL 15.42/22.75/21.69/21.83 | 747/652/629 | 0.672 | 1.249 | 859 |
| 突降 W28 | dip | RLRL 21.78/22.10/22.32/21.44 | 628/652/631 | 0.685 | 0.988 | 286 |
| 突降 W28 | both | 未确认落脚 | — | 31.618 | 13.086 | 2500 |

全部跑满 14 s，警告和提前退出均为 0。仅平地 nominal 通过[原七项筛查](../sim/study.py)。短时下降在平地仍满足步长、间隔、扭转和滑移要求，但有 269 个限幅子步。两项叠加时三种地面都没有确认落脚，不能把完整仿真时长解读为走完。这里未评估控制器恢复能力。

## 复算命令

复算环境为 Linux x86-64 / WSL、Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0。在仓库根目录启用装有 [实验依赖](../requirements-lab.txt) 的环境，使用 Bash 运行。每次生成独立目录，保留每组的 `motion.csv` 和 `result.json`。这里用 `bind()` 适配原来的三参数接口，每次仿真重新绑定。临时替换函数的范围是当前进程，仅限串行或独立工作进程，不要在共享模块的多个线程中使用。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p test_drive_margin.py -v
mkdir -p runs
python -B - <<'PY'
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch
import numpy as np
from sim import plant, study
from sim.drive_margin import DriveMargin

out = Path(mkdtemp(prefix="drive_margin_", dir="runs"))
print(out)
cases = {
    "nominal": DriveMargin(),
    "torque": DriveMargin(torque_scale=0.9),
    "supply": DriveMargin(voltage_scale=0.9),
    "dip": DriveMargin(voltage_scale=0.9, start_ms=4600, end_ms=5400),
    "both": DriveMargin(torque_scale=0.9, voltage_scale=0.9),
}
for ground in plant.TERRAINS:
    baseline = plant.run(ground, ground)
    for tag, drive in cases.items():
        speeds = []
        apply = drive.bind()

        def probe(m, d, goal):
            speeds.append(float(np.abs(d.qvel[6:]).max()))
            return apply(m, d, goal)

        with patch.object(plant, "force_limit", probe):
            r = plant.run(ground, ground)
        if tag == "nominal":
            for key, old in vars(baseline).items():
                new = getattr(r, key)
                if isinstance(old, np.ndarray):
                    assert old.shape == new.shape and old.dtype == new.dtype
                    assert old.tobytes() == new.tobytes(), key
                else:
                    assert old == new, key
            assert study.compare_archive(r, ground)["match"]
        assert np.array_equal(r.controls, baseline.controls[:len(r.controls)])
        n = drive.start_ms // 10
        assert np.array_equal(r.qpos[:n], baseline.qpos[:n])
        meta = dict(terrain=ground, profile=ground, drive=asdict(drive), numpy=np.__version__)
        meta["peak_speed_rad_s"] = max(speeds)
        study.save(out / ground / tag, r, meta)
        s = meta["outcome"]
        print(ground, tag, s["all_listed_checks"], s["saturation_substeps"], s["stop_s"], max(speeds))
PY
~~~

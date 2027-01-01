# microduck-lab

Microduck biped robotics lab for Jetson, simulation, telemetry and replay

![Microduck Lab 项目概览和历史 W28 扭转曲线](docs/assets/overview.svg)

一个基于 [Pollen Robotics Microduck](https://github.com/pollen-robotics/microduck) 的双足机器人改装实验仓库。这一版面向 V23.4 打印机身、Jetson Orin Nano Super 8GB、十台 STS3250 和 ICM-42688-P。目标是让一次动作从输入、判断、异常记录到复算都有迹可查。

**当前版本能离线演练、采集 IMU、运行接触仿真和视觉任务。没有舵机写入后端，也没有实机连续行走、跟人或避障验收。** 所有公开传感器示例均为合成输入或仿真输出。

[五分钟上手](#五分钟上手) · [R2 装配与补件](docs/assembly-r2.md) · [原 37 件复核](docs/assembly-v23-4.md) · [仿真实验](sim/README.md) · [Jetson 采集](s6/README.md) · [视觉巡检](vision/README.md) · [记录与复盘](docs/experiments.md) · [AI 协作](docs/AI.md)

## 已拼装 · 第一次调试

**R37 步态复核**　[结果与下一轮最小实验](docs/crossed-results.md) · [逐例查看 304 次新积分](docs/crossed-cases.html) · [复算命令](docs/crossed-reproduction.md) · [上游核对](docs/postp0-sources.md)。96 个时序配对均保持。膝部减载和偏航修正各新增一条扭转失败，均已冻结。保留 M34 直接交付，尚未验证实机运动。[本轮原执行书](docs/persistent-gait.md)留作归档。

**P0 主机时序对照**　[逐条查看 96 组对照](docs/p0-cases.html) · [72 条新输入与 24 条回归结果](docs/p0-results.md) · [冻结方案](docs/p0-protocol.md)。完整通过由 2/72 增至 11/72，收益集中在两个背景。原有 7 条重点失败仍在，保留 M34 默认设置。仅建议扩大离线验证。

**R2 技术复核**　[根因与实验结果](docs/r2-lead-review.md) · [下一轮 Persistent 执行书](docs/r2-persistent.md) · [复算方法](docs/r2-causality.md)。三次左膝触限早于收步请求 483 ms。定时接收仅通过仿真小试，保留原步态控制器。已修复动作确认后重复使用旧观测的问题。

**R2 最新步态复核**　[结果页](docs/stride-landing-results.html) · [M33 与 M34 的记录、失败行和复算命令](docs/stride-landing.md)。最后 648 条新输入中，两版都走满 179 条、提前收步 159 条、保持 306 条、失败 4 条。修复旧组的四步扭转没有提高新组走完率。暂不放行真机运动。

**M30、M31、M32 对照**　[逐步查看 3,420 条仿真记录](docs/stride-hold-lab.html) · [结果、退步案例和复算命令](docs/stride-pitch-hold.md)。独立检验 648 条中，完整通过从 116 条升至 194 条，另有 145 条提前收步、306 条保持、3 条失败。旧组还出现了新增失败。仅供离线研究，未放行实机运动。

**M29 与 M30 配对复核**　[全部 2,736 条的逐步对照](docs/stride-pitch-window.html) · [复算和失败记录](docs/stride-pitch-window.md)。独立输入由 96/648 提高到 114/648 完整通过。极端输入新增 16 次脚掌扭转超限，另有一次前移收步饱和。尚未达到稳定行走条件。

**第二版离线复算**　先读[结果、失败样本及复算命令](docs/stride-results-02.md)，下载[逐步对照页](docs/stride-lab-02.html)后用浏览器打开。可筛选 216 组固定动作、648 组反馈动作及 8 个示例。固定动作走满 184/216，反馈动作仍有 15 次饱和，长程走满 81/192。保留失败和提前收步记录，未开放实机动作。

想在笔记本先看到结果，可以从[四个离线复算例子](docs/stride-visit.md)开始。首项直接重放两处旧故障，后面分别验证陀螺收步、84 步反馈和模拟视觉。下载 [HTML 结果页](docs/stride-lab.html) 后用浏览器打开，可逐步查看落脚距离和间隔。

先断电核对 [F00A 的髋盘后螺头余量](docs/r2-m18-fit.md)。在电脑上可以复算 [M18 的 12 步与回收分支](docs/stride-recovery.md)、[84 步连续步行](docs/stride-distance.md)及[直行偏差](docs/stride-straight.md)，再查看 [100 Hz 主机计时](docs/release-clock.md)。这些实验分别检查动作、通信时序假设和几何。短收、保持、失败与完整步行分列，仿真不发送动作。

尚未装相机时，可运行[合成画面与障碍响应](docs/vision-flow.md)和[标记定位压力测试](docs/tag-sweep.md)。[Jetson 数据复核](docs/stream-field.md)提供了独立的演练入口。

从[20 个周末的操作入口](docs/weekend.md)开始，打开[40 次分步任务卡](docs/sessions.html)查看当天安排。下载项目后，用浏览器打开 [52 页离线图解](docs/after-assembly.html)。从第 1 页核对断能和支撑，翻到第 52 页逐项完成首周末。没有实体急停和防跌保护时保持舵机动力断开，先做[线束练习](docs/d3-lab.html)、[合成指令](docs/intent_lab.md)与[步态对照](docs/field_trial.md)。公开版无需访问任何私人数据即可做这些练习。

### 逐步检查落脚和提前收步

从 [M19 起步扭转](docs/stride-opening.md) 到 [M20 的报警与实际等待](docs/stride-brake.md)，可以逐行核对收步原因。重点查看报警后仍有几次落脚、最大位移和未通过的供电工况。

下载并解压后，用浏览器打开 [步态复盘](docs/step-retune.html)，先看三种地面，再比较原始 24 组和最后留出的 48 组。 [复算命令和失败记录](docs/step-retune.md)保留了两版中间结果。画面只显示仿真，四次落地、提前收住和迟报单独计数。

称完后打开[断电称重与第四步复核](docs/landing.html)。先试演示，再看[新输入和压力组记录](docs/landing.md)。规则冻结后的 81 组平地中，16 组严格完成四步，28 组三步收住，37 组两步收住。较大质量和位置变化中每种地面仍有 14/24 组未达标。

## 五分钟上手

只需 Python 3.10 或更新版本。可以直接在电脑上运行，先不连接任何机器人设备。下载 ZIP 后解压，在含有 `README.md` 和 `microduck_lab` 的目录打开终端。使用 Git 获取项目时执行下面两行。

```bash
git clone https://github.com/flly12378956-ops/microduck-lab.git
cd microduck-lab
```

```bash
python -m microduck_lab demo --scenario tilt --out runs/first
python -m microduck_lab replay runs/first
python -m microduck_lab waves
```

Linux 上如果只有 `python3`，用它替换 `python`。Windows 也可以用 `py -3`。

1. 双击打开 `runs/first/report.html`。第 300 帧出现 18° 的合成倾斜，状态锁定为 `STOP_LATCHED`。事件文件保留触发前后各 200 帧，加上触发帧共 401 帧。
2. 第二条命令重新执行判断，逐字节核对原始帧、决策、事件、报告及清单。看到 `REPLAY MATCH` 表示复算一致。不要把文件完整性当成数据来源证明。
3. 第三条命令复核 54 个历史仿真工况。预期为 3 次走完、30 次受控停车、21 次未达标。
4. 换一个新输出目录，再试 `--scenario tracking` 或 `--scenario lost_target`。已有目录不会被覆盖。

## 我现在应该打开哪里

| 目标 | 入口 | 可核对的结果 |
|---|---|---|
| 记录传感器、关节目标和异常 | [事件记录与回放](docs/experiments.md) | 时间顺序、第一处故障、事件窗口、SHA-256 |
| Jetson 上只接好了 IMU | [S6 采集和电脑复核](s6/README.md) | 设备身份、定时抖动、FIFO 样本、原设置恢复 |
| 整理舵机编号和零点 | [轴表模板](bench/records/axes.csv) · [准备步骤](bench/README.md) | 15 个关节字段与同总线重号检查 |
| 重放步态和比较控制器 | [MuJoCo 实验](sim/README.md) | 四次落脚、步长、间隔、扭转、滑移与饱和 |
| 复盘抓地力变化 | [交互图表源码](docs/waves.html) · [统计表](examples/simulation/waves.csv) | 下载后用浏览器打开 HTML，可逐条切换 54 组案例 |
| 测试识别与巡检 | [双工位任务](vision/README.md) · [斜视、遮挡与测距复算](docs/tag-sweep.md) | 标记识别、取证、前后变化、掉帧与超时 |
| 让 AI 协助调试和整理 | [可复制提示词](docs/AI.md) · [可选技能](extras/microduck-lab/SKILL.md) | 带命令、证据、失败反例的实验记录 |

## 一次看似成功的四步实验

原始 W28 中，模拟机身前移了 82.22 mm，足底扭转却达到 0.768°。仅看位移就会漏掉这个问题。下表是同一摩擦突降条件下的复算。每步长度按落脚时双足参考点沿前进方向的距离计算。

| W28 / 14 s | 每步长度，mm | 最长间隔 | 峰值扭转 | 横向净偏移 |
|---|---|---:|---:|---:|
| 历史输入重放 | 21.78 / 22.10 / 22.35 / 21.36 | 652 ms | 0.768° | 10.68 mm |
| 角速度触发局部修正 | 21.78 / 22.10 / 20.50 / 21.10 | 666 ms | 0.460° | 2.67 mm |

模型上身固定，质量假设为 2.824 kg。`trim` 在这项开发案例达到了单步 ≥20 mm、步间隔 ≤700 ms 和支撑扭转 ≤0.50° 的筛查目标。低摩擦条带仍然只有两步。模型没有验证导线拉扯、零件碰撞、实机发热或材料承重。

![16组配对条件的完整结果，固定参考3组通过，局部调整8组通过](docs/assets/sensitivity.svg)

[逐条查看实验结果](examples/simulation/sensitivity.csv) · [复现全部 32 次运行](sim/sweep.py)

值得继续查的两个反例是 `unexpected_8` 和 `noisy`。在平地增加未预估的 8 ms 延迟或把模拟陀螺噪声提高到 0.8 °/s 后，局部修正方案误触发了提前收步。16 组里包含拟合条件，结果仅用于比较这两套程序。

## 测试和维护

```bash
python tools/verify.py
```

完整测试使用 Linux / WSL、Python 3.12、C 编译器和 Linux V4L2 开发头文件。以下命令在独立环境运行，不需要相机、GPU、机器人或神经网络权重。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab.txt
python tools/verify.py --full --timed-s6
```

`--timed-s6` 会额外花约 78 秒，使用模拟 I²C 设备。检查范围见 [验证说明](docs/verification.md)。新实验请从 [记录模板](docs/experiment-template.md) 开始。实测数据、相机画面、序列号、身份凭据和下载权重保存在 `private/` 或仓库外。

本项目独立维护。原项目、工具依赖、公开数据来源和分发说明见 [NOTICE.md](NOTICE.md)。

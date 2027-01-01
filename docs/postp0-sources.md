# P0 之后的上游复核与对照设计

[历史失败时序](r2-lead-review.md) · [P0 设计](p0-protocol.md) · [原评分协议](stride-protocol.md)

**先对齐逐包到达时间，再单独看左膝和支撑脚。** A 沿用 M34 直接交付，B 只把主机交付固定到每拍同一相位。本文列出可检验的预测。步态失败行号沿用 M34 的 `fresh` 历史组，另标 P0 的行号。仅查阅公开源码和论文，未安装、运行或分发上游程序、模型和权重。

## 三个能被反例推翻的判断

### 主机定时能消除哪一段抖动

[P0 第 26、27 行](p0-results.md)的 A 到达序列相同，B 只在第 26 行消除了主机准备抖动。旧设计将[标称延迟与背景编号绑定](../sim/p0_panel.py#L63-L83)，不能由两个受益背景推出 4 ms 的门槛。借鉴 Open Duck Playground 分开扰动地面、质量和质心的方法，在每个背景内交叉 4、5、6 ms，固定物理参数和传感噪声。

对每档标称延迟 `d`，冻结逐包扰动 `j[k]`，主机与链路分别分到 `h[k]` 与 `j[k] − h[k]`，令 `j[0] = h[0] = 0`。取 `h = j` 就是纯主机，取 `h = 0` 就是纯链路。无抖动另置 `j = h = 0`。混合组若采用这项配对，须保留整数时间的逐包和，不能把两半独立取整。

用毫秒表示，主机固定相位、没有额外唤醒迟到且每拍按时完成时，A 到达为 `10k + d + j[k]`，B 到达为 `10k + d + j[k] − h[k]`。链路序列只用于模拟交付和事后评估。见 [P0 到达计算](../sim/p0_panel.py#L216-L267) 和 [主机交付](../timing/p0_clock.py#L308-L332)。

最小对照用同一背景的一对纯主机、纯链路输入。两次 A 的逐包到达和物理结果应一致，计划完成时刻可以不同。纯链路时 B 与 A 到达也应一致。若 B 在纯链路中获益，先找目标、可见观测或输入的差异。主机交付间隔稳定本身不能证明关节按时动作。

### K 能否降低起步左膝负担

第 530、531、534 行的首次触限比收步请求早 483 ms。借鉴 Bit-Bots 处理首步和轨迹端点导数的做法，只在公共起步段平滑改变目标，首个有效变化须早于旧极端组的 3.4275 s。可用两段五次曲线平滑进入和退出，让增量在边界的一、二阶导数为零。所有分支仍逐表检查取整后幅值、一阶和二阶差分上限 512、8、3，以及分叉提前量。[轨迹检查](../sim/stride_plans.py#L74-L86)

旧第 530 行在 3.847 s 仅超出约 0.000113 N·m。按[仿真计数](../sim/plant.py#L12-L15)与[力矩公式](../sim/stride_window.c#L82-L105)，固定位置和速度时，一个目标计数可令有符号需求改变约 `40 × 2π / 4096 = 0.06136 N·m`。这是局部计算，不能据此选方向或预测整段受力。对照第 530 行和同背景未触限的 529 行，再查 531、534 与极端组。若触限提前、饱和子步增加或故障转移，冻结 K。若靠保持或提前收步避开峰值，单列记录。

### T 能否减少卸载前的偏航

Placo 把双支撑、摆动足和躯干偏航分开规划。第 533 行左脚在 6.480 s 已越线，右脚到 6.494 s 才落地。只在落地后修正已太迟。用已知计划相位在约 5.9–6.6 s 平滑减少换脚时的偏航变化，独立对照原 A，不叠加 K。先查 533，再查 W28、条带及 P0 第 70 行的晚唤醒反例。连续支撑、拼接和填隙仍取最大值，另查滑移、步幅和间隔。只改善填隙结果，或把超限挪到下一只脚，均不能判为修复。

矩形刚性接触面的分析同时要求摩擦力、零力矩点位置和偏航力矩满足约束。由此可见，平移滑移小仍须检查扭转。该解析模型不能直接代替本项目的分块足底接触评分。接触真值仅供评估。[Caron 等，足底接触稳定性](https://arxiv.org/abs/1501.04719)

## 为什么不能直接沿用原机策略

| 检查项 | Pollen Robotics 上游 | 本项目离线模型 |
|---|---|---|
| 刚体与惯量 | 逐项求和 [robot_walk.xml 的 16 个惯性块](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/robot/microduck/robot_walk.xml#L93-L513) 得 0.820658 kg。头、颈、喙均为活动部件。 | [R2 中档](r2-inertia.md) 整机假设 2.828885 kg。[惯量模型](../sim/r2_inertia.py#L30-L39)将头颈与躯干合并，使用固定上身质心与完整惯量张量。 |
| 轴序与坐标 | [执行器表](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/robot/microduck/robot_walk.xml#L617-L633)依次为左腿 5 轴、上身 5 轴、右腿 5 轴。[策略接口](https://github.com/pollen-robotics/microduck/blob/40f02ee9a4d21d5dd97a4194ff83a688341cf137/duck-control/src/obs.rs#L13-L38)有 61 维观测配 14 动作和 65 维观测配 15 动作两种，角速度用躯干坐标系。 | [十轴模型](../sim/models/f00.xml#L104-L113)只含左右腿。即使关节同名，也须结合父刚体变换核对轴向和零位。仿真列号无法确定实物 ID 或方向。[MuJoCo 3.10 关节定义](https://mujoco.readthedocs.io/en/3.10.0/XMLreference.html#body-joint) |
| 驱动与时钟 | [XL330 与 BAM M6 配置](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/robot/microduck_constants.py#L169-L201)区分金属及塑料齿轮。[命令滞后](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/scripts/infer_policy.py#L41-L51)为 3–6 个 5 ms 物理步，即 15–30 ms。[策略频率](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/README.md#L6-L10)为 50 Hz。 | 十台 STS3250，固定上身。100 Hz 规划、0.5 ms 积分，4/5/6 ms 是合成到达假设。驱动降额没有实测电压或温度含义。 |
| 动作与保护 | [关节位置动作](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py#L269-L276)缩放为 1.0。训练中[动作变化惩罚权重](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py#L788-L800)从 −0.1 逐段加重到 −1.0。 | 只用已发布的有序有限观测和本地时序。单步、扭转、滑移、饱和、报警和尾段稳定仍按原规则逐条验收，不能用奖励均分替代。 |

上游 CPU 推理脚本每个物理步重新抽取历史目标的滞后量。若相邻两步的滞后从 3 变为 6，读取索引会从 `n−3` 退到 `n−5`。这是对实现的推算。它适合检查策略对滞后是否敏感，不能直接解释按序逐包传送中的主机与链路贡献。[BamCommandDelay](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/scripts/infer_policy.py#L70-L90)

## 源码与许可核对

仓库链接固定到核对过的完整提交号。许可只按该版本的文件声明记录。

| 仓库和提交 | 直接依据与取舍 | 许可依据 |
|---|---|---|
| [pollen-robotics/microduck `40f02ee9a`](https://github.com/pollen-robotics/microduck/tree/40f02ee9a4d21d5dd97a4194ff83a688341cf137) | [sim.rs 79–95](https://github.com/pollen-robotics/microduck/blob/40f02ee9a4d21d5dd97a4194ff83a688341cf137/duck-control/src/sim.rs#L79-L95)、[272–284](https://github.com/pollen-robotics/microduck/blob/40f02ee9a4d21d5dd97a4194ff83a688341cf137/duck-control/src/sim.rs#L272-L284) 将模型转换留给仿真端，另存负载是否有效。这里也把未知回执和机械位置留空，避免把缺测写成实测零值。 | [Apache-2.0](https://github.com/pollen-robotics/microduck/blob/40f02ee9a4d21d5dd97a4194ff83a688341cf137/LICENSE#L1-L4) |
| [pollen-robotics/microduck_rl `5cb94acc1`](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf) | [infer_policy.py 70–90](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/scripts/infer_policy.py#L70-L90) 逐步从历史目标取样。只借鉴区分控制周期与物理步。 | [Apache-2.0](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/LICENSE#L1-L4)，列出的两组 STL 另见 [CC BY-NC-SA 4.0](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/LICENSE-MODELS.md#L5-L19) |
| [apirrone/Open_Duck_Playground `b9be205ac`](https://github.com/apirrone/Open_Duck_Playground/tree/b9be205ac64488c23504ca42e5ec790337adeec3) | [randomize.py 40–76](https://github.com/apirrone/Open_Duck_Playground/blob/b9be205ac64488c23504ca42e5ec790337adeec3/playground/common/randomize.py#L40-L76) 分开扰动地面、关节、质心和质量。躯干增重代码取 ±0.1，注释写 ±0.2。只借鉴变量分离。 | [该文件 Apache-2.0](https://github.com/apirrone/Open_Duck_Playground/blob/b9be205ac64488c23504ca42e5ec790337adeec3/playground/common/randomize.py#L1-L14)，全仓许可未确认 |
| [apirrone/Open_Duck_reference_motion_generator `3d7bc6fd8`](https://github.com/apirrone/Open_Duck_reference_motion_generator/tree/3d7bc6fd80e6c35587b2a5279314d946cf63456b) | [auto_waddle.py 115–167](https://github.com/apirrone/Open_Duck_reference_motion_generator/blob/3d7bc6fd80e6c35587b2a5279314d946cf63456b/scripts/auto_waddle.py#L115-L167) 遍历平移和转角组合，逐例写入参数。速度预设仍随机抽取，本项目须额外冻结背景和序列。 | 许可未知。未找到独立许可文件，文件头、README 和 pyproject.toml 也未见声明。 |
| [apirrone/Open_Duck_Mini `b23317a48`](https://github.com/apirrone/Open_Duck_Mini/tree/b23317a485b3cec7d8417f352478778b3475173c) | [sim2real.md 1–31](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a485b3cec7d8417f352478778b3475173c/docs/sim2real.md#L1-L31) 是草稿。用切片估重修正打印件，另建执行器模型。其 STS3215 参数不能当作 STS3250 标定。 | [Apache-2.0](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a485b3cec7d8417f352478778b3475173c/LICENSE#L1-L4) |
| [Rhoban/bam `1a5cd29e4`](https://github.com/Rhoban/bam/tree/1a5cd29e45f775d193af74af607fa363a11a8e5d) | [model.py 145–184](https://github.com/Rhoban/bam/blob/1a5cd29e45f775d193af74af607fa363a11a8e5d/bam/model.py#L145-L184) 分开处理负载和低速摩擦。[型号清单](https://github.com/Rhoban/bam/blob/1a5cd29e45f775d193af74af607fa363a11a8e5d/README.md#L13-L26)列有 STS3215，未见 STS3250。 | [Apache-2.0](https://github.com/Rhoban/bam/blob/1a5cd29e45f775d193af74af607fa363a11a8e5d/LICENSE#L1-L4) |
| [Rhoban/placo `c805092d1`](https://github.com/Rhoban/placo/tree/c805092d1f715339e953efb55ced86ce5bb0966e) | [walk_pattern_generator.cpp 324–370](https://github.com/Rhoban/placo/blob/c805092d1f715339e953efb55ced86ce5bb0966e/src/placo/humanoid/walk_pattern_generator.cpp#L324-L370) 按支撑阶段设置躯干和足部偏航，摆动足终点偏航速度为零。该边界约束不能保证承载脚不转。 | [MIT](https://github.com/Rhoban/placo/blob/c805092d1f715339e953efb55ced86ce5bb0966e/LICENSE#L1-L18) |
| [bit-bots/bitbots_motion `88defa58e`](https://github.com/bit-bots/bitbots_motion/tree/88defa58e35521f63727f0b70babed084bf1f5d3) | 新检索的双足项目。[walk_engine.cpp 438–475](https://github.com/bit-bots/bitbots_motion/blob/88defa58e35521f63727f0b70babed084bf1f5d3/bitbots_quintic_walk/src/walk_engine.cpp#L438-L475) 在换脚时转换位姿及导数，[548–577](https://github.com/bit-bots/bitbots_motion/blob/88defa58e35521f63727f0b70babed084bf1f5d3/bitbots_quintic_walk/src/walk_engine.cpp#L548-L577) 区分起步与周期，[692–710](https://github.com/bit-bots/bitbots_motion/blob/88defa58e35521f63727f0b70babed084bf1f5d3/bitbots_quintic_walk/src/walk_engine.cpp#L692-L710) 用旧段边界值初始化躯干轨迹。只借鉴衔接方式。 | [MIT](https://github.com/bit-bots/bitbots_motion/blob/88defa58e35521f63727f0b70babed084bf1f5d3/LICENSE#L1-L18)，[包声明](https://github.com/bit-bots/bitbots_motion/blob/88defa58e35521f63727f0b70babed084bf1f5d3/bitbots_quintic_walk/package.xml#L18-L20) |

## 简单控制与学习的成本

配对时钟对照按计划需 `2 批 × 4 背景 × 3 延迟 × 4 抖动类型 × 2 方案 = 192` 次从静止开始的积分，只有 8 个物理背景。K、T 可先查轨迹边界，再按预算分别做同输入对照。若原标定失效且无法在预算内重建，结论限于固定轨迹诊断。

上游给出的训练量级是 4,096 个并行环境、约 1–2 小时得到初步步态，依赖 CUDA。该估计没有包含本项目十轴重建、执行器辨识、观测约束、重新训练及独立终评，也不能当作本机耗时。[上游训练说明](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/README.md#L22-L35)

执行器辨识论文使用摆台实测轨迹拟合，并在四种驱动器及双关节机构上验证。当前缺少本机 STS3250 带载轨迹、实际时序和重量分布。保留 M34 基线，暂不训练或加载外部策略。[Duclusaud 等，扩展摩擦模型](https://arxiv.org/abs/2410.08650v4)

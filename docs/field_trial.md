# 把称重和两轮静置 IMU 一起带入 F00

**只有笔记本端的离线对照。** 不连接舵机，不运行采集，不下发动作。要回答的是「在这套固定上身模型里，质量偏差和静置扰动各自会不会改变动作」。结果不能证明实物 R2 装配、带载或连续行走合格。

## 先走一遍练习

打开 Linux 或 WSL 终端，进入仓库根目录。确认当前 Python 是笔记本上已按 `requirements-lab.txt` 配好的实验环境。不要在 Jetson 系统 Python 中按这里的版本改库。

```bash
python3 -c "import sys, numpy, mujoco; print(sys.version.split()[0], numpy.__version__, mujoco.__version__)"
python3 tools/field_trial.py --demo --out runs/example01 --workers 4
cat runs/example01/readout.md
python3 tools/field_view.py --report runs/example01/report.json --out runs/example01/compare.html
```

1. 第一行应能打印三个版本号。本次复算使用 Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0。导入失败先切回实验虚拟环境。
2. 第二行先用两个不同种子的虚拟传感器生成练习输入。虚拟时钟刻意迟到，保留 FIFO 警告。只有练习允许这种输入。程序不会读取 `private/`，也不保留可当成实测输入的 ZIP 或称重表。
3. 等到终端显示「复算完成」。最后一行生成本地交互页 `compare.html`。打开 `runs/example01/readout.md` 看表，或在 VS Code 按 Ctrl+Shift+V 预览。详细数值在同目录 `report.json`。输出目录必须是 `runs/` 下还不存在的一级子目录。重复练习就把命令中的 `example01` 换成 `example02`。
4. **命令正常结束只说明算完了。** 本次演示 18 组中仅 6 组过了原有七项。试着在表里找到下面两条平地记录。每组都看「无、A、B」三行。

| 演示质量 | 平地结果 | W28 短时低摩擦 | 低摩擦带 |
|---|---|---|---|
| 原模型 2824.215 g | RLRL 四步，间隔 628、640、641 ms | 4820 ms 触发 trim，间隔 628、615、666 ms | 4170 ms 触发 strip，仅 RL 两步 |
| 合成 2850.333 g | 3410 ms 触发 strip，仅 RL 两步 | 同样提前收步 | 同样提前收步 |

例中增加约 26.119 g 后，三种地面每次都有 7 个 0.5 ms 子步触及限矩条件。尾段虽安静，四步任务已失败。两轮静置残余确实进入了反馈，每个质量和地面组合下的三份 `feedback_sha256` 各不相同。本例中残余没有改变分支和脚印。不能据此断言任意 IMU 噪声都没影响，也不能把 26 g 当成实物增重上限。

## 后续有三份实测输入时

1. 始终让笔记本在仓库根目录运行。把同一装配状态下两轮**独立**、同姿态、同时长的 [S6.1 静置 FIFO 采集](../s6/README.md) 原始 ZIP 按先后复制为 `private/imu01.zip`、`private/imu02.zip`。保留原件。不要解压重打包，不用演示包、直读包、故障包或单份改两次名。
2. 已有填好的 `private/mass01.csv` 就保留。还没有表格时才运行 `python3 tools/weigh_in.py --template single --out private/mass01.csv`。按表逐项核实条件，填写同配置三轮去皮净克数及显示步进。四点必须用同时测量的四通道平台。保存 UTF-8 逗号分隔 CSV。
3. 运行下面两行。第一行应列出三个非空文件，第二行末尾应为 `RECORDED`。出现 `RECHECK` 先核查称量，不能通过删掉离群值绕过。

```bash
ls -l private/mass01.csv private/imu01.zip private/imu02.zip
python3 tools/weigh_in.py private/mass01.csv
```

4. 先按实物安装核对传感器方向。`--axes` 三项依次是机器人**前、左、上**对应的传感器带符号轴。只有前 = +X、左 = +Y、上 = +Z 时才用下方写法。例如前 = −Y、左 = +X、上 = +Z 应写 `--axes=-y,x,z`。静置重力只能检查竖直方向，无法证明前向。量测时躯干须直立并稳固承托。转换到机体坐标后，重力 Z 须大于 0.8 g，X、Y 绝对值都须小于 0.25 g。没有确认就先停在练习。
5. 替换已确认的轴映射，再执行。实测输入和输出必须都在本仓库 `private/` 下。两份 ZIP 若填过质量，程序会要求各自与三次均值之差不大于通道数乘显示步进，防止把不同配置混用。超出时回查原配置，不修改 ZIP。

```bash
python3 tools/field_trial.py --root private --axes=x,y,z --out private/field01 --workers 4
cat private/field01/readout.md
python3 tools/field_view.py --report private/field01/report.json --out private/field01/compare.html
```

6. 若提示 `STOP`，不要使用残缺目录。按提示复查。核对两次先后、总线、警告、采集期间时钟、温漂和设备恢复，必要时重采。要拆开定位 A、B 时，可分别用 `python3 s6/back.py private/imu01.zip --out private/checkA01` 和 `python3 s6/back.py private/imu02.zip --out private/checkB01`，然后运行 `python3 tools/compare_imu.py private/checkA01/review.json private/checkB01/review.json`。所有输出都要用新目录。未核对输入前不要改轴号、时间或质量去凑结果。

## 对照方法

- 程序对实测输入重算 ZIP 校验、原始整数、时钟和静置曲线，再由 `compare_imu` 调用 `review_s6` 检查两轮的来源字段、寄存器恢复、数据完整性和重复性。任一警告都会阻止实测联合分析。程序检查文件格式与一致性，无法认证传感器来源，也无法确认手填数据是否真实。不要公开 `private/` 中的任何内容。
- 每轮独立使用 `gyro_study.extract`。前三秒只估偏置。其后 14 秒每 10 ms 取最近一个不晚于该拍的估计 FIFO 样本，超过 6 ms 拒绝。只把三轴静置角速度残余加进模型反馈。没有使用未来角速度作控制，没有估计真实舵机延迟、运动振动、编码器误差或总线丢包。
- 原质量与输入质量各跑平地、W28、低摩擦带。每种组合跑无残余、A、B 各一次。所有组共用经公版平地存档核对的参考和原 `trim` 控制器。控制器不读取测试地面、真实接触力或仿真姿态。质量差全部计入刚性躯干，按比例缩放其惯量，局部质心不移动。四点秤的板面投影也不直接当成躯干质心。
- 先在同地面比较「原 / 无」和「输入 / 无」，再比较同质量的无残余与 A、B。若质量一变就早停，先核对实物配重和惯量。若只有 A 或 B 出现分歧，优先复查对应静置记录和固定情况。若都稳定仍需动态实测。`strip` 分支代表提前收步，不代表控制器识别出了某种地面。
- 七项沿用 `sim.study`。完整 14 秒无告警和越界、四步交替、每步至少 20 mm、三个间隔均不超过 700 ms、最大扭转不超过 0.5°、最大滑移不超过 2 mm、无力矩饱和。`rows[].failed` 保留每个失败项。`stop_s` 是越界停算时间，`guard.trigger_ms` 是触发时刻，`rest_tail.quiet_diagnostic` 只检查最后一秒双脚载荷和姿态平稳。都不能代替急停实测或证明连续行走。

复查软件可运行 `python3 -m unittest discover -s tests -p test_field_trial.py -v`。缺 MuJoCo 或 NumPy 时对应测试会跳过，跳过不能算完成物理复算。

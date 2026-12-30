# S6 · 只接 IMU 的第一轮记录

适合已进入 Ubuntu 桌面的 Jetson Orin Nano 开发套件。程序目标为 J12 的 I²C 连接与 ICM-42688-P。先确认实物模块、供电、逻辑电平、接地及针脚方向。单凭商品名或外形相同无法验证兼容性。

## 1. 在 Jetson 上核查

用 U 盘复制整个仓库，或只带 `s6/duck.py`。采集脚本只依赖 Python 标准库。在含 `duck.py` 的文件夹打开终端。机身静止，舵机动力断开，退出其他正在读取或配置 IMU 的程序。

```bash
python3 --version
python3 duck.py --list
python3 duck.py --probe
```

- `--list` 读取系统信息和 I²C 控制器列表，不访问传感器。
- `--probe` 需要已核实的 J12 连接。本项目按物理第 3 脚 SDA、第 5 脚 SCL 设计，由设备树判定控制器。仅在候选地址 0x68、0x69 检查身份和状态。预期 `WHO_AM_I` 为 `0x47`。
- 没有唯一匹配、芯片忙、权限不足或型号不明时先停下。不要轮询所有总线、强制占用设备、跳过身份检查或随意设置 `--bus`。

参照 [NVIDIA 开发套件接口图](https://developer.nvidia.com/embedded/learn/jetson-orin-nano-devkit-user-guide/hardware_spec.html) 与 [TDK ICM-42688-P 数据手册](https://www.invensense.tdk.com/en-us/download-resource/ds-000347-icm-42688-p-datasheet)。第三方模块还要核对商家提供的板级原理图。

## 2. 做一次静置采集

```bash
python3 duck.py --immediate-fifo --out ~/microduck-private/imu01
```

读清终端提示再按回车。程序先做约 30 秒的 100 Hz 定时测试，再临时配置空闲传感器的 FIFO，预热约 3 秒，记录约 45 秒的 200 Hz 样本。可用 `--seconds 35` 至 `--seconds 60` 改变记录时长。有称量结果才使用 `--mass-g` 填含电池整机克数。

程序会尝试恢复原寄存器并核查。出现异常不要在采集期间直接断电或强制结束进程。如果报告显示恢复失败或发生过意外断电，先复核设备状态。`--clock-only` 只测主机定时。`--direct` 是诊断路径，不生成可注入的 FIFO 轨迹。

输出目录有本机 HTML 报告和同名 ZIP。打开报告检查样本数、频率、定时跳帧、采集警告及设置恢复。保留原始 ZIP，勿重新打包。真实采集包包含本机信息，不能提交到公共仓库。

新版的 `--immediate-fifo` 使预热后的采样和计时分别开始。预热末次读取后立即轮询，100 Hz 定时线程仍从 5 ms 后起算。它不删除正式首包，原来的无参数启动仍可用于对照。软件传感器的确定性 35 秒试验中，平稳时钟下首包延迟从 8.460 降至 3.223 ms。另一个包含 13.4 ms 调度停顿的时钟首包从 8.740 降至 3.017 ms，后续停顿仍被判为 `RECHECK`。这些数值来自[虚拟设备测试](../tests/test_s6_start.py)。

如需做 [R2 十二步的双记录复算](../docs/stream-field.md)，保持相同固定方式，另用新目录独立采集第二次，保留两次的原包和异常记录。进入采集前核实现场条件，别在机器人运动中做静置校准。

## 3. 在电脑上重新计算

把 ZIP 复制到仓库根目录的 `private/`，为下方示例把副本命名为 `imu01.zip`。在仓库根目录运行。

```bash
python s6/back.py private/imu01.zip --out runs/imu01
```

它会核对文件名、包内摘要、时序、FIFO 原始值、恢复状态及重算结果。查看 `runs/imu01/review.json` 中的 `source`、`device.restored`、`imu.blocked`、`imu.warnings` 和 `imu.estimated_trace_ready`。只有通过对应检查才会生成 `imu_estimated.csv`。示例设备的报告带 `fixture` 标记，默认拒绝作为实机数据导入。

## 4. 可选的仿真对照

先装好 [仿真依赖](../sim/README.md)。必须确认机身前、左、上分别对应哪根传感器轴。可以用静置重力核对竖直方向，但不能靠单次静置推断前向。下面的 `x,y,z` 只适用于实物安装方向正好一致的情况。

```bash
python s6/gyro_study.py private/imu01.zip --axes=x,y,z --terrain pulse --out runs/imu-sim01
```

查看输出的 `summary.json`。`control` 为无残差对照，`stationary_residual` 使用采集的角速度残差。前 3 秒估计零偏，接下来 14 秒按每个模拟时刻采样最近一个过去的 FIFO 样本。只使用估算的入 FIFO 时间，保留原模拟总线假设。

`back.py --simulate` 用于兼容已有的完整 R15.1 工程。只有你持有并审查过该工程时才可显式传入 `--model` 和 `--axes`。它会导入该目录下的 Python 代码，公共仓库的常规流程不需要此选项。

## 5. 仍需实测

当前工具没有测量舵机通信延迟、编码器响应、实际闭环控制周期或带载行走误差。请单独记录。这轮仿真质量固定，`--mass-g` 只保存称量记录。静置噪声注入不改变质量、惯量、重心或总线时延。

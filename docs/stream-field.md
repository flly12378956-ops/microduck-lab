# 用静置资料重新检查 R2 十二步

还没建好步态校准库时，先做[单包复核和两轮资料预检](stream-ingress.md)。通过资料检查后再回到本页。

本工具只在电脑模拟。测量阵列、设备信息、采集原包和归档目录都不得公开。**没有电机输出接口。** 运行成功说明程序完成计算，不能据此给整机上电。驱动、线束和电池仍需独立核查。没有实体急停和防跌落支撑时不做动力测试。

## 先练习一次

在仓库根目录的 Linux 环境中使用 Python 3.12、固定版 MuJoCo 和系统 C 编译器。若已按 [S40 试验](stream-s40.md)生成基础库，可复用同一份 `bank.npz`，省去生成命令。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
run=$(mktemp -d runs/field-fit.XXXXXX)
python -m sim.stride_aug --first --plan s40 --workers 4 --out "$run/bank"
python tools/stream_field.py --policy s40 --bank "$run/bank/bank.npz" --demo --out runs/field-demo-01
python -m json.tool runs/field-demo-01/report.json
~~~

输出目录必须未使用过。演示使用软件设备生成的两轮记录，随机种子 1234、2309，刻意保留已有时序故障。时间核查和噪声注入是两项独立测试。演示中即使时序失败也会跑模拟以自测软件。必须看到 `SYNTHETIC_ONLY`。本轮演示的两条静置时间线均为 `RECHECK`，首包约 8.740 ms 超出 8 ms。对应 72 条合成动力学回放在 S40 下均走满。不能把 72 次合成回放写成 72 次设备验证。演示中的 2 g 只是输入变量示例。

## 实际资料准备

1. 在同一装机状态下按 [S6 说明](../s6/README.md)独立记录两轮。目标每轮 45 秒。确认机身静置、舵机动力断开且只有这一程序访问 IMU。程序会临时配置 IMU，结束后复核恢复。`--list` 只读主机信息。仅在核实接线后执行探测和采集。两次给不同输出目录。
2. 将两轮原始 ZIP 的副本放入仓库根目录下的 `private/`，依次命名 `imu01.zip` 和 `imu02.zip`。不要拿同一包改名两次，不解压重打包。原包包含本机信息。
3. 机器人完全断电，装齐实际使用的部件，在机械支撑下准备称重。若已有可靠的单台秤，运行以下第一条生成表，在表内按实情确认，三次独立重新放置，记录显示的原数，再运行第二条检查。如果只能用已有四点同步测量台，模板选择 four。

~~~bash
python tools/weigh_in.py --template single --out private/mass01.csv
python tools/weigh_in.py private/mass01.csv
~~~

4. 轴向需要由传感器实际安装方向核实，顺序是机器人向前、向左、向上分别对应的传感器轴，带正负号。必须是右手系。只读芯片名无法推断。最大误差取秤在该载荷下每个通道的误差上限，单位 g，由校准或资料确认。分度值单独在表里填。没有依据就停在这里，保留原始输入。
5. 在同一终端使用上面生成的库，下面两条 read 让你手工录入已确认的内容。第一条只接受三轴逗号分隔的顺序，例如仅在三轴恰好同向时可用 `x,y,z`。输出写入未使用过的 private 一级子目录。

~~~bash
read -r -p '已核实的前、左、上轴序 ' axes
read -r -p '秤每通道最大误差 g ' err
python tools/stream_field.py --root private --policy s40 --bank "$run/bank/bank.npz" --axes="$axes" --scale-error-g "$err" --out private/recheck-01
~~~

## 读结果

- `INVALID` 表示缺件、互相矛盾、格式不符、轴序错误、越出模型范围或输出目录重复。无完整结果时禁止按成功解读。旧记录留存，修正条件后用新目录。
- `RECHECK` 写入 `report.json`，实测模式不会进入动力学。查看两轮 timeline 的 fault，排查缺帧、接收滞后、静置噪声或唤醒间隔。不要修剪记录求通过。
- `OFFLINE_ONLY` 表示输入进入了离线回放，继续看 `counts` 和 `errors`。每一质量有 18 条。complete 表示十二步模拟达标，short 是短程，hold 是保持，failed 是至少一个条件失败。逐行记录在 `rows.jsonl`，完整写完才有 `complete.json`。有失败看 `summary.errors`，例如果出现 saturation 就要先查驱动力矩假设，不能继续增加动作幅度。
- 输入质量采用名义 R2、三轮均值、三轮最小值减去总不确定量、三轮最大值加上总不确定量。总不确定量为通道数乘以每通道误差和半个显示分度之和。相对 R2 超出 ±300 g 拒绝，不截断。实际质量差集中于躯干，保持回转半径不变。没有把四点秤的投影冒充躯干三维质心。
- A 的前 7,000 个样本用于静置估计，B 的前 2,800 个样本作 14 秒扰动，再交换一次。实测时序审核用各自同一时钟的 FIFO 到达时间和同步唤醒。仿真另用假设接收 4±1 ms、计算 1 ms、发送分别 0、4、8 ms。每次走三种地面。无脚底反馈、实测总线时延、行走振动或带载数据。实际轴序、秤精度和现场状态仍由提供者确认。

# 先查 S6 和称重资料，不必先生成步态库

[完整复算说明](stream-field.md) · [S6 采集格式](../s6/README.md) · [称重表](weigh.md)

这个检查只读输入，另建一个目录写入报告。它不会读取校准库、运行步态动力学、连接设备或发出动作。请在仓库根目录使用已装[实验依赖](../requirements-lab.txt)的 Python。计算 R2 质量范围仍需 NumPy 和 MuJoCo。

## 没有设备时先看一次故障

~~~bash
python -B tools/stream_field.py --demo --check-only --out runs/field-check-01
python -m json.tool runs/field-check-01/report.json
~~~

第一条命令**预期返回 1**，第二条可单独执行。两份软件传感器记录故意保留首包约 8.740 ms 的延迟，超过 8 ms 预算。A、B 均显示 `RECHECK receive_delay`。报告中 `source_kind` 为 `synthetic_demo`，`expected` 为 0。演示没有实测唤醒，不能得到实测资料通过结论。再次练习时换一个从未使用的输出目录。

## 有真实资料后再检查

按[原始资料清单](stream-field.md#实际资料准备)准备 `private/mass01.csv`、`private/imu01.zip`、`private/imu02.zip`。保留原始 ZIP，确认为同一装配下按先后独立采集的两轮记录。缺少已核实的安装轴向或秤的误差上限时不要猜。以下命令使用 Bash。

~~~bash
read -r -p '已核实的前、左、上轴序 ' axes
read -r -p '秤每通道最大误差 g ' err
python -B tools/stream_field.py --root private --axes="$axes" --scale-error-g "$err" --check-only --out private/input-check-01
~~~

| 退出码 | 含义和处理 |
| --- | --- |
| 2 | 输入或参数无效。检查原包、来源冲突、丢行、称重和目录。不要补行、改时间戳或重打包。 |
| 1 | 时序需要复核。看 `report.json` 中 A、B 的 `timeline`。例如 `wake_late` 表示唤醒延后超过 2 ms，`receive_delay` 表示收样延后超过 8 ms。 |
| 0 | `INPUTS_CHECKED` 表示格式、两轮一致性、质量范围和记录时序检查通过。下一步可按完整说明另选新目录做离线复算。 |

`--check-only` 不与 `--bank`、`--augment` 或 `--policy` 混用。原有带库的演示仍会在保留故障的同时继续做模拟。各项时间预算属于软件筛查条件，尚未由实物标定。

S6 单包复核会检查报告、说明和虚拟设备标记是否相符，核对原始值、换算表与估计表，核对带立即轮询标记的首拍。重复的 JSON 字段也会被拒绝。**通过只能说明文件内部一致，无法认证设备来源、称量真实性或实际轴向。** 不要公开原始记录或私人报告。此处没有实测行走、舵机通信或运动许可。

## 单独复跑边界测试

~~~bash
python -B -m unittest discover -s tests -p test_stream_ingress.py
~~~

测试只使用临时合成文件。演示与冒名输入经过 ZIP 读取。对缺样、超时与正常时序的对照，在资料读取边界注入自造样本和唤醒表的检查结果，验证下游拦截及报告。未使用真实记录。

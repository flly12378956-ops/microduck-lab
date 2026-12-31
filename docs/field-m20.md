# M20 无设备资料演练

以下保留四条失败。再按 [M21 与 M22 对照](stride-refit.md) 核对轨迹和校准库的影响。

**先看两个独立的结果。** 只检查资料时，软件故意制造的首包延迟应让 A、B 两轮都显示 `RECHECK`。完整演练允许把这两轮合成噪声继续送入仿真，顶层会变为 `SYNTHETIC_ONLY`，两轮的时序故障仍在。两种结果都没有运动许可。

本页在 Linux 主机上练习处理 Jetson 格式的资料。只使用软件生成的称重值和两份虚拟 S6 记录，不需要 Jetson、IMU、串口或舵机。输出留在本机。先按 [Linux 仿真环境](stride-engine.md) 安装依赖，在仓库根目录打开 Bash。后续完整演练还需要可用的 C 编译器。

## 1. 先查资料，不用校准库

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.stream_field --demo --check-only --out runs/m20-input-01
echo "$?"
python -m json.tool runs/m20-input-01/report.json
```

第一条 Python 命令的**预期退出码是 1**。使用了遇错退出模式的终端请单独执行。查看报告时找 `timeline.A` 与 `timeline.B`，两轮都应显示 `RECHECK`、`fault.reason = receive_delay` 和 `max_receive_delay_ms = 8.740048`。首个样本超过 8 ms 软件预算，时序检查接收的样本数与规划拍数因此均为 0。这里 `expected = 0`，只生成 `report.json`。

## 2. 用同一批合成输入做完整演练

M20 沿用 M18 的两套离线标定。已有匹配的主库和扩展库时，把下面的两个变量设到相应目录，跳过两条生成命令。没有时再运行生成命令，这一步的耗时不计入演练。

```bash
basic=runs/m20-fit-basic-01
broad=runs/m20-fit-broad-01
python -B -m sim.stride_aug --plan m18 --first --workers 1 --out "$basic"
python -B -m sim.stride_aug --plan m18 --workers 1 --out "$broad"
```

`--bank` 需要主库的文件，`--augment` 需要扩展库的整个目录。不要把标定计划写成 `m20`。下面使用新目录，与只检查的输出分开。

```bash
python -B -m tools.stream_field --demo --policy m20 \
    --bank "$basic/bank.npz" --augment "$broad" --out runs/m20-demo-01
echo "$?"
python -m json.tool runs/m20-demo-01/report.json
```

第一条 Python 命令正常完成的**预期退出码是 0**。这只说明演练计算结束。报告的 `timeline` 仍有两份 `RECHECK`。时间审核使用合成时钟，动力学另用假设接收 4±1 ms、计算 1 ms、发送 0、4、8 ms。不能由此推断实测通信往返、主机调度或带载表现。

## 3. 检查结果是否完整

完整演练应同时有输入清单 `manifest.json`、逐条记录 `rows.jsonl`、完成摘要 `complete.json` 和汇总 `report.json`。单看完成摘要无法验证后写的汇总文件。以下命令只读本机结果，先检查行数和两份摘要，再用每条记录重新汇总。换过输出目录时，修改代码里的目录名。

```bash
python -B - <<'PY'
from collections import Counter, defaultdict
from pathlib import Path
from tools import stride_review, stride_trial

folder = Path("runs/m20-demo-01")
head, rows = stride_review.read_log(folder)
counts = defaultdict(Counter)
errors = Counter()
if (head["status"], head["policy"], len(rows)) != ("SYNTHETIC_ONLY", "m20", 72):
    raise SystemExit("请核对演练版本、策略和行数")
for label in ("A", "B"):
    t = head["timeline"][label]
    if t["status"] != "RECHECK" or t["fault"]["reason"] != "receive_delay":
        raise SystemExit("缺少预期的时序告警")
for row in [head, *rows]:
    if any(row[k] is not False for k in ("hardware_output", "authorizes_motion", "real_gait_verified")):
        raise SystemExit("停止，离线标记不符")
for row in rows:
    counts[row["mass_case"]][row["summary"]["outcome"]] += 1
    errors.update(row["summary"]["errors"])
summary = dict(head, counts=counts, errors=errors)
if (folder / "report.json").read_text("ascii") != stride_trial.pack(summary) + "\n":
    raise SystemExit("报告与逐行记录不符")
print("仅核对文件一致性", dict(counts), dict(errors))
PY
```

这段检查只验证文件之间的一致性。它不会重新积分、认证文件来源或授权运动。还要看报告中 `command_rtt_ms` 为 `null`、`actual_timing_used_for_control` 为 `false`。完整演练的 `complete` 才表示模型走满十二步，`short` 是提前收回，`hold` 是保持，`failed` 至少有一项未通过。

## 4. 本轮核对值

在 WSL Linux、Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0 上用一个低优先级 CPU 核运行。只检查资料约 2 秒，完整演练约 195 秒，含读取已有两套库、拟合和 72 次仿真。不同机器耗时会变化。此处没有测量 Jetson 运行时间。

两轮合成输入沿用种子 1234、2309。`A_to_B` 用 A 的前 7,000 个三轴样本做静置估计，B 的前 2,800 个样本做 14 秒扰动。`B_to_A` 反过来。每种质量组合两个方向、三档发送延迟与平地、W28、低摩擦条带三种地面，共 18 条。示例中 2 g 的称量误差只用于生成假设范围。

| 质量工况 | 质量（g） | 十二步合格 | 失败 |
| --- | ---: | ---: | ---: |
| 模型 | 2828.8855 | 18 | 0 |
| 合成均值 | 2850.3333 | 18 | 0 |
| 合成下界 | 2847.5 | 18 | 0 |
| 合成上界 | 2853.5 | 14 | 4 |

**四个失败都发生在质量上界、低摩擦条带，足底扭转超过 0.50°。** 各方向分别保留。行号从 1 起，时间为仿真中的首次超限时刻。

| 行号 | 方向 | 模拟发送延迟（ms） | 首次超限（ms） | 扭转峰值（°） |
| ---: | --- | ---: | ---: | ---: |
| 57 | A_to_B | 0 | 5859 | 0.577944 |
| 60 | A_to_B | 4 | 5863 | 0.577936 |
| 66 | B_to_A | 0 | 5859 | 0.577944 |
| 69 | B_to_A | 4 | 5863 | 0.577936 |

72 条中，最短单步 20.65367 mm，最长落脚间隔 670 ms，最大滑移 1.484117 mm，最大电机绝对力矩 1.276470 N·m。未出现饱和或提前退出。没有一条触发 M20 提前收回。即使请求都保持十二步，也只能记作 68 条合格、4 条失败。这一组不能验证提前收回能力，模拟发送延迟也不能用来选择实物发送参数。

## 命令被拒绝时

参数或输入不合要求时，预期退出码为 2。使用新目录重试，避免覆盖已有结果。

- 只检查时移除 `--policy`、`--bank`、`--augment`。完整 M20 演练须同时写全这三项。
- `--demo` 不接受实测轴向、称量误差或设备参数。输出用 `runs/` 下尚不存在的一级子目录。
- 找不到库时，分别核对主库的 `bank.npz` 和扩展目录中的 `bank.npz`、`manifest.json`、`rows.jsonl`、`complete.json`。不要改文件或替换摘要来通过检查。

更多背景见[资料预检](stream-ingress.md)和[静置输入的仿真假设](stream-field.md)。

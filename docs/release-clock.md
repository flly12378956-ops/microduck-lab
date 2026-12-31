# 在本机复核 100 Hz 主机释放时刻

[记录与回放工具](../tools/release_clock.py) · [纯虚拟时钟测试](../tests/test_release_clock.py) · [主机等待仿真](stride-rate.md) · [已有影子循环](shadow_clock.md)

这个练习回答一个具体问题。每 10 ms 开始一拍，在本拍后至少等 1 或 2 ms，再读一次主机时钟，实际往往比设想晚多少？

**“释放”仅指在内存中记下一次单调时钟读数。** 工具只运行合成工作负载，没有包内容、通信、图像推理、传感器输入、硬件写入或动作接口。不要连接任何设备。它不能测量命令排队、单程链路、往返时间、执行器生效或机器人是否稳定。

## 在 Jetson 或普通 Linux 电脑上复算

在完整配套仓库根目录执行。Python 3.10 以上，仅需标准库。先做功能检查，回归使用虚拟整数时钟，无需等待真实的 14 秒。

```bash
python3 -B -m unittest discover -s tests -p 'test_release_clock.py'
```

正式计时时保持主机与负载条件一致。不要同时跑 S6 定时检查、仿真或其它计时测试。按顺序逐条执行，每次约 42 秒，新目录保存在本机。每条命令后查看退出码。三轮可能都返回 1，需保留记录。遇到 2 先检查原因。

```bash
python3 -B tools/release_clock.py --round 1 --out private/release01
echo $?
python3 -B tools/release_clock.py --round 2 --out private/release02
echo $?
python3 -B tools/release_clock.py --round 3 --out private/release03
echo $?
```

每段从新建的影子状态开始，计划 1,400 拍、14 秒。按下表轮换顺序，避免某个方案总在第一段。整套三轮约 126 秒，外加初始化、校验和保存耗时。

| 轮次 | 第一段 | 第二段 | 第三段 |
| --- | --- | --- | --- |
| 1 | `hold` | `gate1` | `gate2` |
| 2 | `gate1` | `gate2` | `hold` |
| 3 | `gate2` | `hold` | `gate1` |

回放只读，不等待时钟。三轮比较按轮次填三个目录。输出中的数组按轮次 1、2、3 排列，不能当作三个方案在同一次唤醒时的配对观测。

```bash
python3 -B tools/release_clock.py --review private/release01
python3 -B tools/release_clock.py --compare private/release01 private/release02 private/release03
```

只看各段的备妥延迟、计划时刻偏差与实际释放延迟，可使用下面的命令。前三项对应各自的 P99，单位为微秒。后四项是释放晚于 2 ms、错过时隙、间隔异常的次数和首次影子故障。

```bash
python3 -B - <<'PY'
from pathlib import Path
from tools.release_clock import review

for i in range(1, 4):
    report = review(Path(f"private/release{i:02}"))
    for mode in report["order"]:
        phase = report["phases"][mode]
        fields = ("ready_us", "overshoot_us", "release_us")
        print(i, mode, *((phase[k] or {}).get("p99") for k in fields),
              phase["release_over_2ms"], phase["deadline_misses"],
              phase["outside_8_12ms"], phase["first_fault"])
PY
```

## 从每一拍还原时间

工具沿用 [S6](../s6/README.md) 的绝对时隙和不追赶原则，复用 `tools.shadow_clock.ShadowWork`、周期与最近秩统计。影子工作负载在内存中解码合成十轴数据、调用 `Monitor`、编码判断，并每五拍处理一次合成居中任务。首次停止会被记下，之后继续做无硬件的时钟观测。没有计算真实步态或执行任何发送。

原始文件为 `hold.csv`、`gate1.csv`、`gate2.csv`，每行对应一次唤醒。所有 `_ns` 字段是整数纳秒，1 ms 等于 1,000,000 ns。时间来自同一本机 `time.monotonic_ns()`，没有墙钟含义。首五个字段沿用 S6 的名称，但跳过数还包括准备和等待期间跨过的时隙。不要把这些 CSV 当成 S6 的同步 IMU 记录。

| 字段 | 含义 |
| --- | --- |
| `slot`、`deadline_ns` | 从 0 开始的拍号与本拍计划起点。首拍起点加拍号乘 10,000,000 ns |
| `wake_ns`、`late_ns` | 等到计划起点后的时钟读数，以及相对起点的延后量 |
| `ready_ns` | 本拍合成逻辑结束时刻，过期未执行时为空 |
| `planned_ns` | 由当前备妥时刻和本拍起点计算的计划释放时刻 |
| `checked_ns` | 最后一次时钟检查，保留过期观测 |
| `release_ns` | 在本拍内到达计划下界时记录的时刻，与该次检查相同。过期时为空 |
| `result`、`skipped_after` | `marked`、`expired_wake`、`expired_ready` 或 `expired_wait`，以及随后跳过的时隙数 |

`plan(mode, deadline_ns, ready_ns)` 是可单独调用的纯时间函数，返回 `max(ready_ns, deadline_ns + 下界)`。下界依次为 0、1、2 ms。它只接受本拍内已经备妥的时间。若实际备妥晚于 2 ms 但仍在本拍内，原值保留。等待采用睡眠并复查时间，提前醒来会继续等待。若唤醒、备妥或结束等待时已到下一拍起点，本拍记为过期，已经开始的后续时隙也会跳过，不补做或追发。

三段结束后才写入 CSV，最后生成 `summary.json`。回放按拍号和时间戳重新计算计划时刻、过期与跳过、统计和合成工作负载的首次故障，同时比对程序与 CSV 摘要。保留原目录和同版本程序，含换行格式。摘要用于发现意外变化，无法证明记录来自哪台主机。不要混用不同设备或不同环境的三轮。

## 怎样判读

| 汇总字段 | 含义 |
| --- | --- |
| `wake_us`、`ready_us`、`plan_us`、`release_us` | 分别相对计划起点的延迟 |
| `prepare_us` | 从唤醒到合成工作完成 |
| `wait_us`、`overshoot_us` | 最后检查减去备妥、最后检查减去计划释放。等候超期的样本也计入 |
| `release_gap_us` | 连续两次有效标记之间的时间，包含中间跳过造成的间隔 |
| `schedule_recheck` | 唤醒、工作或等待过期、跳过、有效标记间隔超出 8–12 ms，或影子判断出现停止 |
| `model_recheck` | 备妥或有效标记相对本拍起点超过 2 ms，超出了上轮仿真的主机时间范围 |
| `ready_off_ms_grid`、`off_ms_grid` | 备妥或有效标记延迟不在整数毫秒格点上的次数 |

- `deadline_misses` 是过期数加跳过数，与成功标记数 `marked` 合计为 1,400。统计同时给出样本量、P50、P95、P99、最大值和最差拍号。某类时刻完全缺失时统计为空。不能用已标记帧的 P99 掩盖未能标记的帧。
- `_us` 以微秒表示，1 ms 等于 1,000 µs。记录纳秒不等于精度达到纳秒。程序要求系统报告的时钟分辨率不粗于 100 µs，记录在 `resolution_ns`。报告分辨率也不能保证唤醒或调度精度。差别接近分辨率时别据此排名。
- 例如计划 2 ms，实际读数为 2,000,001 ns，仍原样记为晚于 2 ms。该样本会触发 `model_recheck`，即使它完全没有错过 10 ms 时隙。这个判定只说明无法严格照搬仿真下界。旧仿真还使用整数毫秒格点和假定的发包后 2–4 ms 延迟，本工具不取整、不填补、不估计链路。即使两类复核标记均为假，也不等同于复现了仿真输入。
- 退出码 0 表示 `TIMING_ONLY`，本次未触发两类复核。1 表示 `RECHECK`，检查两项标记及原始异常行。2 表示命令、计时器、输出目录或文件校验有问题，不使用不完整结果。无论哪种状态，`hardware_output` 与 `authorizes_motion` 始终为假。

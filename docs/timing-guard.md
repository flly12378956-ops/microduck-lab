# 规划这一拍，哪一帧陀螺数据已经到了

[检查器](../sim/timing_guard.py) · [回归测试](../tests/test_timing_guard.py) · [S6 记录与复算](../s6/README.md)

在 11 ms 规划。序号 1 的样本在 5 ms 产生、6 ms 收到。序号 2 的样本在 10 ms 产生、12 ms 才收到。这一拍只能使用序号 1，样本年龄为 6 ms。按产生时间直接挑最新一帧，会提前用到还没收到的数据。

这个工具对齐 200 Hz 三轴静置陀螺记录与 100 Hz 规划时刻，检查进入规划前的数据是否连续、是否已经收到、是否过期。全程只读本地文件或使用合成输入，向终端输出 JSON。它不估算机体平衡，不提供动作、停车或上电接口，任一结果都不能授权运动。

## 先试合成输入

在仓库根目录运行，Python 3.10 以上，仅使用标准库。后三条故障示例预期返回 1。

~~~bash
python -B -m sim.timing_guard --demo nominal
python -B -m sim.timing_guard --demo delay
python -B -m sim.timing_guard --demo stale
python -B -m sim.timing_guard --demo drift
~~~

正常例包含 600 个样本和 300 拍，最后使用序号 598，最大收包延迟与规划时样本年龄均为 1 ms。下表为其余示例首次报错时刻，把 `--demo` 后的名称替换成第一列即可复算。

| 示例 | 首次问题 | 时刻，ms | 观察 |
|---|---|---:|---|
| duplicate | duplicate | 1011 | 序号 201 重复 |
| reorder | reordered | 1011 | 收到比上一包更早的序号 200 |
| loss | sequence_gap | 1016 | 跳过了 202，收到 203 后才确认缺包 |
| delay | receive_delay | 1019 | 202 和 203 同批到达，较早一帧延迟 9 ms |
| stale | stale_sample | 1021 | 尚未收到新包，上一份样本已有 16 ms |
| rate | sensor_rate | 1041 | 每隔 5.2 ms 一帧，单帧间隔合格，持续频率仅约 192.31 Hz |
| noise | noise | 1996 | Z 轴交替 ±0.40 °/s，若只看隔帧取样会看不出交替 |
| drift | drift | 1996 | Y 轴第二个 200 帧窗口均值比首窗高 0.11 °/s |

## 只读回放自己的文件

若使用 S6，先按 [S6 说明](../s6/README.md)用原始 ZIP 复算并核对静置标记、设备状态和来源。这里假定已把复算结果放在 `private/imu01/`。终端输出也按私人实验记录保管。检查器不会上传、重写 CSV 或验证硬件身份。

~~~bash
python -B -m sim.timing_guard --imu private/imu01/imu_estimated.csv
~~~

这条命令在首包收到时建立一条**合成**的 100 Hz 时钟，此后每 10 ms 一拍，检查到最后一次收包为止。它不推断开头等了多久，也无法从单一文件判断末尾是否截断。切勿把结果中的 `synthetic_100_hz` 当成 Jetson 调度实测。

若还保留了**同次采集**的 `clock_with_imu.csv`，可用其单调时钟唤醒记录代替合成时钟。下例用 Bash，假定该文件已从同一 S6 ZIP 取出放在同一私有目录。用配套 `review.json` 的原点对齐，不能用空闲测试的 `clock_idle.csv`、另一轮记录或电脑墙钟。

~~~bash
origin=$(python -B -c 'import json, pathlib
data = json.loads(pathlib.Path("private/imu01/review.json").read_text(encoding="utf-8-sig"))
print(data["imu"]["fifo_clock"]["origin_monotonic_ns"])')
python -B -m sim.timing_guard --imu private/imu01/imu_estimated.csv \
  --ticks private/imu01/clock_with_imu.csv --origin-ns "$origin"
~~~

- 陀螺 CSV 必须按原顺序包含 `stream,seq,sample_ms,receive_ms,gx_dps,gy_dps,gz_dps,quiet`。只接收 `stream=imu`、`quiet=1` 的静置记录。序号从 0 开始，毫秒值非负且至多六位小数，三轴单位 °/s，各轴只接受有限值且绝对值不超过 250。每个 CSV 限 4 MiB。
- 唤醒表头为 `slot,deadline_ns,wake_ns,late_ns,skipped_after`。字段均为非负整数。计划时隙从 0 开始，截止时间每槽递增 10000000 ns，实醒减去截止时间要等于延后时间。工具把 `wake_ns` 减去给定原点，用作相对规划时刻。它只能检查字段关系，无法认证两个文件来自同一轮。
- 也可在 Python 中调用 `replay(samples, ticks=None)`。输入依次是 `Sample(seq, sample_ns, receive_ns, (gx, gy, gz))` 和可选的 `Tick(slot, when_ns, skipped_after=0, late_ns=None)`。时间用同一原点的非负整数纳秒，直接传入唤醒时刻时不用再减原点。每次调用独立，返回统计字典。

## 怎么判读

| 输出 | 含义 |
|---|---|
| `max_receive_delay_ms` | 收包时刻减去样本时刻。S6 的样本时刻是进入 FIFO 的离线估计 |
| `max_age_ms` | 规划时刻减去当时最新已收样本的时刻 |
| `max_planner_gap_ms`、`max_wake_late_ms` | 相邻规划起点最大间隔、记录的最大唤醒延后。缺少截止时间时后者为空 |
| `sensor_hz`、`planner_hz` | 本次处理范围内的平均频率。短时超差另用滚动窗口检查 |
| `static_dps` | 最近一次静置检查的每轴均值、样本标准差和相对首窗的均值变化 |
| `planner_compute_ms`、`command_rtt_ms` | 均为空。这里没有规划执行耗时或命令发出至应答的时间戳 |

`OBSERVED` 返回 0，表示至少有 400 个样本与 200 拍，并且处理范围内没有触发下列规则。`INSUFFICIENT` 和 `RECHECK` 返回 1，分别表示数据不足、发现问题。遇到首个问题即止，`fault.at_ns` 是发现问题的相对时刻，计数与峰值只覆盖检查到的部分。文件不可读、字段格式或数字非法时返回 2。未观测到的时间保留 `null`。

这些门限用于软件回归，未在实物上标定。单帧和静置参考来自 [S6 分析代码](../s6/duck.py)。8 ms 收包预算、10 ms 样本年龄、规划时限和窗口长度为本次试设。

1. 样本时间严格递增，间隔 4.25–5.75 ms。收包时间不倒退，同批可相同，且不得早于样本时刻或晚于样本 8 ms。最近 200 个采样间隔应在 195–205 Hz 内。收包先于或等于规划时刻才可用，恰好同时的批次按已送达处理。不得用下一包补当前空缺。
2. 规划间隔 8–12 ms，最近 100 个间隔应在 98–102 Hz 内。实录唤醒延后至多 2 ms，不得跳过时隙。首次规划若早于首包，记为空观察，下一拍仍无样本即报错。后续不重复使用同一帧，样本年龄至多 10 ms。记录的时钟结束后仍有超过一拍的新数据也报错。
3. 每满 200 个原始样本检查一次静置均值和噪声。结尾不足一窗时另检查最近 200 帧。单轴完全不变、标准差超过 0.165 °/s、与首窗均值相差超过 0.08 °/s 或绝对均值超过 0.15 °/s 均提示复查。**只适用于静置段**，不能把运动时的真实转动按静置噪声处理。

[S6 的对齐过程](../s6/duck.py)会在采集结束后用多段时钟锚点估计 `sample_ms`，回放遵守 `receive_ms` 可见性。它仍无法重建当时在线的时钟估计、传感器内部滤波、驱动排队、命令往返或舵机响应。要区分这些环节，需要在同一单调时基分别记录采样、接收、规划起止、命令发出、应答和实际位置反馈。本工具不生成这些缺失数据。

## 回归与一个反例

在 Linux x86-64 / WSL、Python 3.12.3 上复算。测试包含同源格式的 7000 条合成样本和 3500 次唤醒，并逐字节核对回放前后的文件未改变。

~~~bash
python -B -m unittest discover -s tests -p test_timing_guard.py -v
~~~

以下使用 [S6 虚拟传感器](../s6/test_duck.py)的默认种子和虚拟时钟。整个 35 秒记录有 7002 组，按接收时间计算的均速为 200.0413 Hz，首包的估计延迟却达到 8.740048 ms。检查器在第一拍之前就报 `receive_delay`。这说明仅看全程均速会漏掉启动积压，也说明本次试设的预算会拒绝某些原先能生成静置轨迹的输入。没有用实机验证这一预算。

~~~bash
python -B - <<'PY'
import sys
import tempfile
from pathlib import Path
from sim import timing_guard as t

sys.path.insert(0, "s6")
from test_duck import Clock, Sensor, run

rep, raw, _, trace = run(Sensor(Clock()))
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "imu_estimated.csv"
    path.write_bytes(trace)
    report = t.replay(t.read_imu(path))
    print(len(raw), rep["imu"]["rate_hz"], report["fault"], report["max_receive_delay_ms"])
PY
~~~

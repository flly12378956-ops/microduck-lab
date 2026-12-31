# 把力矩上限降到九成，什么时候才看得出差别

[之前的 S43](stream-s43.md) · [前缀复核代码](../tools/drive_pair_review.py) · [发送频率比较](stride-rate.md) · [物理判据](stream-protocol.md)

**在 35 对首次触及力矩上限的回放中，陀螺数据和已发指令在超限前都逐位相同。** 单靠这段历史无法区分哪一条随后会超限。改进重点是提前降低共同路径的需求，在驱动状态不确定时保守地限制任务。早期统一采取保守动作仍然可能有用。这个结论只适用于本模型、两档共用的政策和给定传感器。真实电流、负载下的总线电压和跟踪误差可能提供其他信息。

## 复算步骤

在仓库根目录用 [Linux 实验环境](stride-engine.md)。本次环境为 Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0。只操作本地文件。代码中十轴坐标与实机舵机 ID 没有对应关系。以下各段用同一个 Bash 终端。中断后在新目录重算，保留原文件。

1. 在一个空目录重建 M17B 用的两份训练数据。最初 702 条和扩展组都由固定模拟生成。机器较慢可把 3 改为 2。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/margin.XXXXXXXX)
echo "$r"
python -m sim.stride_aug --plan m17b --first --workers 3 --out "$r/basic"
python -m sim.stride_aug --plan m17b --workers 3 --out "$r/broad"
args=(--policy m17b --bank "$r/basic/bank.npz" --augment "$r/broad")
~~~

2. 可先用第一行跑 6 次来检查安装和路径。第二、三行才是全组重算和判分。无需插入传感器。若出现校准摘要错误，核对环境和训练配置。

~~~bash
python -m tools.stream_trial "${args[@]}" --mixed-drive --suite frames --groups 1 --workers 2 --out "$r/smoke"
python -m tools.stream_trial "${args[@]}" --mixed-drive --suite frames timing bench blind past --workers 3 --out "$r/mixed"
python -m tools.stream_review "$r/mixed" --out "$r/review.json"
~~~

3. 对所有失败配对和一组预选对照重新积分。每一行先和原始记录逐项核对，再比较两次回放的命令与两相传感器波形。单次评估只取该次已送达的陀螺包和静置标定。对照档位及仿真中的饱和信息只在评分时使用。

~~~bash
python -m tools.drive_pair_review "$r/mixed" --bank "$r/basic/bank.npz" --augment "$r/broad" --workers 3 --out "$r/pairs"
python - <<'PY' "$r/review.json"
import json, sys
with open(sys.argv[1]) as f:
    counts = json.load(f)["counts"]
for k in ("torque_1.00", "torque_0.90"):
    print(k, {s: counts[k][s] for s in ("complete", "short", "hold", "failed")})
PY
~~~

4. 阅读 `pairs/rows.jsonl`。每行含配对编号、首个不同读数的采样时刻、接收就绪时刻、队列读入时刻、最早可决定时刻和共用前缀摘要。时刻以起点为零，单位 ms。没有不同指令时 `first_command_ms` 为空。

## 物理筛查和失败保留

每次 14 秒，目标为 12 次交替落脚。每一步都要达到 20 mm，最长间隔 700 ms，三套支撑扭转检查都不超过 0.50°，滑移不超过 2 mm。检查收尾、支撑、控制时序和饱和。完整动作、合格短收、双脚保持与失败互斥。调整模拟力矩上限时电压倍率固定为 1。两档顺序逐对交换。

| 已用过的开发输入 | 条数 | 走满 12 步 | 合格短收 | 原地保持 | 失败 |
|---|---:|---:|---:|---:|---:|
| S43 额定，同五组 | 1,824 | 1,316 | 352 | 156 | 0 |
| S43 九成力矩，同五组 | 1,824 | 742 | 219 | 156 | 707 |
| M17B 额定 | 1,824 | 1,371 | 297 | 156 | 0 |
| M17B 九成力矩 | 1,824 | 1,346 | 287 | 156 | 35 |
| 九成力矩中的低摩擦条带 | 608 | 447 | 86 | 52 | 23 |

- 上述 3,648 条 M17B 结果由独立闭环积分得到。输入摘要 `f1fd04b66275ff8eb7bb4a0f524eda412c565a5e25ad30164e19c2a821f5b261`。首次完整行文件摘要 `dedaca5396cbfc600726486c5ab8419beb33b7a904f870797abc1b0aef15844a`。
- 两档走满的最短一步 20.38974 mm，最长间隔 673 ms，最大扭转 0.486469°，最大滑移 1.75696 mm。额定档 0 个饱和子步，九成档 143 个。降额后 25 条完整动作、10 条短收转为失败。失败落在 bench 8 条、blind 3 条、past 24 条。
- 另做固定表消融。相同物理输入合并计算，每档 1,419 种，再映射回 1,824 行。没有主动保护时，S41 到 M17B 的额定完成数从 1,762 到 1,773，降额从 985 到 1,726。固定表的完成数不能替代上表的闭环统计。
- 极端情况下，发出回收请求后仍有多达 3 次落脚，平面位移最大 70.26 mm，短收等待最长 1,098 ms。此机制不具备紧急制动能力。

## 触发有没有来得及

复核 53 对，其中 35 对有饱和、18 对为无饱和对照。选择对照时按系列和原始行号匹配，历史合并组中同号的记录全部保留。

| 首次出现差异的环节 | 相对首次超限的时间 | 数量 |
|---|---:|---:|
| 模型采集角速度 | 晚 1–5 ms | 35 对 |
| 模拟链路就绪 | 晚 1–9 ms | 35 对 |
| 每 5 ms 轮询一次的队列读入 | 晚 1–11 ms | 35 对 |
| 100 Hz 决策的最早机会 | 晚 2–16 ms | 35 对 |
| 实际命令第一次出现差异 | 晚 1,067 ms | 1 对 |

其余 34 对在整段回放中没有产生不同命令。35 例中有 24 例全程没有发出回收请求，10 例在超限后才请求，另 1 例虽先请求，但在新目标到达前已经超限。不能把更快的报警逻辑当作零饱和保证。

## 新分布上的代价

`fresh` 和 `wild` 在 S43 冻结后已看过。这里属于开发对照。按 [S43 说明](stream-s43.md)生成旧版基础和扩展库，分别记为 `$r/s43a`、`$r/s43b`。

~~~bash
python -m sim.stride_aug --first --plan s43 --workers 3 --out "$r/s43a"
python -m sim.stride_aug --plan s43 --workers 3 --out "$r/s43b"
python -m tools.stream_trial --policy s43 --suite fresh wild --bank "$r/s43a/bank.npz" --augment "$r/s43b" --workers 3 --out "$r/old"
python -m tools.stream_trial "${args[@]}" --suite fresh wild --workers 3 --out "$r/new"
python -m tools.stream_review "$r/new" --pair "$r/old" --out "$r/paired.json"
~~~

| 组 | 路线 | 走满 | 短收 | 保持 | 失败 |
|---|---|---:|---:|---:|---:|
| 常规 486 | S43 | 389 | 87 | 3 | 7 |
| 常规 486 | M17B | 408 | 72 | 3 | 3 |
| 扩展 270 | S43 | 2 | 52 | 213 | 3 |
| 扩展 270 | M17B | 2 | 45 | 213 | 10 |

常规组有 61 条新增走满，42 条原本走满的改为短收。按 54 个背景重采样的完成率差值 95% 区间约为 −2.47 到 +10.49 个百分点，包含零。扩展组有 7 条短收转为扭转超限。**保留原策略和反例，M17B 不作为无条件替换。**

## 追加同输入的 S43 两档对照

使用前文的训练和回放目录。在同一套程序下运行另一组 3,648 条闭环积分，按相同输入摘要配对。每条完整请求的时长和步数都保持一致。

~~~bash
python -m tools.stream_trial --policy s43 --mixed-drive --suite frames timing bench blind past --bank "$r/s43a/bank.npz" --augment "$r/s43b" --workers 3 --out "$r/mixed-s43"
python -m tools.stream_review "$r/mixed" --pair "$r/mixed-s43" --out "$r/drive-change.json"
~~~

在额定档，172 条由短收变完整，117 条反向变化。九成档新增完成 660 条，来自 580 条失败及 80 条短收，同时有 56 条完整变为短收。原本失败的另外 92 条变成短收，35 条仍失败。两档的 156 条保持均不变。详情见输出中 `counts` 对应力矩组的 `paired.transitions`。

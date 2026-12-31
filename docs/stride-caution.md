# M27 可用时，先核对要付出的代价

[独立输入登记](stride-reserve.md) · [M26 原始实验](stride-focus.md) · [控制器](../sim/stride_caution.py) · [比较器](../tools/caution_trial.py)

**只支持离线研究。** M27 继续使用 M26 的所有拟合、门限和原有动作。改动后不再把最后双支撑期间的响应和无警报的十二步混在一起。本页固定方法，分数另行复核。预留组尚未用于选择参数。

## 时间线与判断依据

- **2.50 秒，判断是否维持双支撑。** 截至这一拍，已收到 498 个五毫秒陀螺样本用于估计等效载荷增量 `m` 和侧向偏移 `y`，原版还会报告一个支撑阶段误差 `e`。如果超出基础库的侧向范围（绝对值大于 0.72 mm）或上方质量范围（大于 50 g），并且 `(m/60)² + y² + (e/0.25)² ≥ 1`，选择原有保持动作。三个量均来自当前已收到的信号，分母采用原版的独立筛查线。等效增量和偏移是估计量，不能拿来代替称重。
- **4.33 秒，检查前移与负载叠加。** 用最晚 4.315 秒的输入计算前移估计 `x`。若 `x`、`m` 都为正，且 `(m/50) × (x/0.72) > 0.60`，走已有的两步收尾。4.33 秒已无法回到起步前，仍可能多落一脚。
- **11.10 至 11.24 秒，响应落脚附近的报警。** 只在原来没有可用收尾的时段启用。按 300 ms 三次平滑函数逐渐削减剩余姿势偏差的一半，首个实际变化发生在 11.26 秒。其余分支包括 10.68 至 11.09 秒的空窗以及 11.24 秒以后的报警保持原判，不允许回填已经发出的指令。1,400 个时刻的分支均有回归测试。
- **评分端** 沿用全部 M26 物理与时序要求。收身分支还要求报警后不再落脚、两脚受力均一直大于 1 N、报警后的再移峰值不大于同一条未改时的结果。满足时单列 `damped`，任一检查不满足仍为 `failed`。原始行中的 `record.summary` 仅对应通用物理检查，最终判断看 `review.json` 的 `counts` 和 `interventions[].after`。禁止用通用检查的 `full_clean` 统计无警报完成。

以上均是开发选择。比较候选时使用了 replica、variable 及早先开发数据。最初只在侧向超范围时检查联合风险，直达组仍有 21 条原本走满转为收步或保持，定时组还有 6 条饱和。随后加入正向加载超出基础库的情况，因此这两组不能再作为新控制器的独立验证。在最初的旧组复测里，脚本误将普通通道的长延迟交给了单周期接收器，任务中断，保留未完目录。现在普通通道用原始到达序列，定时实验仍拒绝超过一拍的包。

## 自己运行一次完整对照

在 [预登记步骤](stride-reserve.md) 末尾继续，保持 Linux 终端和 `x` 不变。若中断，采用新目录名，别删原始失败日志。

~~~bash
set -e
python -B -m unittest discover -s tests -p 'test_stride_caution*.py'
python -B -m unittest discover -s tests -p 'test_stride_cross.py'
for clock in direct anchored; do
  base="$x/reserve-$clock"
  out="$x/m27-reserve-$clock"
  python -B -m tools.caution_trial run --base "$base" --out "$out" --full --bank "$x/m26-basic/bank.npz" --augment "$x/m26-broad" --workers 3
  python -B -m tools.caution_trial review "$out" --base "$base" --out "$out/rechecked.json"
  cmp "$out/review.json" "$out/rechecked.json"
done
~~~

`--full` 从第 0 拍复算全部案例。变化之前的拟合和报警历史必须相同。没有触发新动作的条目须和基线逐字节相同。若复查已知的大型开发组，省略 `--full` 会重跑全部可能改变的输入，另对从第 0 项起每 43 项抽一项复核。其余行先校验原始记录和是否可能触发，再复用。报告头的 `expected` 是重跑条数，`original_rows` 是组内总数。复用模式不能称为全量重跑。

要对比两个时钟和两个旧策略，先执行 [M26 的复算](stride-focus.md)，再用以下命令。不得把某一时钟的优点解释成真机已有的能力。

~~~bash
python -B -m tools.stride_cross --m23-direct "$x/m23-direct" --m23-anchored "$x/m23-anchored" --m26-direct "$x/m26-direct" --m26-anchored "$x/m26-anchored" --out "$x/four-cells.json"
~~~

同一策略的动作和拟合库必须相同，四份记录需要有序 ID 一致。先按物理背景算平均差值，再对背景有放回抽样 5,000 次，使用种子 163054。区间单位为百分点，零差值区间不证明未知条件风险为零。

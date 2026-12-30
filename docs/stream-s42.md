# S42 · 先看实际交替落脚数

[验收条件和信号时序](stream-protocol.md) · [S41 参考](stride-s41.md) · [实测资料入口](stream-field.md)

**仅供固定头颈的 R2 离线仿真。** 一次 14 秒，申请十二步。十二次着地只有十一个间隔，间隔不含起步与最后站稳。步长采用着地时两脚参考点沿场地前轴的距离。模型为 R2 约 2828.885 g 的中值假设，质量、惯量、接触和电机参数尚未实测。没有舵机输出。不得把下表当作实机成功率。

## 先复算旧输入

Linux x86-64，Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0、系统 C 编译器。先在仓库根目录按[环境说明](../sim/README.md)安装依赖。小试时双方加 `--groups 1`，正式复算必须去掉。每次使用新目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/s42.XXXXXX)
MICRODUCK_NATIVE_PARITY=1 python -m unittest discover -s tests -p 'test_stride*.py'
python -m sim.stride_aug --first --plan e3 --workers 4 --out "$r/e3"
python -m sim.stride_aug --first --plan s41 --workers 4 --out "$r/basic"
python -m sim.stride_aug --plan s41 --workers 4 --out "$r/broad"
groups="past load blind outside supply frames timing bench rails"
python tools/stream_trial.py --workers 4 --policy base --suite $groups --bank "$r/e3/bank.npz" --out "$r/base"
python tools/stream_trial.py --workers 4 --policy s42 --suite $groups --bank "$r/basic/bank.npz" --augment "$r/broad" --out "$r/s42"
python tools/stream_review.py "$r/s42" --pair "$r/base" --out "$r/comparison.json"
python tools/stream_field.py --demo --policy s42 --bank "$r/basic/bank.npz" --augment "$r/broad" --out "$r/demo"
```

## 2,292 条开发集回放

开发试验使用 6 个工作进程，输入摘要 `b8ba84d01ad3bb867ff571cb07497f0fe755baa84d84cbfc215089f49f178e83`。以相同输入配对早期 base，原始失败不删除。旧 blind 已参与选型。各组的地面、噪声副本和参数重复，不能合并计算独立样本置信度。

| 组别 | base 走满 | S42 走满 | 缩短 | 原地 | 失败 |
|---|---:|---:|---:|---:|---:|
| 历史 past | 694 | 909 | 246 | 51 | 0 |
| 大偏载 load | 2 | 0 | 3 | 69 | 0 |
| 旧 blind | 166 | 231 | 87 | 6 | 0 |
| 外推 outside | 0 | 0 | 0 | 108 | 0 |
| 供电假设 supply | 52 | 77 | 2 | 0 | 65 |
| 结构 frames | 9 | 11 | 1 | 0 | 0 |
| 时间 timing | 51 | 51 | 12 | 12 | 0 |
| 单因素 bench | 80 | 100 | 19 | 87 | 1 |
| 降额配对 rails | 47 | 79 | 0 | 0 | 65 |

- 全部走满行中，最短 20.404994 mm，最长间隔 672 ms，最大扭转约 0.484850°，最大滑移 1.758896 mm，峰值力矩 1.327762 N·m，无截断。每个物理通过都要检查原始支撑、合并支撑、填隙支撑和尾段。末位显示取舍不参与放行。
- 缩短后，最迟相隔 1,098 ms 才送达改变后的目标。报警后最多仍有 3 次落脚，机身最大平面移动约 70.46 mm。**这些退出路径没有急停功能。** 没有安装硬件急停和防跌支撑时不得给整机舵机接动力。
- bench 52、53 的 x 正向偏移由 4.330 秒的提前判断拦截。bench 42 的 x 负向偏移 1 mm 在条带工况下，5.400 秒提出缩短，5.425 秒已经超限，峰 0.502599°，第一处目标变化要到 6.260 秒。此失败不能靠只改最后的收步消除。
- supply 与 rails 各 65 条失败全部含力矩饱和，部分还伴随扭转、打滑、步长等问题。模型中的扭矩和电压比例是假设，不能推算真实供电档位。载荷组走满数从 2 降到 0，原地与缩短都不满足十二步目标。

## 具体改了什么

1. 沿用 S41 的十二步主表，基础校准 695/702、扩展校准 1073/1296。采纳和淘汰的记录保存在每个本地校准目录的 `rows.jsonl`。主表逐字节匹配才复用校准。二、三、六、十一步分别微调分叉之后的回位。原目标差分上限、选择期限与通知时间不变。
2. 运行期只有按时到达的 200 Hz 三轴陀螺、启动前估计的噪声统计和时钟。对每个 100 Hz 时刻，先由截至上一对的历史预测，再更新匹配距离。模型没有收到地面类型、标签、真实姿态、速度、力、负载或未来传感器值。失配检测仍使用原有阈值。
3. 在 2.50 至 10.18 秒，两个历史预测权重分别为 0.15、0.45，局部模板为 0.40。历史配对误差每拍乘以 0.60，归一化方差加入 0.01。用 2,004 条旧记录筛过 25 个组合，优先排除晚报警和误放行，再做完整动力学回放。快速筛查仅用于开发。
4. 在 4.330 秒，用第 0 至 863 个已到达角速度样本评估纵向偏移外推，末样本 4.315 秒，超出 ±1 mm 即申请两步收回。拟合只用校准网格，这个预测不能代替真实重心测量。复核同时检查样本数、时序、轨迹摘要、落脚、扭转、滑移与饱和。

## 单独测试分叉

```bash
python tools/route_scan.py --profile s42 --suite blind bench frames timing past --routes early late 2 3 6 8 10 11 12 --workers 4 --out "$r/routes"
python tools/route_scan.py --review "$r/routes"
```

固定表按完全相同的物理输入去重，每张表 1,431 次，不能替代带保护回放。两种保持表各 1,431/1,431。两步从 1,407 提至 1,413，三步从 1,393 提至 1,395。原本已在 3.6415 秒饱和的 bench 33，两步改版额外出现 0.513740° 超限，实际控制选择原地保持。三步在历史组最差 0.492208°。十一步在历史和旧 blind 全过，时间组仍 16 条失败。八、十、十二步与 S41 二进制相同。

# 十二步实验中，警报到达后还来得及换动作吗

**本页只运行离线仿真。** [长程实验](stride-clock.md)表明，收到包就立刻使用和按接收端时钟使用，结果可以相差很大。这里进一步检查可随报警收步的 M23。机器人当前的串口转换板没有经过定时缓存验证，不要将以下几种接收器当作已有硬件功能。

## 可用的时间从哪里来

传感器每 5 ms 采一次，按既定接收和计算延迟依次送达，控制器每 10 ms 做一次决定。若第 500 拍才决定收步，最早只能影响第 502 拍。下面给出一个包延迟 7 ms、首包相位 4 ms 的例子。表中时间单位为毫秒。

| 时间 | 主机或接收器此时可以做的事 |
| ---: | --- |
| 5,000 | 控制器只能用已经送达的陀螺仪读数。冻结第 502 拍目标，第 500、501 拍均已确定 |
| 5,010 | 发送刚冻结的第 502 拍，主机有 10 ms 准备时间 |
| 5,017 | 接收器收到第 502 拍，先保存 |
| 5,024 | 按首包相位释放第 502 拍。首次变化发生在本拍时，从决定到生效用了 24 ms |

在第 0 拍之前，参考轨迹已确定第 0、1 两拍。第一包在 −10 ms 发送。程序给物理模型的是已冻结目标的独立副本。任何试图改写已发或已准备目标的决定都会中断实验。例中的 24 ms **不是最长制动时间**。不同收尾可能要等数百毫秒，改变目标后也还会移动。

| 参数 | 接收假设 | 额外条件 |
| --- | --- | --- |
| `direct` | 原时刻发送，包到即使用 | 用来检验新工具能复现旧结果 |
| `anchored` | 比原来提前一拍发送。首包到达后等一拍，之后每 10 ms 使用下一包 | 接收端能按首包计时 |
| `common4` | 提前一拍发送，每拍固定晚 4 ms 生效 | 需共享时间基准 |
| `residual1` | 在首包时钟基础上保留本包相对偏差，最大 ±1 ms | 只用当包与首包时刻 |

时钟只读次序号和接收时刻。包乱序、缺失、排队过多、错过释放时刻、试图回写已发命令时拒绝结果，不填补缺包。此处给定每个包的单程时延在 0 到 10 ms 之间，超出这个范围不能套用结论。电机接收侧抖动、时钟漂移、设备丢包、掉电后的动作都还需要另行验证。

## 改动前基线

使用 [M23 对照](stride-posture.md) 的四组输入，受检顺序为 `timing frames wild stress`，每条配 1.00 和 0.90 两种力矩系数。输入摘要 `c12825762dedb9feb108d5b7f116084d3f957482f4aa932a44d1e657bde8452a`。另用脚本比对原三份记录，按任务 ID 匹配，除新增的接收器审计字段外，直接链路的 1,254 条记录全部逐字段一致。

| M23 直接链路 | 十二步完整 | 短收 | 保持 | 失败 |
| --- | ---: | ---: | ---: | ---: |
| 时序 timing | 102 | 24 | 24 | 0 |
| 机身 frames | 14 | 10 | 0 | 0 |
| 宽扰动 wild | 6 | 108 | 426 | 0 |
| 宽扰动 stress | 0 | 99 | 438 | 3 |
| 总计 | 122 | 241 | 888 | 3 |

这三次是饱和失败。保持或提前收步不能算作完成十二步。周期最大偏差 8 ms，警报到目标首次变化最长 513 ms。通过的短收与保持在警报后仍可能再落两次脚，平面位移最大 39.09 mm。

## 独立复算

使用[仓库的 Linux 仿真环境](stride-engine.md)，在仓库根目录打开 Bash。每次新建目录。第一次只想检查流程，可在所有 `run` 命令中同时加上 `--groups 1`，此时不会得到整张表的数量。

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
x=$(mktemp -d runs/relay.XXXXXXXX)
echo "$x"
python -B -m unittest discover -s tests -p 'test_stride_relay*.py'
python -B -m sim.stride_aug --plan m21 --workers 3 --first --out "$x/basic"
python -B -m sim.stride_aug --plan m21 --workers 3 --out "$x/broad"
for name in direct anchored common4 residual1; do
  python -B -m tools.relay_trial run --policy m23 --clock "$name" \
    --bank "$x/basic/bank.npz" --augment "$x/broad" --workers 3 \
    --suite timing frames wild stress --mixed-drive --out "$x/$name"
  opts=()
  if [[ $name != direct ]]; then opts=(--pair "$x/direct"); fi
  python -B -m tools.relay_trial review "$x/$name" "${opts[@]}" --out "$x/$name/review.json"
done
~~~

每种时钟的 `manifest.json` 固定输入、环境和校准摘要。`rows.jsonl` 逐条保存接收、释放、完整动作、收步与失败。`review.json` 的 `counts.all.pair.transitions` 可见原先走满、保持、短收的记录分别变成什么结果。用 `unresolved` 找失败原始编号。程序退出码为零只说明生成和审计结束。

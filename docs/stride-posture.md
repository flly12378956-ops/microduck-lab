# 十二步复核｜晚到警报与膝关节余量

[前一轮标定](stride-refit.md) · [动作选择程序](../tools/stream_trial.py) · [复核原始记录](../tools/stream_review.py) · [独立输入](../sim/stride_panel.py)

**建议保留 M23 作晚到警报对照。M24 仅作失败复现。** M23 多接住了两次警报。M24 在两套合成静置数据的 72 条运动演练里都走满，在更宽的测试里却增加了足底扭转。两者都没有放行实机。

## 问题怎样重现

在 `2ac57b4` 确定的 `confirm stress` 输入上，M20、M20F、M22、M22F 各跑 1,512 次。每个力矩档有 54 个普通与 30 个较宽的物理背景，每背景各配 3 条陀螺噪声和 3 个地面。注意 756 条并非 756 台独立机器。两种 F 修正均未改变各自对照的任一条动作结论。力矩系数为 0.90 时，四个版本各出现 18 条饱和。该组至此转为开发回归，后续修改的独立验证另用新输入。

| 测试与版本 | 力矩系数 | 走满十二步 | 提前收步 | 保持 | 失败 |
|---|---:|---:|---:|---:|---:|
| 原回归 M22 | 任一档，每档 | 1,397 | 270 | 156 | 1 |
| 原回归 M23 | 任一档，每档 | 1,397 | 271 | 156 | 0 |
| confirm + stress，M20 和 M20F 各自 | 1.00 | 384 | 150 | 222 | 0 |
| 同上 | 0.90 | 378 | 138 | 222 | 18 |
| confirm + stress，M22、M22F、M23 各自 | 1.00 | 387 | 147 | 222 | 0 |
| 同上 | 0.90 | 381 | 135 | 222 | 18 |
| confirm + stress，M24 | 任一档，每档 | 391 | 132 | 222 | 11 |

**M23 的变化**　原回归包含 `frames timing bench blind past`。在旧机架回放的第 10 个 frames 输入，陀螺证据采于 10,640 ms，10,650 ms 决策，原最后可选时刻 10,430 ms 已过。搜索 527 个局部收尾后，用 24 条双档 frames 验证候选。保留一个额外的十一落脚分支，覆盖 10,440 至 10,670 ms 的请求。首次不同目标在 10,690 ms 发出，这一例在 10,694 ms 到达。请求后未再新增落脚，躯干平面位移最多约 2.70 mm。再晚的请求依然判失败。两档各有一条由失败改为短收，未增加完整步行次数。

原回归的 M23 完整行最短单步 20.2387 mm，最长相邻间隔 673 ms，最大扭转 0.47874°，最大滑移 1.66590 mm。整段包含预备和收尾，不能用落脚节拍代替整段速度。宽扰动 `stress` 在两档共 540 条中没有一条走满，直接跳过监测继续走存在风险。

**M24 的变化**　先从 126 套身体俯仰候选中筛选，再把 12 套放到 121 个高负荷或临界动作上。选出左右髋共同最多五个仿真计数的缓变修正，约 0.439°。只影响运动分支的第 286 到 1206 个零基时刻之间。保持目标、九个移动收尾与首个变化时刻逐项复核，相同警报仍选相同步数。针对新姿态重建基础曲线 690/702、扩展曲线 1,177/1,296，只使用合格的独立合成标定轨迹。没有改变 0.5°、2 mm、20 mm、700 ms、零饱和与静止收尾的筛查线。

在 0.90 档，原 18 条饱和转为 8 条完整、10 条短收。但有 8 条先前完整和 3 条先前短收转为扭转失败，1.00 档也出现同样 11 条失败。零基原始行 364 的条带在 5,404 ms 首次超过 0.5°，最大 0.531795°。较窄的合成演练 `--demo` 只覆盖 2,828.89 至 2,853.5 g 等四种设定，72 条走满、最短步 21.0336 mm、最长间隔 667 ms、最大扭转 0.441855°、最大滑移 1.4821 mm、零饱和。静置接收延迟上界 8.740048 ms，A、B 两条时序仍为 `RECHECK`。本次没有 Jetson 实测数据。

## 下一组独立输入

预先确定 `replica` 和 `variable` 两个分层样本。种子分别为 509107367、512907491。普通组 63 个背景，质量扰动 ±48 g，躯干三轴平移各 ±0.60 mm。宽组 36 个背景，±60 g、±0.80 mm，基础摩擦 0.73 至 0.89，突降 0.555 至 0.675，传输抖动至 ±2 ms。两组的 0–8 ms 固定延迟等量覆盖。各背景 3 个独立噪声、平地、W28 型突降、低摩擦条带、两个配对力矩档。预期 1,782 行，顺序指纹 `7dcf918cfb36877c5e7f06030f4e3dcbcfc9854f513ab616a046b811d646ae8b`。固定候选再看结果，后续修订须另取新组。

## 从仓库根目录复算

使用[仿真环境](stride-engine.md)。以下 Bash 命令只读模拟输入。首次运行若想先看流程，在 `--suite` 前加 `--groups 1`，此时结果不可与上表总数比较。

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MICRODUCK_NATIVE_PARITY=1
mkdir -p runs
x=$(mktemp -d runs/posture.XXXXXXXX)
echo "$x"
for part in extension posture trial24; do
  python -B -m unittest discover -s tests -p "test_stride_$part.py"
done
for name in m21 m24; do
  python -B -m sim.stride_aug --plan "$name" --workers 3 --first --out "$x/$name-basic"
  python -B -m sim.stride_aug --plan "$name" --workers 3 --out "$x/$name-broad"
done
for tag in m22 m23 m24; do
  name=m21
  if [[ $tag == m24 ]]; then name=m24; fi
  args=(--policy "$tag" --bank "$x/$name-basic/bank.npz" --augment "$x/$name-broad")
  python -B -m tools.stream_trial "${args[@]}" --workers 3 --mixed-drive --suite confirm stress --out "$x/$tag-check"
  python -B -m tools.stream_trial "${args[@]}" --workers 3 --mixed-drive --suite frames timing bench blind past --out "$x/$tag-old"
  python -B -m tools.stream_trial "${args[@]}" --workers 3 --mixed-drive --suite fresh wild --out "$x/$tag-repeat"
  python -B -m tools.stream_trial "${args[@]}" --workers 3 --suite load outside supply rails --out "$x/$tag-edges"
done
for tag in m23 m24; do
  for setname in check old repeat edges; do
    python -B -m tools.stream_review "$x/$tag-$setname" --pair "$x/m22-$setname" --out "$x/$tag-$setname/pair.json"
  done
done
python -B -m tools.stream_field --demo --policy m24 --bank "$x/m24-basic/bank.npz" --augment "$x/m24-broad" --out "runs/field-${x##*/}"
~~~

核查原始 `rows.jsonl` 的 SHA-256。M23 原回归为 `1060bb8dca2d6a313c6caeb7c404f90e454453683909518ca9dc99d845b42a29`，M23 与 M24 的 confirm + stress 分别为 `a3ffc5ce881db7f955e3adf8d0c0e743b46b535992bf4e37f455bf1f6dfc3ad1` 和 `1036756e7b82170108ba2f022261f2f630d7a652675362687fd77adb21bee799`。复核程序识别原来 F00 检查脚本两个已知且仅换行不同的字节摘要，仍逐一检查其余源码、原始数据、控制分支和时间。历史包不能声称执行了当时尚无的测试集。

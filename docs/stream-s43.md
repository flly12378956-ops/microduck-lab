# S43 · 保护触发与发送抖动

[上版和复算环境](stream-s42.md) · [原判据](stream-protocol.md) · [机身边界](r2-inertia.md)

本轮仅在固定头颈 R2 模型中运行。完整动作要求 14 秒内依次落脚 12 次，每步至少 20 mm，相邻落脚间隔至多 700 ms，支撑扭转至多 0.5°、滑移至多 2 mm，零饱和，尾段稳定，所有报警都有响应。沿用所有原判据。保持和短程都不算走满。

## 怎样复现

按 S42 环境说明在 x86-64 Linux 安装依赖。实测 Python 3.12.3、MuJoCo 3.10.0、NumPy 2.4.1。下列实验不需要机器人、网络或 GPU。开发集复算不能视作独立验证。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/s43.XXXXXX)
MICRODUCK_NATIVE_PARITY=1 python -m unittest discover -s tests -p 'test_stride*.py'
python -m sim.stride_aug --first --plan e3 --workers 4 --out "$r/e3"
python -m sim.stride_aug --first --plan s43 --workers 4 --out "$r/basic"
python -m sim.stride_aug --plan s43 --workers 4 --out "$r/broad"
sets="past load blind outside supply frames timing bench rails"
python tools/stream_trial.py --policy base --suite $sets --workers 4 --bank "$r/e3/bank.npz" --out "$r/base"
python tools/stream_trial.py --policy s43 --suite $sets --workers 4 --bank "$r/basic/bank.npz" --augment "$r/broad" --out "$r/new"
python tools/stream_review.py "$r/new" --pair "$r/base" --out "$r/check.json"
```

## 保留每个失败

一组 2,292 行，输入摘要 `b8ba84d01ad3bb867ff571cb07497f0fe755baa84d84cbfc215089f49f178e83`。本轮运行用了六个工作进程。旧 blind 已用于调试。supply 与 rails 存在相同物理背景，不能合并后当作独立样本。

| 开发组 | base 走满 | S42 走满 | S43 走满 | S43 缩短 | S43 保持 | S43 失败 |
|---|---:|---:|---:|---:|---:|---:|
| past 历史 | 694 | 909 | 923 | 232 | 51 | 0 |
| load 偏载 | 2 | 0 | 0 | 3 | 69 | 0 |
| blind 旧样本 | 166 | 231 | 233 | 85 | 6 | 0 |
| outside 外推 | 0 | 0 | 0 | 0 | 108 | 0 |
| supply 供电 | 52 | 77 | 77 | 3 | 0 | 64 |
| frames 机身 | 9 | 11 | 9 | 3 | 0 | 0 |
| timing 时序 | 51 | 51 | 51 | 12 | 12 | 0 |
| bench 单因素 | 80 | 100 | 100 | 20 | 87 | 0 |
| rails 配对降额 | 47 | 79 | 80 | 0 | 0 | 64 |

在这批开发输入中，走满 1,473 次，缩短 358 次，保持 333 次，失败 128 次。走满部分的最短步长 20.382851 mm、最长间隔 672 ms、最大扭转 0.490632°、最大滑移 1.758896 mm、峰值力矩 1.347623 N·m。所有失败均包含饱和。缩短部分，最坏扭转 0.495733°，最迟 1,098 ms 后改变的目标才送达，报警后最多还有 3 次落脚，机身平面移动最大约 70.53 mm。**收步不能当急停。**

## 为什么这样改

- 输入只有已收到的三轴角速度、静置估计和时钟。纵向估计用前 864 个样本，最晚时间 4.315 秒，在 4.330 秒评估。旧标定沿 x 覆盖 ±0.72 mm。S43 把原有 ±1 mm 的外推否决边界收紧至 ±0.80 mm。该调整提高保守程度，frames 中走满数少两条。bench 42 在 5.425 秒达到 0.502599°，原先 5.400 秒才报警，目标最早在 6.260 秒分叉。现在提前选两步，首个不同的整格目标于 4.354 秒送达。
- S43 中间版在 10.19 秒退出组合预测。历史 challenge 的 46、48 行在开发筛查中晚报，bench 145 的完整回放在 10.610 秒晚报。最后一个可选择时刻为 10.430 秒。正式版从 2.50 秒持续组合到观察结束。基础、扩展和近邻模板的权重分别为 0.14、0.56、0.30。原五次连续超限及历史窗口阈值不变。bench 145 现走满。早期 GPU 批处理只用于比较候选，所有正式输出由 CPU 逐样本计算。
- 十二步主表在 S42 的零基第 560、574、587 拍各做一到两个单格调整。六步在 654 拍修复 timing 53，十一步在 1053 拍修复五个新回退。训练库接收基础 698/702、扩展 1075/1296。训练曲线中不包含验收输入。十二步表 SHA-256 为 `11a70d8da9e3a12ab42c978444c48692667a0ac93a271051922d1f80701666ea`。模拟轴序号不得套到舵机。
- 同一组 1,443 个物理输入分别复算六、八、十、十一步。固定回位通过数依次从 1,394、1,392、1,390、1,386 提高到 1,397、1,396、1,395、1,391。未观察到已通过变失败。固定表仍有失败。仅在第 567 至 584 拍加入同一 ±2 ms 抖动，其余延迟保持 4 ms，可以使右脚在 5.891 秒达到 0.516571°。这解释了为何表中 timing 的保护结果不能外推到任意抖动。

## 复核入口

可在上述命令后追加双静置样本演示，使用的两份记录均由程序合成。真实资料说明见[复算前的检查](stream-field.md)。

```bash
python tools/stream_field.py --demo --policy s43 --bank "$r/basic/bank.npz" --augment "$r/broad" --out "$r/demo"
```

独立测试提前指定两组 `fresh wild`，输入、阈值、代码冻结后才比较结果。另留 `confirm stress` 给后续候选。复算时把上面的 sets 换成一对组名，双方都要改，另起新输出目录。

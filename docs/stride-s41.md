# S41 主轨迹与分支扫描

[对照 S40](stream-s40.md) · [双记录复算](stream-field.md) · [计时与限制](stream-protocol.md)

**固定头颈、原托盘质量假设，未接实物。** 此页独立枚举原路和提前回位。固定路径不响应传感器，不能用来声称机器人已能自主行走。所有门限沿用原协议。

## 修改与失败记录

S40 的末段轴 7 修正换成轴 9 第 535、536 拍各减 1 个模拟单位。中间版修复了 past 第 439 行，但历史组的第 597 行达到 0.502445°。S41 在八步及以上的表中再对轴 9 第 702 拍减 1。这些是从零开始的模拟数组索引，不能当作硬件 ID 或下发目标。原六步、十一步退出时间不变。十二步参考的小端 float64 SHA-256 为 `df5923c1b8a1246be0e3251126d130b6fb3d8eeda4ec3f2f2a0e313a200d2962`。

同一输入的 2,292 次 S40 双预测器对照已另行完成。past 814 次走满、341 次缩短、51 次保持、零失败。旧 blind 对应 189、129、6、0。bench 92、26、87、2，躯干局部沿 x 增加 2 mm 的第 52 和 53 行发生六步步长不足及扭转失败，均在 5.210 秒才报警。supply 与 rails 各 65 次饱和，改动传感器预测器不能直接解决驱动限幅。

## 固定表的 14 秒结果

对五套开发输入合并物理条件完全相同的固定回放。每张表 1,431 条独立物理输入，共 5,724 条完整记录。下表按各组原行数统计通过物理筛查的数量。不同噪声副本不会让物理样本数增加。

| 步数 | past / 1206 | blind / 324 | frames / 12 | timing / 75 | bench / 207 |
|---|---:|---:|---:|---:|---:|
| 6 | 1205 | 324 | 12 | 59 | 166 |
| 8 | 1206 | 324 | 12 | 59 | 164 |
| 10 | 1206 | 324 | 12 | 59 | 162 |
| 12 | 1206 | 324 | 12 | 59 | 161 |

过去失败的平地例已通过。历史十二步最短 20.404994 mm，最大间隔 672 ms，峰值扭转 0.495733°、滑移 1.758896 mm、力矩 1.347083 N·m。扭转余量很小。历史六步仍有 reserve 第 42 行 7.315 s 达到 0.513778°。十一步另有收尾超限，未纳入这四行。时序扫描每张表有 16 行失败，不能据此忽略发送抖动。

## 复算

使用[相同的 Linux 依赖](stride-engine.md)，保留完整目录供复核。首组校准接受 695/702，扩展组 1073/1296，拒绝行均保留。复核旧清单时应使用本轮对应的代码版本。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/s41.XXXXXX)
python tools/route_scan.py --profile s41 --suite blind bench frames timing past --workers 4 --routes 6 8 10 12 --out "$r/scan"
python tools/route_scan.py --review "$r/scan"
python -m sim.stride_aug --first --plan s41 --workers 4 --out "$r/basic"
python -m sim.stride_aug --plan s41 --workers 4 --out "$r/broad"
~~~

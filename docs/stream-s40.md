# S40 降峰和分支反例

[时间顺序和验收线](stream-protocol.md) · [力矩包络](drive-boundary.md) · [受检部件间隙](r2-s40-clearance.md) · [已撤下的晚回位](stream-rejected.md)

**这里保留的是试验版本。** 固定头颈、R2 机架、名义高位托盘，重心和质量未由实物确认。所有输入来自仿真。程序没有真实输出接口。支撑检查使用前 498 个已到达的角速度样本，沿用 60 g 和 1 mm 的外推限制。它只能决定是否拒绝这次启动。质量和质心标签只用于单独的离线拟合。

## 固定轨迹能否走完

S40 在 E3 第 517～599 拍修改 30 个模拟目标，最大变化 3 个计数。首次修改在 5.170 s。它保留 0、2、3、6、8、10、11 步的退出机会，撤下 5.41 s 的晚回位。基础库接受 699/702，扩展库接受 1076/1296。拒收的校准样本及原因同样保存在原始日志里。校准样本不作为验收成绩。

- 在历史 past 1,206 条中，固定十二步通过 1,205 条。第 439 条对应旧记录名 fresh 的第 100 行，平地支撑扭转 0.558994°。这个旧记录名与新独立测试套件名称相同，样本不同。带保护的 s40 在 4.330 s 作出两步收回决定，4.357 s 送达首个改变的目标。
- 在 12 个不降额的成对驱动背景中，最低无截断余量从约 3.90% 提至 8.42%。供电比例和力矩比例是模型假设，不能折算为稳压器档位。
- 新增 route_scan 逐条检验一张表实际走到 14 s 的结果。只有固定动作才合并物理输入完全相同、仅噪声或接收时间不同的行。发送延迟、抖动、地面、重心、质量、驱动或结构任一不同均分别计算。每个物理输入保留对应的原始行。复核时表名后标 unique 是独立模拟数，其他列按原输入计数。固定路径只标 reference 或 failed。

对已查看的 blind、frames、timing 枚举九条路径，得到 1,188 次固定回放。blind 中同一物理组重复三次噪声。三步原表第 281 行在拼接规则下扭转 0.514638°。六步第 119、246 行分别达到 0.501801° 和 0.508664°，十一步第 120 行达 0.523691°。大幅发送波动下，部分两步和三步收回也会失败。只测走满轨迹会漏掉这些风险。

## 单预测器的带保护回放

| 开发组 | 走满十二步 | 缩短 | 原地 | 失败 |
|---|---:|---:|---:|---:|
| past | 750 | 405 | 51 | 0 |
| load | 0 | 3 | 69 | 0 |
| blind | 164 | 151 | 6 | 3 |
| outside | 0 | 0 | 108 | 0 |
| supply | 67 | 12 | 0 | 65 |
| frames | 10 | 2 | 0 | 0 |
| timing | 51 | 12 | 12 | 0 |
| bench | 83 | 37 | 87 | 0 |
| rails | 66 | 13 | 0 | 65 |

blind 的三次失败来自同一物理组，第 246、249、252 行分别在 6.240、5.980、6.240 s 触发，随后进入六步收回。两个降额组均有 65 条发生饱和，可能同时违反多项判据。大质量组没有走满。原地保持和缩短不能等同于完成请求。

## 在新目录复算

环境见[原生子步复核](stride-engine.md)。生成库要求完全匹配 [stream_trial.py](../tools/stream_trial.py) 中的校准签名。双预测器 s40d 另需扩展库。源文件变更后复审历史扫描，请使用产生扫描的那个提交。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/s40.XXXXXX)
python -m sim.stride_aug --first --plan s40 --workers 4 --out "$r/first"
python -m sim.stride_aug --plan s40 --workers 4 --out "$r/broad"
sets="past load blind outside supply frames timing bench rails"
python tools/stream_trial.py --bank "$r/first/bank.npz" --policy s40 --workers 4 --suite $sets --out "$r/guard"
python tools/stream_review.py "$r/guard" --out "$r/summary.json"
python tools/stream_trial.py --bank "$r/first/bank.npz" --policy s40d --augment "$r/broad" --workers 4 --suite $sets --out "$r/dual"
python tools/stream_review.py "$r/dual" --pair "$r/guard" --out "$r/pair.json"
python tools/route_scan.py --profile s40 --suite blind frames timing --workers 3 --out "$r/scan"
python tools/route_scan.py --review "$r/scan"
python tools/route_scan.py --profile s40 --suite past --routes 12 --workers 4 --out "$r/history"
python tools/route_scan.py --review "$r/history"
~~~

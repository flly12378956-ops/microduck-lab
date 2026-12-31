# Microduck R2 · 第二版复算与失败清单

[下载后打开逐步对照页](stride-lab-02.html) · [原始评分规则](stride-protocol.md) · [安装仿真环境](stride-visit.md) · [断电称量](landing.md)

**结论**　固定轨迹在独立的 216 条输入上，完成十二步的次数由 168 提高到 184。反馈方案在另 648 条新输入上让失败从 41 降到 15，但完整通过从 203 降到 169。长距离试验只有 81/192 条走满 84 步。三项在不同输入上得出，不能合并。保留候选供复核，未将任何一项设为实机运动控制器。

## 先在本机看一遍

这版保留原 L04、R04，按已换 F00A、F00L、U09R、U10R 的 R2 模型，十个腿轴、固定上身。输入是离线模拟值，未接入 Jetson、摄像头、电源或舵机。没有验证成品装配、动态线束间隙、电气保护、跌倒后果或真实步态。

1. 已有本机离线包时，解压到下载目录，打开 `Microduck_R2_Stride_02/00_START.html`。先选“扭转 #53”，再选“重载 #698”和“重载 #715”。展开底部的步骤，复制完整 PowerShell 命令。
2. 先运行下方检查命令，看到“文件核对完成”。这些命令需要本机已有的 Microduck-Ubuntu 和 Linux 仿真环境。GitHub 源码不附本机启动脚本和大体积模拟标定库，下文另有从源码复算的命令。
3. 逐条运行 8 个例子。每次得到全新目录，打开其中的 `console.txt` 和 `result.json`，与包内 `examples/stride_visit` 的相应目录核对。退出码 0 代表运行完毕，仍需看每行结果。
4. 在图中选“反馈动作 → 新增失败”，应只有第 599 条。把新输入下旧版通过而新版未过的情况单独查看，不能只看净增加量。

~~~powershell
wsl.exe -d Microduck-Ubuntu --cd "$HOME\Downloads\Microduck_R2_Stride_02" -- bash ./lab check
wsl.exe -d Microduck-Ubuntu --cd "$HOME\Downloads\Microduck_R2_Stride_02" -- bash ./lab quick
~~~

| 入口 | 操作和应看到的结果 |
|---|---|
| quick | 4 条。旧版两处失败，M26 两处恢复 |
| walk | 6 条标称输入。M26 在三种地面、两种力矩下完成 |
| light | 8 条固定动作。4 个已知扭转问题在 J5 恢复 |
| guard | 12 条。3 条走满、2 条收步、7 条失败。第 698 条看报警晚于首次饱和的情况 |
| long | 4 条长程。第 9 条改善，第 24 条退步 |
| balance | 4 条。第 50 条的第 83 步从 19.937 到 20.518 mm。第 74 条没有被附加动作改坏 |
| vision | 8 个合成场景。跟随、接近各走满一次，5 次收步，1 次同外观换人失败 |
| coverage | 7 组静态测距检查。观察边角无回波和姿态变化时的漏报 |

## 评分与控制边界

开始时保留 `16a0128` 基线及复现记录，后续每对都从同一版输入比较。按[原规则](stride-protocol.md)从右脚开始交替。每步至少 20 mm，每对相邻落脚间隔至多 700 ms，扭转不超过 0.50°，滑移不超过 2 mm，零力矩饱和、无警告、结束静止。起止过渡不计入落脚间隔。运动失败、提前收步、保持原地和保护收身均不给完整通过分。固定动作无反馈。陀螺控制只使用已经到达的模拟传感器历史和控制器自己的状态。实际步长、触地、扭转、质量、重心、地面标签和驱动能力只用于建模及评分。

### 固定动作 J4 与 J5

[动作修改明细与种子](effort-challenge.md) · [复算代码](../tools/effort_challenge.py) · [前一版](stride-effort-knee.md)

J5 在上一个落脚前后改变七个非零目标，保持原始驱动能力。冻结后以种子 1349064419 生成 36 个背景，每个三种地面、两档驱动。表中均按到包即执行计算。新组不是训练中的前移挑战。

| 新组 | 条数 | J4 完成 | J5 完成 |
|---|---:|---:|---:|
| 常规质量及位置变化 | 54 | 52 | 50 |
| 加重前移 | 54 | 48 | 54 |
| 叠加短时供电及力矩降额 | 54 | 48 | 52 |
| 摩擦和到包抖动 | 54 | 20 | 28 |
| 合计 | 216 | 168 | 184 |

- 22 条恢复，6 条退步。J5 全部输入最短一步 20.7135 mm，最长 690 ms，无饱和，峰值 1.197241 N·m。32 条失败中 24 条扭转超限，14 条滑移超限，6 条两项都超限。最大值分别为 0.727305° 和 2.230749 mm。单独看速度会漏掉全部 32 条。
- 另一种接收策略用首次到达时刻确定后续时钟，172 → 182，恢复 18 条、损失 8 条，抖动组 24 → 26。该策略需要接收端有缓存与计时能力。不能把两种策略按样本择优。
- 开发及回归组按到包执行。前移 148 → 162 / 162，历史重复 248 → 276 / 324，原预留组 290 → 318 / 378，极端组 282 → 284 / 360。极端组饱和反而从 20 条增至 22 条。J5 无异常收步，不宜替代反馈保护。

### 陀螺反馈 M26 至 M29

[基线 M26](stride-focus.md) · [M27](stride-caution.md) · [预留输入](stride-reserve.md) · [M28](stride-unload.md) · [M29 和降额规则](stride-takeoff.md)

在原 99 个背景、每档合计 891 条的开发对照中，M23 → M26 的直接接收失败从 39 降到 17，走满从 902 降到 885。首包定时失败 49 → 21，走满 984 → 951。已看过的输入不重复声称独立。前移时 3.65 秒左右便可能限幅，等到 4.33 秒作决定已太迟。M29 提前修改膝部需求，重做两套参考标定，并用已收到的陀螺信息决定是否提前收步。

下表为种子 943757123 的独立组。54 个背景，每个两种观测、三种地面、两档驱动。全部 648 条分别从零模拟三版。采用到包即执行。

| 控制 | 完整 | 收步 | 保持 | 保护收身 | 失败 |
|---|---:|---:|---:|---:|---:|
| M26 | 291 | 127 | 138 | 0 | 92 |
| M27 | 203 | 200 | 204 | 0 | 41 |
| M29 | 169 | 266 | 198 | 0 | 15 |

- 相较 M27，27 条失败改为收步，14 条仍失败。第 599 条从完整变成失败，5174 ms 首次饱和。43 条完整转收步，10 条收步转完整，另 6 条保持转收步。M29 的完整组最短 20.359 mm，最长 674 ms，最大扭转约 0.48432°，最大滑移约 1.641 mm。
- 常规 216 条中，完整 172 → 160、失败均为 0。前移 216 条中，完整 22 → 6，失败 11 → 0。抖动的 108 条全部保持。降额的 108 条中，完整 9 → 3，失败 30 → 15。
- M29 残留的 15 条失败全部为饱和，首次分别在 3650.5 ms（6 条）、3840 ms（6 条）、4974 ms（2 条）、5174 ms（1 条）。扰动档在 3300–5400 ms 同时令力矩系数为 0.95、电压系数为 0.94。这些系数不代表实际稳压器档位。
- 原 756 条复核组转为开发组，M26 / M27 / M28 / M29 的完整与失败分别为 384 与 37、340 与 16、358 与 23、365 与 1。最后未过的是第 715 条。324 条前移挑战中 M27、M28、M29 分别为 108 与 15、202 与 33、34 与 0。M28 引入四条由 M26 完整变失败的记录，M29 则大量提前退出。
- 360 条历史极端回放中，M27 和 M29 都有 96 条失败，完整 175 → 185。首次试跑因新旧相关性模板不符，在写入首行前终止。按各自原采样方式读入后重跑，详见 M29 记录。原有 18 ms 超界组单列，没有算入新组。

### 长程与环境感知

[末步调整](stride-follow.md) · [追加噪声](stride-follow-noise.md) · [测距实验证据](body-ranging.md)

84 步试验以 61.16 秒完整积分计分。开发组 1,719 条里，末步规则触发 57 次，恢复 6 条，来自同一背景。针对四个开发母本更新噪声，14 → 28 / 32。独立 16 个新背景的标称组为 39 → 49 / 96，九成力矩为 24 → 32 / 96。这一改善来自已有陀螺反馈，追加末步规则在新组触发 0 次，不能据此确认其泛化能力。

测距用合成障碍物。变化姿态、512 位置下，165 束附加平面判别对 20、40、100 mm 高的方箱依次漏报 71、59、59 次。对照空地无误停。1880 束水平模型在这批静态输入未漏报，但需要水平稳定等条件。不能把单帧测试外推成动态行走保证。相同外观的换人仍有失败，无法仅凭外观确认身份。

## 用源码复算

环境为 x86-64 Linux、Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0、OpenCV 4.11.0、C 编译器。[建立环境及生成参考](stride-visit.md)使用仓库根目录。先依据该页在同一个 Bash 窗口生成 `r`、cal18、cal26、cycles 和 gyro_fit。使用本机离线包的 Linux 环境时可直接让 `r=./calibration` 并跳过标定生成。以下命令不会访问设备。目录均需可写，磁盘应能容纳完整日志。

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
u=$(mktemp -d runs/recheck.XXXXXXXX)
echo "$u"
if [ ! -e "$r/cal29" ]; then
    python -B -m tools.takeoff_fit --out "$r/cal29" --workers 4
fi
for name in quick walk long vision; do
    python -B -m tools.stride_visit "$name" --calibration "$r" --out "$u/$name.json"
done
for name in light guard balance coverage; do
    python -B -m tools.stride_course "$name" --calibration "$r" --out "$u/$name.json"
done
~~~

**完整独立对照**　继续用同一个终端。原运行中 J5 设 6 个进程，M29 设 7 个。命令使用 4 个以减少对笔记本的影响。不同时跑两套。进程数影响耗时，比较用输入签名和各行评分，不比较包含进程数的清单。

~~~bash
for mode in direct anchored; do
    python -B -m tools.effort_challenge --suite new --clock "$mode" --workers 4 --out "$u/j-$mode"
done
python -B -m tools.takeoff_trial --suite fresh --clock direct --workers 4 \
    --bank "$r/cal26_basic/bank.npz" --augment "$r/cal26_broad" \
    --templates "$r/cal29" --out "$u/m-direct"
~~~

各组先核对 `summary.json`，再按 `rows.jsonl` 中从 1 开始的行号查原始结果。J5 输入签名以 `727c17f1` 开头，M29 以 `31eea3fb` 开头。一个场景一行，不能把同一实体背景的不同地面或不同观测视为独立重复。以下计算按背景整组有放回重抽样，固定种子 163054，5,000 次。输出为百分点变化和 95% 百分位区间，只反映这些模拟背景的重抽样不确定性。

~~~bash
python - "$u/j-direct" "$u/j-anchored" "$u/m-direct" <<'PY'
import sys,json
from pathlib import Path
import numpy as np
def data(folder):
    records = [json.loads(x) for x in (Path(folder)/'rows.jsonl').read_bytes().splitlines()]
    assert len({r['id'] for r in records}) == len(records)
    return records
def compare(rows, versions, metric):
    group = {}
    for r in rows:
        a,b = (r['arms'][key] for key in versions)
        change = int(metric(b)) - int(metric(a))
        group.setdefault((r["profile"],r["cluster"]), []).append(change)
    assert len({len(d) for d in group.values()})==1
    avg = np.array([np.mean(x) for x in group.values()])
    draw = np.random.default_rng(163054).integers(0,len(avg),size=(5000,len(avg)))
    lo,hi = np.percentile(avg[draw].mean(axis=1)*100,[2.5,97.5])
    print(len(rows),len(avg),versions,'%.3f [%.3f, %.3f]'%(100*avg.mean(),lo,hi))
for p in sys.argv[1:3]:
    compare(data(p),('j4','j5'),lambda a:a['complete'])
for s in ('complete','failed'):
    compare(data(sys.argv[3]),('m27','m29'),lambda a:a['outcome']==s)
PY
~~~

| 比较 | 变化 / 百分点 | 95% 区间 |
|---|---:|---:|
| J5 对 J4 完整，到包 | +7.407 | +0.926 至 +14.815 |
| J5 对 J4 完整，首包定时 | +4.630 | −2.778 至 +12.037 |
| M29 对 M27 完整 | −5.247 | −9.722 至 −1.389 |
| M29 对 M27 失败 | −4.012 | −7.099 至 −1.389 |

## 软件检查及实物边界

代码记录依次为 M26 `0431225`、J4 `170df8b`、测距 `61c03ff`、预留组 `ea7f223`、M27 `9a8240f`、M28 `c32761c`、长程 `be39611`、M29 `c693158`、J5 和历史传感器兼容 `70b460c`。在 `70b460c` 的本机 Linux 环境执行以下软件检查。最后一项须有上述长程参考文件。

~~~bash
python tools/verify.py --full --timed-s6
export MICRODUCK_D1_FIT="$r/cycles.npz" MICRODUCK_RESPONSE_FIT="$r/gyro_fit.json"
export MICRODUCK_NATIVE_PARITY=1
python -B -m unittest discover -s tests -p 'test_*.py'
~~~

26 个阶段通过。默认发现 840 项、跳过 36 项。附加选项开启后 840 项全部通过。其中包含对失败用例必须报错的检查。不能将此数量解释为步态通过次数。

下一步先记录断电整机质量、电池是否计入及位置。还缺实际 IMU 轴向与噪声、控制与通信时间分布、供电压降、关节跟踪和装配间隙证据。未具备可靠独立断能和防跌支撑时保持动力断开。仿真命令格数与关节索引不能作为真实机器人指令。

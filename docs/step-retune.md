# 第 8 个周末 · 哪些步真的完成了

[回到任务卡](sessions.html) · [离线步态复盘](step-retune.html) · [保护判断基线](gyro_veto.md) · [实物资料如何进入仿真](field_trial.md)

**保持机器人动力断开。这里用固定上身、10 个腿轴的 F00 近似模型。整机装上电池、换过四个打印件后的质量、惯量、线束、足垫和地面都没有实测校准。结果不放行实物。** 不要把模拟目标计数发到串口。

## 第一次打开，先做 15 分钟练习

1. 把仓库下载并解压。用浏览器打开 `docs/step-retune.html`，无需网络。若 GitHub 显示源码，请打开本机解压的文件。
2. 点「看四步落脚」。用纸记下四个落脚长度与相邻的三个时间间隔。看最小步长和最长间隔，不能用平均值代替。R 是右足，L 是左足。步长是落脚时两足参考点沿前进方向的距离，和躯干位移分开记。
3. 先保持组号不变，分别换到「突然变滑」「低摩擦带」。展开时间详情。把地面变化、控制器请求、目标改变、实际生效和落脚五个时刻分成五列，没发生的填「无」。地面变滑前就减速，只说明系统偏保守。
4. 点「5.40 秒请求收步」。首轮复核第 31 行的请求发生在 5400 ms，目标在 5420 ms 改变，经过 7 ms 延迟后生效。此后没有新的落脚。这是三步结束。
5. 点「看新版提早收步」。首轮复核第 97 行，旧方案达到严格四步，本次方案三步就停了。再点「另查迟报 · 第 82 行」。第四步已落地才收到请求，迟报照计。
6. 在本地记录日期、组名、行号、地面、步数、最短长度、最长间隔、最大扭转、滑移、请求时刻、是否还有落脚、最终判定。无法说明两个失败原因时，回到第 3 步。完成练习后回到任务卡。要加入质量和静置数据时，按手册第 49 页先做合成练习。

## 怎么算完成

每次仿真 14 秒，含起步前和结束后的站立。物理积分 0.5 ms，支撑记录每 1 ms，控制每 10 ms。标称仿真质量约 2.824 kg。数据全为合成的静置与运动输入。初始平地摩擦系数 0.8，W28 默认在 4735–5555 ms 改为 0.619401，部分试验另作扰动。低摩擦带宽 27 mm、系数 0.41。地面和负载只交给物理模型与评分程序。

- 原七项检查包括 14 秒算完、四次交替落地、每步至少 20 mm、间隔至多 700 ms、支撑扭转至多 0.50°、滑移至多 2 mm 和未触发模型扭矩限幅。
- 新增检查先合并间断不超过 10 ms 的支撑段，再取跨度至少 61 ms 的段，连同间断计算最坏扭转与滑移。支撑采样需要载荷大于 1 N，足底间隙不超过 1.5 mm。另保留旧的支撑段算法。尾部 1 秒复核双足载荷、位置漂移、质心速度、横滚俯仰合成倾角和偏航变化。
- 严格四步 `four_clean` 必须满足所有相应检查、RLRL 顺序、无实际收步请求且无迟报。原始单参考提醒仍单列。有提醒后经联合判断继续的情况，值得单独检查。
- 两步、三步按对应轨迹检查。提前收步与迟报分开记录。触发新补救的三步还要求请求后无新增落脚。任何短分支都不计为成功四步。
- 控制器只用时钟、预先计算的计划和本拍及以前的陀螺仪数据。合成静置读数先独立估偏。控制器不知道真实质量、场景编号、接触力、未来噪声和地面标签。相同组里的新旧方案、三种地面共用同一扰动。程序检查是否在控制变化生效前就出现观测差异。

## 平地成对结果

| 试验与用途 | 输入数 | 旧严格四步 | 新严格四步 | 新两步 | 新三步 | 新迟报 |
|---|---:|---:|---:|---:|---:|---:|
| original 前 16 组 | 16 | 2 | 6 | 10 | 0 | 0 |
| original 后 24 组 | 24 | 1 | 5 | 16 | 3 | 0 |
| challenge 双噪声 | 32 | 0 | 1 | 29 | 2 | 0 |
| challenge 超出标定延迟 | 8 | 0 | 0 | 8 | 0 | 0 |
| reserve 新增组合 | 32 | 0 | 6 | 21 | 5 | 0 |
| fresh 修正复测 | 40 | 1 | 9 | 25 | 6 | 0 |
| final 首轮复核 | 48 | 1 | 5 | 33 | 10 | 0 |
| blind 冻结后留出复核 | 48 | 1 | 8 | 29 | 9 | 2 |
| **合计，不含示范** | **248** | **6** | **40** | **171** | **35** | **2** |

每行输入还配两种变滑条件。248 × 3 = 744 对，加单个示范的 3 对，总计 747 对，主实验共 1494 次 14 秒仿真。部分输入复用了同一物理条件加两种噪声。试验包含调参、故障复现和留出，不能将汇总比例当作实物成功率。

- 原 24 组中旧七项满足 2 组，有一组迟报，旧严格值只有 1。全体 248 组平地原七项为旧 40、新 42。新版 40 次严格四步中，35 次出现过原始单参考提醒。
- 冻结后最后 48 组平地严格四步达到 8 组，步长 20.901–22.144 mm，间隔 625–660 ms。其中 6 组出现过原始提醒。另有 9 组三步，含 3 次补救。第 10 和 82 行都是 5930 ms 迟报，第四步分别已在 5820 和 5814 ms 落地。
- 248 组摩擦突降有 171 次两步、77 次三步。176 次请求早于摩擦变化，不作成功感知计数。低摩擦条带 248 次均止于两步。另加延迟 9、11、12、14 ms 的八条平地输入全止于两步。
- 新版 744 条非示范轨迹最大扭转 0.467843°、最大滑移 1.982418 mm、峰值倾角 7.41314°，模拟电机峰值 1.377861 N·m，饱和子步、警告和截断均为 0。滑移距本轮筛查线只剩约 0.018 mm。模型未覆盖实物电流、热、回程间隙、软垫剪切、线束拖拽和机身自碰撞，严禁用该差值作现实余量。
- 目前没有持续闭环行走或实机测试。下一轮先核对真实静置噪声、控制时延、质量和质量分布，保留不确定性，另准备未参与调参的试验。切勿放宽报警线来提高四步次数。

## 修改与取舍

保留原保护规则。三轴角速度残差范数超过 1.2°/s 连续 5 拍触发匹配报警。联合复核使用前 80 拍、0.25°/s 限值。原版和新版各自跑 17 种质量或偏置条件 × 9 种延迟（0–8 ms），各 153 条独立平地参考。新版微调四段关节目标，4530 ms 前不变。原两步分支逐点相同。只在仿真中用整数差分限制检查返回曲线，不能转换成实物轴限位。

| 分支 | 最晚请求 | 目标开始分开 | 首次整数变化 |
|---|---:|---:|---:|
| 两步 | 4330 ms | 4350 ms | 4350 ms |
| 通常三步 | 5210 ms | 5230 ms | 5250 ms |
| 第三步后补救 A | 5370 ms | 5390 ms | 5390 ms |
| 第三步后补救 B | 5400 ms | 5420 ms | 5420 ms |

实际生效还要加对应延迟。补救在 0.75 秒内回中，保留错过前两个窗口的标记。六次补救分别为 reserve 第 25 行、fresh 第 49 行、final 第 31 行及 blind 第 28、46、76 行。两套中间版本可复现下列问题。

1. `--previous` 的 fresh 第 17 行在 4755 ms 滑移到 2.014617 mm，4800 ms 才请求。加入局部微调后最大合并段滑移降至 1.304386 mm。第 58 行从 6030 ms 迟报变为严格四步。代价是第 49 行从四步变为补救三步。
2. `--short-window` 的 final 第 31 行在 5400 ms 错过最后窗口，请求后的水平位移达到 24.876811 mm。扩展后降至 6.492622 mm，仍只记三步。
3. 另用 405 条曲线拟合的预测器更容易放行。原 24 组中按它自己的条件完成 10 组，其中 8 组在旧门限要求停止时仍继续。再要求共同轨迹区间内原判断无请求、无放过旧门限的情况，仅余 1 组。这个预测器没有进入主方案。

## 两个独立的诊断

**先判断轨迹能否收住。** 把 249 份平地输入中没有走两步分支的 78 份各复制两次，在 5370 和 5400 ms 直接注入请求。156 次均在第三步结束，没有新增落脚，之后躯干水平位置相对请求时刻最大变化为 4.67–6.89 mm。这只测试已知请求之后的轨迹。

**再检查两次迟报以后还能做什么。** 在看到结果后单列 `fourth_hold.py`，对相同 48 组平地重新跑了 96 次。只对 5930 ms 首次迟报的四步分支，在 5950 ms 开始改已有计划的末段。控制器不读取落脚时刻。使用预编计划第 603、665 拍和末拍的目标构造两段平滑过渡。时长 850 和 750 ms。此单点实验用了已知失败行，不参与主报告计数，也不能证明其他时刻会有效。

| 行号 | 实际改变时间 | 请求后最大水平位移，mm | 合并支撑扭转，° | 合并支撑滑移，mm |
|---|---:|---:|---:|---:|
| 10 | 5958 ms | 9.191 → 7.265 | 0.390 → 0.418 | 1.764 → 1.764 |
| 82 | 5952 ms | 8.768 → 6.819 | 0.396 → 0.451 | 1.929 → 1.929 |

其余 46 组的控制、陀螺仪和评分完全一致。两次落脚记录未变，扭转增大，迟报标记保留。这一段没有并入主方案。

## 用公开仓库复算

在 Linux x86-64，Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0，源文件为 LF 换行。依赖见[周末说明](weekend.md)。下面使用 Bash，从仓库根目录开始，不连接任何设备。每次用新目录。先做示范，再在**同一个终端**继续。运行时用 8 个进程，机器繁忙可减少。不要同时采集实物时序数据。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
out=$(mktemp -d runs/step_check_XXXXXXXX)
echo "$out"
python -B tools/gyro_match.py --suite bank --workers 8 --out "$out/base"
python -B tools/gait_shape.py --suite grid --workers 8 --out "$out/new"
python -B tools/gait_shape.py --suite core --bank "$out/base" --shape "$out/new" --workers 3 --out "$out/core"
python -B tools/step_review.py "$out/core/summary.json" --compare --out "$out/first.html"
~~~

看到 MATCH 后，打开输出位置的 `first.html`，依次看四步、三步、两步。遇到 `incompatible` 或摘要不同，保留记录，核对源文件、换行、依赖和成套参考，不要改名复用旧库。若结果不同请停止该轮比较。

~~~bash
for suite in original challenge reserve fresh final blind
do
  python -B tools/gait_shape.py --bank "$out/base" --shape "$out/new" --workers 8 --suite "$suite" --out "$out/$suite" || break
done
files=("$out"/{core,original,challenge,reserve,fresh,final,blind}/summary.json)
python -B tools/step_review.py "${files[@]}" --compare --out "$out/index.html"
python -B tools/recovery_probe.py "${files[@]}" --workers 8 --out "$out/forced.json"
python -B tools/fourth_hold.py --bank "$out/base" --shape "$out/new" --workers 8 --out "$out/hold.json"
~~~

预期出现完整七套统计、MATCH、156/156、两条迟报位移对照。MATCH 只说明页面所用的字段、版本和参考摘要相符。各目录的 `summary.json` 保存每个条件、脚印、触发、限幅和尾段，以及新旧控制对照。

### 可选，复现被淘汰的方案

~~~bash
python -B tools/gait_shape.py --previous --suite grid --workers 8 --out "$out/old_grid"
python -B tools/gait_shape.py --previous --suite fresh --bank "$out/base" --shape "$out/old_grid" --workers 8 --out "$out/prev"
python -B tools/step_review.py "$out/prev/summary.json" --out "$out/prev.html"
python -B tools/gait_shape.py --short-window --suite final --bank "$out/base" --shape "$out/new" --workers 8 --out "$out/short"
python -B tools/step_review.py "$out/short/summary.json" --out "$out/short.html"
python -B tools/gyro_forecast.py --suite grid --bank "$out/base" --workers 8 --out "$out/extra"
python -B tools/gyro_forecast.py --suite original --bank "$out/base" --extra "$out/extra" --workers 8 --out "$out/forecast"
~~~

两个中间版本不与最新发布页作 MATCH。预测器自己的结果保存在 `forecast/summary.json`，比较 `four_clean`、`four_both` 和 `continued_despite_gate`。可用以下只读命令查看原 24 组平地的三个数量。

~~~bash
python -B - "$out/forecast/summary.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf8") as f:
    rows = json.load(f)["records"]
v = [r["forecast"] for r in rows[48::3]]
assert len(v) == 24
print(sum(x["four_clean"] for x in v), sum(x["four_both"] for x in v),
      sum(x["four_clean"] and any(z["continued_despite_gate"] for z in x["switch"]["checks"]) for x in v))
PY
~~~

页面和这些实验没有电机写入功能。若要从模拟转到机械检查，请回到手册第 25 和 50 页，带齐记录并在具备保护和支撑的现场复核。

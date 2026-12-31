# 连走 84 步时，控制包到达时间能改变什么

[原始长程测试](stride-distance.md) · [D2 的方向偏差](stride-straight.md) · [接收时钟](../sim/stride_playout.py) · [调相](../sim/stride_phase.py) · [启动探测](../sim/stride_probeclock.py)

**把到达抖动隔离在接收端，能挽回一部分失败，但仅凭时间戳无法选出普遍合适的节拍。** 本实验只在仿真里增加接收端本地时钟和提前发送。没有验证现有通信板或舵机支持这种功能，未测串行下行、舵机内部生效延迟、失联停车或热限制。不得把计时表下发给实机。

## 读结果

每次必须从静止完成 84 次交替落脚并回稳。保留单步 ≥20 mm、相邻间隔 ≤700 ms、三种扭转 ≤0.5°、两种滑移 ≤2 mm、零饱和、时间连续、无警告和收尾检查。两个触地之间的指标不包含起步准备和末端静止。一次完整回放为 61.16 s，包括前后准备，不能宣称整段平均每步都只需 0.7 s。

| 输入 | 样本 | 直接到达 | 首包时钟 | 九拍调相 | 启动探测 |
|---|---:|---:|---:|---:|---:|
| demo，三种地面 | 3 | 3 | 3 | 3 | 3 |
| local，小扰动 | 108 | 108 | 108 | 105 | 108 |
| range，变化摩擦与抖动 | 108 | 6 | 40 | 60 | 54 |
| power，驱动变化 | 144 | 80 | 80 | 78 | 80 |
| clock18，新增 18 个背景 | 108 | 9 | 62 | 66 | 66 |
| probe6，新增 6 个交叉背景 | 72 | 16 | 32 | 36 | 34 |

1. 四个原开发组合计 363 行。D1 原版 197 条完整，首包时钟 231 条，九拍调相 246 条，启动探测 245 条。九拍相对首包多恢复 23 条，另有 8 条回退。local 第 7、11 行第 83 步分别为 19.62593、19.74035 mm，第 90 行扭转 0.517463°。power 第 63、97 行新增驱动饱和。用同样的首包方法分别重跑 D2 的 4b 和 6b，range 从 0/108 变为 48 和 23，power 仍为 69 和 60。给首包时钟另加 ±1 ms 残余抖动时，D1、4b、6b 的 range 仅 9、4、5 条通过。
2. 九拍时序先冻结，再看 clock18。18 个背景各含两套噪声和三种地面，物理种子 734028511，链路种子 731282049，包含相位轮换、突发和逐帧变化。首包相对直接恢复 54 条、损失 1 条。调相相对首包恢复 8 条、损失 4 条。调相通过项最短步 20.03915 mm、最长间隔 674 ms、最大扭转 0.49983°、最大滑移 1.85065 mm。**余量很小。**
3. 用过上述数据后，另冻结“启动探测”的选法。新 probe6 种子为 296112349 和 893540711，每个背景三地面、四种抖动组合。启动探测相对直接恢复 19 条、损失 1 条，相对首包恢复 4 条、损失 2 条。第 44 行启动阶段抖动、运动阶段稳定，首包与直接均为 0.412986°，选九拍后在 13,025 ms 超扭，峰值为 0.577621°。第 2 和 38 行的 100 个探测包、6,116 个运动包接收时刻完全相同，却分别只有九拍、只有首包通过。两种方案之间若只用这些时间戳决定，至少要错一条。
4. probe6 的启动探测还有 38 条失败，其中 26 条短步、30 条超扭，存在重叠。原 power 组首包和探测均有 64 条首先受限于饱和。供电和力矩不足不能只靠接收时序补救。不要把相同背景下的地面与噪声重复视作独立实物试验。

## 动作是怎样定时的

- **直接。** 仿真沿用每个目标实际到达时刻，目标间隔可能长短交替。
- **首包。** 让包提前 20 ms 发出，接收器记录首包收到时间，等 20 ms 后开始以 10 ms 周期依次放行。时钟只见编号和已收到的时刻。每段 200 Hz 陀螺历史决定后面的修正，额外检查变化命令已在发送之前算好。仍用 0.5 ms 步长积分，没有移除启动或接触阶段。
- **九拍。** 在首包时钟基础上，第 245–253 号目标额外等待 0.5、1、1、1.5、1.5、1.5、1、1、0.5 ms，从零编号。这是开发搜索挑选的一组固定时序。不是整套动作减速。
- **启动探测。** 增加一秒的 100 个仿真无动作计时包。如果接收间隔全部相同就锁定首包策略，否则锁定九拍。不会读取摩擦、质量、接触、真实姿态或运动期间未来的到达时间。探测抖动可能与后续抖动无关。
- 完整比较保留每行执行来源。只有同一物理背景、噪声、命令逻辑下的 122,320 个 0.5 ms 子步目标编号全部相同，才复用一次积分。前三种方法在前五组 471 行上实际做了 1,146 次完整积分。启动探测只在同一输入已执行的两条轨迹中决定时钟，复用不会计为新增独立试验。

## 在本地复算

用 Linux/WSL，Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0，先完成[引擎检查](stride-engine.md)。在同一个终端的仓库根目录执行。不要接实机，先运行三个演示。运行前给控制台留出时间，首轮 351 条训练会比复核耗时。目录必须使用新名字。

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/clock.XXXXXXXX)
echo "$r"
for t in playout phase probeclock distance; do
  MICRODUCK_NATIVE_PARITY=1 python -B -m unittest discover -s tests -p "test_stride_$t.py" || break
done
python -B -m sim.stride_cycles --profile corrected --workers 3 --out "$r/fit"
c="$r/fit/cycles.npz"
python -B -m tools.distance_phase --cycles "$c" --family demo --workers 2 --out "$r/demo"
python -B -m tools.distance_phase --review "$r/demo" --out "$r/demo.json"
~~~

确认直接、首包和调相均为 3。三条开发地面共用一个噪声种子。直接和首包的最短步为 20.87156 mm，最长间隔 669 ms，最大扭转 0.41882°、滑移 1.42333 mm、终点横移最高约 68.91 mm。调相后最短 20.96564 mm，最长间隔相同，最大扭转 0.41558°、滑移 1.45046 mm、终点横移最高约 69.09 mm。接下来分批执行。每组用时可能达到数分钟至更久。

~~~bash
for f in local range power clock18; do
  python -B -m tools.distance_phase --cycles "$c" --family "$f" --workers 3 --out "$r/$f" || break
  python -B -m tools.distance_phase --review "$r/$f" --out "$r/$f.json" || break
done
for f in demo local range power clock18; do
  python -B -m tools.distance_probeclock --phase-log "$r/$f" --out "$r/gate-$f" || break
  python -B -m tools.distance_probeclock --review "$r/gate-$f" --out "$r/gate-$f.json" || break
done
python -B -m tools.distance_probeclock --cycles "$c" --workers 3 --out "$r/gate-probe6"
python -B -m tools.distance_probeclock --review "$r/gate-probe6" --out "$r/gate-probe6.json"
~~~

对首包和残余抖动做独立对照时，先生成直接到达基线，不能把其他版本的数据当作本版本记录。D2 配置需另按 [4b/6b 说明](stride-straight.md)补对应校准。

~~~bash
python -B -m tools.distance_trial --mode corrected --cycles "$c" --family range --steps 84 --workers 3 --out "$r/base"
for k in anchored residual1 common4; do
  python -B -m tools.distance_sync --reference "$r/base" --kind "$k" --cycles "$c" --workers 3 --out "$r/$k" || break
  python -B -m tools.distance_sync --reference "$r/base" --review "$r/$k" --out "$r/$k.json" || break
done
~~~

原始步骤保留在 `rows.jsonl`，版本和输入摘要保存在 `manifest.json`，完整标记为 `complete.json`。probe6 行摘要为 `f28723f1db844b1d698f493a60ddbad43d9e25cce0b4a4190082206d3bfac657`。不同源码版本下按原提交复算。演示版仍保留原长程危险边界，缺少短程撤销、跌落保护与硬件停机链路。

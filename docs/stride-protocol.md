# R2 有限步态对照协议

仅运行离线 MuJoCo。没有真机输出入口。保留既有 H、W28、低摩擦条带、旧构型、旧验收程序和每条失败。该页记录查阅新测试组结果之前冻结的首轮设置。任何后续改版都需保留这轮比较并另选独立种子。

## 先给出判据

- 原四步档沿用 `tools/gyro_forecast.py` 和 `tools/step_review.py`。目标 RLRL，步长逐步 ≥20 mm，相邻有效落脚间隔逐对 ≤700 ms。14 s 共 1,400 个命令拍，积分步长 0.5 ms。连续支撑、旧拼接和填隙复核的最大脚掌扭转均 ≤0.5°，两种滑移均 ≤2 mm，无警告、提前截断或任何力矩限幅，尾段安静。还要满足原控制切换条件。
- 十二步档 E3 使用同样逐步判据，次序 RLRLRLRLRLRL。按要求走满且没有触发中断才算完成。四步、零步和其他长度分别记账。保留原四步七项结果，十二步另列。任何延迟报警未能响应都算失败。最后一次落脚后仍仿真到 14 s。
- 提前收步须达成选定的短序列。请求至首个浮点目标分歧至少 20 ms，逐拍检查首次实际计数差与应用时刻，晚期恢复还要求报警后没有新落脚。起步拒绝须切换成功且切换实际生效后两脚各始终 >1 N，无落脚，其他物理检查不变。单列完成、收步、原地保持和失败四项。固定轨迹仅用来诊断力学可行性，独立于传感器控制统计。
- 控制器只得到时间序号、静置偏差和噪声估计，以及当前和过去的三轴角速度。接触、真值姿态、重量、质心、驱动能力、延迟、随机种子和地面类别只进离线评估。20 ms 分叉裕量是模型约束，未测 Jetson 时序。假设能在每次选目标前获得最近一笔 IMU，尚不代表物理采样链路。两路各 100 Hz 的独立随机序列交织成 200 Hz，相关参数由各路分别使用。
- 预测器在无噪合成校准库上拟合。最近 80 个 **过去** 样本，二次核系数 0.60，岭系数 0.30；连续 5 拍超过 1.2 °/s 判为异常，另有起步和历史窗口复核。校准种子 4170091。S1 录入 690/702，E3 录入 696/702。所有未录入记录在各自的 rows.jsonl 中。校准样本不计入验证。
- 冻结轨迹 SHA256 为 S1 `97655569a0fe6280d9f2a17553ad14fb712ac6442be9795ce5ae30a9093d4bbd`、E3 `9309d84ee30008118df033f6a9d49af7eaf5e2d8d1a5ae404211ba4983371b4e`。完整库内容签名在 `tools/stride_run.py`。基线代码为 16a0128，模型调整见 40fcab4，软件环境 Linux x86-64、Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0。

## 配对输入

|组|每地面|用途|
|---|---:|---|
|past|402|历史回放和开发，含 all、new、cross|
|load|24|历史大质量变化|
|blind|108|种子 36807601，36 组独立物理参数，各 3 段随机噪声，延迟 0 至 8 ms，躯干质量 ±48 g 以内，质心三轴各 ±0.60 mm 以内|
|outside|36|种子 48902084，质量差绝对值 80 至 250 g，质心各轴 ±3.5 mm 以内，延迟最长 18 ms，另有摩擦和噪声扰动|
|supply|48|种子 64202439，4 组背景各 12 种力矩、供电能力或瞬时下降假设，噪声在条件之间也有变化|

三地面为普通地面、局部时间窗摩擦下降和固定空间低摩擦带。每个策略的同一行共用物理参数、静置和动态噪声。共 1,854 条。按簇而非 324 个独立物理环境解读 blind。驱动能力为无量纲比例假设，不能换算成 UBEC 档位。校准库、测试组以及本轮未试过的真实环境各自独立标记。旧构型只回放 past、load 共 1,278 条。

## 最小复算

在仓库根目录、安装仿真依赖的 Linux 环境运行。每个实验使用全新目录。若使用已生成且签名一致的库，从第 4 行开始。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sim.stride_bank --plan s1 --out runs/bank_s1 --workers 4
python -m sim.stride_bank --plan e3 --out runs/bank_e3 --workers 4
python tools/stride_run.py --policy e3 --bank runs/bank_e3/bank.npz --variant r2 --suite past load --groups 1 --workers 2 --out runs/six
```

首次试跑的前 3 条应走完 12 步，后三条应保持原地。完整复算去掉 `--groups 1`，给 `--suite past load blind outside supply`，依次使用 s1、e3、e3_fixed，其中 e3_fixed 配合 E3 库作同轨迹无保护诊断。每个目录保存输入、源文件指纹、完整记录和结束标记。

## 独立复核

```bash
python tools/stride_review.py runs/six
python tools/landing_check.py --suite grid --workers 4 --out runs/referenceH
python tools/stride_trial.py --policy h --bank runs/referenceH/shaped.npy --variant r2 --suite past load blind outside supply --workers 4 --out runs/h_r2
python tools/stride_run.py --policy s1 --bank runs/bank_s1/bank.npz --variant r2 --suite past load blind outside supply --workers 4 --out runs/s1_r2
python tools/stride_review.py runs/s1_r2 --pair runs/h_r2 --out runs/rechecked-s1.json
```

旧版 H 无起步保持。新版每行输入逐字段配对，比较前检查结束标记、原始行序、数量、源码和摘要值，复算步距、落脚、支撑、力矩、切换时序和尾段条件。只有命令目标相同且环境相同的对比才用来讨论传感器判断改变的影响。比较 H 与 S1 包含轨迹和判断两方面的改动。独立组按 36 个物理参数簇进行 5,000 次有放回抽样，仅表示组内差值的不确定性。试跑的一组不能推断成功概率。

首轮冻结版本 2a56278 留有一个边界问题。足迹读数若比 0.5° 高不到百万分之半度，显示可能仍为 0.500000°。复核器及后续运行还检查原始越线时刻和脚掌标记，发现旧评分不一致时拒绝汇总。没有提高阈值。响应等待从报警开始，算到首次不同的整数目标实际生效。浮点首变可能仅来自舍入。查看 `max_short_wait_ms`、`max_later_steps` 和 `max_later_xy_mm`，分别代表通过收步的最长等待、通过收步或保持后的最大后续落脚数和报警后机身平面相对位移。失败另列。切换过程仍会继续运动，严禁把它用于紧急制动。

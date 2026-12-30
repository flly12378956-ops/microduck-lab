# R2 十二步的采样、决策与执行时间

[原判据](stride-protocol.md) · [机身假设](r2-inertia.md) · [加速与校准](stride-engine.md) · [刚性间隙](r2-route-clearance.md)

**该实验只在电脑内运行。** 不产生总线指令，没有设备后端。步长指落脚时两脚参考点沿前进方向之差，间隔指相邻落脚时刻差。12 次落脚只有 11 个间隔，14 秒观察还含起步和回稳。保持、提前收步、无保护对照均单列。目标仍是 12 次依次交替、每步至少 20 mm、每个间隔不超过 700 ms，脚掌扭转至多 0.5°、滑移至多 2 mm、零饱和、零警告、无提前结束，尾段安静，所有报警有响应。

## 如何复算

使用 x86-64 Linux、Python 3.12 和已安装的 [仿真依赖](../requirements-lab.txt)，本机需要 cc。没有这些依赖时先按[仿真说明](../sim/README.md)创建环境。以下使用新目录，已运行过可给 run 换名。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=runs/stream-a
mkdir "$run"
MICRODUCK_NATIVE_PARITY=1 python -m unittest discover -s tests -p 'test_stride*.py'
python -m sim.stride_aug --first --plan e3 --workers 4 --out "$run/bank_e3"
python -m sim.stride_aug --plan e3 --workers 4 --out "$run/augment"
sets="past load blind outside supply frames timing bench rails"
python tools/stream_trial.py --suite $sets --bank "$run/bank_e3/bank.npz" --workers 4 --policy base --out "$run/base"
python tools/stream_trial.py --suite $sets --bank "$run/bank_e3/bank.npz" --workers 4 --policy bridge --out "$run/bridge"
python tools/stream_trial.py --suite $sets --bank "$run/bank_e3/bank.npz" --augment "$run/augment" --workers 4 --policy pair --out "$run/pair"
python tools/stream_review.py "$run/base" --out "$run/base-check.json"
python tools/stream_review.py "$run/bridge" --pair "$run/base" --out "$run/bridge-check.json"
python tools/stream_review.py "$run/pair" --pair "$run/base" --out "$run/pair-check.json"
~~~

只试软件可对两方均加 `--groups 1`，且另选新目录。部分组无法推断整体成功率。CPU 拟合后用 Linux 子进程共享只读系数。每个结果目录保存清单、逐行记录、校验文件。复核检查输入、时间顺序、目标序列哈希、原始读数、尾段和汇总，要求与运行时相同的依赖及源文件。内容校验只用于发现误改。没有数字签名或第三方认证。

## 真实时间顺序如何影响判断

1. 仿真每 5 ms 生成一笔三轴角速度。只有接收和计算都结束的读数才能进入判断。上限分别为 8 和 2 ms，对超限、重复、乱序或缺失用例报错中止。这个行为只用于离线输入验证。
2. 每 10 ms 选择一次预制目标。先用过去的读数预测，再更新队列。最近的整拍读数可能已滞后 10 ms。历史窗口截止上一个命令拍。旧数据在 4.340 s 才到时，无法占用 4.330 s 截止的分支。退出条件保留连续 5 拍大于 1.2 °/s、0.25 和 0.40 °/s 的既有历史检查。
3. 从决定收步到第一个不同的浮点目标至少 20 ms。实际产生一个计数差的时刻可能更晚。将这两个时刻各自通过发送延迟序列换算，分别核查送达时刻。不会用平均延迟替代。
4. 最后一个可发目标的决策点为 13.990 s。晚于此点的传感器信息不能改变已发目标。没有模拟驱动器内部缓存、真实调度器、总线故障处理和落地冲击的高频电流。
5. 保持要求从变更实际生效起两脚分别始终超过 1 N，且零步、其他物理指标通过。未保护的 open 只检验固定轨迹，输出 reference 或 failed，不能宣称控制成功。

## 开发组记录

base 重放第一轮 E3。与旧版 1,854 行逐一比较，指令和两路陀螺仪哈希、触发信息、落脚、满程判定与失败原因集合一致。bridge 对静置校准计算自相关，仅用前一个残差预测有色噪声，不超过每轴 0.35 °/s。起步时额外检查已收到的前 200 ms 双相样本，并采用三步及十一步收步。pair 在第 250 至 1018 拍平均两个预测器，第二个用两个独立校准库中各隔一行取样、历史长度 110、岭参数 0.27 和二次系数 1.0。两个拟合器共享一部分原校准数据，不能当独立投票。

|开发集|base 走满 / 收步 / 保持 / 失败|pair 同顺序|
|---|---|---|
|past|694 / 467 / 42 / 3|807 / 349 / 48 / 2|
|load|2 / 9 / 57 / 4|3 / 5 / 63 / 1|
|blind，第一轮已查看|166 / 151 / 3 / 4|203 / 118 / 3 / 0|
|outside|0 / 0 / 108 / 0|0 / 0 / 108 / 0|
|supply|52 / 16 / 0 / 76|52 / 16 / 0 / 76|
|frames|9 / 3 / 0 / 0|10 / 2 / 0 / 0|
|timing|51 / 12 / 12 / 0|34 / 29 / 12 / 0|
|bench|80 / 56 / 63 / 8|85 / 45 / 69 / 8|
|rails|47 / 20 / 0 / 77|52 / 15 / 0 / 77|

每种策略 2,292 条，不能把存在重复参数的各类用例加在一起解释成成功概率。pair 的 past 多走满 130 条，另有 17 条从走满转为收步或保持。challenge 32、35 均在 11.210 s 报警，已无可用收步。mass 39 在条带上扭转 0.528585°。timing 的 17 条损失来自同一组摩擦突降与同一段噪声在不同接收时序下重复触发。bench 保留加重 80 g、X 减小 0.5 mm、Y 减小 2 或 3 mm 的八条越线记录。新增 rails 让四个背景内的 12 档驱动假设共用噪声，77 次限幅。比例假设不能换算成朗宇实物挡位。

## 分开留出的输入

在选定策略之后才首次评价 fresh 和 wild。若再改策略，另留 confirm 和 stress，前一批转为开发记录。三类地面在每一簇共用物理参数和同一份随机噪声，每簇三次噪声重复。配对改进率的区间按完整物理簇重采样 5,000 次。

|套件|种子|物理簇 × 噪声 × 地面|约束|
|---|---:|---|---|
|fresh|78210451|54 × 3 × 3|±48 g、各轴 ±0.60 mm、固定发送延迟 0 至 8 ms|
|wild|98401521|30 × 3 × 3|±60 g、各轴 ±0.80 mm、摩擦 0.73 至 0.89，发送波动至多 ±2 ms|
|confirm|113240619|54 × 3 × 3|同 fresh 的另一组独立输入|
|stress|142361811|30 × 3 × 3|同 wild 的另一组独立输入|

新输入用同一条 200 Hz 自相关噪声序列，旧五套保留交织的两个 100 Hz 序列。校准噪声另抽 7,000 笔。模型、地面、扰动、目标到达时刻、接触及实测不到的姿态只进仿真和评分。输入种子、编号及物理簇均不传给控制器。

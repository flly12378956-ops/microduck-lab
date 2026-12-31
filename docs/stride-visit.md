# 在笔记本复算四个例子

[中文交互页](stride-lab.html) · [短程对照](stride-focus.md) · [84 步](stride-response.md) · [视觉截止时刻](candidate-deadline.md)

本页只做离线实验。外部传感器、Jetson、总线、真实电源均不参与。标称机架是 R2，头颈固定。短程 M26、长程 D1 与视觉 M20 使用不同控制器。不能把其中任一张角度表下发给实机。

## 收到本机离线包时

1. 保留下载目录下的 `Microduck_R2_Stride`。如果只有压缩包，使用“全部解压缩”，目标选用户的下载目录，以免多套一层。同一目录内应看到 `00_START.html`、`lab`、`tools` 和 `calibration`。
2. 双击 `00_START.html` 查看离线报告。按 Win + X 打开 PowerShell，逐条复制下方命令。第一条只核对文件。四项复算可独立运行。
3. 在每次新建的 `runs` 子目录下看 `console.txt` 和 `result.json`。没有结果文件、出现回溯或文件损坏时，保留报错并停止该项。不要改评分线或覆盖旧结果。

~~~powershell
wsl.exe -d Microduck-Ubuntu --cd "$HOME\Downloads\Microduck_R2_Stride" -- bash ./lab check
wsl.exe -d Microduck-Ubuntu --cd "$HOME\Downloads\Microduck_R2_Stride" -- bash ./lab quick
wsl.exe -d Microduck-Ubuntu --cd "$HOME\Downloads\Microduck_R2_Stride" -- bash ./lab walk
wsl.exe -d Microduck-Ubuntu --cd "$HOME\Downloads\Microduck_R2_Stride" -- bash ./lab long
wsl.exe -d Microduck-Ubuntu --cd "$HOME\Downloads\Microduck_R2_Stride" -- bash ./lab vision
~~~

## 怎样读输出

| 入口 | 对照范围 | 这次复现的结果 |
|---|---|---|
| quick | 4 次固定表物理重算，刻意挑选两个反例 | M25 在联合组第 162 条饱和一次，在另一个联合组第 321 条扭转 0.5219°。M26 两条都通过 |
| walk | 3 个名义地面与两档力矩，模拟陀螺反馈 | 6/6 走满。最短 20.718 mm，最长 668 ms。不同于另列的 72 条合成静置演练 |
| long | mirror24 的第 9 和 24 条各跑 2 个控制器 | 第 9 条修正后通过。第 24 条从通过变成扭转失败。完整面板另有每档 144 条 |
| vision | 8 个模拟剪影场景，固定平地，M20 收尾延至 10,700 ms | 跟随和靠近各走满，5 次按要求停步，外观完全一致的换人失败。不能以此替代真实环境感知测试 |

`fixed` 只重放预定动作，`gyro` 用已经收到的角速度判断是否收步。长程的 `anchored` 采用首包定时和原航向控制，`response` 还使用三次陀螺决策。视觉的 `trend` 依赖模拟图像、配准深度、近地和前方测距。没有这些传感器时不具备同等观测能力。

查看 `steps_mm` 与 `intervals_ms`，12 次落脚只有 11 个相邻时间差。检查 `twist_deg`、`slip_mm`、`saturation_substeps` 和 `failures`。完成一条计算流程和通过物理检查是两件事。视觉例子中，`action` 记录选择的动作，`outcome` 同时考虑是否做对了任务。

## 从 GitHub 干净副本复算

仓库不发布本地标定库、预测权重、实测记录或安装好的 Python 环境。以下命令在项目根目录和 Linux x86-64 上运行。使用 Python 3.12、C 编译器和可以执行编译产物的临时目录。已有仿真环境时跳过安装段。不要用这里的依赖替换 Jetson 的系统包。

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab.txt
~~~

先用最小例子验证，不需要训练。以下所有命令在同一个 Bash 窗口中继续执行。

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/visit.XXXXXXXX)
echo "$r"
python -B -m tools.stride_visit quick --out "$r/quick.json"
~~~

需要另外三项时，生成标定库。每组有 702 条基础输入和 1,296 条扩展输入。完整的长程拟合另需时间。只复算一项时，walk 只需 m26，vision 只需 m18，long 使用第二段。

~~~bash
for n in 26 18; do
  python -B -m sim.stride_aug --plan "m$n" --workers 3 --first --out "$r/cal${n}_basic"
  python -B -m sim.stride_aug --plan "m$n" --workers 3 --out "$r/cal${n}_broad"
done
python -B -m tools.stride_visit walk --calibration "$r" --out "$r/walk.json"
python -B -m tools.stride_visit vision --calibration "$r" --out "$r/vision.json"
~~~

~~~bash
python -B -m sim.stride_cycles --profile corrected --workers 3 --out "$r/d1"
cp "$r/d1/cycles.npz" "$r/cycles.npz"
python -B -m tools.fit_distance_response --cycles "$r/cycles.npz" --workers 3 --out "$r/gyro_fit.json"
python -B -m tools.stride_visit long --calibration "$r" --out "$r/long.json"
~~~

未绑定新机械参数。现场还需核对含电池的整机质量、安装偏移、IMU 轴向与静置噪声、控制周期、通信延迟、动力余量和机械间隙。缺少独立切断动力的急停及可靠防跌落支架时，仅做离线复算。

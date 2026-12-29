# 拼装后的 20 个周末

适用机体为 V23.4、F00A / F00L / U09R / U10R 四件更新、原有两侧 L04 / R04、两组不同电压的头颈舵机和 10 台腿机。采用每周末两次各 3 小时、另留 2 小时补测的计划。**到某个周末不代表可以开始送电。** 初始假设为机械装好，动力、电池断开，无独立硬切和承托保护。

[40 次任务卡](sessions.html)、[分步手册源文件](after-assembly.html) 和 [28 对端点练习](d3-lab.html) 均为本地 HTML。在电脑下载仓库 ZIP 并解压，进入 `docs`，用浏览器打开。网页不读取电脑端口。第 52 页是首周末执行卡，第 48 页是本地盘点，第 50 页是实验室交接单，未满足硬件条件时用第 51 页。公开版不含用户照片、私人记录、原始打印文件、第三方权重或笔记本专用启动器。打印可用 A4 纵向、取消浏览器页眉页脚、开启背景图形。

## 每次打开任务卡

打开 `docs/sessions.html`，选填首个周六，查看周六与周日各自的安排。点击页码会在新标签打开手册。先读这次要满足的条件，设备不足时从卡片末尾选替代练习。电脑上可以按“只看电脑或纸面”筛选。做完填写简短索引，实际数据保留在私人目录。

进度没有自动授权功能。请分别为本页与手册导出学习进度，文件名依次为 `R2_sessions.json` 和 `R2_progress.json`。任务卡导入时会要求确认，不会覆盖实测资料。日程只在本页计算，不发送提醒。

## 第一次运行

1. 给躯干、头和腿分别提供可靠承托。电池、外部动力、USB 和 Jetson 供电先断开。下列命令只在电脑运行。
2. 用 Python 3.10 或更新版本。在包含 `README.md` 和 `tools` 的项目目录打开终端。Windows 可将最前面的 `python3` 换成已核实的 `python`。不用先安装 ROS 或接串口。
3. 一行完成再运行下一行。初次只需要标准库。

```bash
python3 -B tools/weekend.py prep
python3 -B tools/weekend.py demo
python3 -B tools/weekend.py desk
```

- `prep` 在 `private/` 新建缺少的 CSV，已有同名文件保持原样。合计十张表。不要将演示值填成实测。
- `demo` 在 `runs/demo_日期_时间_尾号` 生成 `index.html`。打开倾斜报告看第 300 帧锁定，回总页看第 2 个日志里的 REPLAY MATCH。合成误接和步距不达标属于本次教学内容。
- `desk` 在 `private/desk_…` 写本机进度快照。通过链接打开对应报告。资料可用性、传感器一致性和操作许可需要分别判断。改了数据后重新运行，不会自动刷新。[盘点口径](desk_review.md)
- 下次回到根目录，先运行 `python3 -B tools/weekend.py` 查看任务列表。两台机器各自保存文件，实测原件请在本地另存备份。

## 一条命令选一个任务

下表仅列入口的**最后一项**。例如 `axis` 要输入 `python3 -B tools/weekend.py axis`。命令行里的 `--workers 4` 适用于有并发的实验，联合复算最多使用 8 个并发进程。做定时采集前请结束本机压力任务。

| 周末 | 可直接练习的入口 | 现场资料与额外条件 |
|---|---|---|
| 01–02 | prep、demo、desk、[D3 练习](d3-lab.html) | [复核四件与原件](assembly-r2.md)。fit 的全部几何检查需要原 STL。d3 只收与设备完全隔离的独立裸线实测通断表 |
| 03–04 | bus、sensors | bus 使用 Linux 伪终端。sensors 的虚拟资料应被实测入口拒收。[S6 采集](../s6/README.md)须核板型、电平、静置姿态后才做。review 核对两份原始包 |
| 05–06 | [axis](axis_guide.md)、safe、interlock | [空循环时序](shadow_clock.md)、[mass / com](weigh.md) 各有实测要求。com 需要同时受力的四通道平台 |
| 07 | [walk](gait_view.md)、[candidate](candidate.md) | 保留落脚数、各步步距、间隔、扭转和滑移。走完与保护动作单独报告 |
| 08 | stress、matrix、holdout、inertia、brake、late、[match](gyro_match.md)、[veto](gyro_veto.md)、[trial](field_trial.md) | load 用三次称量，noise 用两轮静置，[combine](field_trial.md) 同时用两类数据。后两者必须按实物指定带符号的前、左、上三轴，不给默认值 |
| 09 | vision、[target](camera_check.md)、[intent](intent_lab.md) | 无设备。gpu 可选，单独配置兼容的 PyTorch 和 Torchvision、CUDA 与有权使用的素材 |
| 10–12 | 复习 D3、bus、interlock | 由实验室设计和验收直流分断保护、双路假负载和支撑。具备独立卸载夹具后才考虑单机只读。[台架边界](../bench/README.md) |
| 13–15 | axis、dossier、interlock | [two](two_point.md) 仅核已测独立双点。axes 核表，[dossier](crosscheck.md) 交叉比对原件。首轮保留装机零位等缺项，回装后再补。尚无通过验收的实物写入驱动 |
| 16–18 | 逐帧回放，纸片手算 | [steps](step_log.md) 只核实物视频手填值。无保护和独立证据不得悬空试动、落地行走或试接电池 |
| 19–20 | intent、vision、target | 先用固定相机和标靶，距离、跌落和停止覆盖分别测试。网页命令不触发运动 |

## 安装可选的离线实验环境

只为 Linux x86-64 笔记本或 WSL。在项目根目录使用已有 Python 3.12、venv、C 编译器和 Linux V4L2 头文件。安装依赖需要网络或本机镜像。Jetson 保留系统环境，不能照搬此处版本。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-lab.txt manifold3d==3.5.4
python3 -B tools/weekend.py trial --workers 4
python3 -B tools/weekend.py verify
```

打开最新 `runs/trial_…/joint/compare.html`，依次切换基准质量和合成质量，点开「两步」的行，再比对扭转和限矩子步。复算使用原固定上身模型。无真实载荷、线束、回生或动态传感器校准，不能表述为 R2 实机试走。

公共版的可选素材用环境变量 `DUCK_ORIG` 指向含原件的 STL 目录。`DUCK_IMAGES` 指向离线视觉样本目录，默认是 `private/photos`。需有 `bus.jpg`、`zidane.jpg` 和 `ssdlite320_mobilenet_v3_large_coco-a79551df.pth`。只使用可信且获准的原始文件。没有素材时先做 vision。摄像头、传感器和物理串口读操作需要各自单独的程序和条件，`weekend.py` 不支持打开这些设备。

## 结果怎么看

- 用电脑合成练习的报告在 `runs`。涉及个人资料的任务放在 `private`，不要将整份目录发到公共仓库。
- 普通任务返回 0 表示处理结束，1 表示复查，2 表示操作未完成。个别演练刻意拒收错误记录，外层通过仍需看失败场景。盘点页只复核文件和阶段，不能验证来源。
- 用 `private/shift.csv` 写每轮唯一变量、预期、实见、停下原因及下一次动作。用 `private/gates.csv` 记录每一阶段缺少的证据。数据有误时保留原件和日志，另开新批次。具体记录口径见[验证记录](verification.md)。
- 人为解除限位、把仿真目标写入舵机、猜电源线序或在可行动机构上拔线制造故障都不属于本练习。设备、保护、负载能力或人员任一条件未核清就保持断能。

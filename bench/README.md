# 关节记录与总线只读工具

`records/axes.csv` 有 15 行空白实物记录。L0–L4 和 R0–R4 是左右腿的髋偏航、髋侧摆、髋俯仰、膝和踝。N0、N1 是颈根和头俯仰，H0–H2 是头偏航、头横滚和下喙。**这些位置代号不代表你贴在舵机上的 ID。**

## 先整理表格

在仓库根目录运行。第一次用下面的命令创建个人副本，如果文件已存在就保留旧表。只接通 IMU 的阶段到这里即可。

```bash
python -B tools/weekend.py prep
python bench/check_axes.py private/axes.csv
```

初次出现 15 行未完成是预期结果。每次只核对一个关节，按实物标签、已确认的总线、反馈记录和装配基准填写。零点读数和机械中立位分开记录，方向填 1 或 -1。限位、每圈计数、型号全称和两份证据编号应可复核。跨零、跨圈和特殊工作模式要另行评估，不要把表改到刚好能过检查。

表格检查只验证本表逻辑，无法验证孔位、可动性、供电、角度方向或实物身份。相同 ID 在不同总线上可以出现，同总线重号会被拒绝。公开仓库只保留空白模板。

## 先离线测试

```bash
python bench/tools/test_read_sts.py
python bench/tools/test_head_health_pty.py runs/dxl-loopback.json
```

第二条依赖 Linux 伪终端、pyserial 和 dynamixel-sdk，目标父目录需存在，使用新文件名。`python tools/verify.py --full` 会在临时目录运行这两项。前者检查 STS 读包和校验，后者在虚拟设备上通过真实 SDK 验证 Ping 和 Read。

## 保持完全断能，先按手册演练

Linux 笔记本可在已装依赖的环境运行以下演练。第一个入口用两种协议的伪终端测试通信，只在内存和临时文件中构造设备。后两项分别测试虚拟整轮和资料核对。初次档案返回 1、15 轴资料不全符合预期。

```bash
python3 -B tools/first_read.py --self-test
python3 -B tools/weekend.py interlock
python3 -B tools/weekend.py dossier
```

[拼装后图解](../docs/after-assembly.html)第 25–36 页列出实验室交接、台架断能测试、独立单机只读、夹具标定和回装后复核。先核对保护、支撑、隔离和端点。没有独立卸载夹具或硬切时不要给舵机供电。只读工具不能阻止意外起动、不能使舵机失能。不能在装有连杆的整机上用单台流程。回装后先重验机械与线束，再使用另行评审的在机只读程序。详见[双点证据](../docs/two_point.md)和[档案一致性](../docs/crosscheck.md)。

### 端口名称、读写权限和空闲状态要分别核对

手册第 11 页只接不带舵机的通信空板。第 30 页的实体操作必须另有实验室保护、断能与独立卸载条件。核对系统权限时舵机动力始终切断。

1. 使用普通用户，先按手册比对两块板各自的完整节点和别名。运行 `python3 -B tools/first_read.py --list`。列表不会打开串口，脚本仅查询节点类型、名称和当前账号的读取与发送权限。读寄存器也需要发送查询包。
2. 看见「暂停」或某一块板无法辨认，保持断电。请管理员检查该板的设备权限。不要用全员可写权限，也不要改用管理员身份去规避检查。退出占用串口的工具，换口或重新插拔后从头核对。
3. 单机首读入口会在供电提示前和确认后分别核对同一节点及其元数据。路径指向变化、设备节点被替换、读写权限消失时停止，程序不会自动换口。出现 STOP 或 RECHECK，若动力已接就先按独立台架方案断能。
4. 权限初查不证明无人占用、身份正确或稍后能成功打开。不要用打开端口的方式代替本步骤。应用仍须处理实际访问失败。参阅 [Python 的权限检查说明](https://docs.python.org/3.10/library/os.html#os.access) 和 [pySerial 的端口打开行为](https://pyserial.readthedocs.io/en/latest/pyserial_api.html#serial.Serial)。

### 前端流程也能离线检查

在装好两种协议依赖的 Linux 环境或包含原始依赖包的完整离线版中，从仓库根目录执行 `python3 -B bench/tools/test_commissioning_pty.py`。全量检查也包含这个测试。它只用自己创建的 Linux 伪终端，替代 USB 枚举和人工输入，子进程只接该虚拟路径。输出中有三个 nominal 结果 0、三个 unexpected_torque 结果 2。每次寄存器写入均为 0。数字 2 是故意让设备报告意外使能，检查是否停止且不生成正常记录。整项测试正常结束时进程返回 0。

## 已确认设备后才考虑实物读取

| 总线 | 程序 | 所需信息 |
|---|---|---|
| LEG / STS3250 | `python bench/tools/read_sts.py --help` | 微雪 Bus Servo Adapter (A) 的准确端口、已知 ID 列表、当前波特率 |
| DXL / XL330 与 XL430 | `python bench/tools/head_health.py --help` | U2D2 的准确端口、已知 ID、型号、波特率 |

两个工具都需要显式指定设备和已知 ID。读取要向串口发送查询帧，不包含位置、扭矩使能或改写配置指令。不要在同一端口已有控制程序时并发运行。脚本里的电压、温度与型号判断用作故障筛查，不能用作外接电源设定。

U2D2 不供给舵机工作电力。XL330 和 XL430 的供电范围不同，连线和电压必须分别核对。参见 [U2D2 接口说明](https://emanual.robotis.com/docs/en/parts/interface/u2d2/)、[XL330-M288](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/)、[XL430-W250](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/) 和 [飞特通信协议](https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/)。

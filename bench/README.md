# 关节记录与总线只读工具

`records/axes.csv` 有 15 行空白实物记录。L0–L4 和 R0–R4 是左右腿的髋偏航、髋侧摆、髋俯仰、膝和踝。N0、N1 是颈根和头俯仰，H0–H2 是头偏航、头横滚和下喙。**这些位置代号不代表你贴在舵机上的 ID。**

## 先整理表格

在仓库根目录运行。第一次用下面的命令创建个人副本，如果文件已存在就保留旧表。只接通 IMU 的阶段到这里即可。

```bash
python -c "from pathlib import Path as P; P('private').mkdir(exist_ok=True); p=P('private/axes.csv'); p.open('xb').write(P('bench/records/axes.csv').read_bytes())"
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

## 已确认设备后才考虑实物读取

| 总线 | 程序 | 所需信息 |
|---|---|---|
| LEG / STS3250 | `python bench/tools/read_sts.py --help` | 微雪 Bus Servo Adapter (A) 的准确端口、已知 ID 列表、当前波特率 |
| DXL / XL330 与 XL430 | `python bench/tools/head_health.py --help` | U2D2 的准确端口、已知 ID、型号、波特率 |

两个工具都需要显式指定设备和已知 ID。读取要向串口发送查询帧，不包含位置、扭矩使能或改写配置指令。不要在同一端口已有控制程序时并发运行。脚本里的电压、温度与型号判断用作故障筛查，不能用作外接电源设定。

U2D2 不供给舵机工作电力。XL330 和 XL430 的供电范围不同，连线和电压必须分别核对。参见 [U2D2 接口说明](https://emanual.robotis.com/docs/en/parts/interface/u2d2/)、[XL330-M288](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/)、[XL430-W250](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/) 和 [飞特通信协议](https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/)。

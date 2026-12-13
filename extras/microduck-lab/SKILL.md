---
name: microduck-lab
description: 帮助维护 Microduck Lab 改装双足机器人项目。在用户需要检查 Jetson Orin Nano 的 ICM-42688-P 静置数据、审阅 15 轴表、复算 F00 步态、回放异常、测试离线视觉巡检或整理 GitHub 实验记录时使用。
---

# Microduck Lab

始终先定位含 `microduck_lab/`、`sim/` 和 `s6/` 的仓库根目录。读取根目录 README、AGENTS.md 及当前任务的子目录说明。默认优先运行无硬件依赖的检查。用户说“验证”时，区分代码可运行、离线仿真指标和真实设备验收。

## 选择入口

- 首次接手，在仓库根目录运行本技能的 `scripts/inspect_project.py`。仅汇总本地模板和已公开的实验结构。根据最重要的缺口选一项小实验。
- 软件回归，执行 `python tools/verify.py`。Linux 已有依赖时用 `--full`。修改采集器后增加 `--timed-s6`。
- IMU，只拿到静置包时，按 `s6/README.md` 做来源和时序复算。报告样本率、延时、恢复状态及拒绝原因。没有轴向证据时不要注入。禁止用合成标志导入真实数据。
- 步态，按 `sim/README.md` 先跑 archive 再用相同扰动跑 nominal 和 trim。新实验保留控制条件、每步落点、扭转、滑移、饱和和触发时刻。不要向策略传入真实接触状态或未来观测。
- 视觉，先跑 `jetson/rehearse.py`，再查 `jetson/test_live_path.py` 的冻结超时和取消路径。没有硬件测试时明确写“程序生成图像”。禁止把文件回放时钟当成摄像头延迟。
- 发布，读 `NOTICE.md`，检查暂存文件名和差异，运行 `python tools/check_public.py`。避免上传日志、照片、私人路径、证据包、凭据和权重。只有得到明确发布授权后才能推送。

## 回答方式

用适合初学者的中文给出简短结论，随后列出运行目录、命令、预期和实际结果、证据文件及下一步。引用检查失败的原始指标。写入 `docs/experiment-template.md` 的副本，保留命令和反例。不要修改空白公共轴表、猜测 ID、操作未授权设备或默认使能。

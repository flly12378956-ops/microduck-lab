# 验证记录与限制

## 一次完整复核

环境为 x86-64 Linux / WSL、Python 3.12.3、MuJoCo 3.10.0、NumPy 2.4.1、OpenCV Headless 4.11.0.86、pyserial 3.5 和 dynamixel-sdk 3.8.4。测试从仓库根目录执行，禁用硬件输出。下列步骤不会修改 Jetson 的系统环境。

```bash
python tools/verify.py --full --timed-s6
python timing/experiment.py --out runs/timing01
python -m sim.sweep --workers 2 --out runs/comparison01
```

| 范围 | 检查内容 | 未覆盖 |
|---|---|---|
| 核心记录与轴表 | 18 项单元测试，含 10 种影子演练、回放损坏拒绝、空表与同总线重号 | 真实安装方向和限位 |
| 定时队列 | 10 项单元测试及 400 次调度演练 | 真实 USB 往返和机械响应 |
| S6 | 33 项单元测试，另用模拟 I²C 设备运行完整计时、打包、复核与残差注入 | 实物频率、总线质量和静置零偏 |
| 动力学 | 11 项测试，含 3 组各 1,400 帧归档对照、分支因果检查、错误数据拒绝和早停判别 | 实机持续行走、材料和接触模型标定 |
| 任务与守护 | 31 个任务用例、49 个具名守护条件，含锁定、过期和会话隔离 | 真正能切断驱动的安全链路 |
| 舵机总线 | STS 模拟收发与 DYNAMIXEL 伪终端。后者只见 Ping / Read 操作 | 真实端口、负载电压和线束 |
| 视觉 | 程序生成的标记、V4L2 模拟缓冲、工位与保存确认的 17 个检查、双进程冻结和取消演练 | 真实镜头标定、现场光照、人物跟随准确率 |

单元测试数按 Python unittest 统计。上表其余用例和实验为独立脚本内检查，不叠加为一个“成功率”。默认快速检查会按操作系统选择可用项目。完整模式需要 Linux 伪终端、正常调度、C 编译器与 Linux V4L2 头文件。如果进程守护测试在繁忙机器超时，保留错误输出，检查机器负载后复测，避免通过放宽超时掩盖原因。

`motion.csv` 和 `result.json` 记录试验结果。归档对照要求没有数值异常，状态序列逐坐标误差小于 1e-6。诊断指标本身可以不达标。16 组灵敏度实验包含开发条件，重新运行时对照 [原始结果表](../examples/simulation/sensitivity.csv) 的 `case`、`mode`、`checks`、`failed` 与各项数字。

## 可选神经网络检查

另做过本地 CPU 推理流程检查，输入为 3 张程序生成的几何场景，得到 3 条结构化输出，均无目标。没有进行识别精度评测。现有仓库不含权重，无需神经网络即可运行默认流程。

## 发版检查

1. 个人数据放入 `private/`，不要填写公开的 `bench/records/axes.csv`。
2. 只暂存本次要发布的文件。执行 `git diff --cached --stat` 和 `git diff --cached --check`。
3. 在已暂存的仓库执行 `python tools/check_public.py`。它检查索引内的文件类型、已知本地路径模式、部分敏感字符串和数据表白名单。只能辅助人工审核，不能保证识别所有秘密。
4. 对只含源码的解压目录可用 `python tools/check_public.py --extracted 目录路径`。若目录还含 `.git`、缓存或输出，请先用 `git archive` 导出干净副本。
5. 从干净副本运行默认检查及完整检查，避免依赖开发机脚本、个人路径或旧实验产物。
6. 修改公开表格后可运行 `python tools/figures.py` 更新 README 图表。同步核对正文中的统计数字。

[GitHub Actions 模板](../extras/ci.yml) 仅供选择。它当前位于 `extras/`，不会自动运行。可以由具备工作流写入权限的维护者审核后放到 `.github/workflows/ci.yml`。模板只申请读取仓库权限。

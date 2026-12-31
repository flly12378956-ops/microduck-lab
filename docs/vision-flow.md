# 摄像头和测距模块到货前，先演练跟随和停止判断

[合成流演示](../vision/flow_replay.py) · [视觉跟踪](../vision/observe.py) · [任务决策](../edge/task_control.py) · [独立静态检查和超时接收](../edge/safety_guard.py) · [旧决策案例](edge-replay.md)

**先看三个场景。** 单人框移动时，只提出头部构图建议。带 7 号卡的物品满足模拟条件时，可以在演练里产生接近提议，静态检查器会拒绝。通道出现障碍、漏测或距离误差覆盖模拟阈值时，不再提出下一段接近。

整个演练不连接设备，不读照片或权重，不发送头部或腿部命令。几何轮廓只代替检测候选。它不测试真实场景中的人体识别、身份确认、物体分类、制动距离或绕障。

## 在仓库根目录运行

使用安装了[实验依赖](../requirements-lab.txt)的 Python。演练只用 CPU、NumPy、OpenCV 和标准库，不需要 PyTorch、TorchVision 或 Pillow。

~~~bash
python -B vision/flow_replay.py
python -B vision/flow_replay.py --case framing
python -B vision/flow_replay.py --case crossing
python -B vision/flow_replay.py --case obstacle_busy
python -B vision/flow_replay.py --case frozen_clearance
python -B vision/flow_replay.py --case dropped
~~~

第一条命令列出 25 个场景各自的关键时刻。指定 `--case` 可看每一拍。时间从 0 ms 开始，每 50 ms 一拍。后三个数值依次是横向位置、标记深度和独立通道测距。横向位置从 −1 到 1，距离单位为米，缺失值显示为横线。

| 列 | 重点看什么 |
| --- | --- |
| 任务建议 `task` | `head_yaw` 请求构图，`capture` 请求定帧，`hold` 等待，`forward4` 为模拟接近提议，`monitor` 等待回执，`stop` 请求停止 |
| 独立检查 `guard` | 仅接受静态任务允许的建议，所有 `forward4` 均变为 `stop` |
| 接收端 `receiver` | 在独立的接收时刻核对会话、序号和有效期，超时或拒绝后保持停止 |
| 原因 | 前一项是本拍任务理由，后一项是接收端保留的理由。先前拒绝已锁定时，两者可能不同 |

`obstacle_busy` 的第 200 ms，任务层首次提出接近，静态检查立即拒绝，接收端记录 `stationary_action_only`。第 250 ms，脚本单独注入模拟执行回执和障碍，任务层改为 `stop / path_blocked_or_unknown`。接收端保留先前的拒绝。没有机器人真的走出一步。后续回执由测试脚本独立给出，不由先前的批准或拒绝驱动。

## 场景选择

| 想检查的行为 | `--case` 可用值 | 预期 |
| --- | --- | --- |
| 单框跟随、不可见换人 | `framing`、`hidden_swap` | 只构图。相同的可见输入产生完全相同的结果 |
| 两人交叉、开始就有多人、丢失 | `crossing`、`ambiguous_start`、`lost` | 一旦出现歧义，停止本轮，后续只剩一个框也不自动认领 |
| 生产者断流 | `dropped` | 第 150 ms 为最后一拍正常输入，断流期间接收端自行过期，不等图像恢复 |
| 无卡物品、定点检查 | `unmarked_object`、`inspect` | 连续三帧可计入物品清单，计数不提供接近许可。检查卡只产生一次匹配帧的定帧建议 |
| 默认接近开关、已在保持距离、缺少标定 | `default`、`standoff`、`no_depth` | 分别等待、保持距离、拒绝使用缺失的深度 |
| 换卡、同号重复卡 | `wrong_tag`、`two_tags` | 锁定后目标缺失或不唯一时停止 |
| 障碍、未知、误差跨阈值 | `obstacle`、`obstacle_busy`、`unknown`、`corridor_uncertain` | 任务停止，拒绝继续接近 |
| 时间倒退、过期 | `frame_clock`、`clearance_clock`、`stale` | 漏检或确认阶段也保留已见时钟，倒退后停止 |
| 重复和冲突 | `repeated_frame`、`conflicting_frame`、`frozen_clearance` | 重复曝光不增加票数。同一曝光时间下的冲突内容停止本轮。冻结通路读数后须重新累计 |
| 回执不合时序 | `old_ack`、`same_ack` | 首次执行回执须晚于请求，结束回执须晚于最后一次执行反馈 |

需要机器可读的完整记录时，加 `--json`。每条记录只含观察量与判断，不含执行参数。也可给 `--seed` 指定非负整数，改变位置、对比度和标记尺寸。返回 0 表示结果与场景预期相符，出现差异时返回 1。

~~~bash
python -B vision/flow_replay.py --case corridor_uncertain --seed 11 --json
python -B vision/test_flow_guard.py
python -B vision/test_flow_replay.py
python -B edge/decision_replay.py
python -B edge/test_tasks.py
~~~

## 观测与权限如何分开

1. 画面是 640 × 360 灰度几何图。连通域生成匿名候选框，高矩形仅代替人物候选。实际运行 `Session` 的图像质量检查、三帧物品计数与位置关联。单个人物候选须至少 0.70，框须有限、方向正确且位于画面内。即使第二框只有 0.62，也可能是原跟踪对象。先检查所有已返回的人物框是否唯一，再看主框置信度。若检测器根本没返回第二框，或遮挡时合并成一个框，仍可能无法发现换人。需要新选择时重新建立会话，`person:1` 不表明真实身份。
2. 带卡物品通过 `read_tag` 从合成像素识别，使用假设的焦距 640 px、黑边 80 mm、误差 25 mm。标记深度与通道测距分开。演练把通道读数及误差作为独立输入，仅当整个误差区间高于 0.70 m 才视作模拟通畅，整个区间低于该值视作阻挡，跨界或缺失视作未知。例如 0.71 ± 0.04 m 只能判未知。**0.70 m 是此练习的数字，不是实际停止距离。** 单个测距点无法证明全宽通道无障碍。两个同号卡中若有一个被遮住，也不能用剩余卡证明身份。
3. 场景名称和预期结果只用于合成输入和事后比对。任务层读取时间、目标、模拟反馈和通道判断。它看不到身份真值或未来的障碍。普通 `TaskController` 默认不允许提议行走，`station.process` 仍强制关闭移动许可。只有专门的离线案例显式开启提议，用于检查下游拒绝。站点直接调用和文件读取使用相同的遥测白名单，旧目标、视觉置信度和许可不能从遥测字典混入。
4. 目标确认后，距离历史只累计不同曝光和新通道判断。对同一曝光，横向位置、置信度或用于接近的距离信息冲突时停止。图像内容即使完全相同，若采集系统错误地重新打上不同有效时间，本演练无法单凭相同像素断定重放。真实曝光时间、驱动序号和丢帧仍需由采集链独立核对。

## 同输入对照

以 `5515f5b` 为旧逻辑，使用同一演练脚本。旧版在导入时需要可选检测库。此次只为旧版未调用的神经检测入口提供导入占位，未替换视觉关联、OpenCV、任务、静态检查器或接收端。新版按需导入可选网络库。在 Linux x86-64、Python 3.12.3、NumPy 2.4.1、OpenCV 4.11.0 下，默认 25 个案例旧版符合 17 个，新版符合 25 个。

先用种子 11–14 调试，再固定程序与参数，最后用 55231–55262 的 32 组输入逐组配对。每组 25 类 × 13 拍，其中 7 拍断流。两版画面、外部反馈和通路读数的输入散列一致。合计 10,176 帧及 224 次断流，按场景计 800 条。以下结果只说明这些固定逻辑在所列几何扰动下的表现。32 组共用同一套事件顺序，不能当作 800 个独立真实环境。

| 观察项 | 旧版 | 新版 |
| --- | ---: | ---: |
| 与场景预期相符 | 544 / 800 | 800 / 800 |
| 两个歧义场景从首次多人同框起，接收端仍给构图建议的拍数 | 304 | 0 |
| 正常单框场景的接收端构图建议拍数 | 184 | 184 |
| 通过静态检查的定帧建议 | 32 | 32 |
| 任务层接近提议 | 256 | 160 |
| 接收端获准移动 | 0 | 0 |

32 组中的差异集中在 `crossing`、`ambiguous_start`、`frame_clock`、`clearance_clock`、`conflicting_frame`、`frozen_clearance`、`old_ack`、`same_ack`。原有 28 组决策回放、31 项任务检查及两工位模拟巡检也已复核。没有开展实机测试。

在仓库根目录可用以下 Bash 命令重算新版各项计数。每次只运行一条场景流，汇总结果不含图像。

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python -B - <<'PY'
from collections import Counter
from vision.flow_replay import replay

counts = Counter()
for seed in range(55231, 55263):
    report = replay(seed=seed)
    assert not report["hardware_output"] and not report["authorizes_motion"]
    counts["passed"] += report["passed"]
    counts["total"] += report["total"]
    for case in report["results"]:
        for i, row in enumerate(case["trace"]):
            if row["task"] is None:
                counts["dropped"] += 1
                continue
            counts["frames"] += 1
            name = case["name"]
            head = row["receiver"] == "head_yaw"
            if name == "framing":
                counts["framing"] += head
            if name == "ambiguous_start" or (name == "crossing" and i >= 4):
                counts["ambiguous"] += head
            counts["capture"] += row["receiver"] == "capture"
            if row["task"] == "forward4":
                counts["proposal"] += 1
                assert row["guard"] == row["receiver"] == "stop"
print(dict(counts))
PY
~~~

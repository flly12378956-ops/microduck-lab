# 目标换了、通路不明、急停出现，任务会怎样处理

[决策回放](../edge/decision_replay.py) · [任务判断](../edge/task_control.py) · [静态检查器](../edge/safety_guard.py) · [边界测试](../edge/test_decision_replay.py) · [双工位巡检](../vision/README.md)

有一条合成记录，任务已连续看见 7 号标记，在准备提出接近建议的同一拍收到急停。旧版仍提出一次 `forward4`，独立静态检查器将其拒绝。更新后，任务层直接返回 `stop`，并保留 `estop` 原因。即使这时还丢失目标、画面过期、通路有障碍，后面三拍输入全部恢复也不会自动重启。

**所有输入均为合成观测。** 回放没有图像、网络、摄像头、权重、舵机或运动后端。`forward4` 只表示模拟的四步建议。两版的静态检查器都拒绝所有这类建议。这里没有实测制动、跟人或避障能力。

## 离线试一次

仓库根目录，Python 3.10 以上，仅需标准库。

~~~bash
python -B edge/decision_replay.py
python -B edge/decision_replay.py --json
python -B -m unittest edge.test_decision_replay -v
python -B edge/test_tasks.py
~~~

先看 `default` 与 `synthetic_ticket`。默认配置只等待。后者为验证拦截而在进程内显式构造模拟请求。每行依次显示匹配情况、案例、相对时刻（ms）、任务建议、原因，箭头后是独立静态检查结果。程序返回 0 表示回放符合预期，返回 1 表示存在差异。两者都没有运动许可。

`--json` 输出每组的 `expected`、指定时刻的 `event` 和逐拍 `trace`，并把 `hardware_output`、`authorizes_motion` 固定为 `false`。测试从同一合成时钟的 1 s 处开始，相邻观测相隔 50 ms。每组独立，静态检查器的输出不会产生下一拍的输入。模拟步态回执和障碍状态由测试明确给定。

## 与 16a0128 对照

在 Linux x86-64 / WSL、Python 3.12.3 下，使用同一个回放脚本、同一组观测和相同的检查规则。旧版匹配 12/28 组，新版匹配 28/28 组。模拟四步建议从 15 次减到 7 次。保留的 7 次都在第 200 ms，包含一次正常建议和六次需要先有票号才能检查后续异常的情形。这里统计的是刻意构造的回归结果，不能换算为真实场景的成功率。

| 案例 | 关键输入 | 旧版 | 新版 |
|---|---|---|---|
| estop、fault | 准备提议时出现急停或故障 | 提议四步 | 停止并记录对应标志 |
| mixed、obstacle_estop | 急停叠加过期画面或通路阻挡 | 停止，记录画面或通路原因 | 停止，优先记录急停 |
| old_head、old_gait、clear_clock | 头部或步态反馈过期，或通路时间倒退 | 提议四步 | 停止 |
| not_yet_clear | 前两帧未获准且通路未知，刚恢复一帧 | 提议四步 | 等待三帧重新确认 |
| borderline | 三次距离中有一次下界仅 0.585 m | 提议四步 | 等待重新确认 |
| waiting_close | 等回执时的距离下界降至 0.465 m | 继续等回执 | 停止 |
| false_ack | 布尔值 `true` 冒充整数票号 1 | 当作执行中 | 停止，票号不符 |
| uncertain_progress | 距离缩短 30 mm，两次误差各 25 mm | 再提议一段 | 停止，无法确认进展 |
| jump、reselect、weak_person、poor_image | 同编号位置跳变、要求重选、低置信度或图像质量不合格 | 仍给构图建议 | 停止 |

旧版已经会处理的反例也保留了。已确认的目标丢失或换号、图像过期、测距缺失、测距误差过大、通路未知、模拟摆腿时出现障碍、执行中撤回许可，都要停止。`hold` 表示等待，`stop` 表示本轮任务停止，均不能证明机器人实际停住。

### 人物构图的误识边界

`frame_person` 只允许原地构图。它使用 [视觉候选筛选](../vision/observe.py)的 0.70 置信度下限。横向位置 `x` 从 −1 到 1，若相邻位置相差至少 0.40，即图像宽度的 20%，任务停止。若调用方提供 `needs_reselect` 或 `quality_ok`，也会检查其是否与有效目标矛盾。[视觉入口](../vision/station.py)通常只转交选中的目标，选不到时由缺失目标规则处理。

编号是跟踪标签。即便编号不变、横向位置从 0.20 平滑移至 0.38，也可能已换了人。在这个合成反例中，任务仍会给出头部构图建议。它无法区分两段相同的可见输入，也不会以此提出腿部跟随。未进行人脸识别、行人重识别或真实多人交叉试验。

### 接近标记的判据

- 模拟接近需明确提供未触发的 `estop` 和 `fault`，以及同一单调时钟上的 IMU、头部、步态、图像和通路时间。年龄上限依次为 120、150、150、250、250 ms。时间不能倒退。通路未知、过期或受阻都不会被解释为可通行。通路是外部输入，本工具不从单目画面推断障碍，也不规划绕行。
- 目标确认后，只累计获得模拟许可、通路明确且不同的三张新图像。撤回许可会清空距离历史。三次距离与对应通路判断都必须仍在时限内，距离极差不超过 45 mm，每次标注误差大于 0 且不超过 35 mm，数值计算中能区分上下界，三段误差区间要有公共交集。三次距离下界都大于 0.60 m 才可能提议。例中距离为 0.610、0.649、0.645 m，误差均为 0.025 m，第一帧下界为 0.585 m，不能只看最后一帧。
- 等回执、执行和确认结束期间都检查 0.48 m 的下界。执行与结束回执只认匹配的整数票号。等待开始回执且仍报告空闲时，需要双支撑。结束后须重新观察。前后两组各取覆盖三次读数及其误差的区间，只有全部可能的接近量都落在 15–200 mm 内，才会继续评估下一段。一次暂时缩短不能替之后的观测作证。
- 这些数值是离线任务假设。没有标定实际焦距、曝光延迟、通路传感器、机器人外廓或停止距离。旧原因名 `one_calibrated_burst` 的保留仅用于兼容历史报告。

## 复算差异

需要含有基线提交的 Git 工作副本。下面的 Bash 命令将旧版 Python 文件放在新的实验目录，同一回放脚本分别调用两版，不切换工作区。旧版预期返回 1，脚本会核对这个返回值。

~~~bash
(
  set -eu
  mkdir -p runs
  out=$(mktemp -d runs/edge_replay_XXXXXXXX)
  git show 16a0128:edge/task_control.py > "$out/task_control.py"
  git show 16a0128:edge/safety_guard.py > "$out/safety_guard.py"
  cp edge/decision_replay.py "$out/decision_replay.py"
  code=0
  python -B "$out/decision_replay.py" --json > "$out/before.json" || code=$?
  test "$code" = 1
  python -B edge/decision_replay.py --json > "$out/after.json"
  echo "$out"
  python -B - "$out" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
for name in ("before", "after"):
    report = json.loads((folder / (name + ".json")).read_text(encoding="utf8"))
    assert not report["hardware_output"] and not report["authorizes_motion"]
    rows = [r for c in report["results"] for r in c["trace"]]
    requests = [r for r in rows if r["action"] == "forward4"]
    assert all(r["guard"] == "stop" for r in requests)
    print(name, report["passed"], "/", report["total"], "forward4", len(requests))
    print("DIFF", [c["name"] for c in report["results"] if not c["passed"]])
PY
)
~~~

另用原指令演练和历史轨迹做兼容性复核。`edge/test_tasks.py` 同时检查新回放，并保留原来的 31 项统计。旧版和新版的 31 项与历史轨迹 JSON、[指令演练](intent_lab.md)重新生成的网页分别逐字节一致。三段旧四步记录拼接后在 34.1 s 报告 0.6035 m。这里只复用平地轨迹位移和理想投影，未连续积分三段足地接触。

在装有[实验依赖](../requirements-lab.txt)的 Linux 环境可补查下列已有测试。它们使用模拟输入、合成标记或本机监测进程，未开启摄像头或真实运动。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
python -B -m unittest discover -s tests -p test_intent_lab.py
python -B -m unittest discover -s tests -p test_shadow_clock.py
python -B edge/test_recorder.py
python -B edge/test_safety.py
python -B vision/test_marker.py
mkdir -p runs
out=$(mktemp -d runs/edge_checks_XXXXXXXX)
python -B jetson/rehearse.py --out "$out/route"
python -B jetson/test_live_path.py --out "$out/watch.json"
~~~

# 从一个轴的往返看懂自动停机

适用于 S05–S06。打印件和舵机都不用接电。电脑只运行一段固定的无量纲数学模型，不使用关节表、机器人端口、网络、真实扭矩或步态标定。

## S05　跑一次

在含有 `README.md` 和 `tools` 的项目目录打开终端。使用项目已有的 Python 3.10+。只需标准库。如果 Linux 只有 `python3`，把下方两条命令中的 `python` 替换成 `python3`。

```bash
python tools/axis_rehearsal.py --out runs/axis01
python -m unittest discover -s tests -p test_axis_rehearsal.py -v
```

程序没有询问端口或舵机 ID。新目录下应看到 `index.html`、`report.json`、`trace.csv`，终端六行里每一行都有独立单词 MATCH。末行有 `authorizes_motion=false`。单元测试应显示 `Ran 5 tests` 和 `OK`。先读运行结果再执行下一行，不能用测试的退出码替代第一行退出码。退出码 0 为六组判断符合预期，1 为至少一组判断异常，2 为参数或目录异常。遇到已有文件夹的提示，换 `runs/axis02`，不要覆盖。

双击打开 `index.html`，点击顶部“正常往返”。横轴为模型秒，纵轴是无量纲数值，不代表角度或舵机计数。绿线是模型反馈，蓝色虚线是模型内部的计划位置。开始时读数为 0.20，先观察到 0.30 秒，在 2.30 秒到 0.32，停留 0.40 秒，再平滑返回起点。4.70 秒是最后一个目标帧，4.80 秒结束观察，状态变成 COMPLETE。曲线按案例单独缩放，不能靠图片斜率比较两个案例的速度。

## S06　检查何时必须停下

| 案例 | 第一次作出判断的帧 | 模型秒 | 预期原因 |
|---|---:|---:|---|
| roundtrip | 240 | 4.80 | RETURNED |
| over_limit | 0 | 0.00 | OUT_OF_RANGE |
| reversed | 27 | 0.54 | WRONG_DIRECTION |
| dropout | 60 | 1.20 | NO_FEEDBACK |
| frozen | 50 | 1.00 | NOT_TRACKING |
| pause | 130 | 2.60 | PAUSED |

1. 打开 `trace.csv`，筛 `scenario` 为 `dropout`，找到 `frame=59`。此帧有虚拟目标。
2. 到第 60 帧，`measured_u` 和 `virtual_target_u` 都应为空，`state` 为 STOP_LATCHED。第 61 帧有新反馈，`event` 为 FEEDBACK_RESTORED，目标仍为空。该案例以后所有帧都不应有目标。
3. 改筛 `pause`。第 130 帧停下，第 140 帧虽有 RESUME_ATTEMPT，目标仍为空。前次故障的原因应保留。不能通过自动恢复或重试解除锁存。
4. 筛 `over_limit`，应从第 0 帧起就没有目标。筛 `reversed`，看读数与计划朝相反方向分离。筛 `frozen`，读数看似持续正常，但始终不变，跟踪误差触发停机。
5. 打开 `report.json`。核 `source=synthetic`、`all_matched=true`、`authorizes_motion=false`、`row_count=1566`，以及六个案例的 `targets_from_decision=0`。任何一项不符，保存完整输出和失败行，停止进入下一阶段。

五个故障案例都必须停在 STOP_LATCHED，只有正常案例期望 COMPLETE。模型没有新目标时会冻结。真实舵机可能继续追旧目标、发热、失电坠落或滑行。演练通过不能证明真实关节能停下，更不能把示例数字换算成硬件命令。

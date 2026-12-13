# 影子运行、黑匣子与复盘

影子运行读取或生成输入，模拟决策，保存完整记录。它没有向机器人输出控制量的通道。默认演练使用十路人工波形，不能把其中的角度或时序当成真实步态。

## 第一个故障

```bash
python -m microduck_lab demo --scenario tracking --out runs/tracking01
python -m microduck_lab replay runs/tracking01
```

打开 `runs/tracking01/report.html`。第 300 帧开始，L3 的模拟读数偏离目标 7°，连续三帧超出 5° 后，在第 302 帧锁定。数值随后恢复，状态仍保持锁定。

| 文件 | 用途 |
|---|---|
| `frames.jsonl` | 原始输入，每行一帧 |
| `decisions.jsonl` | 状态、首个触发原因、最大误差轴与样本年龄 |
| `incident.jsonl` | 第一次锁定前后各至多 200 条输入与决定 |
| `report.html` | 离线报告，无网络依赖 |
| `manifest.json` | 来源、版本、判据、结果、四个文件的摘要 |

回放会重算判断、检查合成场景以及文件字节，不执行日志中的代码。它能发现记录损坏，无法证明外部输入由哪台设备产生，也无法阻止同时重写全部文件的行为。

## 逐项制造故障

每次更换 `--out`。默认速率 100 Hz，记录编号从 0 开始。

| `--scenario` | 预期首次结果 | 帧 |
|---|---|---:|
| nominal | 前 20 帧预热，随后 SHADOW | 无锁定 |
| tilt | tilt | 300 |
| tracking | tracking_error | 302 |
| stale | imu_age | 300 |
| frozen | imu_frozen | 300 |
| late | period_outside_budget | 300 |
| bus_timeout | reply_timeout | 300 |
| lost_target | target_lost | 300 |
| sequence | sequence_gap | 300 |
| estop | operator_stop | 300 |

筛查参数只用于测试软件。周期大于 15 ms、IMU 年龄超过 20 ms、无应答或应答大于 12 ms、意图超过 150 ms、倾角绝对值达到 12° 都会锁定。未来时间、旧序号、冻结或目标丢失同样会触发。停止输出仅为日志记录，不能代替电源急停、限位或驱动保护。

## 从外部数据练习导入

先用刚生成的文件测试接口。

```bash
python -m microduck_lab inspect runs/tracking01/frames.jsonl --out runs/import01
python -m microduck_lab replay runs/import01
```

新目录标记为 `external_unverified`。需要完整的控制循环记录，**不能把 S6 静置记录伪装成完整控制帧**。未测得的总线反馈或姿态不能补成零。

| 字段 | 类型与约定 |
|---|---|
| seq | 非负整数，正常情况逐帧加 1 |
| clock_us / imu_us / intent_us | 同一单调时钟上的非负整数，单位微秒 |
| reply_us | 非负整数表示一次应答耗时，无应答写 null |
| tilt_deg | 有限实数，单位度 |
| target_deg / observed_deg | 十个角度值，L0…L4 然后 R0…R4 |
| target_visible / stop_requested | JSON 布尔值 |

输入采用 UTF-8 JSONL，每行需以换行符结束。最多 60,000 行、每行 4,096 字节、总量 48 MiB。异常字段、重复键、非有限数、截断文件都会被拒绝。

## 单独测时序

```bash
python timing/experiment.py --out runs/scheduler01
python timing/measure_wakeup.py --slots 3000
```

第一条模拟 400 次调度试验，包含丢包、乱序、心跳停顿和确认延迟。第二条在执行命令的那台电脑上测真实定时唤醒，不访问传感器或舵机。不要将笔记本的数值填写成 Jetson 结果。`timing/jetson_queue.py` 是单独的严格时序原型，不参与主演练的 15 ms 判据。

带图片的黑匣子由 `vision/blackbox.py` 与 `edge/motion_recorder.py` 组成。用 `python vision/test_blackbox.py` 检查模拟跌倒、重复时间戳、过期输入与匹配图像。不要公开任何采集到的人物画面。

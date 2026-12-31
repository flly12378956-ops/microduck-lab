# M19 提前两步收回

[回到 M18 的结果](stride-recovery.md) · [分支选择](../sim/stride_opening.py) · [时间边界测试](../tests/test_stride_opening.py) · [漏拍回放](release-replay.md) · [提前备妥试验](producer-queue.md)

**M19 只对已经发出报警的动作提前收步。** 12 步参考、陀螺仪判定和校准库沿用 M18。没有使用地面类别、真实接触力、模拟姿态或未来观测选动作。结果只覆盖固定上半身的离线模型。

## 为什么需要再早一点

在已经用于开发的宽扰动组中，组内第 214–216 条输入都在 3,390 ms 报警。旧两步收回首个不同整格目标在 4,355 ms 才送达。此时合并短接触的足底扭转早已超限。平地一条在 4,094 ms 首次越界，后续补救无法擦除这个记录。

| 决定时刻，含两端 | 动作 | 最早改变目标 |
|---|---|---|
| 至 2,500 ms | 沿用 M18 的保持分支 | 取决于触发时刻 |
| 2,510–3,740 ms | 两步收回，增加 5 拍短修正 | 3,760 ms |
| 3,750–4,330 ms | 原两步收回 | 4,350 ms |
| 4,340 ms 及以后 | 保留原有切换和过晚判据 | 见对应分支 |

在模拟轴下标 2 上增加的整格数为 1、2、3、2、1。目标每 10 ms 更新一次，第一拍至少晚于报警 20 ms。轴下标不代表实机 ID。对上述三条输入，200 Hz 陀螺证据来自 3,380 ms，首个不同整格目标提前到 3,763 ms 生效，比旧方案早 592 ms。

## 配对检查

每行表示完整仿真次数。短收包含两步、三步或其他较短分支。保持表示未迈步。不能把后两类加到完整次数里。

| 输入 | 方案 | 完整 12 步 | 短收 | 保持 | 失败 |
|---|---|---:|---:|---:|---:|
| 常规 486 | M18 与 M19 各自 | 391 | 92 | 3 | 0 |
| 宽扰动 270 | M18 | 3 | 51 | 213 | 3 |
| 宽扰动 270 | M19 | 3 | 54 | 213 | 0 |

标称力矩下，756 条中的 732 条逐行相同。24 条改动均为早期报警，21 条仍为短收，3 条由失败变为两步收回。改动组按原三种接触口径取最大值，扭转由 0.532118° 降至 0.471702°，最大滑移从 0.86868 增至 0.89784 mm。两版饱和子步均为零。报警后最多仍有两次落脚，组内最大平面位移 39.09 mm，其余分支仍可更远。不能据此确定真机停车距离。

## 复算

使用 [M18 说明](stride-recovery.md) 的 Bash 环境与校准命令生成 `$r/basic` 和 `$r/broad`。保留同目录下 M18 的 `new`。以下每条命令在仓库根目录、同一个终端运行，输出目录需空缺。CPU 仿真不需要机器人。

~~~bash
args=(--policy m19 --bank "$r/basic/bank.npz" --augment "$r/broad")
python -B -m tools.stream_trial "${args[@]}" --workers 3 --suite fresh wild --out "$r/new19"
python -B -m tools.stream_review "$r/new19" --pair "$r/new" --out "$r/new19/paired.json"
python -B -m tools.stream_trial "${args[@]}" --workers 3 --mixed-drive --suite frames timing bench blind past --out "$r/mixed19"
python -B -m tools.stream_review "$r/mixed19" --pair "$r/mixed" --out "$r/mixed19/paired.json"
python -B -m tools.stream_trial "${args[@]}" --workers 3 --mixed-drive --suite fresh wild --out "$r/both19"
python -B -m tools.stream_review "$r/both19" --out "$r/both19/report.json"
~~~

标称 `new19/rows.jsonl` 首次复算的 SHA-256 为 `07b0a15a8ef3e28b40e546f334328ca2fa9ba82b7730a7c2afeed712989b8ba3`。跨环境时先比对库版本和源文件清单，再逐行检查数值与判据。

# 固定表 J4 的右膝收尾调整

[J3](stride-effort-combo.md) 在 `rails` 的双 0.90 开发条件下通过全部 12 条，但 [相同驱动系数的机架回放](effort-pair.md) 有两条在 9734 ms 饱和。J4 对同一条十二步表的右膝做两次短调整，保留前 972 拍和其他九个模拟轴。仍按 100 Hz 拍号发出固定模拟目标，不能根据地面或模拟反馈选表，不含设备访问、实机授权、闭环触发或提前收步分支。

以零基索引和模拟命令格计，J4 在 J3 右膝轴 8 的 `[972:977]` 各加两格，在 `[1093:1098]` 依次减 2、3、3、3、2 格。第一处降低原机架峰值，复查发现后段还有 11.01 秒附近的高需求，第二处用于分散该阶段的需求。完整命令表 SHA-256 为 `2519ea788330b8678df008896262a2304e77b95214f6384573f523ba58429214`。没有改动控制器增益、驱动包络、接触判据或速度与加速度限制。

## 复算和判读

从仓库根目录使用已有仿真环境。输出目录由脚本新建，不覆盖旧数据。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_*effort*.py'
mkdir -p runs
out=$(mktemp -d runs/effort-knee.XXXXXX) || exit 1
for profile in j3 j4
do
    python -m tools.effort_scan --profile "$profile" > "$out/$profile-development.jsonl"
    python -m tools.effort_scan --profile "$profile" --group capacity > "$out/$profile-capacity.jsonl"
    python -m tools.effort_scan --profile "$profile" --group frames > "$out/$profile-frames.jsonl"
    python -m tools.effort_pair --profile "$profile" --group rails > "$out/$profile-pair-rails.jsonl"
    python -m tools.effort_pair --profile "$profile" --group frames > "$out/$profile-pair-frames.jsonl"
done
python - "$out" <<'PY'
from collections import Counter
from pathlib import Path
import json
import sys

def read(profile, group):
    path = Path(sys.argv[1], profile + "-" + group + ".jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert not any(r["authorizes_motion"] or r["hardware_output"] for r in rows)
    return rows

for group, n in (("development", 288), ("capacity", 72), ("frames", 12)):
    paired = []
    for name in ("j3", "j4"):
        rows = read(name, group)
        batch = {r["job_id"]: r["twelve_complete"] for r in rows}
        assert len(rows) == len(batch) == n
        paired.append(batch)
        print(group, name, sum(batch.values()), Counter(s for r in rows for s in r["reasons"]))
    a, b = paired
    assert a.keys() == b.keys()
    print(group, Counter((a[k], b[k]) for k in a))

for group in ("pair-rails", "pair-frames"):
    paired = []
    for name in ("j3", "j4"):
        rows = read(name, group)
        assert len(rows) == len({r["nominal_job_id"] for r in rows}) == 12
        print(group, name, max(r["bounds"]["unclipped"]["required_scale"] for r in rows))
        batch = {v["job_id"]: v["twelve_complete"] for r in rows for v in r["runs"] if v["role"] == "grid"}
        assert len(batch) == 96
        paired.append(batch)
        for x in (0.890, 0.895, 0.898, 0.899, 0.900, 0.901, 0.905, 0.910):
            tests = [v for r in rows for v in r["runs"] if v["role"] == "grid" and v["scale"] == x]
            assert len(tests) == 12
            print(x, sum(v["twelve_complete"] for v in tests), sum(v["saturated_substeps"] for v in tests))
    a, b = paired
    assert a.keys() == b.keys()
    print(group, Counter((a[k], b[k]) for k in a))
PY
```

退出码 0 只代表程序完成，所有对照均使用相同的动作验收。配对计数中的 `(True, False)` 表示 J3 原来通过、J4 失败的记录。各组复用部分背景和轨迹，不能合并估计实机成功率。

## 结果与保留的反例

| 组别 | J3 通过数 | J4 通过数 | J3 饱和子步 | J4 饱和子步 |
| --- | ---: | ---: | ---: | ---: |
| 原供电开发组 | 268/288 | 268/288 | 112 | 84 |
| 六档全程降额 | 62/72 | 62/72 | 56 | 42 |
| 原机架组 | 12/12 | 12/12 | 0 | 0 |
| 双 0.90 的机架组 | 10/12 | 12/12 | 2 | 0 |

前三组的通过和失败记录一一对应。全程力矩系数 0.80 时，J4 仍只通过原 `rails` 第 37、38 行，其余 10 条出现饱和。原供电开发组的第 7 档仍有 20 条失败。两组有共同输入，计数不能直接相加。

两组各 12 条输入、每条 8 档共同系数，共 192 对回放。按相同输入逐条比较，J4 新增 17 条通过，J3 原来通过的记录全部保留。下表只记每组完成十二步的条数，保留未能恢复的档位。

| 共同系数 | rails J3 | rails J4 | frames J3 | frames J4 |
| ---: | ---: | ---: | ---: | ---: |
| 0.890 | 0 | 2 | 0 | 2 |
| 0.895 | 3 | 3 | 2 | 3 |
| 0.898 | 6 | 8 | 3 | 6 |
| 0.899 | 12 | 12 | 9 | 12 |
| 0.900 | 12 | 12 | 10 | 12 |
| 0.901 | 12 | 12 | 10 | 12 |
| 0.905 | 12 | 12 | 12 | 12 |
| 0.910 | 12 | 12 | 12 | 12 |

未限幅名义轨迹给出的最紧共同系数在 `rails` 上由 0.898979600 降到 0.898334095，在 `frames` 上由 0.902550121 降到 0.898831925。J4 在双 0.90 的 `rails` 上最小余量约 0.004309 N·m，出现在第 75 行的 5828 ms。单独对各条轨迹做临界点上下两侧重积分，24 条下侧都发生饱和，24 条上侧都未饱和。

双 0.90 时，J4 在 `rails` 上的峰值需求为 1.160674 N·m，最差扭转 0.481880°，最大滑移 1.703731 mm，最短步长 21.305418 mm，最大步间隔 681 ms。`frames` 的峰值需求为 1.161960 N·m，最差扭转 0.480993°，最大滑移 1.730899 mm，最短步长 21.280280 mm，最大步间隔 680 ms。驱动系数是离线假设，不能据此确定真实供电或力矩余量。

另对已用于调参的 272 条历史输入做配对复核，这部分与上面的命令行公开组分开统计。保留原输入的驱动条件时，J3 和 J4 都通过相同的 271 条。唯一扭转超限在 5899 ms 达 0.542782°，发生在 J4 首次改动之前。把这 272 条输入统一换成双 0.90 后，J3 通过 243 条，J4 保留了这些通过记录并另外完成 6 条。J4 的剩余失败包括 22 条饱和和 1 条扭转超限，累计饱和子步由 50 降到 35。这些历史数据已用于开发，不能充当独立验证。

# 给四条末段反例更换陀螺噪声

[中段左脚调整后的右脚补偿](stride-follow.md)在独立生成的 16 个新背景中没有被触发。为了直接观察这个选择器，这里回到决定过动作设计的四条输入，只更换模拟陀螺噪声。**32 条新噪声输入中追加 20 次右脚动作，完整通过从小幅修正的 14 条增至 28 条。相对小幅修正没有新增整段失败，原有的 4 条右脚短步仍未消除。**

这四条母本是定向开发检查，不能当作新的独立物理背景。三条 `turn20` 输入来自同一背景，第 52、53 行共享新噪声序列但地面不同。每条各重新抽样四次，两档共同使用 12 个新的噪声种子。另有 8 条保留母本噪声的重复条件，单列留档，不并入 32 条新噪声结果。

## 控制条件

保留母本的实际首包时刻，后续目标等间隔放行。每个新种子重新生成静置校准和整段观测噪声，保持该母本的噪声强度、相关参数、偏置、漂移、地面、躯干和质量参数。匹配额定和全程九成扭矩两种条件，使用同一个因果陀螺控制器。

每条输入仍要执行 6,116 个目标，累计 61.16 s。由右脚开始交替完成 84 步，逐步前进至少 20 mm，间隔至多 700 ms，三个口径的扭转至多 0.50°，两个口径的滑移至多 2 mm，目标和差分合法，全程无饱和、无仿真警告，最后 1 s 通过原静止检查。没有接入设备或发送动作。

## 完整通过数

| 母本 | 新噪声输入 | 首包 D1 | 小幅修正 | 条件补偿 | 实际追加 | 相对小幅修正恢复 |
| --- | --- | --- | --- | --- | --- | --- |
| turn20 第 50 行 | 8 | 8 | 4 | 8 | 8 | 4 |
| turn20 第 52 行 | 8 | 8 | 2 | 4 | 4 | 2 |
| turn20 第 53 行 | 8 | 8 | 0 | 8 | 8 | 8 |
| clock18 第 74 行 | 8 | 0 | 8 | 8 | 0 | 0 |
| 合计 | 32 | 24 | 14 | 28 | 20 | 14 |

所有保留的失败都来自 `turn20` 第 52 行。第 2、3 份新噪声在两档下的中段左步预测分别为 19.42561、19.46831 mm，低于现有选择条件的 19.50 mm。控制器保留原末段，右脚第 83 步仍只有 19.93735 mm，于 57.566 s 判短步。首包 D1 在这些输入上通过。这里没有根据结果重选边界。

## 离线复算

在仓库根目录使用[上一步实验](stride-follow.md)的 Linux 或 WSL 环境。先设置 `MICRODUCK_D1_FIT` 和 `MICRODUCK_RESPONSE_FIT` 指向本地重建的两份拟合文件。下列代码实际运行四个母本和两个驱动上限的全部 40 条输入。运行目录保留完整原始对照、决策、目标摘要及失败明细。最后输出的每组四个数依次为首包 D1、小幅修正、条件补偿的通过数和实际追加动作数。

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p runs
n=$(mktemp -d runs/noise84.XXXXXXXX)
printf '%s\n' "$n"
nice -n 12 python - "$n" <<'PY'
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import multiprocessing as mp
import os
import sys
from tools import distance_follow as f

seed = 674912128
sources = (
    ("turn20", 50, 0), ("turn20", 52, 1),
    ("turn20", 53, 1), ("clock18", 74, 2),
)
work = []
for family, parent, key in sources:
    prior = f.jobs(family)[parent - 1]
    first = f.base.delays(prior)[0]
    for trial in range(5):
        case = dict(prior.run.case, delay_ms=first)
        if trial:
            case["seed"] = seed + 10 * key + trial
        for scale in (1.0, 0.9):
            i = len(work) + 1
            info = dict(row=i, family=family, parent=parent,
                        seed=case["seed"], trial=trial, scale=scale)
            run = f.t.cases.Run("weak-near", i, case, f.t.cases.DriveMargin(scale))
            job = replace(prior, family="weak-near", run=run, jitter=0,
                          condition="redraw")
            work.append((info, job))

model = f.t.training.load(Path(os.environ["MICRODUCK_D1_FIT"]), profile=f.base.D1)
weights = f.gyro.estimates(os.environ["MICRODUCK_RESPONSE_FIT"])
f.t.d.engine.build()

def evaluate(sample):
    info, job = sample
    result = f.compare((job, None), model, weights, True)
    return dict(info=info, result=result)

target = Path(sys.argv[1]) / "runs"
header = f.manifest("demo", 3, False, True)
header.update(protocol="offline-gyro-redraw-v1", independent=False,
              family="weak-near", expected=len(work), seed=seed,
              input_sha=f.selector.input_id([item[1] for item in work]))
with (
    f.t.protocol.Log(target, header) as log,
    ProcessPoolExecutor(3, mp_context=mp.get_context("fork")) as pool,
):
    for row in pool.map(evaluate, work):
        log.append(row)

head, rows = f.t.stride_review.read_log(target)
assert head == header
counts = {i: [0, 0, 0, 0] for _, i, _ in sources}
for (info, job), row in zip(work, rows, strict=True):
    assert row["info"] == info
    current = f.check(row["result"], job, weights, False, True)
    if info["trial"] == 0:
        continue
    old = row["result"]["previous"]
    clock = old["original"]["arms"]["anchored"]
    small = old["changed"] or old["original"]["arms"]["response"]
    stats = counts[info["parent"]]
    for j, arm in enumerate((clock, small, current)):
        stats[j] += int(not arm["metrics"]["errors"])
    stats[3] += int(row["result"]["changed"] is not None)
    if current["metrics"]["errors"]:
        print(info["row"], info["parent"], row["result"]["events"][1]["score"],
              current["first"], current["metrics"]["dist"][82])
print(counts)
PY
~~~

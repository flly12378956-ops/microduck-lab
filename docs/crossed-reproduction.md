# R37　如何核对和重算

[先看实验结论](crossed-results.md) · [逐例对照](crossed-cases.html) · [冻结条件](crossed-protocol.md) · [Linux 仿真环境](stride-engine.md)

这里所有指令都在源码根目录执行。全程离线，未使用 Jetson 或设备接口。无需安装外部项目或下载权重。查看结果只需要 HTML。复核使用本轮本地交付包的 `evidence/`，GitHub 只放源代码、测试和精简结果。

## 版本与输入

| 节点 | 版本与结果 |
|---|---|
| 原 P0 锚点 | `2874211`，修改前 HEAD `796feea4ac336941c9df9eda2f2212f48faf1fbd`，分支 main 无未提交差异 |
| 第一阶段 | `d67ba38a16d684305c73bb1c5295de4d1af5f267`，192 次，185.288 s，两个扩大条件均否 |
| 第二阶段配对 | `8c80cc2e3f8640d46318af50ab28ae842b2dd81e`，40 次，80.828 s，硬停，返回码 3 |
| 同一时限内的 A 诊断 | `7864e8390441ebc5afea07e2bb361c4b3c610774`，新增 72 次，第二阶段自原始开始到末条 374.111 s，含中间停顿 |
| 事后审计 | `d68f1d69008bd4379e9f304e590c5344e2304430`，只读复核，单列 K 的扭转首越提前，输出 UTF-8 表格 |

- Linux x86-64 / WSL，Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0、C 编译器，回归另用 OpenCV 4.11.0 和 manifold3d 3.5.4。池大小 3，库内单线程，按当前配对调度任务。可分配内存约 15 GiB。没有证明 GPU 上的逐子步接触判定等价，因此物理积分和最终评分保留 CPU 版本。没有训练、自动云资源或定时任务。
- 每阶段上限 288 次或 900 s，达到任一即停止。本次共 304 次新实验积分，未重试、不计复用的历史归档和单元测试夹具。未重建标定。两份 `manifest.json` 固定原模型、评分、校准和输入摘要，`progress.json` 保存初始对照次数和计时，`motion/direct.json` 保存补齐原始基线的同一阶段计时。时间字段随主机变化，不要求不同运行逐字节相同。
- 全部新积分的逐例耗时、输入编号、源与目标结果、失败原因及扭转口径见本地 `report/cases.csv`。K 的反馈列留空。合成样本和设备遥测不能混用。无到位反馈，不能把时间裕量解释为刹车距离。

| 文件或输入 | SHA-256 |
|---|---|
| P0 原始 rows | `0734661481d9196a17b8142dc0811da082efd1ca0bf0fe0b96e6e4cd4627b8d5` |
| 第一阶段输入与时钟 | `e5404d81a65eda3f63d295bcbbb9d0d981bb1ddd95cf9d7c427b1bdc37dbfeee` |
| 第一阶段 rows | `49824c7a5d312a83f02ef506808da0f657071a445768deb3c663c24699d8b941` |
| 第二阶段全部预设输入与时钟 | `a8c40d1463982fccbabe51cce4a49c08d7a90c96410d1ea8a88bcd1d70162f19` |
| 第二阶段配对 rows | `6893d6e1180518dd2857e50e8e94b933512970193e962301bf65e822bdadf969` |
| 第二阶段剩余 A 记录 | `f98f28fd9455937939a1c33ed7883da67d1434c029bff4c71b39f9099894a661` |

## 首先复核现有证据，无需跑新物理仿真

解压本地交付包后，在含 `tools` 的目录打开终端。独立复核只需 Python 3.10 以上的标准库，无第三方包。独立脚本固定了此次归档的命令、配置和时钟摘要，仅用于随包记录。

~~~bash
python -B independent.py evidence/clock
python -B independent.py evidence/motion
~~~

第一份应显示 `verified=true`，192 次，两批均无净增。第二份应识别 `hard_stop` 以及 K 第 8 行、T 第 16 行，另列 A 的 72 条。复核通过表示数据与规则一致，不能据此认定步态通过。独立脚本没有原始姿态、全部接触力和设备样本，不能独立证明每个实物物理量。

在已装项目依赖的 Linux 环境继续。不要把旧记录的路径指向实机数据。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_p0*.py'
python -B -m tools.p0_screen review evidence/screen
python -B -m timing.p0_replay
python -B -m unittest discover -s tests -p 'test_crossed*.py'
python -B -m unittest discover -s tests -p 'test_support*.py'
python -B -m tools.crossed_screen review evidence/clock
python -B -m tools.support_screen review evidence/motion
python -B -m tools.support_reference review evidence/motion
tempdir=$(mktemp -d)
python -B -m tools.crossed_report evidence --out "$tempdir/report"
cmp report/cases.csv "$tempdir/report/cases.csv"
cmp report/findings.json "$tempdir/report/findings.json"
~~~

这一套复算逐行重建输入及时间、分组、数量、分支摘要与新旧失败，只读已有记录。按时序和动作分开检查，不把未运行分支补零。旧机上的 P0 路径为 `runs/p0_clock36/screen`。旧的四组因果记录已用下面的循环复核。缺这四组时可以使用本地包中的复核摘要，不需要另花积分重做。

~~~bash
for suite in fault fresh clock-a clock-b; do
    python -B -m tools.r2_causality review "runs/lead35/$suite"
done
~~~

## 独立复现实验时的命令

以下命令会重新积分，仅作后续复现说明。本轮已执行完毕，不得在同一预算内重复。使用已核验的历史合成标定。源码库不附原始日志或标定数组。若缺库，停止物理重算，先用上面的只读核对。新建标定需要另行核算 1,998 次输入。不要把另一动作表的标定用于 K。

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
fit="${P0_FIT:-runs/robust1229/cal31}"
test -f "$fit/basic/bank.npz" && test -f "$fit/broad/bank.npz" || exit 1
mkdir -p runs
d=$(mktemp -d runs/replicate37.XXXXXXXX)
python -B -m tools.crossed_screen run --fit "$fit" --workers 3 --out "$d/clock"
python -B -m tools.crossed_screen review "$d/clock"
start=$(date +%s%N)
rc=0
python -B -m tools.support_screen run --fit "$fit" --workers 3 --out "$d/motion" || rc=$?
printf 'motion exit %s\n' "$rc"
test "$rc" -eq 3 || exit 1
python -B -m tools.support_screen review "$d/motion"
python -B -m tools.support_reference run "$d/motion" --fit "$fit" --stage-start-ns "$start"
python -B -m tools.support_reference review "$d/motion"
python -B -m tools.crossed_report "$d" --out "$d/report"
~~~

第二阶段使用原命令开始前的 UTC 纳秒，不能重新取时间。本轮用于合计的起点向前取整至整秒，`1798822848000000000`。若摘要、预算或结果与本次根本不同，应先保留原目录查错。返回码 3 仅表示候选发生退步。复核器要求两个候选都已退出，才可在剩余时间核算 A，禁止用它补跑候选。

## 软件检查与缺口

~~~bash
python -B tools/verify.py --full --timed-s6
git diff --cached --check
python -B tools/check_public.py
~~~

- 修改前 P0 33 项通过。新增时序、动作与报告测试在相应实现缺失时先失败，完成后 P0 33、crossed 11、support 10 共 54 项通过。一次未使用的测试导入被静态检查指出并修正，最终 12 个新增 Python 文件格式与静态检查通过。
- 两次 Linux 完整检查均通过 26 阶段。第一轮主测试发现 940 项、跳过 46 项。启用本机已有几何库并补入四条报告测试后，第二轮发现 944 项、907 通过、37 项按原配置跳过。其余单独的 timing 10、S6 33、决策回放 12、sim 11 通过，另有虚拟串行回环、合成视觉与约 78 秒的 S6 测试。未启用的原生对等重放与需专用标定的测试不计通过。测试不访问真实设备。
- 独立核算器额外拒绝了 12 类针对 A 补充记录的内存篡改，包括重复、时限重置、插入冻结候选、伪造分母和输入错配。不能把检查器通过写成候选通过。
- 未运行 C 的新增积分、强化学习、独立终评、84 步长程或实机试验。没有独立云任务。上身运动、真实电池质量与位置、足底表面、有效扭矩和信号时序仍未实测。

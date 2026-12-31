# 十二步的局部修正 M25

[旧版本 M23、M24](stride-posture.md) · [计算时序](stride-relay.md) · [上身、髋部螺头和相机](r2-m25-j2-clearance.md)

**M25 在九成力矩的复查组把 18 条失败减到 1 条，但在原回归中增加了两条失败。** 因此本次保留它作为开发对照。所有数据来自 R2 固定上身仿真，不能用于给真机发目标。

## 怎样修改和判断

在 M23 上只改 16 个时刻和轴的组合，每次一或两个仿真刻度。六步返回另有两个刻度的改动。穷举 1,400 个请求时刻，核对每个请求的分支、首次浮点变化和首次整数变化。控制器还是从已收到的陀螺数据识别偏离，不知道场景、地面、力矩档、未来的噪声或实际落脚。针对修改后的轨迹单独生成基础和扩展曲线，分别保留 701/702 和 1,093/1,296。没有把评测行当作标定曲线。

下面每格按 **走满十二步 / 收步 / 保持 / 失败** 排列。失败包括发生饱和、滑移超过 2 mm、扭转超过 0.5°、步长小于 20 mm、相邻落脚超过 700 ms 等。实测为零条。两个驱动档是同一输入的两次仿真，不当作独立机器。

| 直接执行的输入 | 力矩系数 | M23 | M25 |
|---|---|---|---|
| frames、timing、bench、blind、past | 各档分别 | 1397 / 271 / 156 / 0 | 1353 / 314 / 156 / 1 |
| fresh、wild | 各档分别 | 398 / 142 / 216 / 0 | 390 / 150 / 216 / 0 |
| confirm、stress | 1.00 | 387 / 147 / 222 / 0 | 377 / 157 / 222 / 0 |
| confirm、stress | 0.90 | 381 / 135 / 222 / 18 | 376 / 157 / 222 / 1 |
| load、outside、supply、rails | 原各组驱动 | 148 / 47 / 177 / 96 | 175 / 20 / 177 / 96 |

- 旧回归零基 320、321 行，躯干 Y 偏移 +1.0 mm，低摩擦脉冲。M23 原本提前收步，M25 继续走，右脚支撑在 7,199 ms 附近扭到 0.521933°。M25 的完整合格轨迹最短单步 20.24368 mm，最长间隔 674 ms，最大滑移 1.65426 mm，最大扭转 0.497130°。最高扭转已非常接近上限。
- 复查组零基 161 行，左膝模拟需求在 8,848 ms 达约 1.295336 N·m，超过当时平坦段的 1.294425 N·m。九成档相比 M23 新增 49 条走满、丢失 54 条走满。按组别和背景一起分组重抽样，完整率变化的 95% 区间约为 −5.03 到 +3.70 个百分点。两边都不能说明完整率稳定上升。
- 供电和驱动边界的 96 次失败全部有饱和。负载组只出现 3 次短收和 69 次保持，超范围组 108 次均未移动。改变姿态没有证明能承受这些载荷。
- 合成静置演练单独跑 72 条，全走满。最短步 20.5034 mm，最长间隔 669 ms，最大扭转 0.446118°，最大滑移 1.52377 mm，峰值 1.274035 N·m，零饱和。两条静置接收时序仍需复查。

另在 timing、frames、wild、stress 共 1,254 条双档输入上模拟定时接收。首包对齐下 M23 为 324 / 201 / 726 / 3，M25 为 296 / 224 / 726 / 8。七秒附近的足底扭转仍会超标。理想的共同时钟 4 ms 下 M23 为 332 / 193 / 720 / 9，M25 为 290 / 244 / 720 / 0。后者只有 290 条走满，且接收端定时能力尚未在现有板卡上确认。不同测试组有交集，不能相加。

## 离线复算

从项目根目录的 Linux 环境启动，Python 3.12、MuJoCo 3.10.0、NumPy 2.4.1。下面的命令默认跑 M25，M23 的标定和同输入复算见[旧版步骤](stride-posture.md)。每个目录必须是新目录。

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MICRODUCK_NATIVE_PARITY=1
mkdir -p runs
x=$(mktemp -d runs/trim.XXXXXXXX)
echo "$x"
python -B -m unittest discover -s tests -p 'test_stride_trim.py'
python -B -m unittest discover -s tests -p 'test_stride_trial25.py'
python -B -m sim.stride_aug --plan m25 --workers 3 --first --out "$x/basic"
python -B -m sim.stride_aug --plan m25 --workers 3 --out "$x/broad"
args=(--policy m25 --bank "$x/basic/bank.npz" --augment "$x/broad")
for grp in "confirm stress" "frames timing bench blind past" "fresh wild" "load outside supply rails"; do
  dest="$x/${grp%% *}"
  flag=(--mixed-drive)
  if [[ $grp == load* ]]; then flag=(); fi
  python -B -m tools.stream_trial "${args[@]}" --workers 4 "${flag[@]}" --suite $grp --out "$dest"
  python -B -m tools.stream_review "$dest" --out "$dest/proof.json"
done
for clock in anchored common4; do
  python -B -m tools.relay_trial run "${args[@]}" --clock "$clock" --workers 2 --mixed-drive --suite timing frames wild stress --out "$x/$clock"
  python -B -m tools.relay_trial review "$x/$clock" --out "$x/$clock/proof.json"
done
python -B -m tools.stream_field --demo "${args[@]}" --out "runs/field-${x##*/}"
~~~

原回归的 rows.jsonl 摘要为 `059215b0171a0d3da9ba3f1fe32dd29180895faa6281da86e20048800e30e276`，复查组为 `aec75ee1cd029ab866aaf1fa89441470690a1abd356925f659736422d788b04d`。上述结果在读过失败后用于开发。另保留 replica、variable 新种子作冻结后的验证。

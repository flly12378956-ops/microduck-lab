# M26 的冻结与对照方法

[M25 的失败样本](stride-trim.md) · [定时接收前提](stride-relay.md) · [复算命令](#独立复算)

**选择依据**　M25 的六步收尾在条带出现扭转和饱和。长分支在 7.2 s 附近扭转过大，约 8.85 s 左膝需求达到模拟上限。用已有失败和临界轨迹做固定动作筛查。两种共有前段的候选各跑了 1,673 个不同的物理背景、时序与返回组合。三个时刻的修改又在 7,818 ms 造成 0.555157° 扭转。单个时刻的修改在这组筛查未超限。只保留后者进入 M26。固定表筛查没有测试控制器会选择哪一条路径。

**改了什么**　相对 M25，十二步主表只改 4 个位置。仿真列 6 在零基第 699 拍增加一格，列 3 在第 884 到 886 拍各增加一格。八步收尾仅继承第一处，更短的分支不继承这四处。另将六步分支第 680 和 681 拍的列 8 恢复为 M23，改为第 658、660 拍的列 5 分别加减一格。穷举 1,400 个触发时刻，动作长度选项及浮点、整数分支首个变化时刻与 M25 相同。没有更改评分、陀螺触发门限、传感器时延或动力边界。标定曲线重新生成，基础库保留 701/702，扩展库保留 1,097/1,296。

## 已知数据的复核

九成力矩下 confirm 与 stress 的 756 条里，M23 的 18 条饱和在 M26 中变成 7 条走满、11 条收步。另有 56 条原本走满的改为收步，39 条原本收步的走满。完整次数 381 降到 371，84 个背景配对重抽样的差值 95% 区间为 −5.82 到 +3.04 个百分点。M26 在两档各走满 371，收步 163，保持 222，失败 0。每档的宽扰动 stress 都没有走满。九成档走满样本最短 20.3560 mm、最长 671 ms、最大扭转 0.4690°、最大滑移 1.6673 mm。合成静置的 72 条运动演练全走满，最短 20.4075 mm、最长 668 ms、扭转 0.44612°、滑移 1.52377 mm，未饱和。接收时序和物理测量仍未确认。

## 独立复算

预先公布的 replica、variable 两组仅用于冻结后对照。两档各 891 行，共 99 个物理背景。每个背景另配三个噪声种子和三种地面。比较方法为 M23 与 M26 各自按包到达时间执行、首包定时执行。两种时间策略分别报告，不允许逐样本挑选表现较好的一种。记录完整、收步、保持、失败、失败原因及配对转移。完整率的置信区间按背景配对重抽样。共同时钟试验只作对照。首包定时需要能按接收端计时的缓存，现有硬件未经验证。

- 输入 SHA-256 为 `7dcf918cfb36877c5e7f06030f4e3dcbcfc9854f513ab616a046b811d646ae8b`。
- M26 十二步参考为 `a9fa503dcda0d8c62f31c2df7999aeba7b53fc40e6769e748f5c171f6228f277`。
- 判定保持不变。严格检查 20 mm、700 ms、0.5°、2 mm、零饱和、交替落脚、最终静止、完整收步时限和全部已有检查项。停住、没动都不计入走满。

在项目根目录的 Linux 仿真环境执行。需要 Python 3.12、NumPy 2.4.1、MuJoCo 3.10.0 和 C 编译器。不要把目标数组交给机器人。

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MICRODUCK_NATIVE_PARITY=1
mkdir -p runs
x=$(mktemp -d runs/focus.XXXXXXXX)
echo "$x"
python -B -m unittest discover -s tests -p 'test_stride_focus.py'
python -B -m unittest discover -s tests -p 'test_stride_trial26.py'
for policy in m23 m26; do
  plan=$policy
  if [[ $policy == m23 ]]; then plan=m21; fi
  python -B -m sim.stride_aug --plan "$plan" --workers 4 --first --out "$x/$plan-basic"
  python -B -m sim.stride_aug --plan "$plan" --workers 4 --out "$x/$plan-broad"
  args=(--policy "$policy" --bank "$x/$plan-basic/bank.npz" --augment "$x/$plan-broad")
  for clock in direct anchored; do
    out="$x/$policy-$clock"
    python -B -m tools.relay_trial run "${args[@]}" --workers 3 --clock "$clock" --mixed-drive --suite replica variable --out "$out"
    opts=()
    if [[ "$clock" == anchored ]]; then opts=(--pair "$x/$policy-direct"); fi
    python -B -m tools.relay_trial review "$out" "${opts[@]}" --out "$out/review.json"
  done
done
~~~

按[开发回归命令](stride-trim.md)把 m25 换为 m26，改用 M26 的基础和扩展库，即可复核旧组。原始试验目录仅追加文件，避免覆盖。

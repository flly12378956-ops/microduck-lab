# M18 在起步、短收和降额条件下的表现

[上一版 M17B](stride-margin.md) · [动作修改](../sim/stride_active.py) · [髋盘间隙核对](r2-m18-fit.md) · [长距离单独测试](stride-distance.md)

**第一件事是区分四种结果。** 表中只有“完整”走满了要求的 12 步。“短收”完成了更短的指定分支并满足相应物理判据。“保持”没有迈步。“失败”包含任何一次饱和、超限或收尾不稳。相同背景重复模拟，行数不能当作不同实机数量。所有程序都在电脑内运行，不能发给舵机。

## 已经使用过的 756 个工况

| 输入 | 版本 | 完整 | 短收 | 保持 | 失败 |
|---|---|---:|---:|---:|---:|
| 常规 fresh | S43 | 389 | 87 | 3 | 7 |
| 常规 fresh | M17B | 408 | 72 | 3 | 3 |
| 常规 fresh | M18 | 391 | 92 | 3 | 0 |
| 宽扰动 wild | S43 | 2 | 52 | 213 | 3 |
| 宽扰动 wild | M17B | 2 | 45 | 213 | 10 |
| 宽扰动 wild | M18 | 3 | 51 | 213 | 3 |

- 常规组有 54 个物理背景，宽扰动组 30 个。每个背景有三份角速度误差，每份重复平地、一次 W28 和低摩擦条带。在 S43 后这两组已被打开，属于开发回归。各版使用对应动作生成的校准库，保持相同输入和评分。
- 与 M17B 逐行比较，常规组 39 条短收变完整，56 条完整变短收，3 条失败变短收。净减少 17 条完整。M18 走满的 391 条中，最短一步 20.40244 mm，最长落脚间隔 673 ms，最大支撑扭转 0.46284° 以内，最大滑移 1.6131 mm 以内，最大末端横移 9.60 mm 以内。最极端的回收请求后还出现三次落脚，平面位移可到 70.25 mm。回收不能当作急停。
- 宽扰动组的 3 条失败都来自第 23 号背景，输入行 214–216。三次都选择两步回收，合并短暂接触后的最大扭转 0.532118°，超过 0.50°。平地回放中，左脚在 4,094 ms 已经越界，首条不同整格目标在 4,355 ms 才生效。改变两步回收末段无法消除更早发生的错误。
- M18 只改部分仿真关节目标，每处相对 M17B 至多一格。沿用 M17B 的陀螺输入和决策函数，用新轨迹单独标定。触发时不使用仿真真值、地面标签、驱动系数或未来图像。

## 468 个负载、供电和边界输入

| 输入 | 条数 | 完整 | 短收 | 保持 | 失败 |
|---|---:|---:|---:|---:|---:|
| load | 72 | 0 | 3 | 69 | 0 |
| outside | 108 | 0 | 0 | 108 | 0 |
| supply | 144 | 80 | 16 | 0 | 48 |
| rails | 144 | 80 | 16 | 0 | 48 |

每个供电系列各有 12 种设定，每种 12 条。以下列出全部 96 条失败所属的档位。两系列有相同的物理背景，主要差别来自传感器误差与到达时间。每个系列里另 96 条无失败，包括主动缩短的 16 条。

| 模拟压力 | 失败 / 条数，两个系列合计 | 首次饱和时刻范围 |
|---|---:|---:|
| 全程力矩系数 0.80 | 24 / 24 | 3,425.0–3,430.5 ms |
| 全程力矩和电压系数各 0.90 | 24 / 24 | 3,426.5–3,432.0 ms |
| 3.10–4.10 s 电压系数 0.85 | 24 / 24 | 3,448.5–3,463.0 ms |
| 4.60–5.60 s 电压系数 0.85 | 24 / 24 | 4,758.0–4,802.0 ms |

这里的无量纲系数只改变模拟驱动包络。低速力矩上限等于 1.43825 N·m 乘两个系数，速度截距还受电压系数影响。数字不能直接换算成稳压器电压或电池余量。实测端电压、命令延迟和力矩能力尚未代入。原装控制板与舵机均未连接。

## 从空目录复算

按 [Linux 实验说明](stride-engine.md) 在仓库根目录运行。环境为 Python 3.12.3、NumPy 2.4.1、MuJoCo 3.10.0。以下命令使用同一个 Bash 窗口。每次从创建新目录开始，保留原始失败数据。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
r=$(mktemp -d runs/recovery.XXXXXXXX)
echo "$r"
python -m sim.stride_aug --plan m18 --workers 3 --first --out "$r/basic"
python -m sim.stride_aug --plan m18 --workers 4 --out "$r/broad"
args=(--policy m18 --bank "$r/basic/bank.npz" --augment "$r/broad")
python -m tools.stream_trial "${args[@]}" --workers 4 --suite fresh wild --out "$r/new"
python -m tools.stream_review "$r/new" --out "$r/new/report.json"
python -m tools.stream_trial "${args[@]}" --workers 3 --suite load outside supply rails --out "$r/edges"
python -m tools.stream_review "$r/edges" --out "$r/edges/report.json"
~~~

基础和扩展校准分别保留 701 / 702、1,104 / 1,296 条。所有校准行包括被拒条目均在 `rows.jsonl`。两份训练行文件已独立重算并逐字节比对。用 [M17B 的生成方式](stride-margin.md) 生成同样顺序的 `fresh wild` 后，可以再运行 `python -m tools.stream_review "$r/new" --pair 旧目录 --out "$r/new/paired.json"`，查看 `counts.fresh.paired.transitions` 和 `counts.wild.paired.transitions`。已使用的输出路径不会被覆盖。

| 首次记录 | 行文件的 SHA-256 |
|---|---|
| basic | `4b7f8e81fbe33c7a67fd2a68a5dd64bf80be41b8ac7aa1d3d20233e296a58f14` |
| broad | `3e932a7d0775cdd12ba28c7cdd41a2457f213c8506bab9b8778f8c4fb5c03e1d` |
| new | `ce1161148e6586207aaa51f10762ac94ce4146069410256b555225961b8ad2ce` |
| edges | `a0fd672b89caf9e4ad304c565129fd33893e86f58ab113644304689116f83aa0` |

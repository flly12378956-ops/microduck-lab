# R2 离线计算与复核

[首轮协议](stride-protocol.md) · [机械间隙](r2-route-clearance.md) · [C 子步](../sim/stride_window.c) · [Python 封装](../sim/stride_fast.py)

## 先用相同的轨迹比对

只在开发电脑的 Linux 或 WSL 环境运行。沿用仓库根目录的 `requirements-lab.txt`，另需系统 C 编译器 `cc`。无需连接 Jetson、舵机板或电池。Python 端仅将仿真角速度传给策略，C 端每次推进 5 ms，每个积分子步 0.5 ms。调用仓库随附的 C 源码和指定的 MuJoCo 3.10.0 本地库。编译文件只保存在临时目录。版本不符、关节/足底编号或数据形状不符时会中止。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
MICRODUCK_NATIVE_PARITY=1 python -m unittest discover -s tests -p 'test_stride*.py'
python -m sim.stride_aug --first --plan e3 --workers 4 --out runs/check-first
python -m sim.stride_aug --plan e3 --workers 4 --out runs/check-more
```

第一条重建命令按旧校准网格计算 E3。702 条中 696 条通过，无压缩数值签名 `6bac308b9f23f106ab7de388b83f671967b21c44c6fd95ed0cd244f203a6ee43`。此次与原 Python 工况库连同容器内容逐字节一致。另有 7 个逐数组对照，覆盖常规地面、摩擦突降、条带、低/高质量、驱动降额及失败例。验算输入、姿态、足力、预测前陀螺仪、力矩和评分。详情见 [对照测试](../tests/test_stride_fast.py)。

第二条重建采用种子 58096717，9 档通信滞后，每档 48 组，各含三种地面。躯干质量扰动在 ±60 g 以内，三轴质心各在 ±0.8 mm 以内，摩擦系数为 0.8 或均匀落在 0.73～0.89，突降另抽取时刻和强度。1,296 条中 1,053 条可用，243 条拒绝。保留目录里的 `rows.jsonl`，包含未选中记录。新增校准库的数值签名为 `facf33c85d7c4e435c2c9222a9f59fc65d97289d80730d3719c6c1062c2b250b`。这两组都是开发数据，不能当独立成绩。运行时使用单独的空目录，避免覆盖任何结果。

## 新分支的边界

原 E3 四步提前收步在部分摩擦突降中扭转超限。新分支在同一个 4.95 s 分歧处转入已有三步回位，第一次不同的整数目标仍在 4.99 s。最后增加 10.45 s 转入的十一步收步。这两种路径都属于缩短动作。主动作依然要求十二步。只增加允许评价的收步长度，不放宽逐步距离、间隔、扭转、滑移和零饱和条件。旧版归档由独立读者按原分叉逻辑复核。

P16 为保留的降峰反例。仅改动 17 个模拟目标，在部分工况可降低峰值，但历史 1,206 条未保护回放中产生 7 个扭转超限，不能据此替换 E3。错误和间隙位置见[复核页](r2-route-clearance.md)。在未授权的情况下，不要把本仓库的模拟控制序列发送给任何设备。

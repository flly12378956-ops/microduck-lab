# 离线看四步和收步

在已有 MuJoCo 的项目根目录打开终端。第一次只看一组时执行以下两行。模拟需要 MuJoCo，第二行生成网页只用 Python 标准库。

```bash
python -m sim.study --mode trim --out runs/trim01
python tools/gait_view.py runs/trim01 --out runs/view01.html
```

想对比原始记录、无反馈和保护分支，再运行以下命令。每次换一组未使用过的文件名。

```bash
python -m sim.study --mode archive --out runs/archive01
python -m sim.study --mode nominal --out runs/nominal01
python -m sim.study --mode guarded --out runs/guarded01
python tools/gait_view.py runs/trim01 runs/archive01 runs/nominal01 runs/guarded01 --out runs/view02.html
```

用浏览器双击打开生成的 HTML，不用联网。先在平地选 trim，点四个落地事件看哪只脚先着地、每次步距与间隔，再切到 pulse 看反馈触发与切换。最后选 strip 看提前收步后两脚受力。逐帧键每次移动 10 ms，姿态在 t + 0.5 ms 取样，接触及陀螺在 t 取样。落脚判定来自原始 1 ms 数据，定位图中取最近的记录帧。扭转与滑移只给支撑期峰值，无法逐帧复原。机身净前移、每次落地步距和足底滑移是不同量。

提前退出和仅落两步的结果仍能打开。即使网页显示四步通过，也只代表固定上身模型的七项筛查。网页不会连接控制板或发舵机动作，不能判定真机能走或停稳。若结果文件被改过、缺失或校验失败，换新目录重跑对应模拟。

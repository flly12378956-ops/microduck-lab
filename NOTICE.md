# 项目来源与分发边界

Microduck Lab 是独立的改装研究工程，与原作者及硬件厂商没有官方隶属关系。仓库保留发起人的项目名称和简介。

## 参考项目

- [Pollen Robotics / microduck](https://github.com/pollen-robotics/microduck) 提供原型和项目背景。
- [Pollen Robotics / microduck_rl](https://github.com/pollen-robotics/microduck_rl) 是可单独查阅的强化学习环境。这里的 F00 试验采用定制参考和角速度反馈，没有打包上游训练工程。
- [MuJoCo](https://github.com/google-deepmind/mujoco)、[OpenCV](https://github.com/opencv/opencv)、[DYNAMIXEL SDK](https://github.com/ROBOTIS-GIT/DynamixelSDK)、[TorchVision](https://github.com/pytorch/vision) 为外部依赖或可选工具，其许可分别由各项目维护。

## 公开内容

- `s6/`、`bench/`、`edge/`、`timing/`、`vision/` 和 `jetson/` 来自本项目的采集、诊断、时序和任务实验，已去除本机路径和照片依赖。部分测试会在内存里生成图像。
- 项目 V23.4 / F00 模型导出质量与惯量参数、关节和足底接触区域。其余外形用几何示意体代替。仓库不包含实体装配包、加工图或上游整套网格。
- `sim/profiles/` 来自 R15.1 的 A01_stock、A07_stock 和 W28_pulse 模拟记录。指令序列是模拟关节相对参考。`edge/*.csv` 为早期模拟运动和倾斜时间序列。
- `examples/simulation/waves.csv` 与 `docs/waves.html` 源自 54 个历史仿真案例和其中 18 个配对对照。表里的原轨迹摘要是来源索引，原始完整轨迹未全部分发。`examples/simulation/sensitivity.csv` 由 `python -m sim.sweep` 生成。
- 示例图像为几何背景和程序生成的标记。没有分发第三方神经网络权重、真实相机照片、个人实测数据、主机配置或设备密钥。

## 许可

仓库目前未为自有代码和数据指定统一的开源许可证。公开展示不代表授予任意再分发或商用许可。如需在其他项目中分发，请先向仓库所有者确认适用许可。引用的第三方项目和依赖仍按其独立条款使用。

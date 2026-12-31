# 从两张标记卡开始

没有摄像头也可以做[人员交叉、目标丢失与障碍演练](../docs/vision-flow.md)。在仓库根目录运行 `python -B vision/flow_replay.py --case crossing`，看第二个人出现时，为什么后续画面只剩一个框仍须重新选人。

先读[斜视标记与模糊测距对照](../docs/tag-sweep.md)。在同一批 4,432 帧合成图上复算，透视修正消除了 21 个错误居中的场景。第二张同号卡被遮挡时仍会确认可见目标，不能据此确认身份或允许接近。

这里有两条独立的验证路径。优先做固定工位巡检。这个例子用代码生成的几何背景、ArUco 标记、模拟 IMU 和模拟头部状态，不需要下载照片或神经网络权重。

## 1. 先做不接摄像头的演练

在仓库根目录使用已安装 `requirements-lab.txt` 的 Python 环境。

```bash
python jetson/rehearse.py --out runs/route01
python jetson/test_live_path.py --out runs/watch01.json
python jetson/station_cards.py --out runs/cards01
```

1. 在 `runs/route01/checks.json` 核对 `all_pass`。应为 `true`。
2. 分别打开 `first/tag07.png` 和 `second/tag07.png`。两个工位轮次的 7 号检查区保持不变。12 号检查区出现持续变化。
3. 查看 `change/` 下的差异图。损坏的图片必须得到无法判定的结果。检查 `watch01.json` 里的 `frozen_complete` 为 `false`，输入冻结后，独立接收进程应记录 `lease_expired`。
4. `cards01/` 是两张可选标记卡。按原比例横向打印，量取实际黑边。图案通过程序复读只说明编码可读。

巡检任务先确认双脚支撑、头部和 IMU 状态是否新鲜，再请求拍摄。照片保存并得到同帧确认后，任务才会进入下一站。两次访问的图像哈希不匹配、工位缺失、同一路径复用或采集未完成，均不能直接作为变化证据。模拟工位会自动换画面，实机还需独立提供视野、定位和状态反馈。

## 2. 启用 Linux 采集模块前

```bash
python vision/camera_source.py --build
python vision/test_camera_source.py
python vision/test_marker.py
python vision/test_blackbox.py
python vision/test_timing_audit.py
```

编译依赖 C 编译器和 Linux V4L2 头文件。共享库在本机编译，路径按 C 源文件摘要命名。平台测试使用生成的图像、模拟缓冲区和不存在的视频节点。测试覆盖时间戳类型、重复帧、未来时间、序号回绕、截断和过期输入。它没有替你验证实体镜头、曝光和 USB 延迟。

- [camera_source.py](camera_source.py) 处理 Linux 单平面 MJPG 或 YUYV 数据与采集时间戳。
- [marker.py](marker.py) 只在提供匹配的内参、分辨率和验证区间后估计距离。更换镜头或分辨率要重新标定。
- [station.py](station.py) 输出观测和动作建议，禁用自动接近。人像构图只能生成意图。
- [inspect_route.py](../jetson/inspect_route.py) 的实机模式需要同一台 Jetson 的本机单调时间和实际反馈。仓库不生成假实机状态。
- [黑匣子](blackbox.py) 按时间匹配本地 JPEG 与 IMU 事件。`--image-root` 只指向自己信任的本地目录。

## 3. 可选目标检测

[observe.py](observe.py) 调用 TorchVision 的 SSDLite320 MobileNetV3 Large。按本机平台准备相互匹配的 PyTorch、TorchVision 和 Pillow。开发机测试组合为 PyTorch 2.9.1、TorchVision 0.24.1 与 Pillow 12.2.0。Jetson 根据实际 JetPack 选择环境，避免覆盖厂商软件栈。

只在本地放置你取得使用许可的 [TorchVision 官方权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)。默认路径是 `private/ssdlite320_mobilenet_v3_large_coco-a79551df.pth`。程序先核对 SHA-256，再以 `weights_only=True` 读取。没有权重也可以完成前两部分。

```bash
python vision/observe.py --device cpu --images runs/route01/first/tag07.png runs/route01/first/tag12.png runs/route01/second/tag12.png --jsonl runs/detections01.jsonl
```

用合成图测试的目标是得到三行可解析输出。几何背景上出现零个目标很正常。离线文件的时间为示意值，不能作为相机频率。接入相机时，普通 OpenCV 读取时间仅代表主机取帧。核对相机时序要区分采集、取帧、推理和意图过期。

## 4. 硬件边界

`edge/task_control.py` 处理人物构图、标记巡检、建议接近与停止。`edge/safety_guard.py` 限定静态任务的有效时长及动作类型。`edge/guard_watch.py` 以独立进程检查会话和超时。`edge/motion_recorder.py` 保存事件附近的数据。

所有示例都没有舵机写入后端。单目物体检测无法证明通道无障碍。没有经过独立验证的距离、通行条件、姿态和停止机制时，不应把建议转换成移动命令。图片、视频、定位信息和身份数据请保留在私有目录。

# 七号标记检测与 USB 相机短测

**没有相机就做到第 3 步。** 前三步只使用合成图片和虚拟视频时间戳。工具不发动作、不接串口、不访问网络。即使以后接相机，也只在内存中处理画面，实测目录只写汇总文件。

## 1　检查当前环境

在能看见 `vision/`、`tools/`、`tests/` 的仓库根目录打开终端。手工加入工具时，将 `camera_check.py` 放进 `tools/`，将 `test_camera_check.py` 放进 `tests/`。保留原有的 `vision/camera_source.py`、`vision/uvc_capture.c` 和 `vision/marker.py`。

使用项目已有的 Linux / WSL 图像实验环境，逐行执行。若该环境使用 `python`，统一替换下面的 `python3`。不同终端的 Python 可能来自不同环境。

```bash
python3 --version
python3 -B -c "from tools.camera_check import stack; cv,np,_,_=stack(); print('OpenCV',cv.__version__,'NumPy',np.__version__,'ArUco OK')"
python3 -B -m unittest discover -s tests -p test_camera_check.py -v
```

预期看到 `ArUco OK`、`Ran 10 tests` 和 `OK`。出现 `skipped=3` 代表只完成授权与流程测试，缺少图片环节。已复核的笔记本 WSL 环境使用 Python 3.12、OpenCV 4.11.0 和 NumPy 2.4.1。缺少 `cv2` 或 ArUco 接口时，先检查是否进入仓库的图像虚拟环境。Jetson 上请保留原厂 Python、CUDA 和 NumPy 配置，不要直接把笔记本的 `requirements-lab.txt` 安装到 Jetson 系统环境。

## 2　不接设备，生成测试和靶纸

```bash
python3 -B tools/camera_check.py --demo --out runs/cam01
echo $?
cat runs/cam01/quality.json
```

退出码应为 0，末行状态为 `DEMO_OK`。输出目录已有内容时，把两行里的 `cam01` 同时换成 `cam02`。打开目录，检查 `quality.json` 和 `tag07_A4.svg` 两个文件。

| 观察什么 | 预期值和原因 |
|---|---|
| 七号唯一检出 | 18 / 24。前 8 帧与最后 10 帧各有一个七号 |
| 中间 6 帧拒绝 | 2 帧是十二号，2 帧没有标记，2 帧各有两个七号 |
| 序号缺口 | 故意少 2 个编号。24 帧都得到处理，漏检与序号跳号分开统计 |
| 时间 | 虚拟帧间隔中值约 33.333 ms，最大 100 ms，虚拟取帧等待 12 ms |
| 结果总耗时 | 模拟的 `source_to_result_ms` 为空。只有本机 `local_detection_ms` 来自实际运算计时 |

本轮生成 960 × 540 像素的 MJPG 缓冲，在内存里走仓库的 `StampedCamera.consume`、解码、重复图像检查和 `marker.read_tag`。没有打开相机，没有经过 USB 与内核驱动。拿到上述结果即可完成软件练习。

## 3　打印前后核尺寸

1. 用浏览器打开 `tag07_A4.svg`，预览应为 ArUco 4×4-50 的 07 号。按 Ctrl+P，选 A4、纵向、实际大小或 100%，关闭页眉和页脚。不要使用按可打印区域缩放。
2. 先印一张。用尺量下面两条竖刻线的中心距，应为 50 mm。再量黑色方块的最外缘，宽、高都应为 80 mm。若两者同比例偏小，检查打印缩放。不要按纸张边长填写标记尺寸。
3. 靶纸贴平，留完整白边，避开强反光。画面只放一张七号纸。这张纸用于识别练习，不能替代相机内参标定。

## 4　可选，已有 USB 相机才进行

以下步骤在连接相机的 Jetson 本机、使用对应的 Linux 图像环境执行。保持舵机电源和通信板断开。对准自己的纸靶，避开人物、屏幕、文件和私人空间。确认允许拍摄后再开始。关闭其他相机程序。

1. 先在 Jetson 重做第 1、2 步。检查能否编译本机采集库。

```bash
command -v cc
test -r /usr/include/linux/videodev2.h && echo V4L2_HEADERS_OK
python3 -B vision/camera_source.py --build
```

应看到编译器路径、`V4L2_HEADERS_OK` 和新建的 `.so` 文件路径。若缺少编译器、V4L2 开发头文件或构建失败，先停在模拟演练。不要把笔记本上的 x86 动态库复制给 Jetson。

2. 先不插 USB 相机，执行 `ls -1 /dev/video*`，记录已有节点。无匹配时可能提示找不到文件。接好自己的相机，再执行一次。仅考虑新出现且确认属于该相机的视频采集节点。若有多个，可在本机用 `ls -l /dev/v4l/by-id/` 查看归属，信息仅自己查看。不确定哪个支持单平面 MJPG 或 YUYV 时，先查该相机说明，不要猜 0 号或逐个盲试。
3. 此前没有允许采集。下一段命令是**明确授权采集**。把示例中的 `N` 换成核实的数字。例如节点名末尾是 2，才填写 `/dev/video2`。准备好后再执行。没有真实设备不要运行这段。

```bash
python3 -B tools/camera_check.py --device /dev/videoN --allow-capture --out private/cam01
echo $?
```

4. 工具只尝试指定节点。仓库原有 V4L2 接口会协商视频格式，默认请求 960 × 540，支持时请求 30 帧/秒。实际尺寸与节奏由设备返回。程序最多读取 24 个缓冲，随后关闭会话。按 Ctrl+C 可中断。设备模式不会保存图像、视频、设备名、序列号、绝对时间戳或图像摘要。
5. 运行结束后查看 `private/cam01/quality.json`。若中断或报错，原目录可能为空，保留该目录，下次用新名字。不要上传实测报告。

| 退出码和状态 | 下一步 |
|---|---|
| 0 · SAMPLE_ONLY | 这 24 帧均唯一检出七号，没有报告驱动跳号、超过 250 ms 的源间隔或结果帧龄。保留报告，再换角度和照明复测 |
| 1 · RECHECK | 先分别检查 `tag07_misses` 与 `skipped_driver_buffers`。前者检查目标编号、边缘遮挡、反光和对焦，后者查其他占用程序、USB 连接和主机负载。每次只改一个条件 |
| 2 · STOP | 核对授权、目录、镜头节点、权限、库与视频格式。时间戳无效、连续解码图像完全相同、流中断或解码失败也会停止。不得跳过时间戳或重复图像检查 |

## 5　看懂时间和能力边界

- `source_interval_ms` 表示相邻视频源时间戳的间隔。序号跳变表示中间编号未出现在读取结果里，不能只凭这个值断言 USB 丢包。
- `source_to_dequeue_ms` 从驱动给出的时刻算到主机取出帧。看 `capture_point` 判断起点是曝光开始还是帧结束。不同起点的结果不能直接合并。
- `local_detection_ms` 仅含七号检测计算。实测的 `source_to_result_ms` 包含取帧、解码、重复检查与检测，不包括控制器、总线和电机响应。
- 本次只有 24 帧，按最近秩法计算的 P99 等于最大值。即使 24 帧都成功，也不能证明持续帧率、实际距离、避障、跟随、步态或停止能力。

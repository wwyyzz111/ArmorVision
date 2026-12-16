# ArmorVision C++ 移植

RoboMaster 步兵视觉自瞄的 C++ 版本，从 Python（`ArmorVision/`）移植，目标平台 **Jetson (aarch64)**，使用 **TensorRT** 推理。

## 目录结构

```
ArmorVision_CPP/
├── CMakeLists.txt          # 工程骨架
├── config/
│   └── params.json         # 运行时配置(端口/模型路径)
├── include/
│   ├── common.h            # 数学工具 + 全部调参常量
│   ├── serial.h            # 串口收发协议
│   ├── detector.h          # TensorRT YOLO Pose 检测
│   ├── solve_pnp.h         # PnP 解算
│   ├── tracker.h           # 8维 EKF 跟踪器
│   ├── aim.h               # 瞄准/开火裁决
│   └── camera.h            # 相机取流
└── src/
    ├── main.cpp            # 主循环
    ├── serial.cpp
    ├── detector.cpp
    ├── solve_pnp.cpp
    ├── tracker.cpp
    ├── aim.cpp
    └── camera.cpp
```

## 与 Python 的对应关系

| C++ 文件 | Python 对应 |
|---|---|
| `common.h` | main.py 调参常量 ①~⑨ + `_wrap_angle`/`_rotation_*`/坐标换序 |
| `serial.cpp` | imu_serial.py（CRC16、四元数帧、角度帧+fire） |
| `detector.cpp` | armorDetect.py（TensorRT YOLO Pose） |
| `solve_pnp.cpp` | main.py `solve_armor`/`_refine`/`build_detection`/`order_corners` |
| `tracker.cpp` | main.py `ArmorTracker`（8维EKF+慢变量学习） |
| `aim.cpp` | main.py `aim_from_result`/`fire_decision`/`FireArbiter`/`angle_delta_from_imu_reference`/`imu_transform_to_ref` |
| `camera.cpp` | HikCamera.py（海康取流） |
| `main.cpp` | main.py `run()` 主循环 |

## 依赖

- **CUDA + cuDNN**（Jetson 自带）
- **TensorRT**（Jetson 自带，或 `sudo apt install tensorrt`）
- **OpenCV**（含 `core/imgproc/calib3d/videoio/highgui`）
- **Eigen3**

## 编译

在 **Jetson 板** 上：

```bash
cd ArmorVision_CPP
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

编译产物在 `build/bin/armor_vision`。

### TensorRT 路径指定

如果 TensorRT 不在标准路径，用环境变量：

```bash
export TRT_INCPATH=/usr/include/aarch64-linux-gnu
export TRT_LIBPATH=/usr/lib/aarch64-linux-gnu
```

## 模型准备（重要）

**TensorRT engine 绑定 GPU 架构，不能跨设备直接拷。** 台式机导出的 `best_fp16.engine` 拿到 Jetson 会加载失败。

正确做法（二选一）：

1. **用 ONNX 现场 build**（推荐）：把 `best.onnx` 放到运行目录，程序首次运行会自动 build engine 并缓存为 `best.engine`。
2. **在 Jetson 上预编译**：用 `trtexec` 或 `deploy/export_engine.py --imgsz 768` 在板上编译。

程序逻辑：**优先加载 `.engine`，加载失败自动从 `.onnx` build**（见 `detector.cpp`）。

## 运行

```bash
cd build/bin
# 需要把 best.onnx / best.engine、内参/外参 json 放到可执行文件能找到的路径
./armor_vision --port /dev/ttyCH9344USB0 --baud 921600
```

参数：
- `--port` 串口设备
- `--baud` 波特率（默认 921600）
- `--no-imu` 关闭 IMU
- `--engine` / `--onnx` 模型路径
- `--show` 显示画面（需要 GUI）
- `--max-frames N` 跑 N 帧后退出

## 相机（海康 MV-CS016-10UC）

相机是海康 MV-CS016-10UC（160万像素、1/2.9" CMOS、USB 3.0、彩色）。

MVS SDK 是**可选（可加）依赖**：

- **不装 SDK（默认）**：用 OpenCV VideoCapture 兜底，任何机器都能编译，适合无相机环境跑通管线。
- **装了 SDK**：编译时加 `-DHAVE_MVS_SDK=ON`，用海康官方 SDK 完整控制（曝光/增益/gamma/分辨率/帧率/取流）。

启用 MVS SDK：

```bash
cmake .. -DHAVE_MVS_SDK=ON -DMVS_SDK_DIR=/path/to/MVS
```

`MVS_SDK_DIR` 指向 MVS 安装目录（含 `Development/Includes/MvCameraControl.h` 和 `lib/` 的那一层），也可用环境变量 `MVS_SDK_DIR`。

> 注意：Jetson 是 aarch64 Linux，需要海康提供 **Linux arm64 版 MVS SDK**。如果海康没提供 arm64 版（很多工业相机 SDK 只支持 x86 Linux），则 Jetson 上只能用 OpenCV 兜底（V4L2/UVC，USB3.0 相机通常能当 UVC 设备用），或在 x86 工控机上跑。

## 串口设备名（Jetson）

CH347 在 Jetson 上的设备节点通常是：
- `/dev/ttyCH9344USB0`（A 口，数据口）
- `/dev/ttyCH9344USB1`（B 口）

用 `ls /dev/tty*` 确认，或 `dmesg | grep tty` 看插入后生成的节点。

## 性能说明

- 编译已开 `-O3 -march=native -ffast-math -funroll-loops`（x86 上还会启用 AVX2，Jetson 上启用 NEON）。
- TensorRT 用 FP16（Jetson Orin 上比 FP32 快约 2 倍）。
- PnP 枚举朝向表在启动时预计算（对应 Python 的 `_build_yaw_poses` 一次性预计算），运行时每帧只做向量乘。
- EKF 全程 Eigen 静态矩阵（8x8），无动态分配。

## 尚未完成 / 需在目标机补全

1. **检测后处理的输出格式**：需根据你的 `best.onnx` 实际输出 tensor 布局微调 `postprocess()`（当前假设 `[N, 6+4*3]` = xywh+conf+kpts）。
3. **角点细化（refine_corners）**：Python 里的数字二值化角点细化逻辑尚未移植，当前直接用 YOLO Pose 输出的角点。如需更高精度可后续补。

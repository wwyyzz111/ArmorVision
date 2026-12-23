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
│   ├── camera.h            # 相机取流
│   └── stream.h            # HTTP MJPEG 推流
└── src/
    ├── main.cpp            # 主循环
    ├── serial.cpp
    ├── detector.cpp
    ├── solve_pnp.cpp
    ├── tracker.cpp
    ├── aim.cpp
    ├── camera.cpp
    └── stream.cpp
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
| `stream.cpp` | stream_server.py（HTTP MJPEG 推流） |
| `main.cpp` | main.py `run()` 主循环 |

## 依赖

- **CUDA + cuDNN**（Jetson 自带）
- **TensorRT**（Jetson 自带，或 `sudo apt install tensorrt`）
- **OpenCV**（含 `core/imgproc/calib3d/videoio/highgui`）
- **Eigen3**

## 编译

在 **Jetson 板** 上：

```bash
cd ArmorVision/cpp
mkdir -p build && cd build
CUDACXX=/usr/local/cuda/bin/nvcc cmake .. -DCMAKE_BUILD_TYPE=Release -DHAVE_MVS_SDK=ON
make -j$(nproc)
```

编译产物在 `build/bin/armor_vision`。

| 选项 | 说明 |
|---|---|
| `-DHAVE_MVS_SDK=ON` | 用海康 MVS SDK（默认 OFF；OFF 时 OpenCV 兜底，无相机也能编） |
| `-DCMAKE_CUDA_ARCHITECTURES=72` | 只编 Xavier NX Volta（sm_72） |
| `-DCMAKE_CUDA_ARCHITECTURES=87` | 只编 Orin Ampere（sm_87） |
| 默认（不指定） | **同时编 72;87**，同一二进制 NX/Orin 都能跑 |
| `CUDACXX=/usr/local/cuda/bin/nvcc` | 板上 `nvcc` 不在 PATH 时指定（否则 cmake 报找不到 CUDA 编译器） |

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

队友实测推荐用 **Ultralytics 导出的 `best_py_768.engine`**（配合通道主序解析，见 detector.cpp 的 postprocess）。

## 运行

```bash
cd build/bin
# 需要把 best.onnx / best.engine、内参/外参 json 放到可执行文件能找到的路径
./armor_vision --port /dev/ttyTHS0 --baud 921600 --show --stream 8080
```

参数全部可被 `config/params.json` 覆盖（命令行优先级更高）。

### 基础

| 参数 | 默认 | 说明 |
|---|---|---|
| `--port` | `/dev/ttyCH9344USB0` | 串口设备（板载 UART `/dev/ttyTHS0`，CH347 `/dev/ttyCH9344USB0`） |
| `--baud` | 921600 | 波特率 |
| `--no-imu` | 用 IMU | 关闭 IMU（无 C 板/无串口时） |
| `--engine` / `--onnx` | `best.engine` / `best.onnx` | 引擎/ONNX 路径；`.engine` 不存在会用 `--onnx` 现场建 |
| `--stream PORT` | 0 | 启动 HTTP MJPEG 推流（`http://<ip>:PORT/`、`/stream`） |
| `--stream-every N` | 3 | 每 N 帧推一次（0=每帧） |
| `--stream-max-width N` | 640 | 推流缩放最大宽度；**0=不缩放（1440 原图，录像用）** |
| `--max-frames N` | 0 | 跑 N 帧后退出（0=无限） |
| `--show` | 关 | 显示画面（需要 GUI；无 X 用推流代替） |

### 相机（硬约束：别动默认值）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--fps N` | 30 | 相机出帧上限；**默认 30 不要动**（不限速会 USB3 溢出 → reset）；测极限才临时 90 |
| `--exposure US` | 11000 | 曝光微秒；**不要调低**（降曝光伤识别）；必须 < 1e6/fps |
| `--gain DB` | 14 | 增益 |

### 性能 / 平台

| 参数 | 默认 | 说明 |
|---|---|---|
| `--threads N` | 0（自动） | CPU 线程池大小；推流开时自动 `ncpu-1`（留 1 核给编码线程） |
| `--no-refine` | 开 | 关角点细化（省 ~1ms/帧，精度略降，压测排障用） |
| `--no-hud` | 关 | 不画 HUD/框线 |
| `--cpu-preprocess` | GPU | 预处理回退 CPU（GPU kernel 的对照/排障） |
| `--refine-gpu` | 关 | GPU 做 refine 的 4 路二值 + 闭运算（Orin 多 block 版；NX 上实测更慢，默认关） |
| `--refine-gpu-down D1 D2` | 平台默认 | GPU refine 降采样阈值：NX 256/512，Orin 0/0（不降采样）；传 `0 0` 强制不降采样 |
| `--dlacore N` | -1（关） | **Orin**：从 ONNX 建引擎时用 DLA core N（Orin NX 1 个）；NX 的 DLA 不支持 INT8 别用 |
| `--int8` / `--fp16` | fp16 | **Orin**：从 ONNX 建引擎时 INT8 校准（噪声占位校准，需实拍验证精度）/ 强制 FP16 |
| 平台检测 | 自动 | 读 `/proc/device-tree/model`：NX → `[plat] Xavier NX (Volta)`，refine 降采样 256/512；Orin → `[plat] Orin (Ampere)`，默认不降采样 |
| CPU 调频 | 自动 | 启动时把 `scaling_max_freq` 写到 `cpuinfo_max_freq`（NX 1.42→1.9 GHz；需 root，失败静默） |

### 跟踪 / 弹道

| 参数 | 默认 | 说明 |
|---|---|---|
| `--v0 MPS` | 0 | 弹丸初速；0=关弹道（只补帧龄/延迟）；步兵实测 18~30，按弹丸标定 |
| `--latency-ms MS` | 10 | 固定处理延迟（检测→下发） |
| `--drag-k K` | 0 | 空气阻力系数 1/m（>5 m 射程建议 ~0.02，未标定保持 0） |
| `target_lost_s`（json） | 0.25 | 最近观测超此时间即停火（跟踪器 0.3 s 才 reset） |

## 跟踪 / 预测 / 弹道（2026-12 优化）

管线：**本帧观测板（锚点）→ 圆弧外推（帧龄 + 延迟 + 飞时）→ 重力/阻力下坠 → 相对 IMU 姿态的 yaw/pitch 增量**。
全部细节、验证数据与调参指南见 [`docs/TRACKING_OPT.md`](docs/TRACKING_OPT.md)。

常用相关配置（`config/params.json`）：

| key | 默认 | 说明 |
|---|---|---|
| `bullet_v0_mps` | 0 | 弹丸初速；0 = 只做帧龄/延迟预测 |
| `latency_ms` | 10 | 固定处理延迟估计 |
| `drag_k` | 0 | 空气阻力下坠系数（>5 m 用） |
| `target_lost_s` | 0.25 | 最近观测距今超过该值即停火（跟踪器 0.3 s 才 reset） |

TX 调试行会附带 `fly=…ms age=…ms rng=…m obs=…ms`，可直接核对补偿量。

## 相机（海康 MV-CS016-10UC）

相机是海康 MV-CS016-10UC（160万像素、1/2.9" CMOS、USB 3.0、彩色）。

MVS SDK 是**可选（可加）依赖**：

- **不装 SDK（默认）**：用 OpenCV VideoCapture 兜底，任何机器都能编译，适合无相机环境跑通管线。
- **装了 SDK**：编译时加 `-DHAVE_MVS_SDK=ON`，用海康官方 SDK 完整控制（曝光/增益/gamma/分辨率/帧率/取流）。SDK 装在 `/opt/MVS` 时无需指定路径。

## 串口设备名（Jetson）

- `/dev/ttyTHS0`：Jetson 板载 UART（队友实测此口 @921600 能收到 `5A A5` 帧）
- `/dev/ttyCH9344USB0`：CH347 USB 转串口 A 口

用 `ls /dev/tty*` 确认，或 `dmesg | grep tty` 看插入后生成的节点。

## 性能说明

- 编译已开 `-O3 -march=native -funroll-loops -fno-math-errno`（x86 上还会启用 AVX2，Jetson 上启用 NEON）。
  注意未用 `-ffast-math`：它会假定无 NaN/Inf，把 `std::isfinite` 优化掉，而 PnP/EKF 依赖它拦异常解。
- TensorRT 用 FP16（Jetson Orin 上比 FP32 快约 2 倍）。
- PnP 枚举朝向表在启动时预计算，运行时每帧只做向量乘。
- EKF 全程 Eigen 静态矩阵（8x8），无动态分配。
- **TensorRT 异步流水**：`Detector::submit()` 只排队（预处理 → H2D → `enqueueV3` → D2H）不等待，`collect_ready()` 用 `cudaStreamQuery` 非阻塞收结果；`main.cpp` 主循环用「上一帧收回的检测框」做本帧 refine/PnP/EKF/瞄准，GPU 与 CPU 重叠。`detect()` 仍是同步包装，老调用方式不受影响。**不碰曝光/帧率锁**（30 fps 上限不变）。
- **GPU 预处理**：`src/preprocess.cu` 一次 kernel 完成 letterbox 双线性 + BGR→RGB + /255 + CHW（`--cpu-preprocess` 回退 CPU）；HUD 默认关；`[FPS]` 日志含 `cam=`/`loop`。真机一键：`bash scripts/bench_jetson.sh`。

## 尚未完成 / 需在目标机补全

1. **角点细化（refine_corners）**：Python 里的数字二值化角点细化逻辑尚未移植，当前直接用 YOLO Pose 输出的角点。如需更高精度可后续补。


---

## orin 分支（Ampere 适配，2026-12-23）

`main` = Xavier NX；`orin` 分支 = Orin NX/AGX（**260-pin 引脚兼容**）。改动是**运行时自适应**（读 `/proc/device-tree/model`），同一二进制在 NX 上行为与 `main` 一致。

| 改动 | 说明 |
|---|---|
| CMake 默认 `sm_72;sm_87` | 同时编 Volta + Ampere，NX/Orin 都能跑 |
| 平台检测 | `[plat] Orin (Ampere)` → refine 降采样阈值 0/0（不降采样，精度更高）；NX 保持 256/512 |
| `--dlacore N` | 从 ONNX 建 DLA 引擎（`kGPU_FALLBACK`，`DeviceType::kDLA`） |
| `--int8` | 从 ONNX 建 INT8 引擎（伴随 FP16 + 熵校准器） |
| `--refine-gpu` + 多 block kernel | `refine_gpu.cu` 多 block 分段（gray→blur→bin→sobel→mag→NMS→4×dilate/erode），内置 ds=2/4 降采样；大 ROI 吃满 GPU |
| `refine_set_downsample(d1,d2)` | 原子可调阈值（CPU/GPU 两条 refine 路径共用） |

**上机**（详细命令见 [`docs/ORIN_OPT_PLAN.md`](docs/ORIN_OPT_PLAN.md) §7）：

```bash
git clone -b orin https://gitee.com/lyc0r1s/ArmorVision.git
cd ArmorVision/cpp && mkdir -p build && cd build
CUDACXX=/usr/local/cuda/bin/nvcc cmake .. -DCMAKE_BUILD_TYPE=Release -DHAVE_MVS_SDK=ON && make -j$(nproc)
# 基线 → DLA → INT8 → 1440 推流 → GPU refine
./bin/armor_vision --no-imu --fps 90 --exposure 11000 --engine best.engine --onnx best.onnx --threads 7
./bin/armor_vision --no-imu --dlacore 0 --engine best_dla.engine --onnx best.onnx
./bin/armor_vision --no-imu --int8 --engine best_int8.engine --onnx best.onnx
```

> NX 的 `best_cpp_768.engine` 是 Volta 引擎，在 Orin 上加载失败 —— 必须 `--onnx best.onnx` 让 Orin 重建。
> 文档：[`docs/XAVIER_NX_OPT.md`](docs/XAVIER_NX_OPT.md)（NX 优化全部清单）、[`docs/ORIN_OPT_PLAN.md`](docs/ORIN_OPT_PLAN.md)（Orin 研究 + 上机步骤 + 验证记录）、[`docs/CHANGELOG.md`](docs/CHANGELOG.md)、[`../AGENTS.md`](../AGENTS.md)（Agent 速查）。

# AGENTS.md — 给 AI Agent / 自动化的使用说明

> 目标：让一个**第一次接触本仓库的 agent** 在 2 分钟内知道：这个项目是什么、代码在哪、怎么编、怎么跑、哪些约束不能动、改完怎么验证。
> 人读版见 [`README.md`](README.md)；更深的原理/调参见 [`cpp/README.md`](cpp/README.md) 与 [`cpp/docs/`](cpp/docs/)。

---

## 1. 一句话

**RoboMaster 步兵自瞄视觉**：海康 USB3 相机（1440×1080）→ YOLO11n-pose 检测数字牌（TensorRT）→ 角点细化（refine）→ PnP → 整车 EKF（+ IMU 参考系）→ 串口下发 yaw/pitch 增量 + 开火；可选 HTTP MJPEG 推流（HUD 叠加）。

部署主力是 **C++ 版**（`cpp/`）；Python 版（`main.py`）是上游旧版、**未同步**（两套管线不一致）。**上板以 C++ 为准。**

## 2. 两分钟上手

```bash
# ① 克隆（默认 main = Xavier NX 版；orin 分支 = Orin 适配版）
git clone https://gitee.com/lyc0r1s/ArmorVision.git
cd ArmorVision

# ② 环境（相机 SDK 必需；无相机可只编译跑测试）
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH

# ③ 编译 C++（Jetson 板上，一次）
cd cpp && mkdir -p build && cd build
CUDACXX=/usr/local/cuda/bin/nvcc cmake .. -DCMAKE_BUILD_TYPE=Release -DHAVE_MVS_SDK=ON
make -j$(nproc)                                   # 产物 build/bin/armor_vision

# ④ 运行（回仓库根，模型/内参按相对路径找）
cd ../..
./cpp/build/bin/armor_vision \
    --port /dev/ttyTHS0 --baud 921600 \
    --engine best_cpp_768.engine --onnx best.onnx \
    --stream 8080 --v0 25 --latency-ms 10
```

> **引擎必须在本板生成**（绑定 GPU 架构）：`.engine` 不入库；不给 `--engine` 或文件不存在时程序会用 `--onnx` 现场建（首次 ~1 分钟）。
> 推流地址：`http://<板子IP>:8080/`（HTML）；`/stream`（MJPEG）。

## 3. 目录速查

| 路径 | 是什么 |
|---|---|
| `cpp/src/main.cpp` | 主循环 + 配置解析 + 平台检测 + CPU 调频 + 取流线程 + pinned 双槽 |
| `cpp/src/detector.cpp` / `preprocess.cu` | TRT 异步流水（submit/collect）、GPU letterbox kernel、DLA/INT8 构建 |
| `cpp/src/refine.cpp` / `refine_gpu.cu` | 角点细化（4 路二值化 + 轮廓 + 评分）、大 ROI 降采样、GPU 多 block refine |
| `cpp/src/solve_pnp.cpp` / `tracker.cpp` / `aim.cpp` | PnP、8 维 EKF、弹道/瞄准/开火裁决 |
| `cpp/src/stream.cpp` / `camera.cpp` / `serial.cpp` | MJPEG 推流（编码线程 nice19+绑核）、海康相机、29B 下行 / 19B 上行串口 |
| `cpp/include/common.h` | **全部调参常量**（阈值、装甲板尺寸等） |
| `cpp/config/params.json` | 运行时配置（曝光/帧率/推流/HUD/弹道…） |
| `cpp/tests/` | 纯 CPU 验证程序（不依赖相机/TensorRT），见 `cpp/tests/README.md` |
| `cpp/docs/XAVIER_NX_OPT.md` | Xavier NX 专项优化清单（已做/回退/实测） |
| `cpp/docs/ORIN_OPT_PLAN.md` | Orin 优化研究 + orin 分支代码说明与上机步骤 |
| `cpp/docs/TRACKING_OPT.md` | 跟踪/预测/弹道优化原理与调参 |
| `cpp/docs/CHANGELOG.md`、`修改文档.md` | 相对上游的逐文件改动 |
| `JETSON_DEPLOY.md` | 部署流程 + 踩坑记录 |

## 4. 硬约束（改代码前必读，**不要破**）

用户拍板，勿动：
1. **曝光 11000 µs 不能砍**（默认 `exposure_us=11000`；`params.json` + 代码默认都保持）。
2. **`camera_fps` 默认 30**（限速防 USB3 reset；只有测极限时才临时 `--fps 90`）。
3. **处理分辨率 1440×1080 不能变**（检测/refine/PnP 都在原图上；HUD 只在推流缩放图上画）。
4. **`.engine` 不入库**（`.gitignore` 含 `*.engine`）；不同设备/架构的引擎不通用。
5. **不要用 `-ffast-math`**（会优化掉 `std::isfinite`，PnP/EKF 靠它拦异常解）。

## 5. 常用命令（复制即用）

```bash
# 全部可用参数
./cpp/build/bin/armor_vision --help 2>&1 | head -50     # 或见 cpp/README.md 参数表

# 不推流、90 请求、曝光 11000 的极限测速（看 stderr 的 [FPS] 行）
./cpp/build/bin/armor_vision --no-imu --fps 90 --exposure 11000 \
    --engine best.engine --onnx best.onnx --max-frames 600

# 1440 原图推流录像（流到 /stream，配合 ffmpeg）
./cpp/build/bin/armor_vision --no-imu --fps 90 --exposure 11000 \
    --stream 8080 --stream-max-width 0 --stream-every 1 \
    --engine best.engine --onnx best.onnx
# 本机拉流: ffmpeg -f mpjpeg -i http://<板IP>:8080/stream -t 45 -c:v copy out.mp4

# 纯 CPU 验证（不需要相机/TRT）：跟踪/瞄准/并行一致性
cd cpp && g++ -std=c++17 -O2 -Iinclude tests/test_track.cpp src/tracker.cpp src/aim.cpp -o /tmp/test_track && /tmp/test_track
g++ -std=c++17 -O2 -Iinclude tests/test_parallel.cpp src/refine.cpp src/solve_pnp.cpp src/thread_pool.cpp -o /tmp/test_parallel && /tmp/test_parallel

# 后台跑（ssh 断开不杀；单元名可换）
sudo systemd-run --unit=av_run --working-directory=/home/wbx/ArmorVision \
    /home/wbx/ArmorVision/cpp/build/bin/armor_vision --no-imu --fps 90 \
    --exposure 11000 --engine best.engine --onnx best.onnx
# 日志: sudo systemd-run -p StandardOutput=file:/tmp/av.log ... (文件须 root 可写且不存在)
```

## 6. 平台差异（Xavier NX / Orin）

| | Xavier NX 8GB（`main` 分支） | Orin NX（`orin` 分支） |
|---|---|---|
| 架构 | Volta sm_72，6× Carmel 1.42→1.9 GHz（程序启动自动写 `scaling_max_freq`） | Ampere sm_87，8× A78AE 2.0 GHz（**引脚兼容**，载板不动） |
| 构建 | `cmake ..`（默认同时编 sm_72+sm_87；`-DCMAKE_CUDA_ARCHITECTURES=87` 只编 Orin） | 同左 |
| 平台检测 | 启动打印 `[plat] Xavier NX (Volta)`，refine 降采样 256/512 | `[plat] Orin (Ampere)`，默认**不降采样**（0/0） |
| 新参数（orin 分支） | — | `--dlacore N`（DLA 构建）、`--int8`/`--fp16`、`--refine-gpu-down D1 D2` |
| 引擎 | 本板生成 | **必须本板重新生成**（Volta 引擎在 Orin 上加载失败） |

`orin` 分支的改动是**运行时自适应**：同一份二进制在 NX 上行为与 `main` 一致。详见 `cpp/docs/ORIN_OPT_PLAN.md` §7。

## 7. 改代码后怎么验证

1. **编译**：`cd cpp/build && make -j$(nproc)`（NX 板需 `CUDACXX=/usr/local/cuda/bin/nvcc`，已 cmake 过不用重来）。
2. **一致性**：`cpp/tests/` 纯 CPU 测试（`test_track`、`test_parallel` 等，见 `cpp/tests/README.md`）。
3. **真机**：跑 `--max-frames 600`，看 `[FPS]` 行的 `loop / det / refine / pnp` 与 `fps`；基线参考：NX 1.9GHz 不推流 **86.9 fps / loop 7.3 ms / det 11.5 ms / refine 2.6 ms**。
4. **精度**：录 45 s 看数字牌锁定率 / PnP `err`；改动引擎（DLA/INT8）或 refine 阈值后**必须重测**。
5. **提交**：`git add -A && git commit -m "..." && git push origin <branch>`（`main` / `orin` 各自维护，不要把 NX 专属改动混进 orin 分支）。

## 8. 坑（踩过，别再踩）

- **`make -j6` 报 "No targets specified / makefile not found"**：要在 `cpp/build/` 里 make，不是 `cpp/`。
- **板上起服务忘带 `--engine`/`--onnx`/`--no-imu`** → 会去 ONNX 现场建引擎，卡住。三样必带。
- **ssh 退出杀 nohup 进程**：用 `sudo systemd-run --unit=...`；单元重名先 `systemctl reset-failed <unit>`。
- **`journalctl` 抓不到带 `\r` 的 `[FPS]` 行**：重定向到文件再 `tr '\r' '\n'`。
- **`pkg-config opencv4` 在 ssh 里找不到**：`export PKG_CONFIG_PATH=/usr/lib/aarch64-linux-gnu/pkgconfig:$PKG_CONFIG_PATH`。
- **`kill -9` 锁相机 U3V**：只能物理重插相机；用 `SIGTERM` / `systemctl stop`。
- **推流无客户端也编码**：`has_clients()` 已门控，无需改。
- **`SCHED_IDLE` 给编码线程** → 推流掉到 46fps（已回退）；用 `nice 19` + 绑最后一个核。
- **`cv::projectPoints` 传 `std::vector<cv::Point3f>` 会出 1e20** → 必须用 `cv::Mat`。
- **4 路候选并行 / PnP 并行在 NX 上反而慢**（线程开销 > 计算量）：保持默认关。

## 9. 文档地图

| 想了解 | 看 |
|---|---|
| 相对上游改了什么 | `修改文档.md`、`cpp/docs/CHANGELOG.md` |
| Xavier NX 怎么榨 | `cpp/docs/XAVIER_NX_OPT.md` |
| Orin 怎么迁移/优化 | `cpp/docs/ORIN_OPT_PLAN.md` |
| 跟踪/预测/弹道原理与调参 | `cpp/docs/TRACKING_OPT.md` |
| 全部命令行参数 + `params.json` | `cpp/README.md` |
| 纯 CPU 测试程序 | `cpp/tests/README.md` |
| 部署流程/排障 | `JETSON_DEPLOY.md` |
| 串口协议（29B 下行 / 19B 上行） | `视觉串口协议_发给主控.md`、`视觉上行帧格式_19字节.md` |

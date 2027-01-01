# ArmorVision — RoboMaster 步兵装甲板自瞄视觉

海康 USB3 相机 → YOLO11n-pose（TensorRT）→ 角点细化 → PnP → 整车 EKF（+ IMU 参考系）→ 串口角度/开火输出 + MJPEG 推流。

仓库同时包含 **Python 版**（`main.py`）和 **C++ 版**（`cpp/`，Jetson 部署主力），两套管线算法对齐。

---

## 目录结构

```
ArmorVision/
├── main.py                     # Python 主程序：检测 → PnP → EKF → 串口/推流/HUD
├── HikCamera.py                # 海康 MVS 相机封装（曝光/增益/Gamma/像素格式）
├── imu_serial.py               # IMU 下行解析（29B 四元数）+ 上行角度帧
├── armorDetect.py              # 角点排序等检测工具
├── stream_server.py            # MJPEG 推流
├── cpp/                        # ★ C++ 实现（CMake，Jetson 上直接编译运行）
│   ├── src/                    #   main / camera / detector / solve_pnp / refine
│   │                           #   tracker / aim / serial / stream
│   ├── include/
│   ├── CMakeLists.txt
│   └── README.md               # C++ 构建与调参说明
├── deploy/                     # 工具：export_engine.py / bench.py / debug_serial_tx.py
├── src/Camera/                 # camera_imu_extrinsic.json（外参）、内参 JSON
├── tests/                      # test_imu_frames.py
├── JETSON_DEPLOY.md            # Jetson 部署流程 + 踩坑记录（很详细）
├── 视觉串口协议_发给主控.md     # 双向串口协议
├── 视觉上行帧格式_19字节.md     # 新上行帧（新增 yaw/pitch 角速度）说明
├── best.pt / best.onnx         # 模型（YOLO11n-pose）
└── best_fp16.engine            # TensorRT 引擎（*.engine 不入库）
```

## 管线概览

1. **取流**：海康 MV-CS016-10UC，1440×1080 BayerRG8，`target_fps=30`，手动曝光/增益/Gamma、手动白平衡
2. **检测**：YOLO11n-pose（4 个角点 + 类别），TensorRT FP16，letterbox 640/768
3. **角点细化**：`refine_corners` —— 4 种二值化（adaptive/otsu_inv/otsu/canny）→ 轮廓 → minAreaRect → 面积/位移/边长代价筛选，通过则用细化四边形
4. **PnP**：解装甲板位姿 & 外法线 yaw，带重投影误差
5. **整车 EKF**：8 维状态 `[cx,vx,cy,vy,cz,vz,yaw,ω]`；每块板自己的慢变量 `plate_dz / plate_da`；半径学习；马氏距离编号匹配；重投影误差加权观测噪声
6. **IMU 参考系补偿**：下行 29 字节四元数帧（921600），四元数 → 参考系旋转/平移
7. **瞄准/开火**：`aim_from_result`、`angle_delta_from_imu_reference`、`fire_decision` + `FireArbiter`
8. **输出**：上行 19 字节串口帧（fire / yaw Δ / pitch Δ / yaw ω / pitch ω / t_ms / CRC16 / 0D 0A）
9. **推流**：HTTP 8080，`/` 看 HTML，`/stream` MJPEG

## 环境（Jetson Orin Nano）

```
Linux 5.10.192-tegra aarch64
Python 3.8.10 / PyTorch 2.2.0+cu / ultralytics 8.4.x
TensorRT 8.5.2.2 / CUDA 11.4 / numpy 1.24.4
OpenCV 4.10（C++）、cv2 4.13（Python）
MVS SDK：/opt/MVS（libMvCameraControl.so）
Eigen 3.3、CMake 3.16.3、GCC 9
```

运行前必须设置相机环境变量：

```bash
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
```

## 快速开始

### C++（推荐，Jetson 主力）

```bash
# 编译（只编译一次；改了代码后重新 make 即可）
cd ~/ArmorVision/cpp
mkdir -p build && cd build
export PATH=/usr/local/cuda/bin:$PATH
cmake .. && make -j$(nproc)

# 运行
cd ~/ArmorVision
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
./cpp/build/bin/armor_vision \
    --port /dev/ttyTHS0 --baud 921600 \
    --stream 8080 --engine best_cpp_768.engine
```

常用参数：`--port` `--baud` `--stream PORT` `--engine` `--onnx` `--no-imu` `--show` `--max-frames`
（`--engine` 文件不存在时，会用 `--onnx` 现场构建）

后台运行（或直接用 systemd，见下）：

```bash
setsid nohup ./cpp/build/bin/armor_vision --port /dev/ttyTHS0 --baud 921600 \
    --stream 8080 --engine best_cpp_768.engine > /tmp/cpp768.log 2>&1 < /dev/null &
disown
```

### Python

```bash
cd ~/ArmorVision
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
python3 main.py --stream 8080 --no-show
```

### 推流地址

```
浏览器： http://<jetson-ip>:8080/
MJPEG：  http://<jetson-ip>:8080/stream
```

（Jetson 经 USB-C NCM 接 PC 时为 `192.168.55.1`；拔掉 Type-C 后 NCM 网络不可用。）

---

## 模型与引擎

`best.pt` 为 YOLO11n-pose（训练 imgsz=640 / 576 / 512 中 mAP50-95 最优为 640）。

**两套引擎不通用**（`.gitignore` 含 `*.engine`，不入库）：

| 引擎 | 构建方式 | 用在哪 |
|---|---|---|
| `best_py_768.engine` | Ultralytics `model.export(format="engine")`，带 metadata | Python `main.py` |
| `best_cpp_768.engine` | `nvonnxparser` / `trtexec` 从 `best.onnx` 构建，无 metadata | C++ `armor_vision` |
| `best_cpp_640.engine` | 同上（imgsz=640 模型） | C++，帧率更高 |

导出：

```bash
# Python 引擎（Jetson 上）
python3 deploy/export_engine.py --imgsz 768 --precision fp16

# C++ 引擎（PC 导出 ONNX → Jetson trtexec）
#   PC: from ultralytics import YOLO; YOLO("best.pt").export(format="onnx", imgsz=640, dynamic=False)
trtexec --onnx=best_640.onnx --fp16 --memPoolSize=workspace:1024MiB --saveEngine=best_cpp_640.engine
# 或直接让 armor_vision 现场构建： --onnx best_640.onnx --engine best_cpp_640.engine
```

> 注意：C++ 加载 Ultralytics 导出的 engine 会 `magicTagRead` 失败；Python 加载 nvonnxparser 引擎会 `Metadata not found` —— 必须用各自对应的 engine。

## 数据协议

- **下行（主控→视觉）**：29 字节 IMU 四元数帧 `5A A5 | seq | t_us | q(16B) | ref_id | flags | CRC16 | 0D 0A`（CRC 覆盖前 25B）
- **上行（视觉→主控）**：**19 字节** `A5 5A | fire | yaw_i16 | pitch_i16 | yaw_omega_i16 | pitch_omega_i16 | t_ms_u32 | CRC16 | 0D 0A`
  - 角度：`int16 = round(rad × 10000)`，角速度：`int16 = round(rad/s × 1000)`，CRC-16/CCITT-FALSE 覆盖前 15 字节
- 详见 `视觉上行帧格式_19字节.md` 与 `视觉串口协议_发给主控.md`

## 性能参考（Jetson Orin Nano，refine on，IMU 正常）

| 场景 | FPS |
|---|---|
| USB3 + `best_cpp_640.engine` | 35 ~ 40 |
| USB3 + `best_cpp_768.engine` | 28 ~ 33 |
| USB2（480M）+ 30fps 限速 + 640 引擎 | 30 |
| USB2 + 30fps 限速 + 768 引擎 | 21 ~ 28 |

- trtexec 推理耗时：640 引擎 ≈ 7.13 ms，768 引擎 ≈ 9.57 ms（GPU compute mean）
- 相机 `target_fps` 固定 30：更高帧率会让 USB3 流量超出稳定范围，触发 `tegra-xusb` endpoint halt / device reset
- 相机 60fps 配置在 USB 上会溢出卡死，已统一限 30

## 开机自启动（systemd）

`/etc/systemd/system/armor_vision.service`：

```ini
[Unit]
Description=ArmorVision C++ (armor_vision)
After=local-fs.target

[Service]
Type=simple
User=jyu
Group=jyu
WorkingDirectory=/home/jyu/ArmorVision
Environment=MVCAM_COMMON_RUNENV=/opt/MVS/lib
Environment=LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib
ExecStartPre=/bin/sleep 15
ExecStart=/home/jyu/ArmorVision/cpp/build/bin/armor_vision --port /dev/ttyTHS0 --baud 921600 --stream 8080 --engine best_cpp_768.engine
Restart=always
RestartSec=5
StandardOutput=append:/tmp/cpp768.log
StandardError=append:/tmp/cpp768.log

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable armor_vision
sudo systemctl start armor_vision
```

常用：`systemctl status armor_vision` / `sudo systemctl restart armor_vision` / `tail -f /tmp/cpp768.log`

> 已知局限：相机 USB 链路 reset 时进程还活着但不出帧，`Restart=always` 不会触发——需要看门狗（日志长时间不更新就重启），尚未合入。

## 已知问题 / 排障要点

- **USB3 相机 reset**：`tegra-xusb … WARN Set TR Deq Ptr cmd failed` → `usb 2-1.x: reset SuperSpeed` → `MV_CC_GetOneFrameTimeout` 卡死 → 推流只剩最后一帧。30fps 限速能缓解；根治等换 USB3 数据线。详细见 `JETSON_DEPLOY.md`
- **`kill -9` 会锁相机 U3V**（MVS 枚举不到，只能物理重插）；请用 `SIGTERM`/`systemctl stop`
- **IMU STALE**：先看 `/dev/ttyTHS0` 有没有字节（`python3 -c "import serial;..."`），`good=0` 说明 C 板没发 / 波特率不对 / 线松
- **外参 t 读错**：旧代码 `find("t_camera_to_gimbal_m")` 会先命中 `convention` 描述；已改为带引号的 key 查找
- **EKF 整车被学歪**：`plate_da/dz` 慢变量在编号错配时会把整车模型带偏；已收紧限幅（4° / 8cm）、关闭半径学习、顶到限幅即 reset tracker
- 更完整的排障表见 `JETSON_DEPLOY.md` 第 6 节

## 相关文档

- [`JETSON_DEPLOY.md`](JETSON_DEPLOY.md) — 部署流程、排障、历史提交
- [`视觉串口协议_发给主控.md`](视觉串口协议_发给主控.md) — 双向协议
- [`视觉上行帧格式_19字节.md`](视觉上行帧格式_19字节.md) — 19 字节上行帧详解
- [`cpp/README.md`](cpp/README.md) — C++ 构建/参数
- [`deploy/README.md`](deploy/README.md) — 引擎导出与压测

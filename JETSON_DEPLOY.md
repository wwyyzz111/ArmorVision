# ArmorVision Jetson 部署与当前进度

> 更新时间：2026-12
> 目标平台：NVIDIA Orin Nano Developer Kit（aarch64，无外网）

---

## 0. 硬件 / 软件环境

**硬件**

| 项 | 值 |
|---|---|
| 板子 | NVIDIA Orin Nano Developer Kit |
| 相机 | Hikrobot MV-CS016-10UC（SN `DB2967076`，USB3） |
| IMU 串口 | `/dev/ttyTHS0`，921600 8N1（C 板发四元数、视觉发角度帧） |
| PC ↔ Jetson | USB NCM：PC `192.168.55.100`，Jetson `192.168.55.1` |

**软件（Jetson 自带，无外网）**

```
Linux 5.10.192-tegra aarch64
Python 3.8.10（系统 python3）
PyTorch 2.2.0 + CUDA、ultralytics 8.4.18
TensorRT 8.5.2.2、CUDA 11.4、numpy 1.24.4
OpenCV 4.10（C++）、cv2 4.13（Python）
MVS SDK：/opt/MVS（Python 绑定 + C++ 库 libMvCameraControl.so）
Eigen3：/usr/include/eigen3（3.3 系列）
CMake 3.16.3、GCC 9
```

环境变量（运行相机前）：

```bash
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
```

---

## 1. 当前进度

### 1.1 Python 版 `main.py`（可用）

- 检测模型：`DETECTION_MODEL = "best_py_768.engine"`（Ultralytics 导出的 TRT FP16 768，8.4 MB，带 metadata）
- 帧率：**22~24 fps**（相机在 USB2 上，这是上限）
- 推流：`python3 main.py --stream 8080` → `http://192.168.55.1:8080/`
- IMU：`imu_serial.py` 已兼容**新旧两套帧布局**（用帧尾 `0D 0A` 区分）
- 串口发送开关：`SERIAL_TX_ENABLED`（环境变量 `VISION_TX=0` 可只收不发）
- 其余：角点细化（refine）、EKF、fire 裁决、`ref_id` 变更重置、HUD、二值化调试面板、无显示自动关窗（`--no-show`）、`np.bool` 兼容补丁

### 1.2 C++ 版 `cpp/`（可编译、可运行）

- 引擎：`best_cpp_768.engine`（`nvonnxparser` 从 `best.onnx` 现场构建，8.2 MB，**无** Ultralytics metadata）
- 帧率：**24.1 fps**
- IMU：`serial.cpp` 已加 `cfmakeraw()` 后 **imu=LIVE**（good 计数持续增长）
- 检测后处理已修正：实际输出 `[1, 17, 12096]` 通道主序（4 box + 1 class + 4×3 keypoints），加了置信度阈值、NMS、letterbox 反变换
- 绘制已对齐 Python：
  - 检测框/红角点/编号/四边形（绿=通过黄=不过）
  - `draw_model` 同款：EKF 四块装甲板紫色折线 + 中心点
  - 多行 HUD：FPS/imu、`#i pnp`、`id … yaw`、`plate dz`、`plate da … r`、`aim`、`TX`
- **目前仍不出 EKF track**：画面 `pnp yes`、`imu LIVE`，但 HUD 没有 `id …` 行、没有紫色模型、`TX --`
  → 待查 `tracker.cpp`（`initialize` / `diverged` / 匹配逻辑，对照 Python `ArmorTracker.update`）

### 1.3 引擎（**不在 git 里**，`.gitignore` 有 `*.engine`）

| 文件 | 大小 | 用途 |
|---|---|---|
| `best_py_768.engine` | 8,435,998 | Python（Ultralytics 导出，有 metadata） |
| `best_cpp_768.engine` | 8,187,697 | C++（nvonnxparser 构建，无 metadata） |
| `best.engine` | — | 当前导出的临时产物 |

> ⚠️ C++ 构建的 engine **不能给 Python 用**：Ultralytics 找不到 metadata 会按 `detect` 解析，
> 报 `RuntimeError: Trying to create tensor with negative dimension -980`。
> 反之 Python 导出的 engine 能不能给 C++ 用，尚未验证。

---

## 2. 代码部署流程（PC → Jetson）

Jetson 上的 `~/ArmorVision` **不是 git 仓库**，用打包上传覆盖：

```powershell
# PC 端（E:\codex\rm\ArmorVision 为 git 工作区）
cd E:\codex\rm\ArmorVision
git archive --format=tar.gz -o E:\codex\rm\_av.tar.gz HEAD
# 用 SFTP 传到 Jetson 后：
```

```bash
# Jetson 端
cd ~/ArmorVision
tar xzf ~/_av.tar.gz --overwrite
rm ~/_av.tar.gz
```

> 注：只同步了代码/配置，**引擎文件不包含在 archive 里**，需要单独保留/重编。

---

## 3. 编译 C++ 版（Jetson 上）

```bash
cd ~/ArmorVision/cpp
mkdir -p build && cd build
export PATH=/usr/local/cuda/bin:$PATH
cmake .. -DCMAKE_BUILD_TYPE=Release -DHAVE_MVS_SDK=ON
make -j$(nproc)
# 产物：build/bin/armor_vision
```

**已为 Jetson 做的 CMake 兼容改动**（CMake 3.16 没有 CUDAToolkit 模块）：
- `cmake_minimum_required` 3.18 → 3.16
- CMake < 3.17 时用 `FindCUDA` 代替 `CUDAToolkit`
- CUDA include 目录加入 target
- 链接 `libnvonnxparser`
- `serial.cpp`：`B256000` 加 `#ifdef`；`tracker.cpp`：Eigen 3.3 不支持 `Vec8(a,b,…)` 变参构造
- `detector.h/cpp`：`Detector() = default` 移到 .cpp；`nvonnxparser::` 命名空间
- `solve_pnp.cpp`：`cv::solvePnP` 初值放进 rvec/tvec + `useExtrinsicGuess=true`；Eigen→cv::Mat
- `main.cpp`：内参 JSON 的 `camera_matrix` 不能只找 `"[["`（JSON 带换行），改成找第一个 `[`

---

## 4. 引擎

### 4.1 Python 引擎（带 Ultralytics metadata）

```bash
cd ~/ArmorVision
python3 deploy/export_engine.py --weights best.pt --imgsz 768 --precision fp16 --workspace 4
# 约 14 分钟，输出 best.engine
cp best.engine best_py_768.engine
```

### 4.2 C++ 引擎（nvonnxparser 构建，无 metadata）

```bash
cd ~/ArmorVision
# 删掉旧 engine，让 C++ 首次运行从 best.onnx 构建（约 14 分钟）
rm -f best.engine
./cpp/build/bin/armor_vision --port /dev/ttyTHS0 --stream 8080 --onnx best.onnx
# 构建完成后退出/继续跑，产物 best.engine
cp best.engine best_cpp_768.engine
```

---

## 5. 运行

### Python

```bash
cd ~/ArmorVision
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
python3 main.py --stream 8080
```

### C++

```bash
cd ~/ArmorVision
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
./cpp/build/bin/armor_vision --port /dev/ttyTHS0 --stream 8080 --engine best_cpp_768.engine
```

常用参数：`--port` `--baud` `--no-imu` `--engine` `--onnx` `--show` `--max-frames` `--stream PORT`

### 推流

```
网页：   http://192.168.55.1:8080/
MJPEG：  http://192.168.55.1:8080/stream
```

### 后台运行（SSH 断开不掉）

```bash
setsid nohup ./cpp/build/bin/armor_vision --port /dev/ttyTHS0 --stream 8080 \
  --engine best_cpp_768.engine > /tmp/cpp.log 2>&1 < /dev/null &
disown
```

---

## 6. 排障清单（踩过的坑）

| 现象 | 原因 / 处理 |
|---|---|
| `imu STALE(crcErr:20318)`（Python） | 固件换了帧布局；`imu_serial.py` 已兼容（新：`5A A5\|seq\|t_us\|q\|ref\|flags\|CRC\|0D 0A`，CRC 吃前 25 字节） |
| C++ `imu=STALE` 但串口在流 | 漏了 `cfmakeraw`，`ICRNL` 把 `0D` 翻成 `0A`；已修 |
| `imu STALE(crcErr:0)` | `bad_crc=0` 且 `good=0` → 串口没数据；查 C 板上电/TX 线/复位 |
| `AttributeError: np.bool` | TRT 8.5 绑定用了旧别名，`main.py` 顶部已补 `np.bool = np.bool_` |
| `Metadata not found for best.engine` | 引擎是 C++ 造的，没有 Ultralytics metadata；用 `best_py_768.engine` |
| `negative dimension -980` | 同上（被当成 detect 解析 pose 输出） |
| MVS 枚举 `count=0`（USB3） | 内核能枚举（speed 5000）但 `lsusb -v` 报 EAGAIN；换 USB2 口可用（480M，24 fps 上限）；`echo 2-1 > unbind/bind` 重置 hub |
| `lsusb -v` `Resource temporarily unavailable (11)` | 相机控制传输无响应（非进程占用）；整板重启不清，需给相机彻底断电 |
| 检测框巨大、角点乱飞 | C++ 后处理按 `[N,18]` 读，实际 `[1,17,12096]`；已修 |
| 没有 EKF 紫色模型 | `track` 为空（IMU 不新鲜 / `pnp no` / C++ tracker 未出 track） |
| `qt.qpa.xcb: could not connect to display` | 无 DISPLAY 时 `cv2.imshow` 崩；Python 自动关窗，C++ 默认 `show=false` |
| SSH 打不开、`VID_0955` 消失 | Jetson 重启或 USB NCM 掉线；等重新枚举/重插 USB-C |
| CPU 版帧率 24 fps 上不去 | 相机接了 USB2（480M）带宽上限 |

---

## 7. 已知待办

- [ ] **C++ EKF 不出 track**（P0）：`pnp yes` + `imu LIVE` 仍无 `id …` 行 / 紫色模型
      → 对照 Python `ArmorTracker.update` 查 `initialize` / `diverged` / 匹配门槛
- [ ] C++ 角点细化未移植（HUD 显示 `refine off`）
- [ ] C++ 二值化调试面板未移植
- [ ] USB3 相机枚举问题（目前只能用 USB2，帧率被限 24）
- [ ] 引擎跨脚本兼容验证（Python 导出的 engine 能否给 C++ 直接用）
- [ ] 局域网/公网推流（PC `netsh portproxy` 或内网穿透，未实施）
- [ ] 推流鉴权（当前无鉴权，局域网内任何人可看）

---

## 8. 相关提交

```
f473c3b  fix(cpp): 修正 YOLO pose 输出解析 (实测 [1,17,12096] 通道主序) + NMS + 坐标反变换
3b605ca  feat(cpp): 调试界面对齐 Python(draw_detection 样式 + 多行 HUD)
a6592d2  feat(cpp): EKF 预览改成 Python draw_model 同款(4 板折线+中心点, draw_hud 样式)
cc077fa  fix(cpp): 串口 raw 模式, 修复 IMU 一直 STALE
b327068  feat(cpp): 串口双帧布局兼容 + HTTP MJPEG 推流(--stream)
a4e5305  chore(main): 用 Ultralytics 导出的 best_py_768.engine; 保留 C++ 引擎备份
4d69d59  fix(cpp): Jetson Orin / TensorRT 8.5 编译与运行兼容性
```

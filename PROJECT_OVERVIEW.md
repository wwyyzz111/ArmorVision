# ArmorVision 项目总览（AI 上下文文档）

> **这份文档的目的**：让任何一个 AI（或人）在没看过历史对话的情况下，读完这一份就能理解整个项目、接手开发、避免重复踩坑。
> 如果你是要修改本项目的 AI，**请至少读完第 2、4、5、12、14 节**再动手。
>
> 最近更新：2026-12-16
> 仓库：`wwyyzz111/ArmorVision`（GitHub），本地路径 `C:\Users\ZhuanZ1\Desktop\ArmorVision`

---

## 目录

1. [一句话定位](#1-一句话定位)
2. [项目现状速览](#2-项目现状速览) ← 先看这个
3. [目录结构](#3-目录结构)
4. [全链路数据流](#4-全链路数据流)
5. [核心概念与坐标系约定](#5-核心概念与坐标系约定) ← 最容易搞错
6. [模块详解](#6-模块详解)
7. [标定与关键参数](#7-标定与关键参数)
8. [串口协议](#8-串口协议)
9. [Python 版：运行与调试](#9-python-版运行与调试)
10. [C++ 版：编译与运行](#10-c-版编译与运行)
11. [性能优化与部署](#11-性能优化与部署)
12. [已知问题与踩坑记录](#12-已知问题与踩坑记录) ← 血泪史，务必读
13. [双版本对应关系与同步状态](#13-双版本对应关系与同步状态)
14. [常见任务导航：改哪里](#14-常见任务导航改哪里)
15. [术语表](#15-术语表)

---

## 1. 一句话定位

RoboMaster 步兵机器人的**视觉自动瞄准（自瞄）系统**：相机采图 → YOLO Pose 检测装甲板四角点 → 角点细化 → PnP 解算 3D 位姿 → 整车 EKF 跟踪预测 → 算出云台角度增量 + 开火建议 → 串口发给主控（电控）。

**职责边界**：视觉只负责"看准并建议"，最终扣不扣扳机、射速多少由主控（下位机 STM32）决定。串口里的 `fire` 字节是"建议/使能"电平，不是开火命令。

**背景**：坐标系、整车 EKF、弹道补偿等理论参考同济 SuperPower 战队 25 赛季开源方案（`sp_vision_25`，C++/OpenVINO），但本项目是**独立实现**，EKF 用 8 维状态 + 慢变量（不是同济原版的 11 维），检测用 YOLO Pose 四点模型 + 传统二值化角点细化。

---

## 2. 项目现状速览

| 项 | 说明 |
|---|---|
| **两套实现** | Python（根目录，主力/参考实现）+ C++（`cpp/`，Jetson 上板用，从 Python 移植） |
| **目标平台** | Jetson Orin（aarch64 Linux），队友实测平台；开发机 Windows |
| **推理引擎** | Python 可切 `best.pt`/`best.onnx`/`best_fp16.engine`；C++ 用 TensorRT engine |
| **相机** | 海康 MV-CS016-10UC（160 万像素，1/2.9"，USB3.0，彩色） |
| **IMU** | BMI088，经串口发四元数（`q = R_chip2ref`） |
| **串口** | 921600 8N1，全双工；下行 `5A A5` 四元数帧，上行 `A5 5A` 角度帧 |
| **网络状况** | 本地 git 网络常不通（schannel/SSL 错误），远程操作走 GitHub MCP 接口 |
| **当前 git** | 本地 `main`，HEAD=`6233fdb`，比 `origin/main` ahead 1（内容已含队友全部修复；因网络无法 push） |

**重要**：工作区里另有两个背景分析文档（在 WorkBuddy 工作区，不在本仓库）：
- `同济SuperPower步兵视觉方案梳理.md` — 同济方案全链路理论（11 维整车 EKF、轨迹规划器等）
- `整车EKF分析与靶车识别诊断.md` — 同济 EKF 输入/状态/观测/输出分析 + 早期脚本诊断
它们是**理论参考**，描述的是同济原版，跟本项目的实际实现（8 维）有差异，读的时候注意区分。

---

## 3. 目录结构

```
ArmorVision/
├── main.py                    ★ Python 主程序：全部调参常量 + EKF/PnP/瞄准/开火 + 主循环
├── armorDetect.py             YOLO Pose 装甲板四点检测封装
├── imu_serial.py              串口收发：CRC16、四元数帧解析、角度帧组帧
├── HikCamera.py               海康相机 Python 封装（MVS SDK）
├── stream_server.py           HTTP MJPEG 推流服务
├── best.pt / best.onnx / best_fp16.engine   模型（PyTorch / ONNX / TensorRT）
├── 视觉串口协议_发给主控.md    给电控的串口协议文档
├── tests/
│   └── test_imu_frames.py     串口帧解析单元测试
├── deploy/                    Jetson 部署与性能实测
│   ├── README.md              TensorRT 加速说明 + 实测数据（必读）
│   ├── export_engine.py       ONNX → TensorRT engine
│   ├── bench.py               前处理/推理/后处理耗时 + 角点误差基准
│   └── samples/               INT8 校准图（40 张实拍）+ calib.yaml
├── src/                       早期版本归档 + 标定工具（主程序仍引用其中的标定产物）
│   ├── main.py / armorDetect.py / HikCamera.py / track.py / solvePnP.py / test.py   旧版代码
│   ├── Camera/
│   │   ├── calibrate.py                相机内参标定
│   │   ├── calibrate_camera_imu.py     相机-IMU 外参标定
│   │   ├── distortionCoeffs_cameraMatrix_config.json   ★ 权威内参（程序优先读它）
│   │   └── camera_imu_extrinsic.json   ★ 相机→IMU 外参
│   ├── BMI088/
│   │   ├── BMI088.c/.h                 IMU 驱动
│   │   ├── calibrate.py                上电零点 R_ref2vehicle 标定
│   │   └── R_ref2vehicle_config.json   标定结果
│   └── TODO.md                坐标链/标定/坑的技术笔记（有价值，读）
├── main.before_imu_frame_fix.py   历史备份（改帧布局前的 main.py）
├── cpp/                       ★ C++ 移植版（Jetson 上板）
│   ├── CMakeLists.txt         构建（MVS SDK 可选：-DHAVE_MVS_SDK=ON，路径 /opt/MVS）
│   ├── README.md              C++ 版说明
│   ├── config/params.json     运行时配置
│   ├── cmake/aarch64-toolchain.cmake  交叉编译模板
│   ├── include/  (8 个 .h)    common/serial/detector/solve_pnp/tracker/aim/camera/stream
│   └── src/      (8 个 .cpp)  与头文件一一对应
└── .gitignore
```

`src/` 里的 `.py` 是**旧版归档**，日常改代码只改根目录的 4 个 py；但 `src/Camera/*.json` 和 `src/BMI088/*.json` 是主程序实际读取的标定数据，不能删。

---

## 4. 全链路数据流

```
[相机线程] 海康取流 ──(timestamp, BGR frame)──> 帧队列(maxsize=1, 只留最新)
                                                    │
[主循环] vision.process(frame, timestamp)          │
   │                                               │
   ├─ ① 检测 armorDetector.detect_with_boxes()      │  YOLO Pose → 框 + 4 角点（左上→右上→右下→左下）
   │                                               │
   ├─ ② 角点细化 refine_corners()                   │  数字区域二值化 → 更精确的四角点
   │                                               │
   ├─ ③ IMU 补偿 imu_transform_to_ref()             │  四元数 → R_ref，把相机系位姿转到静止参考系
   │                                               │
   ├─ ④ PnP build_detection()→solve_armor()         │  枚举 yaw + 解平移 + solvePnP 精修 → 位置/朝向/误差
   │                                               │
   ├─ ⑤ EKF tracker.update()                        │  8 维整车 EKF + 慢变量学习 → 跟踪/预测结果 TrackResult
   │                                               │
   └─ ⑥ 输出                                        │
        ├─ aim_from_result()      → yaw/pitch/距离 + 标准差 + trusted
        ├─ angle_delta_from_imu_reference() → 相对当前 IMU 姿态的 yaw/pitch 角度增量
        ├─ fire_decision()+FireArbiter() → fire 电平（去抖）
        └─ imu.send_angle_delta(..., fire) → 串口 A5 5A 帧发给主控
                                                    │
[显示] draw_detection/draw_model/draw_hud + 可选 MJPEG 推流
```

**关键时序点**：
- 相机独立线程取流，主循环只处理最新帧（防积压）。
- IMU 四元数必须与图像同一时刻；`is_fresh(0.1s)` 判活，**过期时整条 track 输出会被挡住**（见第 12 节）。
- `ref_id` 变化 = 姿态零点重建 → tracker 立即 reset。

---

## 5. 核心概念与坐标系约定

这是整个项目**最容易搞错**的地方，改任何几何/解算代码前必须先看这节。

### 5.1 四元数

- 下行帧的四元数是 `q = [w, x, y, z]`，含义 `R_chip2ref`：IMU 芯片系（随云台转）→ 上电自拟参考系（+Z 竖直向上）。
- IMU 与炮口同轴同向（仅几厘米平移），所以**IMU 系 ≈ 炮口系**，可用 q 反解云台当前转动。
- `R_ref2vehicle` 需上电标定（`src/BMI088/calibrate.py`），标定结果放 `R_ref2vehicle_config.json`。

### 5.2 三套坐标系

| 坐标系 | 含义 | 备注 |
|---|---|---|
| `camera` | 相机系 | 图像出图，x 右 / y 下 / z 前（OpenCV 约定） |
| `ekf`（= ref / vehicle） | EKF 状态系 | **前向 x、右向 y、向下 z**（注意 z 向下！） |
| `gimbal` | 炮口系 | ≈ IMU 芯片系 |

- `to_ekf_axis()` / `to_camera_axis()` / `to_ekf_rotation()` 做 camera↔ekf 换序（main.py 555-580）。
- **pitch 符号**：EKF 里 z 向下，所以瞄准输出 `pitch_deg = atan2(-z, horizontal)` —— 抬头为正。
- **yaw 符号**：右转为正，`yaw_deg = atan2(y, x)`。

### 5.3 装甲板几何

- 用板上**数字**的最小外接矩形做 PnP 目标，尺寸 `DIGIT_WIDTH_M=0.070`、`DIGIT_HEIGHT_M=0.105`（拿尺子量）。
- 物体点顺序必须是 **左上→右上→右下→左下**（`order_corners()` 保证）。顺序错 → 解全落到相机后面 → "检到了但 PnP 没解"。
- 装甲板坐标系：x 外法线，y 指向画面左，z 指向画面下。
- 整车 4 块板（`ARMOR_NUM=4`），到旋转中心半径 `DEFAULT_ARMOR_RADIUS=0.30 m`，安装仰角 `15°`。
- 半径填错不报错：误差被车心吸收（差 6cm 车心偏 6cm），外在表现是"对面两块板散开 2×半径差"。

### 5.4 整车 EKF 的状态设计（本项目实际实现，与同济 11 维不同）

**状态 8 维**：`[cx, vx, cy, vy, cz, vz, yaw角, 角速度]`

**慢变量（不进状态，用残差在线学）**：
- `plate_dz[i]`：第 i 块板相对整车高度基准的竖直偏移（修"整体上下抽"）
- `plate_da[i]`：第 i 块板相对严格 90° 的安装角偏移
- `radius`：常量参数，**不进状态**（与法线方向退化，进去会被相机运动带跑）

**观测 4 维**：`[yaw, pitch, distance, armor_yaw]`（球坐标 + 板朝向），不是直角坐标——对 PnP 深度误差更鲁棒。

**板号匹配**：`angle = state[6] + id·2π/4 + plate_da[id]`，按位置最近匹配槽位 id，实现小陀螺切板不断跟。

> 注意：工作区那份《整车EKF分析与靶车识别诊断》描述的是同济 **11 维**版本（多了 r/l/h 进状态），本项目改成了 8 维 + 慢变量，别照搬那份文档的状态向量。

---

## 6. 模块详解

### 6.1 相机采集（`HikCamera.py` / `cpp/camera.cpp`）
- 海康 MV-CS016-10UC，1440×1080，曝光 `11000us`、增益 `14dB`、gamma `0.7`、目标 60fps。
- 曝光/帧率/拖影强耦合：拖影像素 ≈ 焦距 × 角速度 × 曝光。曝光 11000us 时 100°/s ≈ 30px（临界）。想高速不丢要压到 4000us 以下，但本机增益已到上限，压曝光就变黑 → 真正解法是加光/开大光圈。
- C++ 版 MVS SDK 是可选依赖：不装用 OpenCV VideoCapture 兜底；装了加 `-DHAVE_MVS_SDK=ON`（SDK 在 `/opt/MVS`）。
- 相机独占：推流必须在同一进程内做，不能两个程序同时开同一个口。

### 6.2 检测（`armorDetect.py` / `cpp/detector.cpp`）
- YOLO Pose 模型，`task="pose"` **必须显式指定**（猜成 detect 会"跑得动但一个都检不出"）。
- 输入 imgsz=768，每帧取置信度前 3 个目标；输出每块板 4 个角点。
- `order_corners()`：按角度排序 + 有向面积校正 + 左上角置首 → 严格左上→右上→右下→左下。
- `.pt` 会 fuse（BN 折进卷积）；`.onnx`/`.engine` 跳过 fuse。
- **C++ 坑**：实测引擎输出是 `[1,17,12096]` **通道主序**（`out[c*N+i]`），不是行主序；已按通道主序解析 + NMS + 坐标反变换修好。

### 6.3 角点细化（`refine_corners()`，main.py 1700+）
- 在 YOLO 框内按 ROI 外扩，对数字区域做 4 种二值化（adaptive / otsu_inv / otsu / canny），每种取 3 个轮廓评选。
- 代价 = 中心偏移 + 0.5·|ln(面积比)|，代价 > 0.70 就放弃细化、原样用 YOLO 角点。
- **C++ 版尚未移植**（直接用 YOLO 角点），精度够用；要更高精度再补。
- 快捷键 `r` 可开关，`1~4` 指定二值化方法，`0` 自动。

### 6.4 PnP 解算（`solve_armor()`，main.py 1442）
- 不直接 solvePnP，而是**暴力枚举 yaw**（-90°~+90°，步长 1°，共 181 个朝向）：
  1. 先 `undistortPoints` 把角点校正到理想针孔模型；
  2. 四个角点对平移是线性的，伪逆一次算好，每个朝向只做向量乘（181 朝向整体向量化，避免逐帧几十 ms）；
  3. 取重投影误差最小 + 深度为正 + 外法线朝相机的解；
  4. 用 `solvePnP` 放开全部位姿精修一次（`_refine`），精修后误差 ≤ 2px（单角点 ≤ 5px）才接收。
- 输出 `(位置, 外法线 yaw角, 平均重投影误差)`。
- `build_detection()` 把结果换到 EKF 系，若 IMU ready 再乘 `rotation_to_ref`。

### 6.5 IMU 云台补偿（`imu_transform_to_ref()`，main.py 369）
- 把相机系板子位姿转到"上电静止参考系"，这样云台转动不会带飞 EKF。
- `USE_IMU_COMPENSATION=True`；IMU 不新鲜时**不切换坐标系**，并暂停 detections 注入和 track 输出。

### 6.6 整车 EKF（`ArmorTracker`，main.py 613 / cpp/tracker.cpp）
- 8 维状态 + 球坐标观测 + 解析雅可比（`_measurement_jacobian`）。
- 过程噪声分段白噪声：线加速度方差 100、角加速度 400、z 方向 4；CV 模型。
- 观测噪声随目标"侧对程度"自适应（越侧对深度/朝向越不可信 → 放大噪声）。
- 匹配门限 `MATCH_GATE_CHI2=15`，丢失超时 0.3s，角速度上限 40 rad/s。
- 慢变量学习：plate_dz 学习率 0.10（限幅 0.35m）、plate_da 0.08（限幅 12°）、radius 0.02（限 0.15~0.45m）。
- `TrackResult` 提供 `plates[i]=(R,T)`、`plate_sigma`（标准差）、`matched_id`。

### 6.7 瞄准输出（`aim_from_result()`，main.py 1228）
- 从协方差投影出 yaw/pitch/距离的标准差（不是经验值）：刚被测量纠正就小，连续漏检靠预测就变大。
- `trusted` = yaw_std ≤ 3° 且 pitch_std ≤ 3°（`AIM_TRUST_DEG`）。
- 接云台时**唯一要取的东西**就是 `aim` 和 `angle_delta`。

### 6.8 开火裁决（`fire_decision()` + `FireArbiter`，main.py 1332）
- fire 是**电平语义**：1 = 锁定+允许射击，主控自行决定射速/点连射。
- 四条件全满足才置 1：① `trusted` ② `|yaw_delta|<2°` 且 `|pitch_delta|<2°` ③ 距离 0.5~6m ④ 连续 8 帧。
- 去抖滞后：开 8 帧 / 关 6 帧（`FIRE_DEBOUNCE_ON/OFF`），防边界反复跳。
- **不是开火命令**——电控最终裁决。

### 6.9 串口收发（`imu_serial.py` / `cpp/serial.cpp`）
- 详见第 8 节。Python 用 pyserial，C++ 用 termios（必须 `cfmakeraw`，见第 12 节）。
- 帧解析用 `0D 0A` 尾自动区分新旧固件布局。

### 6.10 显示 / 推流 / 调试
- HUD：FPS、refine/filter 开关、imu 状态（LIVE/STALE）、每块板的细化方法/面积/位移/PnP 结果、整车状态、aim 可信度、`TX ... fire=0/1`。
- 快捷键：`q`/`ESC` 退出，`d` 面板，`r` 细化，`k` 滤波，`1~4` 二值化方法，`0` 自动。
- `--stream 8080` 开 HTTP MJPEG，浏览器看画完 HUD 的帧（远程调试利器）。

---

## 7. 标定与关键参数

### 7.1 权威内参（`src/Camera/distortionCoeffs_cameraMatrix_config.json`）
- 2026-12-09 标定，MV-CS016-10UC + 6mm 镜头，1440×1080，20 视图，RMS 0.215px。
- `focal_px ≈ 1768.30`，`camera_matrix ≈ [[1768,0,689],[0,1766,539],[0,0,1]]`
- 畸变 `[-0.0713, 0.1482, -0.0011, -0.0019, -0.1938]`
- 主程序**优先读 json**，读不到才用 main.py 里的 fallback 副本（`f≈1821`，仅保底，非权威）。**改分辨率必须重标内参**。

### 7.2 调参总入口
**所有可调参数集中在 `main.py` 顶部 ①~⑩ 段**（103~518 行），按功能分组：
① 相机 ② 检测 ③ 角点细化 ④ PnP 验收 ⑤ 几何标定 ⑥ 观测噪声 ⑦ 过程噪声 ⑧ 慢变量学习 ⑨ 瞄准输出 ⑩ 显示。
C++ 版对应 `cpp/include/common.h` 的常量区。改参数**只改这一处**，别在 armorDetect.py 里改（那里只是兜底默认值）。

### 7.3 外参与零点
- 相机→IMU 外参：`src/Camera/camera_imu_extrinsic.json`（`calibrate_camera_imu.py` 产出）。
- IMU 上电零点 `R_ref2vehicle`：`src/BMI088/R_ref2vehicle_config.json`（`calibrate.py` 产出，Windows 用 ps1 / Linux 用 sh 跑）。
- 定点约定见 `src/TODO.md`：IMU 视角（Type-C 朝自己）x 前/y 左/z 上；云台 x 后/y 左/z 下。

---

## 8. 串口协议

物理层：CH347 双串口，**A 口**（Windows `COM10` / Jetson `/dev/ttyTHS0` 或 `/dev/ttyCH9344USB0`），**921600** 8N1 全双工，共用一口靠帧头区分。端口可用环境变量 `IMU_PORT` 覆盖。

### 下行（主控 → 视觉）：四元数帧 29 字节
```
5A A5 | seq | t_us(4) | q_wxyz(4×float32) | ref_id | flags | CRC16 | 0D 0A
```
- CRC-16/CCITT-FALSE，覆盖前 25 字节，小端。
- `flags bit0 = VALID`；`ref_id` 递增 = 零点重建（触发 tracker reset）。
- **新旧布局兼容**：新固件带 `0D 0A` 尾（q 在 [7:23]）；旧固件无尾（q 在 [9:25]，多一个 `0x1018` 字段）。用 `frame[27:29]==0D0A` 区分。

### 上行（视觉 → 主控）：角度增量帧 15 字节
```
A5 5A | fire | yaw_i16 | pitch_i16 | t_ms(u32) | CRC16 | 0D 0A
```
- 角度编码 `int16 = round(弧度 × 10000)`，范围 ±3.27 rad；yaw 右转正、pitch 抬头正。
- `fire = 0x01` 电平 = 建议射击（四条件裁决，见 6.8），最终主控决定。
- CRC 覆盖前 11 字节。

完整协议（含 C 版 CRC 实现、时序、联调注意）见 `视觉串口协议_发给主控.md`。单元测试见 `tests/test_imu_frames.py`。

---

## 9. Python 版：运行与调试

```bash
# 依赖：opencv-python, numpy, ultralytics, pyserial
python main.py                    # 默认开窗口
python main.py --stream 8080      # 同时开 MJPEG 推流
```
- 主入口 `run()`（main.py 2174），参数：`debug_panel / use_filter / use_refine / show / max_frames / stream_port`。
- 无相机时可用 `src/test.py` 或喂视频验证识别/PnP。
- 诊断看 HUD 第一行：`imu LIVE ok:N`（正常）/ `imu STALE(crcErr:N)`（异常）/ `imu off`。

---

## 10. C++ 版：编译与运行

目标机 Jetson Orin（aarch64），本机 Windows 无法编译验证（无 g++/CUDA/TensorRT）。

```bash
cd cpp && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
# MVS SDK：cmake .. -DHAVE_MVS_SDK=ON   （/opt/MVS 无需指定路径）
./armor_vision --port /dev/ttyTHS0 --baud 921600 --show --stream 8080
```
- 依赖：CUDA/cuDNN、TensorRT、OpenCV（core/imgproc/calib3d/videoio/highgui）、Eigen3。
- 编译优化：`-O3 -march=native -ffast-math -funroll-loops`；TensorRT FP16；PnP 朝向表预计算；EKF 用 Eigen 静态矩阵零动态分配。
- 交叉编译模板：`cpp/cmake/aarch64-toolchain.cmake`。
- 运行参数：`--port --baud --no-imu --engine --onnx --show --stream --max-frames`。

---

## 11. 性能优化与部署

**实测结论（RTX 3050 Ti，20 张实拍，详见 `deploy/README.md`）**：

| 方案 | 整体 | 纯推理 | 角点误差 | 结论 |
|---|---|---|---|---|
| PyTorch FP32 | 1.0x | 1.0x | 基准 | 调试用 |
| **TensorRT FP16** | **2.9x** | **4.9x** | 中位 0.88px | ✅ 用这个 |
| TensorRT INT8 | 1.7x | 3.1x | 中位 2.89px，漏检 | ❌ 关键点别用 |

- 整条管线：best.pt 35fps → best_fp16.engine 49fps（顶到相机曝光上限）。换引擎后**模型不再是瓶颈，相机曝光才是**。
- **engine 绑定 GPU 架构 + TensorRT 版本，不能跨机器拷**。必须现场 build：`python3 deploy/export_engine.py --imgsz 768 --precision fp16`（imgsz 必须与 `DETECTION_IMAGE_SIZE` 一致）。
- Python 换引擎只改 `DETECTION_MODEL = "best_fp16.engine"`；C++ 优先加载 engine、失败自动从 onnx build。
- 想更快：先降 imgsz（前处理 4.5~9.7ms 是大头，Orin ARM CPU 更慢）→ 加光缩短曝光 → 把 letterbox 挪 GPU。
- INT8 校准图在 `deploy/samples/`（40 张），换镜头/曝光要重拍；calib.yaml 需 `kpt_shape: [4,2]`。

---

## 12. 已知问题与踩坑记录 ★

这些是已经踩过并修复的坑。**改串口/PnP/检测代码前务必读**，避免重复踩。

### 12.1 IMU 一直 STALE（crcErr 暴涨）——三个独立根因，都修过
1. **固件换了帧布局**（commit `b728307`）：新固件去掉 `0x1018` 字段、CRC 从 `[27:29]` 前移到 `[25:27]`、尾部加 `0D 0A`。修法：用帧尾 `0D 0A` 自动区分新旧布局。
2. **C++ termios 没开 raw 模式**（commit `cc077fa`，队友实测修复）：Python pyserial 默认 raw，C++ 手写 termios 漏了 `cfmakeraw`，输入字节 `0x0D` 被系统翻译成 `0x0A`，破坏了新帧尾 → CRC 全失败。**修法：`cfmakeraw(&tio)`**。实测 `imu=LIVE good=16201 bad=0`。
3. **先判 fresh 再 poll 导致首帧永不 poll**：`read_quaternion()` 内部才会 poll 串口，若上层先 `is_fresh()` 再调它，永远拿不到首帧。已修为内部先 poll。
4. 另外 IMU 新鲜度阈值从 0.1s 放宽到 0.25s（C++，容忍串口断档）。

**诊断口诀**：`crcErr:0` = 没找到帧头（端口/波特率错）；`crcErr` 暴涨 = 字节在进但 CRC 全错（波特率错配 / raw 模式没开 / 帧布局错）。串口助手与视觉程序**不能同时占用同一个串口**。

### 12.2 "识别有、预测没有"
不是预测代码丢了（`tracker.update()` 每帧在跑），而是 `imu_ready=False` 时 `result.track` 被设为 None（`main.py:2010`），画面不画预测框、也没瞄准输出。根因就是 12.1 的 IMU STALE。同理 `detections` 也只在 `imu_ready` 时才注入 EKF。

### 12.3 YOLO 输出通道主序（C++，commit `f473c3b`）
实测引擎输出 `[1,17,12096]` 是**通道主序** `out[c*N+i]`，旧的行主序解析全错 → 检测全废。已修。Python 版走 ultralytics 原生后处理，无此问题。

### 12.4 其他已修
- `refine_corners` 的角点顺序/尺寸必须与实际标注一致，否则 PnP 解镜像/翻转（早期脚本诊断的重点）。
- 重投影误差必须做门控（算了不用 = 白算），坏解直接丢。
- C++ 兼容修复：CMake 3.16、Eigen 3.3（不支持变参构造/无 `allFinite`）、solvePnP 初值重载等，队友都已处理。

### 12.5 git/网络
本地 git push/fetch 到 GitHub 经常 schannel/SSL 失败（curl 也 exit 35）。远程代码通过 GitHub MCP 接口读取。`origin/main` 可能落后，以 MCP 查到的远程为准。

---

## 13. 双版本对应关系与同步状态

| C++ 文件 | Python 对应 | 备注 |
|---|---|---|
| `common.h` | main.py 常量 ①~⑨ + 数学工具 | |
| `serial.cpp` | imu_serial.py | 含 cfmakeraw 修复、新旧布局兼容 |
| `detector.cpp` | armorDetect.py | 通道主序解析 + NMS |
| `solve_pnp.cpp` | solve_armor/_refine/build_detection | |
| `tracker.cpp` | ArmorTracker | Eigen 3.3 兼容 |
| `aim.cpp` | aim/fire/angle_delta/imu_transform | |
| `camera.cpp` | HikCamera.py | MVS SDK 可选 |
| `stream.cpp` | stream_server.py | HTTP MJPEG |
| `main.cpp` | main.py `run()` | 含可视化叠加层 |

**同步状态**：C++ 版已通过 GitHub 接口从远程逐文件下载，**与远程最新版逐字节一致**（git 哈希核对过）。本地提交 `6233fdb` 记录了这次同步（内容 = 队友 7 个提交，但提交历史不同，因为网络无法 fetch）。旧版本地 cpp 备份在 `_backup_cpp_local/`（被 gitignore 忽略）。

---

## 14. 常见任务导航：改哪里

| 你想做的事 | 去哪里改 |
|---|---|
| 调曝光/增益/gamma/帧率/分辨率 | main.py ① 相机段（改分辨率必须重标内参） |
| 调检测置信度/尺寸/模型 | main.py ② 检测段（`DETECTION_MODEL` 切 pt/onnx/engine） |
| 调角点细化阈值 | main.py ③ 段 |
| 调 PnP 误差门限/搜索范围 | main.py ④ 段 |
| **核对装甲板尺寸/半径/内参** | main.py ⑤ 段 + `src/Camera/*.json`（最阴的系统性偏差来源） |
| 调 EKF 噪声/门限 | main.py ⑥⑦ 段 |
| 调慢变量学习率 | main.py ⑧ 段 |
| 调瞄准 trusted 门限 | main.py ⑨ `AIM_TRUST_DEG` |
| 调开火条件/去抖 | main.py `FIRE_*` 常量（1332 段） |
| 改串口协议/波特率/端口 | imu_serial.py（C++ 改 serial.cpp / main.cpp） |
| 重新标定内参 | `src/Camera/calibrate.py`（采集图 + 标定） |
| 重新标定 IMU 零点 | `src/BMI088/calibrate.py`（ps1/sh 启动） |
| Jetson 部署/提速 | `deploy/README.md` + `deploy/export_engine.py` |
| C++ 编译问题 | `cpp/README.md` + `cpp/CMakeLists.txt` |

**给 AI 的改代码前应做的事**：
1. 先 `git status` 看本地是否 ahead（当前 ahead 1，别误以为丢失提交）。
2. Python 和 C++ 是两套实现，改一处要问是否同步另一处。
3. 任何几何改动后用已知距离靶验证（1/2/3m 深度误差 <5%、重投影误差中位 <1px）。
4. 串口改动用 `tests/test_imu_frames.py` 对拍。

---

## 15. 术语表

| 术语 | 含义 |
|---|---|
| 自瞄 | 自动瞄准，相机出图到云台指令的整条链路 |
| 装甲板 / armor | 敌方机器人身上的矩形靶板，中央有数字 |
| 四点 / keypoints | 装甲板四个角点（左上→右上→右下→左下） |
| PnP | Perspective-n-Point，由 2D 点 + 3D 物体点解算相机位姿 |
| EKF | 扩展卡尔曼滤波，融合多帧观测跟踪/预测目标 |
| 整车模型 | 估计旋转中心 + 朝向 + 角速度，而非单块板，切板不断跟 |
| 小陀螺 | 敌方步兵旋转自身，装甲板周期性切换 |
| 慢变量 | plate_dz/plate_da/radius，不进状态、用残差在线学 |
| ref_id | 姿态参考系编号，变化 = 零点重建 |
| fire 电平 | 开火建议（1=建议射击），主控据此自行裁决 |
| 上行 / 下行 | 视觉→主控 / 主控→视觉 |
| imgsz | YOLO 推理输入尺寸 |
| engine | TensorRT 序列化引擎，绑定 GPU 架构 |
| CH347 | USB 转双串口芯片，A 口传 IMU 数据 |
| MVS SDK | 海康机器视觉 SDK |

---

*本文档基于项目实际代码（main.py / imu_serial.py / armorDetect.py / cpp/ / deploy/ / src/）与 git 历史整理。凡涉及"同济原版"的描述（如 11 维 EKF）均为理论参考，与本项目实现（8 维）不同，请勿混淆。*

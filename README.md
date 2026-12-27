# ArmorVision — RoboMaster 步兵装甲板自瞄视觉

海康 USB3 相机 → YOLO11n-pose（TensorRT）→ 角点细化 → PnP → 整车 EKF（+ IMU 参考系）→ 串口角度/开火输出 + MJPEG 推流。

仓库包含 **Python 版**（本分支在 `src/main.py`，较旧）和 **C++ 版**（`cpp/`，Jetson 部署主力）。

> **本仓库定位**：基于上游 [`wwyyzz111/ArmorVision`](https://github.com/wwyyzz111/ArmorVision) 的优化版本——
> 1. **链路性能调优**（CPU 预处理 / TensorRT 推理 / 角点细化 / PnP / 取流 / 推流）：同硬件下每帧计算耗时显著下降、丢帧减少；**不靠砍曝光或放开相机帧率锁**（曝光保持 11 ms、相机 30 fps 限速防 USB3 reset）
> 2. **步兵场景跟踪 / 预测 / 瞄准优化**：小陀螺、急停、平移、弹丸飞行时间与下坠补偿
>
> 相对上游的全部修改、原理与验证数据见 **[`修改文档.md`](修改文档.md)**；细节见 [`cpp/docs/TRACKING_OPT.md`](cpp/docs/TRACKING_OPT.md)。

> **本分支 `hardware_speed_up`**：= Gitee 仓库 `main`（`fbaf2ef`，12-23）+ 我们在 **Orin Nano** 真机上调试时改的少量本地补丁（见下节「本分支相对 Gitee main 的本地补丁」）。
> Gitee 的 `orin` 分支是另一条线（平台自适应 / DLA / INT8 / 多 block GPU refine / sm_72+sm_87 双架构），见 [`cpp/docs/ORIN_OPT_PLAN.md`](cpp/docs/ORIN_OPT_PLAN.md) §7。
> 本仓库是 `wwyyzz111/ArmorVision` 的 fork 再分叉；`main`、`orin`、`hardware_speed_up` 三个分支互不包含对方的改动。

---

## 目录结构

```
ArmorVision/
├── src/main.py                 # Python 版（Gitee 源仓库放在 src/；本分支根目录没有 main.py，且与 C++ 不同步）
├── HikCamera.py                # 海康 MVS 相机封装（曝光/增益/Gamma/像素格式）
├── imu_serial.py               # IMU 下行解析（29B 四元数）+ 上行角度帧
├── armorDetect.py              # 角点排序等检测工具
├── stream_server.py            # MJPEG 推流
├── cpp/                        # ★ C++ 实现（CMake，Jetson 上直接编译运行）
│   ├── src/                    #   main / camera / detector / solve_pnp / refine
│   │   │                       #   tracker / aim / serial / stream
│   │   ├── docs/               #   TRACKING_OPT.md / CHANGELOG.md
│   │   └── tests/              #   5 个纯 CPU 验证程序（不需要相机与 TensorRT）
│   ├── include/
│   ├── config/params.json      #   运行时配置（相机/模型/弹道/丢目标）
│   ├── CMakeLists.txt
│   └── README.md               # C++ 构建与调参说明
├── deploy/                     # 工具：export_engine.py / bench.py / debug_serial_tx.py + samples
├── src/Camera/                 # camera_imu_extrinsic.json（外参）、内参 JSON
├── src/BMI088/                 # BMI088 IMU 原始驱动与标定
├── tests/                      # test_imu_frames.py
├── JETSON_DEPLOY.md            # Jetson 部署流程 + 踩坑记录（很详细）
├── 视觉串口协议_发给主控.md     # 双向串口协议
├── 视觉上行帧格式_19字节.md     # 新上行帧（新增 yaw/pitch 角速度）说明
├── 修改文档.md                  # ★ 相对上游的全部修改（帧率 + 跟踪/瞄准）
├── best.pt / best.onnx         # 模型（YOLO11n-pose）
└── best_fp16.engine            # TensorRT 引擎（*.engine 不入库，见「模型与引擎」）
```

## 文档索引

| 文档 | 说明 |
|---|---|
| [`修改文档.md`](修改文档.md) | **先读这个**：相对上游的全部修改（两轮改动、验证数据、已知限制） |
| [`cpp/docs/TRACKING_OPT.md`](cpp/docs/TRACKING_OPT.md) | 跟踪/预测/瞄准优化的原理、改动清单、调参指南 |
| [`cpp/docs/CHANGELOG.md`](cpp/docs/CHANGELOG.md) | 相对上游的逐文件修改记录 |
| [`cpp/docs/XAVIER_NX_OPT.md`](cpp/docs/XAVIER_NX_OPT.md) | Xavier NX 专项优化清单（已做/回退/实测） |
| [`cpp/docs/ORIN_OPT_PLAN.md`](cpp/docs/ORIN_OPT_PLAN.md) | Orin 迁移与优化研究 + Gitee `orin` 分支说明 |
| [`cpp/README.md`](cpp/README.md) | C++ 构建、全部参数、跟踪/弹道配置表 |
| [`cpp/tests/README.md`](cpp/tests/README.md) | 纯 CPU 验证程序（编译命令 + 实测参考） |
| [`JETSON_DEPLOY.md`](JETSON_DEPLOY.md) | Jetson 部署流程、排障、历史提交 |
| [`视觉串口协议_发给主控.md`](视觉串口协议_发给主控.md) | 双向串口协议 |
| [`视觉上行帧格式_19字节.md`](视觉上行帧格式_19字节.md) | 19 字节上行帧详解 |
| [`deploy/README.md`](deploy/README.md) | 引擎导出与压测 |

## 落点补偿的自动重拟合（aim_comp.json）

> 解决“电控改一次代码，之前拟合的竖直补偿就失效”的问题：把补偿表从 C++ 里拆出来，由单独脚本每次重启时按数据文件重拟合。

```
cpp/config/aim_comp_points.csv   ← 实测数据(你维护)     0.6,6.85 / 1.2,4.65 / ... / 5.0,7.0,20.7964
tools/fit_aim_comp.py            ← 最小二乘拟合(纯 stdlib)  python3 tools/fit_aim_comp.py
cpp/config/aim_comp.json         ← 导出给主程序读的系数/flags
armor_vision                     ← 启动时读取 aim_comp.json；缺失/无效则回退内置曲线
```

**systemd**（`ExecStartPre`，每次 `systemctl restart armor_vision` 都会自动重拟合）：

```ini
ExecStartPre=-/usr/bin/python3 /home/jyu/ArmorVision_gitee/tools/fit_aim_comp.py \
    --data /home/jyu/ArmorVision_gitee/cpp/config/aim_comp_points.csv \
    --out  /home/jyu/ArmorVision_gitee/cpp/config/aim_comp.json
```

**CSV 列**：`distance_m, height_cm[, applied_comp_cm]`
- `distance_m`：炮口→装甲板距离（m）
- `height_cm`：观测落点高度（cm，相对装甲中心水平面，**+ = 偏高**）
- `applied_comp_cm`（可选）：测量时程序已经抬高的量（cm，+ = 抬高）；填了则 `原始落点高度 = height_cm − applied_comp_cm`（可直接录“补偿开着测到的残差”）

**JSON 字段**（平铺数字，主程序用现有精简解析器读）：`a3,a2,a1,a0`（f(d)=Σai d^i，cm，d=炮口距离）、`d_lo,d_hi`（区间外按端点斜率线性外推）、`range_offset_m`（枪口前伸量 0.645）、`sign`（+1：数据正=偏高需要压低）、`enabled`、`r2`、`max_err_cm`、`n_points`。**JSON 加载成功后 `enabled/sign/range_offset_m` 会覆盖 params.json 的同名项**；CLI `--aim-comp-json <path>` 可换文件；JSON 缺失/非法时回退到 `aim.cpp` 内置曲线（日志 `[AIM] aim_comp source=builtin`），成功时日志 `[AIM] aim_comp source=json d=[..] a3=..`。

**电控改代码后的流程**：改/量新数据 → 把点写进 `aim_comp_points.csv`（或先关补偿测原始点）→ `sudo systemctl restart armor_vision`（自动重拟合+重启）或手动跑一次脚本。注意：**只改代码不换数据，重拟合结果不会变**——必须重新测落点；拟合脚本会打印每点残差与 R²，R² 明显变差说明数据/条件有问题。

## 本分支相对 Gitee `main`（fbaf2ef）的本地补丁（Orin Nano 实机）

> 都直接改在 Gitee 代码上，Gitee 上游没有；改动很小、位置明确，方便回退或合并给上游。

| 文件 | 改动 | 目的 |
|---|---|---|
| `cpp/CMakeLists.txt` | `-gencode` 追加 `arch=compute_87,code=sm_87`（与 `sm_72` 并存） | Gitee `main` 只编了 Xavier NX 的 sm_72，Orin（sm_87）上 GPU 预处理 kernel（`preprocess.cu`）启动失败 → 模型输入为空 → `boxes 0`（无检测/无预测/无 TX）。加 sm_87 后正常（`cuobjdump -lelf` 可见 sm_72+sm_87 双 cubin） |
| `cpp/config/params.json` | `enable_hud: 1` | Gitee 默认 HUD 关（`enable_hud=0`），推流画面没有文字/框；本分支默认开 |
| `cpp/include/stream.h`、`cpp/src/stream.cpp` | `HudSnapshot::QuadDraw` + `model_quads`；编码线程画浅紫 EKF 预测四边形 | Gitee 把 HUD 挪到编码线程后只保留了检测框/中心点，丢了原「整车四板预测框」；补回来 |
| `cpp/src/main.cpp` | ① 生成 `hud.model_quads`；② **只画 matched 板**（`if (p != track->matched_id) continue;`）；③ 加 `[TRK]` 调试打印（每 30 帧一行 `state vs det`，诊断用，可删） | 4 板 90°/R=0.30 的模型与这台车（侧板在臂上、角度斜）不符时，其余 3 块预测框会“飘”→ 只保留当前匹配/观测板（方案 A）；`[TRK]` 用于对比 EKF 状态与当前检测 |
| `cpp/include/common.h`、`cpp/include/tracker.h`、`cpp/src/tracker.cpp` | **快速重捕获**：`MATCH_MISS_RESET_FRAMES = 3`；本帧有检测但没有任何板通过马氏门限，连续 3 帧 → 立即 `reset()`，下一帧用当前检测重新初始化 | 原逻辑要等 `LOST_TIMEOUT_S = 0.3 s` 才复位，高速旋转/目标突跳时状态会滞后一段 |
| `cpp/src/aim.cpp` | **修正弹道下坠方向**：`aim_pipeline` 里 `target[2] += drop` → `target[2] -= drop`（EKF 系 z 向下为正，下坠要让瞄准点抬高） | Gitee 原实现符号反了：v0>0 时会瞄得更低（3m/v0=25 时约 −1.35°，应为 +1.35°），`test_track.cpp` 的“理论值”也是负的。本分支已修正，并同步改 `test_track.cpp` 期望值 |
| `cpp/include/aim.h`、`cpp/src/aim.cpp`、`cpp/src/main.cpp`、`cpp/config/params.json` | **新增竖直瞄准偏移 `aim_offset_mm`**（params 当前 0.0 = 关闭；`--aim-offset-mm N` 或 params 可调）：`aim_pipeline` 在预测出瞄准点后 `target[2] -= target_z_offset_m` 把目标坐标抬高几毫米。main.cpp 读 params/CLI 并传入（`cfg.aim_offset_mm * 1e-3`） | 实弹落点比目标偏下时做标定补偿。验证：3m 处 5mm → pitch +0.0954°（理论 atan(0.005/3)=0.0955°）；实车试过 5/20mm，当前关闭。不影响旧调用方（`target_z_offset_m` 默认 0） |
| `cpp/include/aim.h`、`cpp/src/aim.cpp`、`cpp/src/main.cpp`、`cpp/config/params.json` | **实测距离-落点补偿（`aim_comp_enable` 默认开 / `aim_comp_sign` 默认 +1 / `aim_comp_range_offset_m` 默认 0.645）**：炮口正对装甲、无弹道重力时实测/反推的原始落点高度：0.6/1.2/1.8/2.4/3.0/3.6/5.0 m → 6.85/4.65/2.50/1.35/0.00/-4.00/-13.80 cm（正=偏高；5.0m 点：旧补偿查表 d=5.0 抬高 20.80cm 后实测 +7cm，反推原始 -13.80cm；旧 5.4→-29.10 来自更早两次残差反推，与本次直接测量矛盾，已剔除）；三次拟合 `f(d) = -0.262256d³ + 1.477767d² - 5.528305d + 9.608481` [cm]（R²=0.9959，最大残差 0.76cm），瞄准点抬高 `-f(d)`；区间外按端点斜率线性外推（<0.6: -4.04cm/m，>5.0: -10.42cm/m）；查表距离 = EKF原点到目标距离 − 枪口前伸量(0.645m) | 关闭：`--no-aim-comp` / `aim_comp_enable: 0`；符号相反改 `aim_comp_sign: -1`。板上验证：3m 处补偿 pitch 增量 +0.1446°（理论 +0.1447°，f(3m)=-0.757cm） |
| `cpp/src/main.cpp`、`cpp/config/params.json` | **预测超前量缩放 `predict_lead_scale`**（当前 1.0；`--predict-lead-scale S` 可调）：`latency_s = (帧龄 + latency_ms) × S` 传给 `aim_pipeline`（飞行时间不缩放）；启动时打印 `[AIM] latency_ms=… predict_lead_scale=… v0=… aim_comp=… sign=… aim_offset_mm=…` | 目标运动预测超前过大/过头时压低（当前 1.0：有效超前 ~24~28ms（再+mcu 5ms））；S=0 等价于不超前，S=1 恢复原值 |
| `cpp/include/common.h`、`cpp/src/main.cpp`、`cpp/config/params.json` | **方案1：飞行时间超前**：`bullet_v0_mps=18.01` + 新增 `gravity_mps2=0.0`（关闭重力项，只让 `fly = d/v0` 参与预测；5m 处 fly≈278ms）；竖直仍用已有实测补偿，避免重力双重补偿；启动日志 `v0=18.01 g=0.00`、HUD TX `fly=…ms`。**方案2：距离自适应开火门限**：在 `fire_decision`(固定2°)之外再 AND：`|yaw|≤atan(0.35×ARMOR_PLATE_WIDTH_M/d)`、`|pitch|≤atan(0.35×ARMOR_PLATE_HEIGHT_M/d)`；新增 `fire_tol_ratio=0.35`、`fire_face_min_cos=0.6`（预测命中时刻 板法线·弹道 cos 门限）；FireArbiter 去抖 `8/6 → 3/2` 帧；CLI `--gravity`/`--fire-tol-ratio`/`--fire-face-min` | 5m 旋转靶(0.4rev/s) 飞行 0.28s 靶转 ~40°、切向 ~19cm，之前 v0=0 没补飞行时间；固定 2° 门限在 5m 允许偏 ~17cm。ARMOR_PLATE_WIDTH_M=0.135/HEIGHT=0.125 可按考核靶尺寸改；若改回重力需重拟合竖直经验项 |
| `tools/fit_aim_comp.py`、`cpp/config/aim_comp_points.csv`、`cpp/config/aim_comp.json`、`cpp/include/common.h`、`cpp/include/aim.h`、`cpp/src/aim.cpp`、`cpp/src/main.cpp` | **外部化落点补偿表 + 每次重启自动重拟合**：拟合脚本读 CSV 做三次最小二乘（纯 Python 无依赖），平铺 JSON 输出 a3..a0/d_lo/d_hi/sign/range_offset_m/enabled；`common.h` 新增 `AimCompTable`，`aim_pipeline` 增加 `comp_table` 参数；main 启动读 `cpp/config/aim_comp.json`（缺失/非法回退内置；JSON 的 enabled/sign/range_offset_m 覆盖 params），启动日志 `[AIM] aim_comp source=json/builtin ...`；systemd 增加 `ExecStartPre=-python3 tools/fit_aim_comp.py` | 电控改代码后旧竖直拟合失效 → 以后只需改 `aim_comp_points.csv` 并重启，自动重拟合+加载，无需重编译；数据必须重新测，否则曲线不变。验证：Jetson 上脚本输出与本地一致 (a3=-0.262256...), 重启后日志 `source=json` 且 mtime 更新 |

实机注意（踩过的坑）：
- 编译必须 `-DHAVE_MVS_SDK=ON`（该选项默认 OFF → 编出无海康相机支持的版本，运行时报 “OpenCV 打开相机失败(无 MVS SDK)”）
- 运行要 `--port /dev/ttyTHS0`（`params.json` 默认 `serial_port` 是 `/dev/ttyCH9344USB0`）
- `aim_offset_mm`（当前 0.0 = 关闭）：手动瞄准点竖直抬高几毫米（正=抬高）；改 `params.json` 或加 `--aim-offset-mm <mm>` 重启生效
- `predict_lead_scale`（当前 1.0）：预测提前量缩放，只缩放 `(帧龄 + latency_ms)`；改 `params.json` 或加 `--predict-lead-scale <S>` 重启生效
- `mcu_latency_ms`（当前 5.0）：串口/单片机接收处理延迟(ms)。在缩放后的超前量上**额外叠加**（不受 `predict_lead_scale` 缩放）：`latency_s = (帧龄 + latency_ms) × predict_lead_scale + mcu_latency_ms`；CLI `--mcu-latency-ms` 可调，启动日志 `[AIM]` 会打印
- `aim_comp_enable` / `aim_comp_sign`（当前 1 / 1）：实测距离-落点曲线（见上表）。曲线本身已包含竖直下坠；当前 `bullet_v0_mps=18.01` 但 **`gravity_mps2=0`**（v0 只用于飞行时间超前、不加重力项），所以不重复；若把 gravity 改回 9.80665，需重拟合竖直残差。关闭用 `--no-aim-comp` 或 `aim_comp_enable: 0`
- `aim_comp_range_offset_m`（当前 0.645）：炮口前伸量。查表用 `EKF 原点→目标距离 − 该值` = 炮口→装甲板距离；设 0 时直接按 EKF 距离查表（曲线在更远约 0.645m 处取值，远距离补偿更大）；如果你们的距离本来就是从相机/云台原点量的，把它设 0
- `bullet_v0_mps` **当前 18.01**（实测）、`gravity_mps2` **当前 0.0**：**只启用飞行时间超前**，重力项关闭（竖直仍由实测经验补偿负责，避免双重补偿）。若改为 9.80665 启用重力/阻力，需重新拟合竖直经验项
- `fire_tol_ratio`（0.35）/`fire_face_min_cos`（0.6）：开火窗口按距离自适应（`atan(0.35*ARMOR_PLATE_*/d)`）+ 预测命中时刻的面朝门限；`ARMOR_PLATE_WIDTH_M=0.135/HEIGHT=0.125` 在 common.h，按考核靶尺寸修改
  - 本机实测初速 **18.01 m/s**；枪口离地约 **350 mm**，与相机/云台原点近似同高 → 不需要额外竖直偏移，PnP 测得的相对高度 + 下坠修正即可。**当前 systemd 未加 `--v0`（弹道补偿关闭）**；要开加 `--v0 18.01`（纯重力；空气阻力 `--drag-k` 待标定）。注意开之前确认 aim.cpp 的下坠符号修复已生效
- `camera_fps` 参数默认仍是 30，但本分支在 Jetson 上以 `--fps 120 --exposure 10000` 运行（见「开机自启动」）；旧 USB 线在 40/60fps 会触发 USB3 reset，换线后才放开
- 本分支根目录**没有 `main.py`**（Gitee 源仓库的 Python 拷贝在 `src/main.py`，与 C++ 不同步）；上板以 C++ 为准
- `[TRK]` 调试行：`cpp/src/main.cpp` 搜索 `[TRK]` 可整段删除

## 管线概览

1. **取流**：海康 MV-CS016-10UC，1440×1080 BayerRG8，`target_fps` 参数默认 30（限速防 USB3 endpoint halt / device reset）；**本分支在 Jetson 上以 `--fps 120 --exposure 10000` 运行**（约 98fps；换新 USB3 线后；曝光 10ms → 上限 ~100fps），手动曝光/增益/Gamma、手动白平衡
2. **检测**：YOLO11n-pose（4 个角点 + 类别），TensorRT FP16，letterbox 640/768
3. **角点细化**：`refine_corners` —— 4 种二值化（adaptive/otsu_inv/otsu/canny）→ 轮廓 → minAreaRect → 面积/位移/边长代价筛选，通过则用细化四边形
4. **PnP**：解装甲板位姿 & 外法线 yaw，带重投影误差
5. **整车 EKF**：8 维状态 `[cx,vx,cy,vy,cz,vz,yaw,ω]`；每块板自己的慢变量 `plate_dz / plate_da`；半径学习；马氏距离编号匹配；重投影误差加权观测噪声
6. **IMU 参考系补偿**：下行 29 字节四元数帧（921600），四元数 → 参考系旋转/平移
7. **瞄准/开火**：`aim_from_result`、`angle_delta_from_imu_reference`、`fire_decision` + `FireArbiter`；**C++ 版**新增 `aim_pipeline`：本帧观测板（锚点）沿「中心平移 + 圆弧转动」外推到「帧龄 + 处理延迟 + 弹丸飞行时间」，再补重力/空气阻力下坠（`--v0` / `--latency-ms` / `--drag-k`，`target_lost_s` 丢目标停火）。详见 [`cpp/docs/TRACKING_OPT.md`](cpp/docs/TRACKING_OPT.md)
8. **输出**：上行 19 字节串口帧（fire / yaw Δ / pitch Δ / yaw ω / pitch ω / t_ms / CRC16 / 0D 0A）
9. **推流**：HTTP 8080，`/` 看 HTML，`/stream` MJPEG

## 环境（Jetson Xavier NX 8G / Orin Nano）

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

### 1. 克隆

```bash
git clone https://gitee.com/lyc0r1s/ArmorVision.git
cd ArmorVision
```

> 仓库已包含 `best.pt` 与 `best.onnx`（YOLO11n-pose），**不含** TensorRT 引擎 `*.engine`（绑定 GPU 架构，需在目标板上构建，见「模型与引擎」）。克隆后大小约 100 MB，其中 `deploy/samples` 的 40 张实拍样本占 ~21 MB。

### 2. C++（推荐，Jetson 主力）

```bash
# 编译（只编译一次；改了代码后重新 make 即可）
cd ArmorVision/cpp
mkdir -p build && cd build
export PATH=/usr/local/cuda/bin:$PATH
cmake .. -DCMAKE_BUILD_TYPE=Release -DHAVE_MVS_SDK=ON
make -j$(nproc)        # 本分支 CMake 已含 sm_72 + sm_87（手加）；只编 Orin 可改 CMAKE_CUDA_FLAGS

# 运行（在仓库根目录，模型/内参/外参按相对路径找）
cd ../..
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
./cpp/build/bin/armor_vision \
    --port /dev/ttyTHS0 --baud 921600 \
    --stream 8080 --onnx best.onnx --engine best_cpp_768.engine \
    --v0 25 --latency-ms 10
```

常用参数：`--port` `--baud` `--stream PORT` `--engine` `--onnx` `--no-imu` `--show` `--max-frames`
`--fps` `--exposure` `--gain` `--no-refine` `--no-hud` `--stream-every`
`--v0`（弹丸初速 m/s，**0=关弹道（默认）**） `--latency-ms` `--drag-k`
（`--engine` 文件不存在时，会用 `--onnx` 现场构建；更多参数见 [`cpp/README.md`](cpp/README.md)）
> 上面的 `--v0 25` 只是示例（打开飞行时间+重力补偿）；当前默认 `bullet_v0_mps=0`，飞行时间/重力不生效，只有帧龄+延迟外推。

后台运行（或直接用 systemd，见下）：

```bash
setsid nohup ./cpp/build/bin/armor_vision --port /dev/ttyTHS0 --baud 921600 \
    --stream 8080 --onnx best.onnx --engine best_cpp_768.engine > /tmp/cpp768.log 2>&1 < /dev/null &
disown
```

### 3. Python

```bash
cd ArmorVision
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
python3 src/main.py --stream 8080 --no-show      # 本分支 Python 拷贝在 src/main.py（较旧，上板以 C++ 为准）
```

### 4. 纯 CPU 跑验证程序（不需要相机与 TensorRT）

```bash
cd ArmorVision/cpp
g++ -std=c++17 -O2 -Iinclude tests/test_track.cpp src/tracker.cpp src/aim.cpp -o /tmp/test_track
/tmp/test_track
```

其余 4 个程序与实测参考见 [`cpp/tests/README.md`](cpp/tests/README.md)。

### 推流地址

```
浏览器： http://<jetson-ip>:8080/
MJPEG：  http://<jetson-ip>:8080/stream
```

（Jetson 经 USB-C NCM 接 PC 时为 `192.168.55.1`；拔掉 Type-C 后 NCM 网络不可用。）

---

## 模型与引擎

仓库自带 `best.pt`（PyTorch 权重）与 `best.onnx`（ONNX，可直接喂 TensorRT），均为 YOLO11n-pose（训练 imgsz=640 / 576 / 512 中 mAP50-95 最优为 640）。
`best_fp16.engine` 是上游台式机（x86）导出的引擎，**绑定 GPU 架构，Jetson 上不能直接用**，因此不入库。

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
>
> 文件校验（SHA-256）：`best.onnx` `a739a0f757438c1c9c6e83c8449723d4340b23dafc91b68c8183912827b39a23`，`best.pt` `761688267d97a181e6233fc6459e084d3a96bd6f3cce6507de4290084674392c`。

## 数据协议

- **下行（主控→视觉）**：29 字节 IMU 四元数帧 `5A A5 | seq | t_us | q(16B) | ref_id | flags | CRC16 | 0D 0A`（CRC 覆盖前 25B）
- **上行（视觉→主控）**：**19 字节** `A5 5A | fire | yaw_i16 | pitch_i16 | yaw_omega_i16 | pitch_omega_i16 | t_ms_u32 | CRC16 | 0D 0A`
  - 角度：`int16 = round(rad × 10000)`，角速度：`int16 = round(rad/s × 1000)`，CRC-16/CCITT-FALSE 覆盖前 15 字节
- 详见 `视觉上行帧格式_19字节.md` 与 `视觉串口协议_发给主控.md`

## 性能参考（Jetson Xavier NX 8G，refine on，IMU 正常）

### 2026-12 调优前（旧基线）

| 场景 | FPS |
|---|---|
| USB3 + `best_cpp_640.engine` | 35 ~ 40（当时未限速） |
| USB3 + `best_cpp_768.engine` | 28 ~ 33 |
| USB2（480M）+ 30fps 限速 + 640 引擎 | 30 |
| USB2 + 30fps 限速 + 768 引擎 | 21 ~ 28 |

- trtexec 推理耗时：640 引擎 ≈ 7.13 ms，768 引擎 ≈ 9.57 ms（GPU compute mean）
- 当时把相机 `target_fps` 固定 30：更高帧率会让 USB3 流量超出稳定范围，触发 `tegra-xusb` endpoint halt / device reset

### 2026-12 调优后（链路性能优化）

> **两条真机约束**：① 曝光保持 **11000 us** 不砍（降曝光伤识别）；② 相机帧率锁 **30 fps** 不开（不锁会 USB3 溢出触发 `tegra-xusb` endpoint halt / device reset）。
> 实测放宽这两项只多 1~2 fps，属于换识别效果换帧率的错误方向——**已撤回**。（这是 Gitee main 的结论；**本分支当前运行参数是 `--fps 120 --exposure 10000`**（`--v0` 未加 = 弹道补偿关闭），实测 ~98fps，见下「本分支在 Orin Nano 上的实测」。）帧率余量全部来自下列计算链路优化。

调优点（C++ 主程序，Python 版未改）：
- 预处理改 OpenCV 整型快速路径（resize → copyTo 画布 → cvtColor → convertTo 1/255 → 逐行去交织成 CHW），去掉逐像素 float 循环与每帧新建 Mat
- 检测器 pinned host 内存 + 私有 CUDA stream（`cudaMemcpyAsync` + `enqueueV3(stream)` + 流同步），替代 pageable 内存的隐式同步拷贝
- 后处理置信度先扫最大值（空帧直接 return）、`nth_element` 取 Top-512 再排序、栈数组 `kp[4]`
- 角点细化零堆分配（复用缓冲/固定数组）、积分图 + 固定 4 槽位、Top-3 插入选择不再 sort
- PnP 固定尺寸 Eigen（8x3 闭式正规方程）、枚举阶段提前返回错误门限已移除、solvePnP 精修后判门限（与 Python 完全一致）
- 取流独立线程（双缓冲 latest-frame），主线程检测；推流无客户端不编码、默认 640/quality 60、每 3 帧一次；HUD 可按需关（**本分支 `params.json` 设 `enable_hud=1`**，画面上会叠加文字 + matched 板的预测框）
- 串口 poll 复用缓冲 + `memchr`；`camera.read` 零拷贝（取流线程 clone 一次）
- CMake 去掉 `-ffast-math`（`std::isfinite` 不能被优化掉）
- **TensorRT 异步流水（2026-12 新增）**：`detector.submit()` 提交一帧后不等 GPU，主循环立刻用上一轮已收回的检测框跑 refine/PnP/EKF/瞄准，GPU 推理与 CPU 链路重叠；`collect_ready()` 用 `cudaStreamQuery` 非阻塞取结果（`detect()` 保留为同步包装）。**不动曝光 11000 us、不动 30 fps 帧率锁**——所以 fps 上限仍是 30（追不上 Intel OpenVINO 方案的 60，那是 x86 强单核 + 不锁帧相机），收益是单帧耗时从 `推理+CPU` 压到 `≈max(推理, CPU)`、不丢帧、帧龄变小（本分支以 `--fps 120 --exposure 10000` 运行，约 98fps，GPU 侧 `det` 墙钟 ≈10.2ms 是限制项）
- **GPU 预处理（2026-12 新增）**：`cpp/src/preprocess.cu` 用一次 CUDA kernel 完成 letterbox 双线性 + BGR→RGB + /255 + CHW（`Config.preprocess_gpu` 默认开，`--cpu-preprocess` 回退）。CPU 预处理（6~10ms）搬 GPU 后 CPU 只剩 memcpy 命令 + kernel launch；HUD 默认关（**本分支已改为 `enable_hud=1` 打开**）、`[FPS]` 日志新增 `cam=`（相机实际送帧）与 `loop`（单帧墙钟）。真机一键验证：`bash cpp/scripts/bench_jetson.sh`

实测（M5 单核等价参考；Jetson NX 上 PnP≈0.5-0.8ms、refine≈4ms 级别）：refine 7/7 帧与 Python 逐像素一致（maxdiff 0.000px），PnP 7/7 有效解。
上板需：`sudo nvpmodel -m 0 && sudo jetson_clocks`、USB3 5Gbps 链路（`lsusb -t` 看 5000M）、换好线/供电；`best.engine` 必须在本板用 `trtexec --onnx=best.onnx --fp16 --memPoolSize=workspace:1024MiB` 重建。
调参详见 [`修改文档.md`](修改文档.md) 第一轮与 [`cpp/docs/TRACKING_OPT.md`](cpp/docs/TRACKING_OPT.md)。

### 本分支在 Orin Nano 上的实测（768 引擎，USB3 5000M，IMU LIVE，HUD 开）

| 场景 | FPS | loop | det(墙钟) | refine | pnp | ekf/aim |
|---|---:|---:|---:|---:|---:|---:|
| `--fps 90`，有目标（1~2 块板） | **89.2~89.6**（cam≈89.4） | 6.4~7.8 ms | 11.2 ms | 2.4~3.3 ms | 0.3~0.6 ms | 0.1/0.1 ms |
| `--fps 90`，无目标 | 89.4~89.9 | 3~4.4 ms | 11.2 ms | 0 | 0 | 0 |
| `--fps 60`，有目标 | 57.7~59.3 | 6.4~7.5 ms | 11.2 ms | 2.5~3.7 ms | 0.3~0.5 ms | 0.1/0.1 ms |
| `--fps 120 --exposure 10000`，无目标 | 97.8~98.0（cam≈98） | 3.2~3.8 ms | 10.2 ms | 0 | 0 | 0 |
| `--fps 120 --exposure 10000`，有目标（1 块板） | 98.1~98.2 | 4.7~5.2 ms | 10.2 ms | 1.5~1.8 ms | 0.3 ms | 0.1/0.1 ms |

- `det` 是「submit→collect」的墙钟（含与 CPU 段的重叠），不是纯推理；纯 GPU compute：768 引擎 ≈ 9.57 ms、640 ≈ 7.13 ms（trtexec）
- 曝光 11000 us 时帧率上限 ≈ 1/0.011 ≈ 90.9 fps；当前部署用 `--exposure 10000`（上限 ≈100fps，实测 98fps）
- 90/60fps 连续跑时新 USB3 线仍有偶发 `reset SuperSpeed`（程序能继续跑）；旧线 40/60fps 约 1 分钟 reset

## 开机自启动（systemd）

`/etc/systemd/system/armor_vision.service`（本分支在 Jetson 上的实际配置，仓库目录 `~/ArmorVision_gitee`）：

```ini
[Unit]
Description=ArmorVision C++ Gitee (armor_vision)
After=local-fs.target

[Service]
Type=simple
User=jyu
Group=jyu
WorkingDirectory=/home/jyu/ArmorVision_gitee
Environment=MVCAM_COMMON_RUNENV=/opt/MVS/lib
Environment=LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib
ExecStartPre=/bin/sleep 15
ExecStart=/home/jyu/ArmorVision_gitee/cpp/build/bin/armor_vision --port /dev/ttyTHS0 --baud 921600 --stream 8080 --engine best_cpp_768.engine --fps 120 --exposure 10000
Restart=always
RestartSec=5
StandardOutput=append:/tmp/gitee_auto.log
StandardError=append:/tmp/gitee_auto.log

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable armor_vision
sudo systemctl start armor_vision
```

常用：`systemctl status armor_vision` / `sudo systemctl restart armor_vision` / `tail -f /tmp/gitee_auto.log`

> 本机还保存了一份旧配置，指向我们自己的版本（`~/ArmorVision`，`/tmp/cpp768.log`）：`armor_vision_ours.service`（未启用）。
> 切回：`sudo systemctl disable armor_vision && sudo systemctl enable --now armor_vision_ours`

> 已知局限：相机 USB 链路 reset 时进程还活着但不出帧，`Restart=always` 不会触发——需要看门狗（日志长时间不更新就重启），尚未合入。

## 已知问题 / 排障要点

- **USB3 相机 reset**：`tegra-xusb … WARN Set TR Deq Ptr cmd failed` → `usb 2-1.x: reset SuperSpeed` → `MV_CC_GetOneFrameTimeout` 卡死 → 推流只剩最后一帧。30fps 限速能缓解；根治等换 USB3 数据线。详细见 `JETSON_DEPLOY.md`
- **`kill -9` 会锁相机 U3V**（MVS 枚举不到，只能物理重插）；请用 `SIGTERM`/`systemctl stop`
- **IMU STALE**：先看 `/dev/ttyTHS0` 有没有字节（`python3 -c "import serial;..."`），`good=0` 说明 C 板没发 / 波特率不对 / 线松
- **外参 t 读错**：旧代码 `find("t_camera_to_gimbal_m")` 会先命中 `convention` 描述；已改为带引号的 key 查找
- **EKF 整车被学歪**：`plate_da/dz` 慢变量在编号错配时会把整车模型带偏；已收紧限幅（4° / 8cm）、关闭半径学习、顶到限幅即 reset tracker
- 更完整的排障表见 `JETSON_DEPLOY.md` 第 6 节

## 相关文档

- [`修改文档.md`](修改文档.md) — 相对上游的全部修改（帧率调优 + 跟踪/瞄准优化 + 文档测试）
- [`JETSON_DEPLOY.md`](JETSON_DEPLOY.md) — 部署流程、排障、历史提交
- [`视觉串口协议_发给主控.md`](视觉串口协议_发给主控.md) — 双向协议
- [`视觉上行帧格式_19字节.md`](视觉上行帧格式_19字节.md) — 19 字节上行帧详解
- [`cpp/README.md`](cpp/README.md) — C++ 构建/参数
- [`cpp/docs/TRACKING_OPT.md`](cpp/docs/TRACKING_OPT.md) — 步兵场景跟踪/预测/弹道优化说明（改动、验证数据、调参）
- [`cpp/docs/CHANGELOG.md`](cpp/docs/CHANGELOG.md) — 相对上游的逐文件修改记录
- [`cpp/tests/README.md`](cpp/tests/README.md) — 纯 CPU 验证程序
- [`deploy/README.md`](deploy/README.md) — 引擎导出与压测

（本仓库是 upstream `wwyyzz111/ArmorVision` 的优化版本：链路性能调优（不砍曝光、不放开帧率锁）+ 步兵场景跟踪/瞄准优化。相对上游的全部修改见 [`修改文档.md`](修改文档.md) / [`cpp/docs/CHANGELOG.md`](cpp/docs/CHANGELOG.md)，跟踪/瞄准优化细节见 [`cpp/docs/TRACKING_OPT.md`](cpp/docs/TRACKING_OPT.md)。）

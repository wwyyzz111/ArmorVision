# 修改记录（相对上游 ArmorVision）

本仓库基于 `https://github.com/wwyyzz111/ArmorVision`，本文档记录相对上游的**全部修改**，按三块：
1) Jetson Xavier NX 链路性能调优（`d39b25c`，**不砍曝光 / 不放开帧率锁**）；2) 步兵场景跟踪/预测/瞄准优化；3) 文档与测试；4) TensorRT 异步流水（不碰曝光/帧率锁）。

> 所有改动都在 `cpp/`（C++ 版，Jetson 部署主力）；Python 版 `main.py` 保持上游原样，**两套管线目前不一致**。

---

## 一、Jetson Xavier NX 链路性能调优（上游 d39b25c 已包含；2026-12-22 已撤回曝光/帧率锁改动）

| 文件 | 改动 |
|---|---|
| `cpp/src/camera.cpp` | **保持 target_fps=30、曝光 11000 us**（2026-12-22 更正：初版误改为 90 / 5000，真机证实降曝光伤识别、不限速触发 USB3 reset，且只多 1~2 fps，已撤回）；`read` 零拷贝（取流线程 clone 一次） |
| `cpp/src/detector.cpp` | pinned host 内存 + 私有 CUDA stream（`cudaMemcpyAsync` + `enqueueV3(stream)` + 流同步）；预处理改 OpenCV 整型快速路径（resize → copyTo → cvtColor → convertTo 1/255 → 逐行去交织 CHW），去掉逐像素 float 循环；后处理置信度先扫最大值、`nth_element` 取 Top-512、栈数组 `kp[4]` |
| `cpp/src/refine.cpp` | 角点细化零堆分配（复用缓冲/固定数组）、积分图 + 固定 4 槽位、Top-3 插入选择 |
| `cpp/src/solve_pnp.cpp` | PnP 固定尺寸 Eigen（8x3 闭式正规方程）；枚举阶段提前返回的错误门限移除，solvePnP 精修后判门限（与 Python 一致） |
| `cpp/src/main.cpp` | 取流独立线程 + 双缓冲 latest-frame；推流无客户端不编码、默认 640/quality 60、每 3 帧一次；HUD 可关 |
| `cpp/src/serial.cpp` | 串口 poll 复用缓冲 + `memchr` |
| `cpp/CMakeLists.txt` | 去掉 `-ffast-math`（`std::isfinite` 不能被优化掉） |
| `cpp/config/params.json` | 新增 `camera_fps / exposure_us / gain_db / refine_mode / stream_every / enable_hud`（**默认值 `camera_fps=30`、`exposure_us=11000`**，不改动相机曝光/限速） |

实测参考（Jetson Xavier NX 8G）：调优前 28~40 fps；30 fps 限速 + 11 ms 曝光下相机出帧上限即 30 fps，单帧计算耗时按优化项逐条下降、丢帧减少（具体 ms 以真机分项日志为准）。本机（M5 单核等价）refine 7/7 帧与 Python 逐像素一致（maxdiff 0.000 px），PnP 7/7 有效解。

### 1.1 TensorRT 异步流水（2026-12-22 新增，仍不碰曝光 / 帧率锁）

- `cpp/include/detector.h` / `cpp/src/detector.cpp`：新增 `submit(bgr)`（预处理 + H2D + `enqueueV3(stream_)` + D2H，**不同步**）、`collect_ready(out)`（`cudaStreamQuery` 非阻塞查询，算完才做后处理）、`busy()`；`detect()` 改为 `submit` + 轮询 `collect_ready` 的同步包装，行为不变。
- `cpp/src/main.cpp`：主循环把「提交」和「收回」拆开——拿到帧先 `submit`，本轮 refine/PnP/EKF/瞄准用上一轮已收回的 `det_result`；GPU 算当前帧时 CPU 跑整段链路；循环开头/末尾 `collect_ready` 收结果；拿不到上一轮框（首帧/卡顿）回退同步 `detect()`。**不持 `det_mtx` 嵌套取 `cap_mtx`**，无锁序死锁风险（异步路径全部在 `cap_mtx` 解锁之后）。
- 代价：检测框比输入帧晚一帧（由 EKF 帧龄/预测补偿）；`pending_` 为真时不得重复 `submit`（私有 `det_inflight` 保证）。
- 预期：单帧墙钟 `推理 + CPU` → `≈ max(推理, CPU)`，30 fps 相机下体现为不丢帧、帧龄变小；**fps 上限仍是 30**（相机锁 30 + 曝光 11 ms），追不上 Intel OpenVINO 60 fps 的根因是：Jetson ARM Cortex-A57 单核弱（CPU 段 10~12 ms）+ 相机 30 fps 天花板。

### 1.2 GPU 预处理 + HUD 默认关 + 真机诊断（2026-12-22 新增，仍不碰曝光 / 帧率锁）

- `cpp/src/preprocess.cu`（新增）：`letterbox_bgr2rgb_chw_kernel`，一次 kernel 完成 letterbox 双线性 + BGR→RGB + /255 + CHW；host 包装 `gpu_preprocess()`。
- `cpp/include/detector.h` / `cpp/src/detector.cpp`：`Config.preprocess_gpu`（默认 true）；`src_device_` 原图 device 缓冲（`cudaMallocPitch` 惰性分配）；`submit()` 分流 GPU/CPU——GPU 路径 `cudaMemcpy2DAsync(H2D 原图) + kernel(直接写模型 device 输入)`，不再经 `input_host_`；CPU 回退路径把 `cvtColor + convertTo + 去交织` 合并成一次遍历。
- `cpp/src/main.cpp`：`enable_hud` 默认改 false；`--cpu-preprocess` 回退开关、`preprocess_gpu` 配置项；启动打印实际生效参数；`[FPS]` 行新增 `cam=`（相机实际送帧）与 `loop`（单帧墙钟 ms）。
- `cpp/scripts/bench_jetson.sh`（新增）：真机一键满频→查 USB3→编译→GPU/CPU 预处理各跑 N 秒→汇总。
- 原因：CPU 段（预处理 6~10ms + HUD 3~6ms）是 ARM 单核上逼近 33ms 帧预算的主因；预处理搬 GPU 后 CPU 只剩 memcpy 命令 + kernel launch（<0.2ms）。

---

## 二、步兵场景跟踪 / 预测 / 瞄准优化（本仓库新增）

### 2.1 跟踪器 `cpp/src/tracker.cpp` + `cpp/include/tracker.h`

| # | 改动 | 解决的问题 |
|---|---|---|
| 1 | **初始化角固定 0** + 首帧 6 次 `apply_update` | 初始化拿观测 yaw 当状态 yaw，`yaw + id·90°` 板身份错位；reset 后 yaw 滞后约 90°，要 10 帧才收敛 |
| 2 | **匹配只取马氏距离最小**（撤回 `preferred_id` 锁板） | 偏好上一帧的板会把转过 90° 的观测硬挂到旧板，角度量测注入 90° 跳变，ω 被甩到 **-13.7 rad/s** |
| 3 | **慢变量学习门控**：`learn_frames_ < 30` 冻结 + 残差 `|r| > 0.02` 不学 + 限幅检查放到钳位后 | `plate_da` 正反馈学歪到 -3.4°；`plate_dz` 在高速切换时瞬态顶限幅触发 reset |
| 4 | **观测锚点** `anchor_id_/anchor_pos_/anchor_valid_` | 预测起点应是本帧实测板位，不是滤波后状态（有滞后、误差会累积） |
| 5 | **有效角速度** `omega_eff_`（同板相邻帧角度差分 0.3 + `x_[7]` 0.7） | 换板帧 `x_[7]` 被量测拉偏 |
| 6 | **自适应 Q（NIS）** `q_scale = clamp(nis/4, 0.25, 4)`，观测噪声 `R /= q_scale` | 急停/急转单帧新息突然变大，固定 R 跟不上 |
| 7 | **预测接口** `predict_position(id, dt)` / `predict_displacement` | `dt==0` 曾返回零向量；非锚点板误用锚点位置（误差 4.3°） |
| 8 | **`predict_anchor_plate(dt)`**（新） | 瞄准点 = 发射瞬间正对相机的板转 dt 后的位置（锚点板圆弧外推），旧接口相当于延后发射 |
| 9 | **`anchor_plate_angle()`**（新） | 角度起点由锚点实测位置反推，避免 EKF yaw 相位滞后把切向方向转偏 |
| 10 | **`center_velocity_clean()`**（新） | 中心位置一阶差分抑制小陀螺下中心速度的零点漂移 |
| 11 | 暴露 `last_measurement_time()` / `last_timestamp()` / `has_anchor()` / `anchor_position()` / `angular_velocity()` / `last_matched_id()` / `state_position()` | 开火判定与调试 |

### 2.2 瞄准 `cpp/src/aim.cpp` + `cpp/include/aim.h`

- 新增 `aim_pipeline(track, tracker, quat, latency_s, v0, gravity, drag_k, target_dt_floor_s, …)`：
  帧龄/延迟 → 飞时迭代（5 次，`|Δt|<1e-4` 收敛）→ 重力/阻力下坠 → 相对当前 IMU 姿态的 yaw/pitch 增量。
- 新增 `ballistic_drop(horiz, fly, v0, g, drag_k)`：`0.5·g·t² + (1/3)·k·v0·t³`（线性阻力近似，`k` 由 >5 m 射程标定）。
- 兼容包装 `angle_delta_from_imu_reference_predict(...)` 保留；旧 `angle_delta_from_imu_reference` 不动。

### 2.3 主循环 `cpp/src/main.cpp`

- CLI：`--v0`（弹丸初速，0=关弹道）、`--latency-ms`（固定处理延迟，默认 10）、`--drag-k`（阻力系数，默认 0）。
- `params.json` 新增并读取：`bullet_v0_mps / latency_ms / drag_k / target_lost_s`（命令行优先级更高）。
- 帧龄 = `monotonic_seconds() - timestamp`，与固定延迟一起进 `aim_pipeline`。
- **丢目标停火**：`obs_age = timestamp - tracker.last_measurement_time()`，超过 `target_lost_s`（默认 0.25 s）则 `should_fire=false`。
- TX 调试行追加 `fly=…ms age=…ms rng=…m obs=…ms`。

### 2.4 常量 `cpp/include/common.h`

- `MAX_PREDICT_DT` 0.1 → 0.5（3 m@25 m/s 飞时已 0.12 s）。
- `OMEGA_DECAY_TAU_S`（默认 0）：>0 时预测按 `exp(-dt/τ)` 衰减角速度（停转场景旋钮，实测会压低真值 ω，默认关）。

---

## 三、文档与测试（本仓库新增）

| 文件 | 说明 |
|---|---|
| `cpp/docs/TRACKING_OPT.md` | 跟踪/瞄准优化：改动清单、原理、验证数据、调参指南、已知限制 |
| `cpp/docs/CHANGELOG.md` | 本文件（相对上游的全部修改） |
| `cpp/tests/*.cpp` + `README.md` | 5 个纯 CPU 验证程序（不需要相机与 TensorRT）+ 编译/运行说明 |
| `cpp/README.md` | 补充新参数、预测/弹道配置表、跟踪优化入口 |
| `README.md` | 管线第 7 步、相关文档链接 |

---

## 四、关键验证数据（3 m 合成观测，纯 CPU）

| 场景 | 现在 0.1 s 预测误差 | 不预测基线 |
|---|---|---|
| 小陀螺 2 rad/s + 平移 | 0.052° | 0.229° |
| 小陀螺 8 rad/s | 0.092° | 3.983° |
| 小陀螺 14 rad/s | 0.081° | 5.404° |
| 纯平移 1.5 m/s | 0.017° | 0.210° |

端到端（帧龄 30 ms + 飞时 + 重力，v0=25）：小陀螺 2/8/14 从 2.831/5.539/5.632° → 1.085/0.901/0.763°；
复合机动（小陀螺 8 → 急停 → 反向 4）0.690°（旧瞄准 4.134°）。弹道 3 m@v0=25：fly 0.1200 s（理论 0.1200）、pitch −1.3483°（理论 −1.3490°）。

---

## 五、已知限制

1. **急停（ω 8→0 阶跃）**：首帧按旧 ω 外推，约 2.6°，6 帧内自适应 Q 拉回；要缓解可开 `OMEGA_DECAY_TAU_S`（会压低真值 ω）。
2. **遮挡超 `LOST_TIMEOUT_S`(0.3 s)** 触发 reset，恢复首帧有 0.02~0.14 m 瞬态（5 帧内收敛）；`target_lost_s=0.25` 在该窗口临时停火。
3. **高速切换（2→14 rad/s 阶跃）** 瞬态 1~2 帧 2~3°（无模型突变，未专门优化）。
4. **Python 版 `main.py` 未同步** `aim_pipeline` 与异步流水；上板以 C++ 为准。
5. `sim` 为合成观测（无检测漏检/角点抖动/姿态误差），实机精度以炮位标定与实弹为准。

---

## 六、面向 Xavier NX 的专项优化 + Orin 迁移研究（2026-12-23 新增）

新增两份文档（`cpp/docs/`）：

| 文档 | 内容 |
|---|---|
| `XAVIER_NX_OPT.md` | Xavier NX 专属优化清单：硬件/软件基线（L4T R35.6.0、CUDA 11.4、TRT 8.5.2.2、OpenCV 4.5.4、`MODE_20W_6CORE`）、10 条优化（CPU 调频 1.9 GHz −30%、GPU letterbox kernel、TRT 异步 submit/collect、pinned 双槽零拷贝、大 ROI 降采样 58.6→6.0 ms、框间并行线程池、HUD 外移编码线程、编码线程 nice19+绑核+留核 1440 推流 48→80 fps、`stream_max_width=0`、`has_clients` 门控）、7 条回退项、NX 上还能榨的 1 条（NVJPG 硬编）、实测总表、迁移 Orin 前体检表 |
| `ORIN_OPT_PLAN.md` | Orin 研究（纸面 + 待实测）：Xavier NX / Orin NX 16GB / 8GB / AGX Orin 规格对比；现有 NX 优化在 Orin 上的命运（照旧/重做/重估）；Orin 专属优化按收益排序（DLA v2 离线卸载、Ampere 2:4 稀疏、TF32/BF16、LPDDR5 102.4 GB/s 收益、JetPack 6/TRT 10、NVENC 硬编替代 NVJPG、PVA 不划算）；迁移风险与检查清单；建议实验顺序 |

核心结论：Orin NX 16GB 与 Xavier NX **引脚兼容**（260-pin SO-DIMM）；最大收益在 **CPU**（8 核 A78AE 2.0 GHz vs 6 核 Carmel 1.42/1.9 GHz）→ 预计 loop 7.3→4~5.5 ms、det 11.5→6~8 ms；Orin NX **无 NVJPG 硬件 JPEG**（编码线程绑核优化照旧必要），但有 1× NVDLA v2（20 TOPS，需实测 YOLO Pose 算子覆盖率）与 LPDDR5 102.4 GB/s。

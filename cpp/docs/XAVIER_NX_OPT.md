# 面向 Jetson Xavier NX 的专项优化清单

本文档把 ArmorVision 在 **Jetson Xavier NX 8GB（JetPack 5.1.4 / L4T R35.6.0）** 上做过的优化逐条收拢：每条对应的 NX 硬件特性、代码位置、改前/改后数据、试过但回退的方案，以及**在 Xavier NX 上还能怎么榨**。末尾附 Orin 迁移前先要做的体检（Orin 专属优化见独立文档 `ORIN_OPT_PLAN.md`）。

约束（用户拍板，不可动）：曝光 11000 µs、处理分辨率 1440×1080 原图、`camera_fps` 默认 30。

---

## 1. Xavier NX 硬件/软件基线（真机实测值）

| 项 | Xavier NX 8GB | 对本项目的含义 |
|---|---|---|
| SoC | Tegra X1/T194，6 核 Carmel ARMv8.2-A（64-bit，无 SMT） | CPU 段（refine/PnP/框处理）靠核数 + 频率 |
| CPU 频率 | 默认 `MODE_20W_6CORE` 锁 **1.4208 GHz**；`cpuinfo_max_freq` = **1.9072 GHz** | ⚠ 最大隐藏收益点，见 §2.1 |
| GPU | 384 核 Volta，48 Tensor Core，最高 1.109 GHz | 768×768 INT8 推理 ~11.5 ms，是硬墙 |
| 内存 | 8 GB LPDDR4x 128-bit，**60 GB/s** | H2D/D2H 走统一内存，零拷贝/pinned 很关键 |
| AI 算力 | 21 TOPS INT8（稀疏） | 只用 GPU，DLA/PVA 未启用（见 §4） |
| 解码/编码 | 2× NVDEC、2× NVENC、**1× NVJPG**（硬件 JPEG） | 推流 JPEG 目前走 OpenCV 软编，见 §3.4 |
| 存储 | microSD / eMMC | 引擎加载 ~1 s，不影响帧率 |
| 功耗模式 | 8 个 `nvpmodel` 模式（15W/20W × 2/4/6 核、MAXN 等） | 6 核模式都锁 1.42 GHz，只有 2 核模式给 1.9 GHz |
| 软件栈 | L4T R35.6.0、CUDA 11.4、TensorRT 8.5.2.2、OpenCV 4.5.4、Ubuntu 20.04 | 只有 CUDA 11.4（Ampere 的 TF32/sparse 在 Orin 才有） |
| 温度 | 满载 90 fps 处理 + 推流 39 ℃ | 散热余量极大，调频不怕热 |

> 真机输出（2026-12-23）：`cat /proc/device-tree/model` → `NVIDIA Jetson Xavier NX Developer Kit`；
> `cat /etc/nv_tegra_release` → `R35 (release), REVISION: 6.0, BOARD: t186ref`；
> `nvpmodel -q` → `NV Power Mode: MODE_20W_6CORE (8)`。

---

## 2. 优化清单（按收益排序）

### 2.1 CPU 调频 1.42 → 1.907 GHz（最大收益，−30% 主循环）

**背景**：NX 出厂 `MODE_20W_6CORE` 在 `/etc/nvpmodel.conf` 里给 6 核写死 `MAX_FREQ 1420800`（6 核都这样，2/4 核 15W/20W 模式同样 1.42 GHz）；只有 `MODE_15W_2CORE` 是 1.9072 GHz。所以正常路子只有「2 核 1.9 GHz」，试试发现不稳（见 §3.2）。

**做法**（`cpp/src/main.cpp` `main()` 开头）：程序启动时对每个在线核读 `cpufreq/cpuinfo_max_freq`（1907200），直接写 `cpufreq/scaling_max_freq`。**sysfs 这层绕过 nvpmodel 的模式锁，且 nvpmodel 重启/切换不会把它改回去**（除非重新 `nvpmodel -m`）。需要 root，写失败静默跳过（代码对所有 `fopen` 都判空）。

```cpp
for (int c = 0; c < ncpu; ++c) {
    snprintf(maxp, ..., "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
    snprintf(curp, ..., "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", c);
    // 读 cpuinfo_max_freq → 写 scaling_max_freq
}
```

**验证**：

| 指标 | 1.42 GHz（默认） | 1.907 GHz | 变化 |
|---|---|---|---|
| loop | 10.4 ms | **7.3 ms** | **−30%** |
| refine | 3.6~3.7 ms | **2.6 ms** | −29% |
| pnp | 0.7 ms | **0.6 ms** | −14% |
| det（GPU 墙钟） | 11.6 ms | 11.5 ms | 不变（GPU 瓶颈） |
| 不推流 FPS（90 请求） | 85~86 | **86.9** | +1 |
| 温度 | — | 39 ℃ | 余量巨大 |

**注意**：`MODE_20W_6CORE` 名里虽有 20W，但 `EMC MAX_FREQ` 是 1866 MHz 没有限死；如果实测功耗墙触发降频（`tegrastats` 的 `CPU` 频率回落），再考虑 `jetson_clocks` 或换更大功率模式（NX 最大 20W，无 MAXN）。

### 2.2 GPU 预处理（letterbox + 灰度 + 归一 + CHW 单 kernel）

**为什么**：NX 的 Volta GPU 与 CPU 共享 LPDDR4x；把 1440×1080 的 letterbox/归一化放在 CPU 上要 2~3 ms 且吃 CPU 核，而 GPU 此时在等 TRT。

**做法**（`cpp/src/preprocess.cu`）：`letterbox_bgr2rgb_chw_kernel`，16×16 block、grid 覆盖 768×768，**一个 kernel** 从 pinned 的 1440×1080 BGR 直接产出 768×768 RGB CHW float/NHWC 张量，一次 `cudaLaunchKernel`。默认开（`preprocess_gpu=1`），`--cpu-preprocess` 回退。

**验证**（30 fps + 11 ms 曝光）：GPU 预处理 loop 10.1~10.8 ms vs CPU 预处理 13.3~14.4 ms；GPU 上 det 墙钟 31.9~33.3 ms → 27.4~32.3 ms（含重叠，看 loop 更准）。

### 2.3 TensorRT 异步流水（submit / collect 两段式）

**做法**（`cpp/include/detector.h`、`cpp/src/detector.cpp`）：
- `submit_raw(bgr, w, h, step)`：H2D `cudaMemcpy2DAsync` → GPU 预处理 kernel → `enqueueV3` → D2H `cudaMemcpyAsync`，**全异步返回**；
- `collect_ready()`：`cudaStreamQuery` 非阻塞，本帧 GPU 没算完就不阻塞主循环，先做上一帧的 CPU 段；
- 双缓冲槽 `slot_busy[2]` 让「CPU 段处理帧 N-1 的 refine/PnP」与「GPU 推理帧 N」重叠。

**验证**：det 墙钟 11.5~12 ms 与 CPU 段完全重叠；loop 7.3 ms 而 det 11.5 ms 说明主线程实际没在等 GPU。**在 NX 上这是让 90 fps 能跑起来的关键**（串行时一帧 = det 11.5 + CPU 10 ≈ 21 ms → 47 fps）。

### 2.4 零拷贝：pinned 双槽 + `cudaMemcpy2DAsync` 直接送

**为什么**：NX 统一内存 60 GB/s，但页锁（pageable）内存 H2D 要走驱动 staging 拷贝，白白多一次；每帧 `cv::Mat::clone` 还占 CPU。

**做法**（`cpp/src/main.cpp`）：启动时 `cudaMallocHost` 两块 `pin_bytes = 1440×1080×3 × 1.125`（对齐）的 pinned 缓冲；取流线程把最新帧 `memcpy` 进 pinned（行拷贝，支持 stride 对齐），主线程 `detector.submit_raw(pin_buf[slot], ...)` **直接从 pinned 发 H2D**，不 clone、不 copy。

### 2.5 大 ROI 降采样（refine 58.6 → 6.0 ms，本轮前最大收益）

**为什么**：大框（如 310×496）在 1440×1080 上 ROI 达 394×642，ARM 单核 `GaussianBlur(51×51, CV_32F)` 15.6 ms + `findContours` 16.3 ms（3405 个轮廓），4 路串行 41 ms（-O3 后 21~22 ms）。

**做法**（`cpp/src/refine.cpp` `refine_impl`）：ROI 长边 >256 px → `resize(INTER_AREA)` 0.5；>512 px → 0.25；`MIN_CONTOUR_AREA_PX` 按 `scale²` 缩放（60→15）；角点 `/scale` 映射回原图。
**验证**：`method/cost` 不变（0.270 vs 0.269）、角点最大偏差 2.24 px（相对 620 px 对角线 0.3%）；耗时 **58.6 → 6.0 ms**；小框（≤256 px）与原版逐位一致（test_parallel max_diff 0）。

### 2.6 CPU 段并行化：线程池（框间并行，4 路候选串行）

**为什么**：NX 有 6 个 Carmel 核，主线程单核跑 refine 时其余 5 核闲着；但 NX 单核弱（1.42 GHz 的 Carmel），核数比单核频率更值钱。

**做法**：
- `cpp/src/thread_pool.cpp`：固定线程池 `ThreadPool(n_threads)`，worker = `n_threads-1`，**调用线程也参与抢任务**；`parallel_for(count, f)` 有 `t_in_parallel` 重入标记，嵌套自动退化串行（杜绝死锁）；`Job` 带 `active` 计数，`parallel_for` 返回前等所有 worker 离开（防栈上 `Job` 悬空崩溃）。
- `cpp/src/refine.cpp`：`thread_local RefineWork`（4 路 bin/morph/contours 缓冲，替代全局 static `g_work`）；`refine_batch(frame, reqs, res, pool)` 框间并行。
- `cpp/src/main.cpp`：`ThreadPool pool(pool_threads)`；推流开时 `pool_threads = ncpu - 1`（6→5），理由见 §2.8。

**验证**：48 框并行加速 2.77~3.23×；嵌套 `parallel_for` 测试 acc=400 无死锁。
**反例（重要）**：**4 路候选内部并行在 NX 上反而更慢**：refine 3.6→4.0~4.6 ms（parallel_for 调度 + gray 拷贝不划算），已回退；`solve_armor_parallel`（PnP 181 朝向分段枚举）并行 1.90 ms vs 串行 0.71 ms，默认关（`pnp_set_parallel_enabled(false)`）。**NX 上只有「框间」并行有收益。**

### 2.7 HUD 移到推流编码线程（主线程 0 成本）

**为什么**：1440 原图上 4 行 `putText` ~4 ms，90 fps 帧预算 11.1 ms 直接被吃掉 1/3。

**做法**（`cpp/include/stream.h`、`cpp/src/stream.cpp`、`cpp/src/main.cpp`）：
- 主线程只填 `HudSnapshot`（文本行 + 框/角点/四边形/投影点，**原图坐标**）→ `StreamServer::publish(frame, hud)`（~0.8 ms，Mat 头浅拷贝）；
- `encode_loop`（独立线程）先 resize 到 640（推流本来就这样），在 **640 图上画 HUD**（字更清晰、<1 ms）；
- 字号/行距/边距按缩放系数反比 `0.444444 / s`（640 上字号 0.62，1440 上 1.4）；
- 无客户端（`has_clients()==false`）→ 不构造 `HudSnapshot`、不 `copyTo(work_bgr)`：loop 10.4 → 9.1 ms，draw 1.1 → 0.0 ms。

**验证**：HUD on/off 对时序无影响（60 fps 下 59.9~60.1）；90 fps 请求下 HUD on 仍 85~86。

### 2.8 推流编码线程降优先级 + 绑核 + 线程池留 1 核（1440 推流 48 → 80 fps）

**现象**：1440 原图 JPEG 编码 ~14~16 ms/帧（OpenCV 软编**单线程**），编码线程和主循环+worker 抢 6 个核 → 主循环 48 fps、refine 3.4 → 9.6 ms。

**做法**（`cpp/src/stream.cpp` `encode_loop` 开头 + `cpp/src/main.cpp`）：
1. `setpriority(PRIO_PROCESS, 0, 19)` + `sched_setaffinity` 绑最后一个核（`cpu{ncpu-1}`）—— 编码线程被挤到边上，主循环/线程池避开它；
2. 推流开时 `pool_threads = ncpu - 1`（6→5）自动留 1 核给编码 + 系统；
3. 无客户端跳过（同 §2.7）。

**验证**：1440 推流 主循环 48 → **80~83 fps**；refine 9.6 → 3.x ms；640 推流 主循环 83 fps / 推流 82.7 fps；1440 推流 主循环 80~83 / 吞吐 74.6 fps。

### 2.9 1440 原图推流（`stream_max_width=0`）

**做法**：`stream_max_width` 默认 640；`--stream-max-width 0` = 不缩放，直接用 1440×1080 原图编码（录 1440 录像用）。
**代价**：推流吞吐 82.7 → 74.6 fps、主循环 83 → 80~83（编码线程占一核）。**只在录像时开**。
**换 turbojpeg？** 实测只快 2 ms（16 → 13.9 ms/帧），不值得换库。

### 2.10 其它小项

| 项 | 位置 | 说明 |
|---|---|---|
| `has_clients()` 门控推流 | `stream.h` | 无客户端不拷贝、不建快照 |
| `enable_hud` 默认关 | `params.json` | 只有调试/推流时才画 |
| `--show` 在 NX 上默认 false | `main.cpp` | gdm 下窗口不 map，走推流看 |
| `solve_armor_parallel` 默认关 | `solve_pnp.h` | NX 上串行更快（§2.6） |
| `refine_gpu` 默认关 | `refine_gpu.cu` | 单 block kernel 25 万像素 ROI 72 ms，见 §3.3 |
| `--threads N` | `main.cpp` | 默认 `ncpu-1`（推流开）/ `ncpu`（关） |
| 双槽 pinned 对齐 stride | `main.cpp` | 兼容相机行对齐 |

---

## 3. 试过但回退的方案（别再试）

| 方案 | 结果 | 原因 |
|---|---|---|
| `SCHED_IDLE` 给编码线程 | 推流跌到 46 fps | 编码线程被饿死 |
| 4 路候选内部并行 | refine 3.6 → 4.0~4.6 ms | `parallel_for` 调度 + gray 拷贝开销 > 计算量 |
| PnP 并行（`solve_armor_parallel`） | 1.90 ms vs 串行 0.71 ms/次 | 181 朝向枚举计算量太小，线程开销不划算 |
| `MODE_20W_2CORE`（2 核 1.9 GHz） | 22~48 fps 不稳 | 核数掉到 2，线程池/取流/编码全挤 2 核 |
| 砍曝光 / 放开 30fps 锁 | — | 用户拍板：曝光 11000 µs、默认 30 fps 不动 |
| turbojpeg 替代 OpenCV JPEG | 只快 2 ms/帧 | 不值得换库 |
| GPU refine（`--refine-gpu`） | 单 block kernel ROI 25 万像素 72 ms | 大 ROI 下不划算，默认关 |
| CUDA graph | — | 收益不抵复杂度，det 已不是瓶颈 |

---

## 4. Xavier NX 上还能怎么榨（做了评估、没做）

按收益/风险排序：

1. **NVJPG 硬解/硬编 JPEG（推流）**：NX 有 1 个 NVJPG 硬件 JPEG 单元，`GstJpegEnc`/`nvjpeg` 可把 1440×1080 q=60 编码从 15 ms（CPU 单线程）降到 ~2~3 ms 且不占 CPU 核 → 1440 推流可到 ~85 fps 主循环不降。**代价**：换库/换管线（GStreamer 或 nvjpeg API），现状 80 fps 已够录像；收益只在「1440 推流同时要 90 fps 主循环」时体现。
2. **DLA / PVA**：NX 有 2× NVDLA（但 TensorRT 在 NX 上 DLA 只支持 FP16，INT8 不支持；且 768 输入的自定义 Pose 模型算子未必全支持）。预处理/后处理量太小，不值得。
3. **TRT 引擎层**：768×768 → 640×640 或 INT8 动态范围校准会改变检测精度，且「1440 处理分辨率不能变」；模型是用户给定，不动。
4. **关掉 kernel 调度的 `sched_smt` 等**：Carmel 无 SMT，无意义。
5. **`jetson_clocks` + 风扇曲线**：温度 39 ℃ 已很低，没有降频；`jetson_clocks` 会把 GPU/EMC 锁死最高，可能略提 det 抖动，但在 20W 模式会撞功耗墙，不建议默认开。

**结论**：在「1440 处理 + 曝光 11000 + 30fps 默认」约束下，NX 已榨到：不推流 86.9 fps / loop 7.3 ms；640 推流 83 fps；1440 推流 80~83 fps。再往上只有 NVJPG 硬编 1 条路。

---

## 5. 实测总表（2026-12-23，曝光 11000，90 fps 请求）

| 场景 | 主循环 FPS | loop | refine | det 墙钟 | 推流吞吐 | 温度 |
|---|---|---|---|---|---|---|
| 不推流（1.9 GHz） | **86.9** | 7.3 ms | 2.6 ms | 11.5 ms | — | 39 ℃ |
| 640 推流（默认） | 83 | 9.0 ms | — | — | 82.7 fps | 39 ℃ |
| 1440 原图推流 | 80~83 | 8.8~9.2 ms | — | — | 74.6 fps | 39 ℃ |
| 1.42 GHz 对照（不推流） | 85~86 | 10.4 ms | 3.6~3.7 ms | 11.5 ms | — | — |
| 1440 推流修复前 | 48 | — | 9.6 ms | — | — | — |

600 字总结：**NX 上真正值钱的是四件事——调频 1.9 GHz（−30%）、大 ROI 降采样（−89% refine）、TRT 异步流水（det 与 CPU 重叠）、编码线程降级绑核+留核（1440 推流 48→80 fps）**。剩下都是围绕这四件的配套（GPU 预处理、pinned 零拷贝、HUD 外移、`has_clients` 门控）。

---

## 6. 迁移到 Orin 前的体检表

> Orin 的硬件差异和专属优化见 `ORIN_OPT_PLAN.md`，这里只列「从 NX 搬代码/搬设备前必须做」的动作。

| # | 动作 | 原因 |
|---|---|---|
| 1 | **在 Orin 上重新生成 TRT engine**（`trtexec --onnx=best.onnx --int8` 或程序 `--onnx` 自动建） | 引擎绑定 SM 架构与 CUDA/TRT 版本；Xavier Volta + CUDA 11.4 + TRT 8.5 的 `.engine` 不能直接给 Orin Ampere |
| 2 | **重装 MVS SDK**（海康相机驱动/Linux SDK aarch64） | L4T 大版本变了，`libMvCameraControl.so` 依赖的 usbfs/UVC 接口要重装 |
| 3 | **检查 `nvpmodel.conf`** | Orin 的模式表完全不同（10W/15W/20W/25W/MAXN、名字与 ID 都不一样）；`main.cpp` 的调频代码读 `cpuinfo_max_freq` 写 `scaling_max_freq`，逻辑通用但要确认 Orin 上 `cpufreq` 路径仍是 `/sys/devices/system/cpu/cpuN/cpufreq/` |
| 4 | **确认 GPU 频率不被锁** | Orin NX 的 GPU 上限 1173 MHz（Super 版默认模式可能限在低档）；用 `tegrastats` / `cat /sys/devices/gpu.0/devfreq/.../cur_freq` 确认 GPU 真跑满 |
| 5 | **检查内存与工具链** | JetPack 5（CUDA 11.4/TRT 8.4+）或 JetPack 6（CUDA 12.x/TRT 10）；`CMakeLists.txt` 的 CUDA/TRT 路径与 OpenCV 版本 |
| 6 | **重跑一致性测试** | `cpp/tests/test_parallel` 在 Orin 上跑一遍；PnP 并行开关、refine 并行阈值（Orin 单核快得多，`>256 px` 降采样阈值可能要调） |
| 7 | **重校 `pool_threads`** | Orin NX 16GB 是 8 核，`ncpu-1` 逻辑不变；但 Ampere 单核更强，框间并行收益阈值会变（见 Orin 文档） |

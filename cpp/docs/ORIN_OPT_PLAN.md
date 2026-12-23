# Jetson Orin 上的优化研究（相对 Xavier NX）

本文档回答两个问题：**① 现在这套在 Xavier NX 上做的优化，搬到 Orin 后哪些照旧、哪些要改、哪些会失去意义；② Orin 上有哪些 NX 根本没有、值得新开的优化。**
数据来源为 NVIDIA 官方规格页 + 本仓库真机实测（NX 8GB，JetPack 5.1.4）；Orin 侧为纸面分析 + 实验室可验证项，**未在 Orin 实机测过**（标注「需实测」）。

---

## 0. 结论先行

| 结论 | 说明 |
|---|---|
| **可以迁移，且是引脚兼容的** | Orin NX 16GB/8GB 与 Xavier NX 同为 260-pin SO-DIMM（69.6×45 mm），载板不动；JetPack 5.0+ 支持 Orin NX |
| **最大的收益不是 GPU，是 CPU** | Orin NX 16GB：8 核 Cortex-A78AE @2.0 GHz（vs NX 的 6 核 Carmel @1.42 GHz，手调 1.9 GHz）→ CPU 段（refine / PnP / 框处理 / 取流）单核快 ~1.5~2×，**多 2 个核** |
| **GPU 快 ~2.5~4×，但本项目已不是 GPU 瓶颈** | det 墙钟 11.5 ms 里含 H2D/D2H + 768×768 INT8；Ampere 1024 核 + 32 TC @1173 MHz（NX：384 核 + 48 TC @1.1 GHz）→ 预计 det 5~7 ms（需实测）；但 TRT 异步流水里 det 已被 CPU 段覆盖，CPU 变快后 loop 才真正受益 |
| **Orin 独有的新优化** | ① DLA v2 离线卸载（Orin NX 有 1× NVDLA v2，20 TOPS）② Ampere 结构化稀疏（2:4）→ TRT `--sparsity=enable` ③ TF32/BF16 ④ LPDDR5 102.4 GB/s（NX 60 GB/s）→ 零拷贝/大图传输收益更大 ⑤ JetPack 6（TRT 10 / CUDA 12）⑥ PVA v2 离线做前处理（可选，ROI 小） |
| **NX 上已做的，在 Orin 上照旧有效** | GPU 预处理 kernel、TRT 异步 submit/collect、pinned 双槽零拷贝、大 ROI 降采样、框间并行线程池、HUD 外移、编码线程 nice19+绑核、`has_clients` 门控、`stream_max_width` |
| **NX 上已做的，在 Orin 上要重估的** | CPU 调频（`cpufreq` 路径/上限不同）、PnP 并行（串行 vs 并行阈值）、refine 降采样阈值（Ampere 单核快，阈值可能要放宽/收紧）、`pool_threads`（核数变了） |

---

## 1. 硬件对比

| 项 | Xavier NX 8GB | Orin NX 16GB | Orin NX 8GB | AGX Orin 64GB |
|---|---|---|---|---|
| CPU | 6 核 Carmel ≤1.907 GHz（默认锁 1.4208） | 8 核 Cortex-A78AE ≤2.0 GHz | 6 核 A78AE ≤2.0 GHz | 12 核 A78AE ≤2.2 GHz |
| L2 / L3 | 1.5 MB（每核 256 KB）+ 4 MB | 2 MB + 4 MB | 2 MB + 4 MB | 3 MB + 6 MB |
| GPU | Volta 384 核 + 48 TC @1.1 GHz | Ampere 1024 核 + 32 TC @1173 MHz | 同左（1024 核 + 32 TC） | 2048 核 + 64 TC @1.3 GHz |
| AI 算力（INT8 稀疏） | 21 TOPS | 100 TOPS（稠密 50） | 67 TOPS（稠密 34） | 275 TOPS |
| DLA | 2× NVDLA（TRT 只支持 FP16） | 1× NVDLA v2（20 TOPS） | 1× NVDLA v2 | 2× NVDLA v2 |
| 内存 | 8 GB LPDDR4x 128-bit 60 GB/s | 16 GB LPDDR5 128-bit **102.4 GB/s** | 8 GB LPDDR5 128-bit 102.4 GB/s | 64 GB LPDDR5 256-bit 204.8 GB/s |
| 功耗档 | 最大 20W（15W/20W × 2/4/6 核） | 10/15/20/25W + MAXN | 10/15/20W | 15~60W |
| 引脚 | 260-pin SO-DIMM | **同（引脚兼容）** | 同 | 不是（AGX 载板专用） |
| 软件 | L4T R35.6 / CUDA 11.4 / TRT 8.5 / OpenCV 4.5 | JetPack 5（CUDA 11.4/TRT 8.4+）或 JetPack 6（CUDA 12.x/TRT 10） | 同左 | 同左 |

**Ampere 相对 Volta 的架构级差异（对 TRT 引擎有影响）**：
- 第三代 Tensor Core，支持 **TF32**（FP32 矩阵乘以 TF32 跑，无需改模型）、**BF16**、**2:4 结构化稀疏**（INT8 再快 ~1.3×，需 `--sparsity=enable` + 稀疏化权重）；
- 每个 SM 的 FP32/INT8 吞吐显著高于 Volta（这也是 384→1024 核 + 每核 IPC 提升叠加的来源）；
- 统一 L1/共享内存 192 KB（需实测区分），CUDA 侧 `__ldg`/async copy 带宽更好；
- **`NVJPG` 在 Orin NX 上无硬件 JPEG**（与 NX 不同）→ 推流 JPEG 仍走 CPU 软编，`stream.cpp` 的编码线程绑核优化在 Orin 上**依然必要**（除非换 NVENC 硬编 H.264，见 §4.6）。

---

## 2. 现有 NX 优化在 Orin 上的命运

| 优化（`XAVIER_NX_OPT.md`） | Orin 上 | 说明 |
|---|---|---|
| 2.1 CPU 调频 1.9 GHz | **重做** | Orin 的 `nvpmodel.conf` 不同，但 `main.cpp` 的「读 `cpuinfo_max_freq` 写 `scaling_max_freq`」逻辑通用；只需确认 Orin 上 `cpufreq` 路径与 `cpuinfo_max_freq` 读数（A78AE 2.0/2.2 GHz）。建议先跑 `nvpmodel -q` + `tegrastats` 看默认模式给多少 |
| 2.2 GPU 预处理 kernel | **照旧**（需重编） | `preprocess.cu` 与架构无关；在 Ampere 上 L2 更大、带宽翻倍，收益更大 |
| 2.3 TRT 异步流水（submit/collect） | **照旧** | 这是 NX 上让 90 fps 成立的关键；Orin 上 det 更快，重叠窗更窄，但仍保留 |
| 2.4 pinned 双槽零拷贝 | **照旧** | Orin LPDDR5 102.4 GB/s，零拷贝收益只增不减；且 Orin 的 H2D 走统一内存，pinned 仍正确 |
| 2.5 大 ROI 降采样 | **阈值重估** | A78AE 单核快 ~1.5~2×，`GaussianBlur(51×51)`/`findContours` 会变快；`>256 px → 0.5` / `>512 → 0.25` 阈值可能要上调（否则精度损失没换来足够收益）——**需实测** |
| 2.6 框间并行线程池 | **照旧，但核数变 8** | `pool_threads = ncpu - 1`（7）自动适配；单核更强 → 框间并行的边际收益变低，可考虑 `--threads 4~6` 对比；**4 路候选并行/PnP 并行在 Orin 上仍不建议开**（Orin 单核快，线程开销占比只会更大） |
| 2.7 HUD 外移编码线程 | **照旧** | 与硬件无关；Orin 上 90 fps 更容易，HUD 外移仍是零成本 |
| 2.8 编码线程 nice19+绑核+留核 | **照旧（必要）** | Orin NX 无 NVJPG，JPEG 仍软编；1440 推流编码仍 ~15 ms 单线程，抢核问题照旧 |
| 2.9 `stream_max_width=0` | **照旧** | 功能不变 |
| 2.10 `refine_gpu` 默认关 | **可重估** | Ampere 单 block kernel 吞吐高 ~2×，但仍不看好大 ROI；小 ROI/多框时再试 |
| `solve_armor_parallel` 默认关 | **保持关** | Orin 单核快，并行更不划算 |

---

## 3. Orin 专属新优化（按预期收益排序）

### 3.1 DLA v2 离线卸载 TensorRT（最高优先级，Orin NX 有 1× NVDLA v2）

**前提**：JetPack 5/6 的 TensorRT 支持 `--useDLACore=0`，但 **DLA 在 Orin NX 上只支持 1 个核**，且算子集受限（CONV/POOL/ELTWISE/RELU 等；YOLO Pose 的 `GridSample`/`Resize`/`NonMaxSuppression` 等可能 fallback 到 GPU）。
**做法**：
```bash
trtexec --onnx=best.onnx --useDLACore=0 --allowGPUFallback --int8 --saveEngine=best_dla.engine
```
- 若 DLA 能覆盖主干 + 检测头，**GPU 完全空出来给预处理（kernel）与后处理**，det 墙钟可降到 **4~6 ms** 级别（需实测）；
- 不能覆盖的层 `--allowGPUFallback` 自动回落 GPU；用 `trtexec --loadEngine=... --dumpLayerInfo` 看 DLA/GPU 层分布；
- NX 上 DLA 只支持 FP16、不支持 INT8；**Orin 的 DLA v2 支持 INT8**（需实测验证）。
**风险**：Pose 输出头（含 kpt 分支）算子不在 DLA 支持列表 → fallback 多则收益打折；需用真实 `best.onnx` 试。

### 3.2 Ampere 结构化稀疏 + INT8（Orin 有 2:4 稀疏硬件）

- Orin 的 Ampere Tensor Core 支持 **2:4 结构化稀疏**；TRT 8.4+ 给 `--sparsity=enable`，但要求权重已按 2:4 剪枝（需要模型侧用 NVIDIA 的 `ASP`/`SparseML` 做稀疏化训练或事后剪枝）——**本项目 `best.onnx` 是第三方训练的模型，没做稀疏化，直接开 `--sparsity` 无效**。
- 若允许微调模型：用 SparseML 对 YOLO Pose 做 2:4 稀疏后再 TRT 编译，INT8 推理可再快 ~1.3×（需实测），但**这是改模型，超出「只做部署优化」的范围**，列为长期项。

### 3.3 TF32 / BF16 试跑

- Orin 的 Ampere 支持 TF32；`trtexec --fp16` 仍是最稳的；当前引擎是 INT8。**不需要改**，除非 INT8 精度掉 → 用 FP16/TF32 兜底（Orin 上 FP16 算力够，1024 核 + 32 TC 的 FP16 吞吐远高于 NX 的 INT8）。
- 注意：**从 FP16 切回需要重建引擎并重测检测精度**（INT8 校准与 FP16 数值不同）。

### 3.4 LPDDR5 102.4 GB/s 的间接收益

- NX 上 H2D 1440×1080×3 ≈ 4.6 MB/帧，60 GB/s 理论 77 µs，实际受 pinned/对齐影响 ~0.3~0.5 ms；
- Orin 102.4 GB/s → 传输时间减半，且 GPU 预处理 kernel 读帧带宽更高 → **preprocess kernel 时间与 det 墙钟里的 H2D/D2H 段都会缩**；
- 无需改代码，但要重测 `det` 墙钟（看看是不是 H2D 段变成瓶颈占比）。

### 3.5 JetPack 6（CUDA 12 / TRT 10 / Ubuntu 22.04）对比 JetPack 5

- **Orin NX 支持 JetPack 6**（L4T R36，TRT 10 / CUDA 12）：TRT 10 对新算子、INT8 性能与 Ampere 调度有优化，且 2026 年仍在维护；
- **代价**：MVS SDK 需 JetPack 6 版（海康有 aarch64 新包）、OpenCV 需重编或 apt 版、`CMakeLists.txt` 的 CUDA 路径变化、`nvpmodel` 模式表再变一次；
- 建议：**先 JetPack 5 迁移跑通（最快），再评估 JetPack 6 的增益（需实测）**。

### 3.6 推流编码：Orin NX 无 NVJPG → 考虑 NVENC 硬编或保持软编

- Xavier NX 有 NVJPG 硬件 JPEG，Orin NX 没有；**Orin NX 有 1× NVENC（H.264/H.265 硬编）**。
- 现状 1440 JPEG 软编 15 ms 单线程、绑核后主循环仍 80~83 fps，**够用**；
- 若要再榨：推流改 **H.264 硬编（NVENC，经 GStreamer `nvv4l2h264enc`）**，CPU 占用 ~0 → 主循环可回到 86+ fps；代价是浏览器 MJPEG 客户端要换成 rtsp/http-h264，`stream.cpp` 要重写编码后端（工作量中等）。**列为可选长期项**。

### 3.7 PVA v2 离线前处理（可选，收益小）

- Orin 的 PVA v2 可用于图像前处理（去畸变/缩放/颜色转换）并送回内存；对本项目 letterbox+归一化（一个 kernel 已 <1 ms）收益小，不建议投入。

---

## 4. 迁移风险与检查清单

| 风险 | 现象 | 处置 |
|---|---|---|
| TRT 引擎不兼容 | 加载 `.engine` 报 `INVALID_DEVICE` / 反序列化失败 | 在 Orin 上重新生成（`--onnx best.onnx` 首次启动自动建，或 `trtexec`） |
| MVS SDK 缺失/不兼容 | 打不开相机、`libMvCameraControl.so` 找不到 | 装海康对应 L4T 版本的 aarch64 SDK；`camera.cpp` 的枚举接口不变 |
| `nvpmodel` 模式差异 | `nvpmodel -q` 看到的模式名/ID 与 NX 不同，`main.cpp` 调频写 `scaling_max_freq` 失败（权限/路径） | 先看 `cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq`；确认 `scaling_governor` 是 `nvhob`/`ondemand` 哪个；失败静默不影响正确性 |
| GPU 未到最高频 | `tegrastats` 显示 `GR3D_FREQ` 低于 1173 MHz | 默认模式可能限频；`sudo jetson_clocks` 或换 MAXN 模式（Orin NX 16GB 支持 MAXN 25W） |
| OpenCV/CUDA 路径 | `CMakeLists.txt` 找不到 `cuda_runtime.h` / `opencv2` | 用 JetPack 自带路径或 `-DCUDA_TOOLKIT_ROOT_DIR`；OpenCV 可用 `pkg-config opencv4` |
| 线程数/核数 | `pool_threads` 自动取 `ncpu-1`；Orin NX 8 核→7 | 验证 refine/pnp 耗时，按实测调 `--threads` |
| 温度/功耗墙 | 25W 模式长时间跑 90 fps 可能触功耗墙降频 | `tegrastats` 观察；必要时降到 20W 模式或接受轻微降频 |
| 精度回归 | DLA / 稀疏 / TF32 改动后 mAP 或跟踪发散 | 每次换引擎后跑 3 m 合成观测 + 录 45 s 验证锁定率与 PnP err |

---

## 5. 建议的 Orin 实验顺序（最省时间）

1. **拿到 Orin NX 16GB 后先跑通基线**：同仓库、重新生成 engine、`--fps 90 --exposure 11000` 不推流，记录 `[FPS]` 行（loop / det / refine / pnp）和 `tegrastats`（CPU/GPU/EMC 频率）；
2. **对比 NX 1.9 GHz 的数据**：预期 loop 7.3 ms → **4~5.5 ms**（CPU 核数+频率+IPC），det 11.5 → **6~8 ms**；
3. **开 `--stream 8080` + `--stream-max-width 0` 测 1440 推流**：预期主循环 85+、吞吐 80+；验证 §2.8 的绑核优化在 Orin 上是否仍需要（大概率需要）；
4. **DLA 试编**：`trtexec --useDLACore=0 --allowGPUFallback --int8`，看 DLA 覆盖率与 det 墙钟；
5. **JetPack 6 对比**（可选）：同模型同参数再跑一遍，只保留有实测收益的改动；
6. 把最终数字写回本文件「实测补充」一节。

---

## 6. 与 NX 文档的关系

- Xavier NX 侧完整清单、实测数据、回退项：`cpp/docs/XAVIER_NX_OPT.md`
- 通用跟踪/预测优化：`cpp/docs/TRACKING_OPT.md`
- 改动总账：`cpp/docs/CHANGELOG.md`、仓库根 `修改文档.md`

---

## 7. 代码已落地（orin 分支，2026-12-23）

> 分支：`origin/orin`（`main` 保持 Xavier NX 版本不动）。下面的改动**全部是运行时自适应**：
> 同一份二进制在 NX 上行为与 `main` 一致，在 Orin 上自动启用对应优化。

### 7.1 改动清单

| 文件 | 改动 | 平台 |
|---|---|---|
| `cpp/CMakeLists.txt` | 默认同时编 `sm_72`(Volta) + `sm_87`(Ampere) 双架构；`-DCMAKE_CUDA_ARCHITECTURES=87` 可只编 Orin | 构建 |
| `cpp/src/main.cpp` | ① 平台检测（`/proc/device-tree/model`）：Orin 默认 `refine 降采样阈值 = 0/0`（不降采样，精度更高）；NX 保持 256/512。② 新增 `--dlacore N`、`--int8`/`--fp16`、`--refine-gpu-down D1 D2` 参数与 `params.json` 字段。③ 启动打印 `[plat] Orin (Ampere)` / `Xavier NX (Volta)` | 自适应 |
| `cpp/include/detector.h` / `cpp/src/detector.cpp` | `Config` 新增 `dlacore`（>=0 时 build 用 DLA core + `kGPU_FALLBACK`）、`int8`（INT8+FP16 校准 build）。启动时统计 engine 里的 DLA 层并打印 `引擎含 N 个 DLA 层` | Orin |
| `cpp/src/refine_gpu.cu` | 新增 `gpu_refine_roi_multi_ds()`：把原来「单 block 串行」拆成**多 block 分段**（gray→blur→bin→sobel→mag→NMS→4×dilate/erode，每阶段一个 grid launch），并内置降采样（ds=2/4 → 0.5/0.25）。大 ROI 也能吃满 Orin 的 1024 核 | Orin |
| `cpp/include/refine.h` / `cpp/src/refine.cpp` | 新增 `refine_set_downsample(d1,d2)` / `refine_get_downsample()`（原子、可运行时设）；`refine_one_gpu` 改用 `gpu_refine_roi_multi_ds`，Otsu 在最终尺度上算；`score_out4()` 抽公共评分逻辑。GPU refine 路径支持降采样（与 CPU 路径同一套阈值） | 双平台 |

### 7.2 Orin 上机步骤（一条命令一个动作）

```bash
git clone -b orin https://gitee.com/lyc0r1s/ArmorVision.git
cd ArmorVision/cpp && mkdir -p build && cd build
CUDACXX=/usr/local/cuda/bin/nvcc cmake .. -DCMAKE_BUILD_TYPE=Release -DHAVE_MVS_SDK=ON
make -j$(nproc)
# 只想要 Orin 架构: cmake .. -DCMAKE_CUDA_ARCHITECTURES=87 ...
```

```bash
# 1) 纯 CPU 基线(不推流, 90 请求, 曝光 11000)
./bin/armor_vision --no-imu --fps 90 --exposure 11000 \
   --engine best_engine.engine --onnx best.onnx --threads 7
#   -> 看 loop / det / refine / pnp 与 [plat] 行

# 2) DLA 卸载: 先让程序从 ONNX 建 DLA 引擎(Orin NX 1 个 DLA core)
./bin/armor_vision --no-imu --dlacore 0 --engine best_dla.engine --onnx best.onnx
#   -> 启动日志出现 "[TRT] 启用 DLA core 0" 与 "引擎含 N 个 DLA 层"
#   -> 再跑 1) 同参数(引擎已是 DLA 版)对比 det 墙钟

# 3) INT8(可选, 需在 Orin 上重新建引擎; 用噪声占位校准, 精度需用实拍验证)
./bin/armor_vision --no-imu --int8 --engine best_int8.engine --onnx best.onnx

# 4) 推流 + 1440 录像(验证编码线程绑核在 Orin 上照旧必要)
./bin/armor_vision --no-imu --fps 90 --exposure 11000 --stream 8080 \
   --stream-max-width 0 --stream-every 1 --engine best.engine --onnx best.onnx

# 5) GPU refine 实验(Orin 上多 block 版 + 不降采样)
./bin/armor_vision --refine-gpu --refine-gpu-down 0 0 --engine best.engine --onnx best.onnx
```

### 7.3 预期/验证点（待真机填数字）

| 项 | NX 1.9GHz 实测 | Orin NX 目标 | 怎么看 |
|---|---|---|---|
| loop | 7.3 ms | 4~5.5 ms | `[FPS]` 行 |
| det 墙钟 | 11.5 ms | 6~8 ms（DLA 后 4~6 ms） | `[FPS]` 行 det |
| refine（不降采样） | 3.4~3.7 ms（降采样 6ms 前） | 1.5~2.5 ms | `[FPS]` 行 refine |
| 1440 推流主循环 | 80~83 fps | 88~90 fps | `[FPS]` 行 + 推流吞吐 |
| DLA 层数 | — | 引擎日志 `引擎含 N 个 DLA 层` | 启动 stderr |

### 7.4 已知边界

- `--dlacore 0` 只影响「从 ONNX 现场 build」的引擎；已存在的 `best.engine` 是 NX 的 Volta 引擎（sm_72），**在 Orin 上加载会失败** → 必须用 `--onnx best.onnx` 让 Orin 重建，或先在 Orin 上用 `trtexec --onnx best.onnx --useDLACore=0 --allowGPUFallback --int8` 生成。
- INT8 噪声占位校准是**近似**：真实 `best.onnx` 是否能被 `IInt8EntropyCalibrator2` + 0.05 阈值保持一致需要实拍验证（数字检测对量化不敏感，但暗光边缘可能掉框）。如果验证有掉框：用 `--fp16` 重建即可。
- `refine_gpu` 在 Orin 上默认仍**关**（`--refine-gpu` 才开）：需要实测确认多 block 版对大 ROI（394×642）是否 < 2ms。
- 两个平台的默认 `params.json` 是同一份（`camera_fps=30 / exposure_us=11000 / enable_hud=0`），Orin 上同样遵守用户约束。

### 7.5 已做的验证（Xavier NX 上跑 orin 分支，2026-12-23）

| 项 | 结果 |
|---|---|
| 编译 | NX 上 `CUDACXX=/usr/local/cuda/bin/nvcc cmake .. -DHAVE_MVS_SDK=ON && make -j6` 通过（sm_72+sm_87 双架构） |
| 平台检测 | 启动打印 `[plat] Xavier NX (Volta) | refine 降采样阈值 256/512`（自动走 NX 路径，与 main 一致） |
| 主循环 | 90 请求/曝光 11000：`FPS 86.8~87.2, loop 7.0~7.2ms, det 11.5, refine 2.9~3.2` — 与 main 基线（86.9 / 7.3）一致，说明 Orin 改动没破坏 NX |
| `--refine-gpu` 多 block 路径 | 可跑通（无崩溃/无回退报错），但 NX Volta 上 `refine 8.8ms / loop 13ms / FPS 77` 比 CPU 路径（3.0ms/7.1ms/87）**慢** → 印证「GPU 只该留给推理」；默认仍关。Orin 上因 1024 核 + 多 block 复核有效（需真机再测，若仍慢就保持默认关） |
| 未验证 | Orin 上 DLA / INT8 / 不降采样 refine 的实测数字（需拿到 Orin 板按 §7.2 跑） |

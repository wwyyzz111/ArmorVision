# ArmorVision 当前帧率优化说明

> 版本：2026-12-27 混合版  
> 代码：`E:\codex\rm\ArmorVision_perf`（分支 `perf_main_ekf`，最新提交见 `git log`）  
> 部署：Jetson `/home/jyu/ArmorVision_gitee`  
> 目标：在保留 `ac79e8d/main` EKF 逻辑的前提下，恢复 Gitee 版的高帧率流水线。

## 1. 当前实测结果

测试环境：

- 设备：NVIDIA Orin Nano Developer Kit
- CPU：6 核，当前 `nvpmodel` 为 15W，CPU 上限约 1.51GHz
- 模型：`best_cpp_768.engine`，TensorRT FP16，输入 768×768，约 7.8MB
- 相机：1440×1080，目标帧率 120fps，曝光 11000us
- 服务：`armor_vision.service` 单进程运行

实测日志：

```text
[FPS] 79.8 cam=89.8 | loop 12.2ms det 12.3 refine 8.1 pnp 0.4 ekf 0.0 aim 0.0 draw 0.3 pub 0.0 | boxes 1.0 | imu=LIVE good=... bad=...
```

当前画面有目标（`boxes=1`），并且已按要求移除“大 ROI 降采样”和“无客户端跳过编码”两项优化。关键数据：

| 项目 | 当前值 | 说明 |
|---|---:|---|
| 整机 FPS | 约 79.8～82 | 有目标、移除两项优化后实测 |
| 相机实际 FPS | 约 89.8 | 曝光 11ms，理论上限约 90.9fps |
| 检测器耗时 `det` | 约 12.3～12.6ms | GPU 推理墙钟，异步隐藏 |
| 主循环 CPU `loop` | 约 12.2～12.6ms | 有目标时的主线程处理耗时 |
| `refine` | 约 8.1ms | 移除大 ROI 降采样后 CPU 细化耗时 |
| `pnp` | 约 0.4ms | 当前 PnP 枚举走串行 |
| IMU | LIVE | `good` 持续增长，`bad` 偶发 0/1 |

> 当前约 80fps 是**有目标**且移除了大 ROI 降采样 / 无客户端跳过编码后的数据；无目标时的 89.4fps 是上一版记录。大 ROI 降采样被移除后 refine 约占 8.1ms；无客户端跳过编码被移除后，`stream_every=3` 时即使没有客户端也会执行 JPEG 编码。

## 2. 优化目标与边界

### 保留不变

- `main` 版 8 维 EKF：`tracker.cpp`、`tracker.h`
- `main` 版瞄准逻辑：`aim.cpp`、`aim.h`
- `main` 版 EKF 常量与事件处理
- PnP 重投影误差修复：`Kt = K * translation`
- EKF 使用**相机源帧时间戳**更新
- IMU stale 不喂检测、`ref_id` 变化 reset 等输入保护

### 不引入

- Gitee 的 anchor / `predict_anchor_plate`
- `aim_pipeline` / `omega_eff` / `center_velocity_clean`
- 任何在 worker 线程中更新 EKF 的做法
- 把旧检测贴上“当前帧时间戳”的做法

## 3. 帧流水线

当前为“采集线程 + GPU 推理异步 + 主线程 EKF/串口 + 编码线程”四段式：

```text
相机采集线程
  └─ HikCamera::read()
      └─ 写入 2 槽 pinned host 缓冲（保留最新帧，槽位忙则跳过）
          │
          ▼
主循环
  ├─ detector.collect_ready() 取上一帧 TensorRT 结果
  ├─ refine（CPU 线程池；可选 GPU refine）
  ├─ PnP（当前默认串行；Pnp 修复保留）
  ├─ EKF tracker.update(source_timestamp, detections)
  ├─ aim_from_result + angle_delta_from_imu_reference
  ├─ FireArbiter + 19 字节串口帧
  ├─ 每 stream_every 帧：
  │    ├─ 主线程只复制当前帧 + 填 HudSnapshot
  │    └─ StreamServer::publish()
  └─ detector.submit_raw() 把当前帧提交给 GPU（不等待）
          │
          ▼
推流编码线程
  └─ 按需拷贝帧 → 640 宽缩放 → 画 HUD → JPEG → MJPEG 客户端
```

关键点：

- TensorRT 推理在私有 CUDA stream 上异步执行；
- 当前帧提交给 GPU 时，CPU 同时处理上一帧结果；
- 主线程使用的 `frame` 和 `timestamp` 始终来自**同一帧**；
- EKF 更新使用该帧的源时间戳，不使用当前墙钟时间；
- 检测器是单路 in-flight（`pending_`），必须 `collect_ready()` 后再提交下一帧；
- 主循环 `loop` 约 3ms，而 `det` 约 11ms，说明推理和 CPU 段已经重叠。

## 4. 优化项清单

### 4.1 模型 / 引擎

- 使用 `best_cpp_768.engine`，而不是 960 引擎；
- 768 输入模型在 Orin Nano 上当前约 11.1ms，960 模型约 14ms，整机约 70fps；
- 需要 90fps 时使用 768 引擎。

服务启动参数：

```bash
--port /dev/ttyTHS0 --baud 921600 --stream 8080 --engine best_cpp_768.engine
```

### 4.2 相机采集与 pinned 内存

- 采集线程持续读相机，主循环只取最新帧；
- 2 槽 pinned host 缓冲，避免每帧重新分配；
- 检测器通过 `submit_raw()` 直接把 pinned 指针交给 CUDA，减少一次 cv::Mat/CPU 拷贝；
- 槽位有 `slot_busy[]` 保护，检测器正在使用的槽不能被采集线程覆盖；
- 当前参数 `camera_fps=120`、`exposure_us=11000`，实际约 89.4fps。

### 4.3 GPU 预处理

- `preprocess_gpu=1`，用 `src/preprocess.cu` 的 CUDA kernel 完成 letterbox、归一化等；
- 替代原本在 ARM CPU 上较重的整图 resize/letterbox；
- 检测器内有 CPU 预处理回退路径；
- 当前 `refine_gpu=0`，GPU refine 代码保留但暂未开启。

### 4.4 线程池

- `threads=0` 时自动取 `CPU 核数 - 1`；当前 6 核 Orin，因此线程池为 5 个 worker；
- `ThreadPool` 用于 refine 批次并行（按检测框/通道分摊）；
- 当前已移除“大 ROI 降采样”：`refine.cpp` 不再把长边 >256px 的 ROI 缩小 0.5/0.25 倍，始终按原尺寸做 4 路 refine；
- PnP 的 181 朝向枚举也保留了线程池实现，但当前 `g_pnp_parallel_enabled` 默认为 false，走串行；原因是 NX/Orin 上单框枚举约 0.7ms，线程唤醒开销可能大于收益；
- PnP 线程池版本同样保留 `Kt = K * translation` 修复，避免性能合并把旧 PnP bug 带回来。

### 4.5 HUD 移出主线程

- 主线程不再直接 `putText/polylines`，只构造 `HudSnapshot`；
- `HudSnapshot` 包含检测框、角点、refine 四边形、EKF 四块板预测框（浅紫色四边形）和文本；
- 推流编码线程负责缩放、画 HUD、JPEG 编码；
- `stream_every=3`，默认约每 3 帧推一帧；
- 当前已移除“无客户端跳过编码”：即使 `client_count_=0`，编码线程仍按 `stream_every` 编码并画 HUD。

### 4.6 CPU governor

- 启动时尝试把每个 CPU 的 `scaling_max_freq` 写到 `cpuinfo_max_freq`，尽量解除 Jetson 默认降频；
- 当前设备 `nvpmodel` 为 15W，CPU 最大频率约 1.51GHz；
- 写 sysfs 需要权限；没有权限或文件不存在时静默跳过，不影响运行；
- 该优化只提升 CPU 段（refine/PnP/boxes）余量，不改变检测精度。

### 4.7 推流/显示节流

- 默认 `stream_every=3`；
- 推流分辨率默认 640 宽；
- HUD 只在需要发布的帧上构造/绘制。
- 当前不会再因为没有客户端而跳过编码；`client_count_` 只用于连接状态，不再作为编码跳过条件。

## 5. EKF 一致性保护

这是本次合并最重要的约束：

1. **EKF 仍在主线程**：`tracker.update(source_timestamp, detections)`，不在线程池里调用。
2. **时间戳绑定源帧**：异步只改变处理先后，不改变 EKF 使用的时间戳；下一帧的检测仍按下一帧的源时间戳进入 EKF。
3. **PnP 输入修复保留**：并行 `enum_segment` 内已经使用 `Kt = K * translation`，EKF 不会收到旧单位 bug 产生的错误候选解。
4. **不加 anchor**：瞄准仍基于当前 EKF 瞄准板，不引入 Gitee 的 `predict_anchor_plate`。
5. **HUD 不写 EKF 状态**：`HudSnapshot` 只是值拷贝，编码线程不调用 tracker。
6. **IMU/ref 保护保留**：IMU 不新鲜时不把相机系坐标喂给参考系 EKF；`ref_id` 变化重置 tracker。

结果：

- `ac79e8d` 的 EKF 数学逻辑没有被性能优化改写；
- 异步只带来固有的流水线一帧延迟，不改变源时间戳含义；
- 要精确比较，建议固定同一组检测结果/时间戳，关闭测量更新，比较性能版前后的 EKF 状态（应一致）。

## 6. 性能分析与当前瓶颈

当前有目标场景（boxes=1，已移除大 ROI 降采样/无客户端跳过编码）：

```text
FPS ≈ 80
相机实际 ≈ 89.8fps
检测墙钟 ≈ 12.5ms
主循环 CPU ≈ 12.4ms（refine ≈ 8.1ms）
```

在当前配置下，限制帧率的主要是：

1. **CPU 段约 12.4ms**：主要来自移除降采样后的 refine（约 8.1ms）；
2. **相机/曝光 11ms**：相机实际约 89.8fps；
3. **检测 12.5ms**：与 CPU 段重叠，但当前 CPU 段更重，整机约 80fps。

如果目标更高：

- 曝光 11000us → 10000us 可尝试接近 98fps，但需复查 USB3 是否稳定；
- 960 引擎会增加推理时间，通常反而降低 FPS；
- `refine_gpu=1` 可作为后续试验项，当前默认关闭；
- PnP 并行当前默认关闭，不建议在未实测前强行打开；
- 推流客户端越多，编码线程负载越高，但不阻塞 EKF 主循环；当前无客户端也会按 `stream_every` 编码。

## 7. 复现与验证命令

构建：

```bash
cd /home/jyu/ArmorVision_gitee/cpp/build
export PATH=/usr/local/cuda/bin:$PATH
cmake .. -DHAVE_MVS_SDK=ON
make -j$(nproc)
```

重启：

```bash
sudo systemctl restart armor_vision
```

查看当前帧率与耗时：

```bash
systemctl is-active armor_vision
tr '\r' '\n' < /tmp/gitee_auto.log | grep -a '\[FPS\]' | tail -n 3
```

查看当前进程（应只有一个）：

```bash
pgrep -a armor_vision
```

验证 EKF/PNP 相关日志：

```bash
tr '\r' '\n' < /tmp/gitee_auto.log | grep -a -E '\[TRT\]|\[pool\]|\[FPS\]|PNP|tracker' | tail -n 50
```

## 8. 当前版本的变更来源

混合版结构：

| 来源 | 内容 |
|---|---|
| Gitee main | GPU 预处理、线程池、HUD 编码线程、CPU governor、异步检测、零拷贝 pinned |
| GitHub `ac79e8d` / main | EKF tracker/aim、PnP 修复、帧源时间戳语义 |
| 当前本地提交 | `8d033d3` 性能合并；`8c6640e` HUD 预测框恢复；`5549bb3` 移除大 ROI 降采样/无客户端跳过编码 |

当前工作区：

```text
E:\codex\rm\ArmorVision_perf
分支: perf_main_ekf
最新提交: 5549bb3
```

当前 Jetson 部署已包含上述改动；旧的 602c 版本备份在：

```text
/home/jyu/backup_602c_before_perf_20261227_205334/
```

## 9. 待验证事项

- [x] 有目标（静止靶）时的实测 FPS：约 80fps；
- [x] 有目标时 `refine/pnp/ekf/aim` 的实际耗时：refine ≈8.1ms、pnp ≈0.4ms；
- [ ] 逆时针小陀螺、高速旋转时的 FPS 与 EKF 预测框贴合度；
- [ ] 目标旋转时 EKF 四块预测框是否贴合；
- [ ] 是否开启 `refine_gpu` 能进一步改善有目标场景；
- [ ] 高帧率下相机 USB3 长时间稳定性；
- [ ] 推流客户端数量增加时的 FPS 下降幅度。

# ArmorVision C++ 视觉「漂移 / 模型框跳」问题排查总结

> 时间：2026-12-16 ~ 2026-12-18
> 对象：Jetson Orin Nano（Ubuntu 20.04，JetPack）上运行的 C++ 视觉程序 `armor_vision`
> 背景：队友在 Python 版之外新增了 C++ 移植（`cpp/` 目录），本文件记录从「拉代码、跑起来、看推流」到「修漂移」的完整排查结论。

---

## 一、已确认并修复的问题（确定性结论）

### 1. 外参 JSON 解析 bug —— `find("[[")` 匹配失败
- **文件**：`cpp/src/main.cpp` 的 `load_extrinsic()`
- **现象**：外参加载失败 → `has_extrinsic=false` → `use_ref` 恒为 false → 不出紫色模型、HUD 无 `id` 行、`TX --`
- **根因**：JSON 里 `R_camera_to_gimbal` 数组带换行缩进，代码用 `find("[[")`（假设两个 `[` 紧挨）找不到，导致返回 false。内参 `load_intrinsics` 已改成找第一个 `[`，外参漏改了。
- **修复**：`find("[[")` → `find("[")`。

### 2. 外参 t 字段误匹配 bug —— 读到了 R 第一行
- **文件**：`cpp/src/main.cpp` 的 `load_extrinsic()`
- **现象**：启动日志 `[外参] 已加载 t=0.0326 -0.0138 0.9994`，这个 t 值其实是 **R_camera_to_gimbal 第一行**，不是真正的平移。
- **根因**：`json.find("t_camera_to_gimbal_m")` 裸字符串匹配，第一次命中的是 `convention` 字段的字符串值里的 `t_camera_to_gimbal_m` 文本，`strtod` 从那里往后读到 R 第一行的三个数。
- **修复**：改用带引号的键名 `find("\"t_camera_to_gimbal_m\"")`（R 的查找也同步改成 `find("\"R_camera_to_gimbal\"")`）。
- **验证**：修复后日志变成 `[外参] 已加载 t=0.0836 -0.0452 0.0442`（正确值）。

### 3. PnP 重投影误差单位 bug —— 像素 + 米直接相加
- **文件**：`cpp/src/solve_pnp.cpp` 的 `solve_armor()`
- **现象**：紫色框整体偏移（往左上/左下偏），`plate da` 被逼到 ±12° 饱和。
- **根因**：`m = K·R·P`（像素单位）直接 `m + translation`（translation 是米单位），单位不一致。Python 里是 `YAW_PROJECTED + pinv@rhs`，其中 `pinv@rhs = K·t`（像素）。
- **修复**：`h = m + K * translation`（即 `Kt = intr.K * translation; h = m + Kt`）。

### 4. ref_id 变化不 reset tracker
- **文件**：`cpp/src/main.cpp` IMU 处理段
- **现象**：IMU 姿态参考重建（yaw 零点变）后，EKF 用旧历史状态硬匹配新测量 → 模型整体偏移、追不上。
- **根因**：Python 里 `ref_id` 变化会 `tracker.reset()`，C++ 只打印日志。
- **修复**：`ref_id_changed()` 时补 `tracker.reset()`。

### 5. IMU stale 时把相机系坐标喂给参考系 EKF
- **文件**：`cpp/src/main.cpp` 检测段
- **现象**：IMU 短暂断档时，C++ 用相机系坐标喂参考系 EKF（两套坐标系混用）→ 一直飘。
- **根因**：Python 里 `imu_ready=false` 时不把检测送进 EKF（只预测），C++ 缺这个判断。
- **修复**：新增 `imu_ready` 判断，IMU stale 时跳过该帧检测（`ok=false`）。

### 6. IMU 新鲜度阈值不一致
- **文件**：`cpp/src/main.cpp`
- **现象**：过期 IMU 数据被当新鲜用，参考系变换抖动。
- **根因**：C++ 是 `0.25s`，Python 是 `0.10s`（`IMU_FRESH_MAX_AGE_S`）。
- **修复**：改回 `0.10s`。
- **注意**：队友后来在 `39199bb` 提交里又改回 `0.25`（理由是「容忍串口断档」），合并时**保留了 0.10**。这是一个**需要和队友对齐的潜在分歧**，见第三节。

### 7. 串口波特率
- 队友实测确认 **C 板 IMU 串口当前波特率是 921600**（不是 460800）。队友已在 `8a543b8` 改回 921600。
- 中间我误改过 460800，已被队友纠正。**最终值：921600**。

### 8. 引擎跨设备问题（性能类，非漂移）
- `best_cpp_768.engine` 若在别的板子/JetPack 上构建，加载后 FPS 暴跌（0.1~3.9），日志有 `Using an engine plan file across different models of devices is not recommended`。
- **修复**：在目标板上从 `best.onnx` 现场重建（`--onnx best.onnx`，约 14 分钟 ~ 1 小时），之后 FPS 恢复正常（20~28）。

---

## 二、已逐行核对、确认「没问题」的部分

这些地方我做了 Python ↔ C++ 的逐行符号级对比，**两边完全一致**，可以排除：

| 模块 | 结论 |
|---|---|
| `_wrap_angle` / `wrap_angle` | ✅ 一致（`atan2(sin, cos)`） |
| 坐标换序 `to_ekf_axis` / `to_camera_axis` | ✅ 一致，且互为逆变换 |
| `to_ekf_rotation` / `to_camera_rotation` | ✅ 一致，且互为逆变换 |
| `_rotation_z` / `_rotation_y` | ✅ 一致 |
| 全部调参常量（噪声、门限、慢变量、半径） | ✅ 一致 |
| EKF `_predict`（F/Q 矩阵填充） | ✅ 一致 |
| EKF `_initialize` | ✅ 一致 |
| EKF `_match`（马氏距离选板） | ✅ 一致 |
| EKF `_residual`（角度归一化） | ✅ 一致 |
| EKF `_apply_update`（卡尔曼增益） | ✅ 一致 |
| EKF `_learn_plate_height` / `_learn_plate_angle`（慢变量 + 零均值化） | ✅ 一致 |
| `_learn_radius` | ✅ 一致 |
| `build_detection` 的 yaw 提取（`atan2(R[1,0], R[0,0])`） | ✅ 一致 |
| `solve_armor` 枚举/外法线/精修/门限 | ✅ 一致 |
| 四元数解析顺序（w,x,y,z）+ `quat_to_R` | ✅ 一致 |
| `imu_transform_to_ref` 矩阵乘法顺序 | ✅ 一致 |
| 内外参 JSON 字段值 | ✅ 板子与 Windows 一致 |
| 角点排序 `order_corners` | ✅ 逻辑一致 |

---

## 三、还可能有问题的部分（未完全解决，需继续排查）

### ⚠️ 核心未解决问题：插 IMU 时 yaw 跳变 + 模型框跳 + plate_da 饱和

**现象**（已通过调试日志确认）：
- 拔 IMU（`--no-imu`）→ 完全稳，不飘，只有识别轻微晃动（正常）
- 插 IMU → 紫色框跳来跳去、`plate da` 顶满 ±12°、`plate dz` 漂移（框「慢慢上升」）、`id` 跳变

**关键调试数据（`--dbg-file /tmp/dbg.log` 抓取）**：
```
[PNP-DBG] corners=[749~752, 797~806] ... best_idx 在 56~62 之间跳, best_yaw 稳定在 146~152°
[DET] pos=(1.816,-0.224,...) yaw=144.4 → 跳变到 pos=(1.957,...) yaw=159.0 / 163.1 / 166.3
```

**重要发现**：
1. **角点非常稳定**（±3px 内），不是检测器抖动问题
2. **`best_yaw`（相机系）稳定在 146~152°**，但**最终 `yaw`（参考系）跳到 144~166°**
3. **position 和 yaw 同步跳**（`pos.x` 从 1.816 跳到 1.957，跳 0.14m）

**推断根因（待最终确认）**：
- 跳变主要来自 **IMU 参考系变换（`rotation_to_ref` / `translation_to_ref`）**，而不是 PnP 本身。
- 即：`build_detection` 里 `rotation_to_ref @ R_armor2ekf` 这一步，因为 IMU 四元数（或外参 R）有帧间抖动/误差，把「稳定的相机系 yaw」旋成了「跳动的参考系 yaw」。

**下一步排查方向（按优先级）**：
1. **加打印对比 `cam_yaw`（相机系）和 `yaw`（参考系）**，确认两者差异是否来自 `rotation_to_ref`（已改代码，编译后 `[DET]` 行会同时打两个值）
2. 若确认是 IMU 参考系变换抖动 → 查：
   - IMU 四元数是否有帧间跳变（可打印 `read_quaternion` 的原始四元数）
   - 外参 `R_camera_to_gimbal` 的「gimbal 系」和 IMU 固件「chip 系」是否真正对齐（外参 JSON 里注释 `must match runtime IMU chip axes` 是人工确认点）
   - `imu_transform_to_ref` 里四元数的使用是否有时序/插值问题
3. 外参标定本身是否需要重新标定（`src/Camera/calibrate_camera_imu.py`）

### ⚠️ 待对齐的分歧：IMU 新鲜度阈值
- 队友把 `imu_fresh_max_age` 改成 `0.25s`（容忍串口断档），我这边保留 `0.10s`（抗飘）。
- **取舍**：0.25 容忍断档但断档期间用过期 IMU → 可能加剧飘；0.10 抗飘但断档时短暂丢跟踪。
- 建议：和队友确认后，要么折中取 0.15，要么根治串口断档问题。

### ⚠️ 我做的「yaw 连续性校正」改动（尚未验证有效，且可能不治本）
- 给 `solve_armor` 加了 `prev_yaw` 参数，尝试在 yaw 突跳时选回最接近上一帧的朝向。
- **问题**：调试发现跳变来自 IMU 参考系变换而非 PnP，所以这个校正**大概率解决不了根本问题**。
- 建议：先按「第三节第一步」确认跳变来源，再决定是否保留这个校正。若确认是 IMU 问题，这个校正应回退。

### ⚠️ 单块板观测时的固有弱点（非 bug，是算法特性）
- 只检测到 1 块板时，EKF 的四块板位姿靠「半径 + 90° 间隔」外推，另外 3 块板会悬空/不准。
- 这是 EKF 的固有问题，Python 版也有，只是没这么严重。`plate_da` 慢变量在单板时会无约束累积漂移。

---

## 四、当前本地代码改动状态

以下改动**已在本地 `C:/Users/ZhuanZ1/Desktop/ArmorVision` 完成，但部分尚未提交/未同步到板子**：

| 文件 | 改动 | 状态 |
|---|---|---|
| `cpp/src/main.cpp` | 外参 `find("[")` + 带引号键名 + ref_id reset + stale 不喂 + 阈值 0.10 | 已提交 push（`46ce6ac`、merge `821d517`） |
| `cpp/src/solve_pnp.cpp` | PnP 单位 bug 修复（`h = m + Kt`） | 已提交 |
| `cpp/src/solve_pnp.cpp` | yaw 连续性校正 + 调试打印 | **未提交**，待验证 |
| `cpp/include/solve_pnp.h` | `solve_armor`/`build_detection` 加 `prev_yaw` 参数 | **未提交** |
| `cpp/include/common.h` | `Detection` 加 `cam_yaw` 字段 | **未提交** |
| `cpp/src/main.cpp` | `last_det_yaws` 连续性状态 + `--dbg-file` 参数 | **未提交** |
| `main.py` | 去掉优雅退出（`except KeyboardInterrupt`/`finally`） | **未提交** |

---

## 五、关键命令速查

```bash
# 板子上编译 C++（在 ~/ArmorVision/cpp/build 下）
make -j$(nproc)

# 运行 C++ 版（带推流）
cd ~/ArmorVision
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:/opt/MVS/lib:$LD_LIBRARY_PATH
./cpp/build/bin/armor_vision --port /dev/ttyTHS0 --stream 8080 --engine best_cpp_768.engine

# 关 IMU 测试（定位「插 IMU 就飘」的关键手段）
./cpp/build/bin/armor_vision --port /dev/ttyTHS0 --no-imu --stream 8080 --engine best_cpp_768.engine

# 运行 Python 版
python3 main.py --stream 8080

# 调试日志输出到文件（编译最新代码后）
./cpp/build/bin/armor_vision ... --dbg-file /tmp/dbg.log
grep "\[DET\]" /tmp/dbg.log    # 看 cam_yaw 和 yaw 对比
grep "PNP-DBG" /tmp/dbg.log    # 看角点、枚举朝向

# 看推流
浏览器打开 http://192.168.55.1:8080/
```

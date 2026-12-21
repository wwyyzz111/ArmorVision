# 步兵场景跟踪与瞄准优化说明

本文档记录 2026-12 这轮针对 **RoboMaster 步兵实测场景**（小陀螺、急停急转、平移、3 m 最佳交战距离、弹丸飞行时间 0.1 s 量级）做的跟踪/预测/瞄准优化：改了什么、为什么这么改、怎么验证、怎么调参、已知限制。

改动全部在 `cpp/`（Jetson 部署主力）。Python 版 `main.py` 未同步，两套管线此时**不一致**（见文末）。

---

## 1. 背景：场景与瓶颈

步兵对抗里自瞄要打中的是「**飞行 0.1 s 后**目标装甲板所在的位置」，而视觉链路从成像到主控下发还有帧龄 + 处理延迟（典型 10~30 ms）。几个必须正视的事实：

| 事实 | 数值 | 意味着 |
|---|---|---|
| 弹速/飞行时间 | v0≈25 m/s，3 m → 0.12 s | 补偿窗口 0.1 s 量级以上，不是「略微提前」 |
| 小陀螺角速度 | 2~14 rad/s（极限测到 40） | 0.1 s 内板转 11°~80°，瞄准点必须落在圆弧上 |
| 装甲板分布 | 45° 均布 / 四点 | 0.1 s 内可能换板，预测的「板身份」必须连续 |
| 帧龄 | 采集→当前 10~50 ms（Jetson 推理 7~10 ms） | 用状态不预测，静止目标也会滞后两帧 |
| 半径 | 步兵装甲板 == 旋转半径 ≈ 0.30 m | 板绕整车中心画圆，切向/法向差 0.3 m |
| 重力下坠 | 3 m @ 0.12 s → 0.5·g·t² ≈ 7 cm ≈ 1.35° | 不补下坠，3 m 外基本打飞 |

核心结论：**瞄准量 = 本帧观测板（锚点）沿「中心平移 + 圆弧转动」外推到 `帧龄 + 处理延迟 + 飞行时间` 后的位置**，并且下坠要补。

---

## 2. 管线总览

```
检测角点 → PnP(位置, yaw, error_px)
   ↓
ArmorTracker::update(ts, det)
   ├─ 未初始化：initialize(pos, yaw=0) + 首帧 6 次更新（yaw 状态贴到观测）
   ├─ 预测：x_ 用 P 传播 dt
   ├─ 匹配：马氏距离最小（不做 preferred 锁板）
   ├─ 慢变量：learn_plate_height/angle（冻结 30 帧 + 残差门限 0.02）
   ├─ apply_update（自适应 Q：NIS → 观测噪声缩放）
   └─ 记锚点 anchor_id_/anchor_pos_、omega_eff_、中心差分基准
   ↓
aim_pipeline(track, tracker, quat, latency_s, v0, g, drag_k)
   ├─ 飞时迭代：fly ← hypot(horiz, drop)/v0（5 次收敛，|Δt|<1e-4）
   ├─ 目标点 = tracker.predict_anchor_plate(lat + fly)  ← 锚点板圆弧外推
   ├─ 下坠 = 0.5·g·fly² + (1/3)·drag_k·v0·fly³         ← 空气阻力项
   ├─ 转成相对当前 IMU 姿态的 yaw/pitch 增量
   └─ target_fresh（最近一次观测距今 < target_lost_s）才允许开火
```

---

## 3. 改进清单

### 3.1 跟踪器（`tracker.cpp` / `tracker.h`）

| # | 改动 | 解决的问题 | 关键实现 |
|---|---|---|---|
| 1 | **初始化角固定为 0** | 初始化拿观测 yaw 当状态 yaw，`yaw + id·90°` 的板身份与观测错位，小陀螺下状态位置立刻漂离观测（0.37~0.40 m） | `initialize(items[0].position, 0.0)`，再用标准量测走 `apply_update`，`anchor = 首帧观测` |
| 2 | **首帧 6 次更新** | reset 后首帧 yaw 滞后约 90°，遮挡恢复要 10 帧以上才收敛 | 第一帧连续 `apply_update` 6 次（只用一条量测，等权重），yaw 立刻贴近观测 |
| 3 | **匹配只看几何马氏距离** | 用「上一帧板」做 preferred 会把转过 90° 的观测硬挂到旧板上，角度量测注入 90° 跳变，omega 被甩到 **-13.7 rad/s** | `match()` 只取最小 d²；`preferred_id` 参数保留兼容 |
| 4 | **慢变量学习门控** | `plate_da` 正反馈（EKF yaw 滞后被学进 `plate_da` 又把 yaw 拉偏，学歪到 -3.4°）；`plate_dz` 在高速切换时瞬态顶限幅触发 reset | `learn_frames_ < 30` 冻结；残差 `|residual| > 0.02` 不学；第一块板只占位；限幅检查挪到去均值/钳位**之后** |
| 5 | **锚点（anchor）** | 预测起点应是「本帧实测的板位」，不是滤波后状态（滤波有滞后、且误差会累积） | `anchor_id_/anchor_pos_/anchor_valid_` + `anchor_position()` / `has_anchor()` |
| 6 | **有效角速度 `omega_eff_`** | 单纯 `x_[7]` 在换板帧会被量测拉偏 | 同板相邻帧角度差分与 `x_[7]` 加权 0.7/0.3（|差分| < 2·OMEGA_MAX 才用差分） |
| 7 | **自适应 Q（NIS）** | 急停/急转时单帧新息突然变大，固定 R 跟不上（瞬态误差大） | 上一轮累计 NIS 均值 → `q_scale = clamp(nis/4, 0.25, 4)`，观测噪声 `R /= q_scale`（等效更信动力学） |
| 8 | **预测接口** | `predict_position(id, dt)` 的 `dt==0` 曾返回零向量（aim 里 `obs` 取到 0）；非锚点板误用锚点位置 | `dt<=0` 返回锚点本身；只有 `anchor_id_==id` 才用锚点 |
| 9 | **`predict_anchor_plate(dt)`** | 瞄准点应是「**发射瞬间**正对相机的板」转 dt 后的位置；旧接口把「锚点板**此刻**位置」当 dt=0 起点，相当于**延后发射**，小陀螺下会打早/打错板 | 锚点位置 + 圆弧（`anchor_plate_angle()` 起算）+ `center_velocity_clean()` 平移 |
| 10 | **`center_velocity_clean()`** | 小陀螺下 `x_[1],x_[3]`（中心速度）被抖出的零点漂移（静止目标 1.6 mm/s → 0.15 s 后 2.4 mm 平移偏差） | 中心位置 = 锚点 − R·[cos a, sin a] 的一阶差分，与 `x_[1,3]` 一致性检查（差 > 2 m/s 回退） |
| 11 | **丢目标时间戳** | 开火判定需要「最近一次有效观测」的时刻 | `last_measurement_time()` / `last_timestamp()` 暴露 |

### 3.2 瞄准管线（`aim.cpp` / `aim.h`）

| # | 改动 | 说明 |
|---|---|---|
| 1 | `aim_pipeline(track, tracker, quat, latency_s, v0, gravity, drag_k, target_dt_floor_s, …)` | 一整套：帧龄/延迟 → 飞时迭代 → 下坠 → IMU 参考系 yaw/pitch 增量 |
| 2 | `ballistic_drop(horiz, fly, v0, g, drag_k)` | 纯重力 `0.5·g·t²` + 线性阻力近似 `(1/3)·k·v0·t³`（`drag_k` 由 >5 m 射程标定） |
| 3 | 飞时迭代 | `fly` 用 `hypot(horiz, drop)/v0` 更新 5 次，`|Δt|<1e-4` 收敛；`v0<=0` 退化为「只补帧龄+处理延迟」 |
| 4 | `target_dt_floor_s` | 可选下限（兼容旧 `fly_time_override_s` 行为） |
| 5 | 兼容包装 `angle_delta_from_imu_reference_predict` | 保留旧签名，内部转调 `aim_pipeline`；无 tracker 时直接瞄观测位置 |
| 6 | 旧 `angle_delta_from_imu_reference` **保留不动** | 不破坏既有调用方 |

### 3.3 主循环（`main.cpp`）与配置

| 改动 | 说明 |
|---|---|
| `--v0`（`bullet_v0_mps`，默认 0=关） | 弹丸初速 m/s；`0` 时只做帧龄/延迟预测，不编造飞行时间 |
| `--latency-ms`（默认 10） | 除帧龄外的固定处理延迟（检测→下发） |
| `--drag-k`（默认 0） | 空气阻力系数 1/m；`>0` 启用阻力下坠（>5 m 建议 ~0.02） |
| `target_lost_s`（params.json，默认 0.25） | 最近一次观测距今超过该值 → `should_fire=false`（跟踪器 `LOST_TIMEOUT_S=0.3` 才 reset，中间这段「track 还在但已不新鲜」不再允许开火） |
| `params.json` 追加 4 个字段 | `bullet_v0_mps / latency_ms / drag_k / target_lost_s`；启动时 `target_lost_s` 之外 3 个字段若 `params.json` 里存在则写入配置，命中 `LOST_TIMEOUT_S` 的情况改走 `target_lost_s`（默认 0.25 s 停火） |
| TX 调试输出 | 追加 `fly=…ms age=…ms rng=…m obs=…ms`，便于看板/日志核对补偿量 |
| `MAX_PREDICT_DT` 0.1 → 0.5 | 帧龄 + 延迟 + 飞时可超 0.1 s（3 m@25 m/s 已 0.12 s） |
| `OMEGA_DECAY_TAU_S`（默认 0） | `>0` 时角速度按 `exp(-dt/τ)` 在预测时衰减；**默认关**（实测会压真值 ω，停转场景另议） |

---

## 4. 关键设计决定

### 4.1 为什么瞄准「锚点板」而不是「滤波后瞄准板」

滤波后状态（`track.plates[matched_id].t`）有两个问题：
- 有相位滞后（EKF 跟圆弧总慢一点，且慢变量 `plate_da` 会放大）；
- 多帧误差会累积进预测起点。

本帧观测板位置（锚点）是**实测**的，作为 `t=0` 起点，误差只有单帧测量噪声。预测 = 锚点 + 圆弧位移 + 中心平移。

### 4.2 为什么角度起点用 `anchor_plate_angle()` 而不是 `armor_angle(x_, id)`

小陀螺下 EKF 的 yaw 状态与观测板存在相位差，用 `armor_angle(x_, id)` 起算会把圆弧的切向方向整体转偏（实测残差 0.1~0.2°）。改用「锚点实测位置相对中心的方位角」`atan2(A−c)`，与慢变量无关；验证后这个误差归零。

### 4.3 为什么用「锚点板」而不是「当前时刻最正对相机的板」重新选板

主控要打的是「此刻正对镜头的那块板」；发射瞬间它开始转，`dt` 后转到哪——**板身份连续**，不会中途换板。这正是 `predict_anchor_plate(dt)` 的语义：`A_anchor + R·(e^{i(a+ωdt)} − e^{ia}) + v·dt`。

对照：`predict_position(-1, dt)` 用的是「本帧观测板的位置」当 `t=0`，语义上是「延后 dt 时刻的瞄准板」，会偏。

### 4.4 为什么不做「偏好上一帧的板」

见 3.1 #3。这是本轮踩得最重的一个坑：偏好匹配在 spin14 下把 omega 甩到 -13.7 rad/s，且不会自恢复。板身份只能由几何（马氏距离）决定。

### 4.5 为什么保留 `OMEGA_DECAY_TAU_S` 但默认 0

停转（急停）时预测若仍按原 ω 外推会过冲；衰减项是给这个场景的「旋钮」，但实测默认开启会压低真值 ω（2→1.3），所以默认 0，需要时手动打开并配合调参。

---

## 5. 验证

验证环境：`/tmp/av_verify`（本机 macOS 单核，Eigen 3.4 + OpenCV 5.1，`-O3`）；
`test_track.cpp` 是**纯 CPU 仿真**（合成 3 m 处小陀螺+平移观测，33 ms/帧，量测噪声 4 mm+0.01 rad，误差 0.8 px），所以数字是**算法精度**，不是 Jetson 实机帧率。

### 5.1 跟踪/预测精度（3 m，预测 0.1 s）

| 场景 | 当前状态误差 | 0.1 s 预测误差 | 不预测基线（瞄当前观测） |
|---|---|---|---|
| 小陀螺 2 rad/s + 平移 0.5 m/s | 0.018° | **0.052°** | 0.229° |
| 小陀螺 8 rad/s | 0.032° | **0.092°** | 3.983° |
| 小陀螺 14 rad/s | 0.031° | **0.081°** | 5.404° |
| 纯平移 1.5 m/s | 0.006° | **0.017°** | 0.210° |

`test_track2`：帧龄 30 ms、小陀螺 8 rad/s → 不补偿 0.489° → 补偿后 **0.042°**（3 m 约 2.2 mm）。

### 5.2 预测时长扫描（角度误差，`sim` 合成场景）

| 场景 | T=0.05 s | 0.10 s | 0.15 s | 0.20 s | 0.25 s | 0.30 s |
|---|---|---|---|---|---|---|
| spin2+平移 0.5 | 0.042° | 0.049° | 0.060° | 0.072° | 0.088° | 0.104° |
| spin8 | 0.073° | 0.078° | 0.079° | 0.082° | 0.105° | 0.147° |
| spin14 | 0.066° | 0.061° | 0.083° | 0.123° | 0.137° | 0.117° |
| spin3+平移 1.0 | 0.020° | 0.022° | 0.023° | 0.025° | 0.025° | 0.025° |
| 纯平移 1.5 | 0.015° | 0.018° | 0.023° | 0.029° | 0.034° | 0.040° |

### 5.3 弹道（3 m，目标静止正前方，v0=25）

| 项目 | 结果 | 理论 |
|---|---|---|
| 飞行时间 | 0.1200 s | 0.1200 s |
| 纯重力下坠角 | -1.3483° | -1.3490° |
| drag_k=0.05 多下坠 | 0.014° | — |
| 帧龄 50 ms（静止目标） | fly=0.1200 s，pitch 不变（帧龄只影响运动目标） | — |
| v0=0（关闭弹道） | fly=0，pitch 0（不编造） | — |

### 5.4 端到端（旧瞄准 vs 新管线，3 m，帧龄 30 ms）

| 小陀螺 ω | v0=0（只补帧龄） | v0=25（帧龄+飞时+重力） |
|---|---|---|
| 2 rad/s | 0.348° → **0.132°**（2.6×） | 2.831° → **1.085°**（2.6×） |
| 8 rad/s | 1.319° → **0.132°**（10×） | 5.539° → **0.901°**（6.1×） |
| 14 rad/s | 2.246° → **0.128°**（17.5×） | 5.632° → **0.763°**（7.4×） |

复合机动（小陀螺 8 → 急停 → 反向 4）：新管线平均 **0.690°**（max 0.914°），旧瞄准平均 4.134°（max 4.796°）。

> 说明：上表是最终版本的数；修正「角度起点」前同场景的数值为 1.085° / 0.901° / 0.763°，差异主要体现在单帧 ~0.1° 的 yaw 残差与 spin14 的 0.79°→0.76°。

### 5.5 遮挡 / 丢目标

| 遮挡时长 | 场景 | 遮挡期返回空 | 恢复后首帧位置误差 → 第 5 帧 |
|---|---|---|---|
| 0.10~0.26 s | spin2+平移 / spin8 / 平移 | 0 | 0.002~0.003 m → ~0.001 m |
| 0.33 s | spin2+平移 | 1/10 | 0.139 → 0.007 m（5 帧内） |
| 0.33 s | spin8 | 1/10 | 0.018 → 0.005 m |
| 0.66 s | spin2+平移 | 11/20 | 0.093 → 0.008 m |
| 0.83 s | spin8 | 16/25 | 0.076 → 0.016 m |

`LOST_TIMEOUT_S=0.3 s` 内：轨迹连续外推；超过：reset，恢复后由首帧 6 次更新把 yaw 贴到观测。

### 5.6 编译

`bash syntax.sh` 9 个源文件（main/detector/solve_pnp/refine/serial/stream/camera/tracker/aim）全部 OK；
`-Wall -Wextra` 只余 1 条与本轮无关的旧告警（`aim.cpp:58 unused 'dist'`）。

---

## 6. 调参指南

| 参数 | 位置 | 默认 | 怎么调 |
|---|---|---|---|
| `bullet_v0_mps` / `--v0` | params.json / CLI | 0 | **上路必填**：实测弹速（25 / 18 / 15 因弹丸而异）；0 = 只做帧龄补偿 |
| `latency_ms` / `--latency-ms` | params.json / CLI | 10 | 实测 `TX 时间 − 帧时间戳` 的稳定偏移；Jetson 上通常 5~15 |
| `drag_k` | params.json / CLI | 0 | >5 m 射程有效，~0.02（25 m/s 3 m 约多 0.006°）；不标定就保持 0 |
| `target_lost_s` | params.json | 0.25 | 丢观测多久停火；≥ `LOST_TIMEOUT_S`(0.3) 则永不因该条件停火，注意别设太大 |
| `OMEGA_DECAY_TAU_S` | common.h | 0 | 停转/遮挡场景可试 0.2~0.5；**开前先看急停是否过冲**，实测会压真值 ω |
| `MAX_PREDICT_DT` | common.h | 0.5 | 预测上限（s），一般不用动 |
| `PLATE_HEIGHT/ANGLE_*` | common.h | 0.08 m / 4° | 车体安装误差太大时，放宽前先确认是慢变量还是匹配问题 |

调参顺序建议：先 `--v0` 与 `--latency-ms`（影响最大），再看 `target_lost_s`，最后才动 `drag_k` / `OMEGA_DECAY_TAU_S`。

---

## 7. 已知限制 / 未做

1. **Python 版未同步**：`main.py` 仍是「瞄当前观测位置」，两套管线此时不一致；上板以 C++ 为准，若要 Python 对齐需移植 `aim_pipeline`/`predict_anchor_plate`。
2. **高速切换（2 → 14 rad/s 阶跃）**：理论最优需要 ω 突变对齐（卡尔曼无法预测加速度），实测瞬态 1~2 帧误差 2~3°；不是当前需求重点，未专门优化。
3. **遮挡超 `LOST_TIMEOUT_S` 后 reset 的恢复瞬态**：恢复首帧位置误差 0.02~0.14 m，第 2~3 帧收敛；`target_lost_s=0.25` 会在恢复窗口内临时停火，避免打偏。
4. **急停（ω 8 → 0 阶跃）**：自适应 Q 让 ω 在 ~6 帧内从 8 降到 2 以下，但首帧仍按旧 ω 外推（2.6° 误差）；这是「无模型突变的物理极限」，若比赛常有急停可开 `OMEGA_DECAY_TAU_S` 折中。
5. **`sim` 是合成观测**（无检测漏检/角点抖动/姿态误差），实机精度要以炮位标定与实弹为准。
6. **`aim.trusted` / `fire_decision` 未改**：仍按 `Aim` 的标准差与角度阈值（`FIRE_ANGLE_DEG=2.0`、去抖 8/6）裁决；本轮只加了 `target_lost_s` 这一道。

---

## 8. 文件清单（本轮改动）

```
cpp/include/common.h     MAX_PREDICT_DT 0.1→0.5；新增 OMEGA_DECAY_TAU_S
cpp/include/tracker.h     anchor / omega_eff / predict_* / last_* / 中心差分成员
cpp/src/tracker.cpp       初始化、匹配、慢变量门控、锚点、predict_anchor_plate、center_velocity_clean、自适应 Q
cpp/include/aim.h         aim_pipeline 声明；兼容包装保留
cpp/src/aim.cpp           aim_pipeline / ballistic_drop / 飞时迭代 / 兼容包装
cpp/src/main.cpp          --v0 / --latency-ms / --drag-k；帧龄+延迟进预测；target_lost_s 停火；TX 调试字段
cpp/config/params.json    bullet_v0_mps / latency_ms / drag_k / target_lost_s
cpp/docs/TRACKING_OPT.md  本文档
```

# 跟踪 / 瞄准 验证程序(纯 CPU, 不需要相机与 TensorRT)

这些程序用合成观测直接驱动 `ArmorTracker` 与 `aim_pipeline`，用来验证优化后的跟踪/预测/弹道精度。

## 编译与运行

在 `cpp/` 目录下（只需要 Eigen3）：

```bash
g++ -std=c++17 -O2 -Iinclude tests/test_track.cpp        src/tracker.cpp src/aim.cpp -o /tmp/test_track
g++ -std=c++17 -O2 -Iinclude tests/test_track2.cpp       src/tracker.cpp src/aim.cpp -o /tmp/test_track2
g++ -std=c++17 -O2 -Iinclude tests/test_aim_e2e.cpp      src/tracker.cpp src/aim.cpp -o /tmp/test_aim_e2e
g++ -std=c++17 -O2 -Iinclude tests/test_mixed_motion.cpp src/tracker.cpp src/aim.cpp -o /tmp/test_mixed_motion
g++ -std=c++17 -O2 -Iinclude tests/test_occlusion.cpp    src/tracker.cpp src/aim.cpp -o /tmp/test_occlusion

/tmp/test_track && /tmp/test_track2 && /tmp/test_aim_e2e && /tmp/test_mixed_motion && /tmp/test_occlusion
```

## 各程序内容

| 文件 | 内容 |
|---|---|
| `test_track.cpp` | 小陀螺 2/8/14 + 平移 0.5 的 0.1 s 预测误差 vs 不预测基线；弹道（飞行时间/重力下坠/阻力）；IMU 姿态增量 |
| `test_track2.cpp` | 帧龄 30 ms 补偿效果；遮挡 0.5 s 后恢复 |
| `test_aim_e2e.cpp` | 端到端：旧瞄准 vs `aim_pipeline`（v0=0 / v0=25） |
| `test_mixed_motion.cpp` | 小陀螺 8 → 急停 → 反向 4 的复合机动 |
| `test_occlusion.cpp` | 遮挡时长扫描（0.10~0.83 s）恢复后位置误差 |

## 实测参考（macOS 单核, -O3）

```
test_track:  小陀螺2+平移 0.018° / 0.052° / 基线 0.229°
             小陀螺8   0.032° / 0.092° / 基线 3.983°
             小陀螺14  0.031° / 0.081° / 基线 5.404°
             纯平移1.5 0.006° / 0.017° / 基线 0.210°
             弹道 v0=25: fly=0.1200s pitch=-1.3483° (理论 -1.3490°)
test_track2: 帧龄30ms 0.489° -> 0.042°；遮挡 0.5s 恢复 ok=45/45
test_aim_e2e:  v0=0  : 2.6x / 10.0x / 17.5x
               v0=25 : 2.6x / 6.1x / 7.4x
test_mixed_motion: 新管线 0.690° (max 0.914°) vs 旧瞄准 4.134° (max 4.796°)
test_occlusion: 遮挡 0.33s 恢复首帧 0.139m -> 第 5 帧 0.007m
```

// ============================================================================
// test_track.cpp —— 跟踪 / 预测 / 弹道 单元测试(纯 CPU, 不需要相机)
//   1) 小陀螺 + 平移场景: 当前帧精度、提前 dt 预测精度 vs 不预测基线
//   2) 弹道: 飞行时间、重力下坠、空气阻力下坠
//   3) aim_pipeline: 相对 IMU 姿态的 yaw/pitch 增量
// 编译: clang++ -O3 -std=c++17 -I<eigen> -I../cpp/include test_track.cpp \
//         ../cpp/src/tracker.cpp ../cpp/src/aim.cpp -o test_track
// ============================================================================
#include "common.h"
#include "tracker.h"
#include "aim.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

using namespace armor;

static double g_time = 0.0;

// 仿真: 目标绕中心 (cx,cy) 以 omega 自转、以 vy 平移; 每 33ms 观测最正对相机的板
static double sim(const char* name, double omega, double vy, double dt_fwd,
                  double* out_base, double* out_age, double* out_reset, int seed = 7) {
    ArmorTracker tr;
    const double cx = 3.0, cy = 0.2, cz = -0.1, R = 0.3;
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    double t = 0.0, ang = 0.0, y = cy;
    double e_pred = 0.0, e_base = 0.0, e_age = 0.0;
    int n = 0;
    const double frame_dt = 0.033;
    for (int k = 0; k < 260; ++k) {
        t += frame_dt;
        ang += omega * frame_dt;
        y += vy * frame_dt;
        // 最正对相机的板: 板朝向 = ang + id*90°, 正对相机意味着朝向 yaw ≈ 180°(朝 -x)
        int best = 0; double bd = 1e9;
        for (int id = 0; id < 4; ++id) {
            double f = std::fabs(wrap_angle(ang + id * PI / 2 - PI));
            if (f < bd) { bd = f; best = id; }
        }
        double a = ang + best * PI / 2;
        Vec3 pos(cx + R * std::cos(a), y + R * std::sin(a), cz);
        pos += Vec3(0.004 * nd(rng), 0.004 * nd(rng), 0.003 * nd(rng));
        std::vector<Detection> dets(1);
        dets[0].position = pos;
        dets[0].yaw = wrap_angle(a + 0.01 * nd(rng));
        dets[0].error_px = 0.8;
        const TrackResult* r = tr.update(t, dets);
        if (!r || k < 150) continue;
        // 当前帧: 被瞄准板(本轮观测板)的真实位置
        Vec3 gt_now(cx + R * std::cos(a), y + R * std::sin(a), cz);
        // 瞄准板(本轮观测板)在 dt_fwd 后的真值(转 dt_fwd*omega, 平移 dt_fwd*vy)
        double a1 = a + omega * dt_fwd;
        Vec3 gt_fut(cx + R * std::cos(a1), y + vy * dt_fwd + R * std::sin(a1), cz);
        Vec3 pred = tr.predict_position(-1, dt_fwd);   // -1 = 瞄准板(本帧观测板)
        Vec3 cur = tr.state_position(r->matched_id);
        // 不预测基线: 用当前观测板位置直接瞄(假设弹丸瞬达, 无提前量)
        e_base += std::fabs(wrap_angle(std::atan2(dets[0].position[1], dets[0].position[0]) -
                                       std::atan2(gt_fut[1], gt_fut[0])));
        e_pred += std::fabs(wrap_angle(std::atan2(pred[1], pred[0]) -
                                       std::atan2(gt_fut[1], gt_fut[0])));
        e_age += std::fabs(wrap_angle(std::atan2(cur[1], cur[0]) -
                                      std::atan2(gt_now[1], gt_now[0])));
        n++;
    }
    if (out_base) *out_base = e_base / n * RAD2DEG;
    if (out_age) *out_age = e_age / n * RAD2DEG;
    if (out_reset) *out_reset = (double)tr.angular_velocity() - omega;
    std::printf("%-14s 当前状态误差 %6.3f°  0.1s预测 %6.3f°  不预测基线 %6.3f°  (w=%.2f, 真值 %.2f)\n",
                name, e_age / n * RAD2DEG, e_pred / n * RAD2DEG, e_base / n * RAD2DEG,
                tr.angular_velocity(), omega);
    return e_pred / n * RAD2DEG;
}

int main() {
    std::printf("=== 1. 跟踪/预测(3m, dt_fwd=0.1s) ===\n");
    sim("小陀螺2+平移0.5", 2.0, 0.5, 0.1, nullptr, nullptr, nullptr);
    sim("小陀螺8", 8.0, 0.0, 0.1, nullptr, nullptr, nullptr);
    sim("小陀螺14", 14.0, 0.0, 0.1, nullptr, nullptr, nullptr);
    sim("纯平移1.5", 0.0, 1.5, 0.1, nullptr, nullptr, nullptr);

    std::printf("\n=== 2. 弹道 (3m, 目标静止在正前方) ===\n");
    {
        ArmorTracker tr;
        const double cx = 3.0, cy = 0.0, cz = 0.0;
        std::vector<Detection> dets(1);
        dets[0].position = Vec3(cx, cy, cz);
        dets[0].yaw = 0.0;  // 板外法线朝 +x(朝向相机)
        dets[0].error_px = 0.5;
        tr.update(0.1, dets);
        const TrackResult* r = tr.update(0.133, dets);   // 第一帧初始化, 第二帧才走锚点+预测
        std::array<double, 4> q = {1, 0, 0, 0};
        double yd, pd, fly, rng;
        const double v0 = 25.0, g = 9.80665;
        // 帧龄=0
        bool ok = aim_pipeline(*r, tr, q, 0.0, v0, g, 0.0, 0.0, yd, pd, fly, rng);
        double exp_fly = std::sqrt(3.0 * 3.0 + 0.5 * 0.5 * g * g * std::pow(3.0 / v0, 4)) / v0;
        double exp_pitch = std::atan2(0.5 * g * exp_fly * exp_fly, 3.0) * RAD2DEG;  // 抬头为正
        std::printf("v0=25 纯重力: ok=%d fly=%.4fs 理论%.4fs  pitch=%.4f° 理论%.4f°  range=%.3fm\n",
                    ok, fly, exp_fly, pd * RAD2DEG, exp_pitch, rng);
        // 带阻力: 下坠 > 纯重力
        double yd2, pd2, fly2, rng2;
        aim_pipeline(*r, tr, q, 0.0, v0, g, 0.05, 0.0, yd2, pd2, fly2, rng2);
        std::printf("v0=25 drag_k=0.05: pitch=%.4f° (比纯重力多下坠 %.3f°)\n",
                    pd2 * RAD2DEG, (pd * RAD2DEG) - (pd2 * RAD2DEG));
        // 帧龄补偿: 帧龄 50ms 时飞行时间更长/下坠更大
        double yd3, pd3, fly3, rng3;
        aim_pipeline(*r, tr, q, 0.05, v0, g, 0.0, 0.0, yd3, pd3, fly3, rng3);
        std::printf("帧龄50ms(目标静止): fly=%.4fs pitch=%.4f°  (帧龄只影响运动目标)\n", fly3, pd3 * RAD2DEG);
        // v0=0: 只做帧龄, 无弹道
        double yd4, pd4, fly4, rng4;
        aim_pipeline(*r, tr, q, 0.0, 0.0, g, 0.0, 0.0, yd4, pd4, fly4, rng4);
        std::printf("v0=0(关闭弹道): fly=%.4fs pitch=%.4f°\n", fly4, pd4 * RAD2DEG);
    }

    std::printf("\n=== 3. IMU 姿态: 云台朝前(yaw=0) 目标在 (2.99, 0.10, 0) ===\n");
    {
        ArmorTracker tr;
        std::vector<Detection> dets(1);
        dets[0].position = Vec3(2.99, 0.10, 0.0);
        dets[0].yaw = wrap_angle(std::atan2(-0.10, 2.99));  // 板外法线朝向相机
        dets[0].error_px = 0.5;
        tr.update(0.1, dets);
        const TrackResult* r = tr.update(0.133, dets);   // 第一帧初始化, 第二帧才走锚点+预测
        std::array<double, 4> q = {1, 0, 0, 0};
        double yd, pd, fly, rng;
        aim_pipeline(*r, tr, q, 0.0, 0.0, 9.8, 0.0, 0.0, yd, pd, fly, rng);
        std::printf("yaw_delta=%.3f° (期望 %.3f°)  pitch_delta=%.3f°\n",
                    yd * RAD2DEG, std::atan2(0.10, 2.99) * RAD2DEG, pd * RAD2DEG);
    }
    (void)g_time;
    return 0;
}

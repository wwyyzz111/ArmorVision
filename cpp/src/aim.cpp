// ============================================================================
//  aim.cpp —— 瞄准输出 + 开火裁决 + IMU 参考系变换
// ============================================================================

#include "aim.h"

#include <cmath>

namespace armor {

void imu_transform_to_ref(const std::array<double, 4>& q,
                          const Mat3& R_cam2chip, const Vec3& t_cam2chip,
                          Mat3& rotation, Vec3& translation) {
    // camera_cv_from_local: 把 EKF(前,右,下) 转到 OpenCV 相机(右,下,前)
    Mat3 camera_cv_from_local;
    camera_cv_from_local << 0.0, 1.0, 0.0,
                            0.0, 0.0, 1.0,
                            1.0, 0.0, 0.0;
    // local_from_chip = diag(1, -1, -1)
    Mat3 local_from_chip = Mat3::Zero();
    local_from_chip(0,0) = 1.0; local_from_chip(1,1) = -1.0; local_from_chip(2,2) = -1.0;

    Mat3 chip_to_ref = quat_to_R(q[0], q[1], q[2], q[3]);

    rotation = local_from_chip * chip_to_ref * R_cam2chip * camera_cv_from_local;
    translation = local_from_chip * chip_to_ref * t_cam2chip;
}

Aim aim_from_result(const TrackResult& track, int armor_id) {
    Aim aim;
    if (armor_id < 0) armor_id = track.matched_id;

    const Plate& plate = track.plates[armor_id];
    Mat3 R_armor2ekf = plate.R;
    Vec3 T_armor2ekf = plate.t;

    if (track.has_ref) {
        T_armor2ekf = track.rotation_to_ref.transpose() * (T_armor2ekf - track.translation_to_ref);
    }

    double x = T_armor2ekf[0], y = T_armor2ekf[1], z = T_armor2ekf[2];
    double horizontal = std::hypot(x, y);

    aim.valid = true;
    aim.armor_id = armor_id;
    aim.yaw_deg = std::atan2(y, x) * RAD2DEG;
    aim.pitch_deg = std::atan2(-z, std::max(horizontal, 1e-6)) * RAD2DEG;
    aim.distance_m = horizontal;

    // 标准差投影
    Vec3 sigma = track.plate_sigma[armor_id];
    if (track.has_ref) {
        Mat3 cov = track.plate_position_covariance[armor_id];
        cov = track.rotation_to_ref.transpose() * cov * track.rotation_to_ref;
        double rho_sq = std::max(x*x + y*y, 1e-12);
        double rho = std::sqrt(rho_sq);
        double dist_sq = std::max(rho_sq + z*z, 1e-12);
        double dist = std::sqrt(dist_sq);

        Eigen::Matrix3d jac;
        jac << -y/rho_sq, x/rho_sq, 0.0,
               x*z/(rho*dist_sq), y*z/(rho*dist_sq), -rho/dist_sq,
               x/rho, y/rho, 0.0;
        Mat3 aim_cov = jac * cov * jac.transpose();
        sigma = Vec3(std::sqrt(std::max(aim_cov(0,0),0.0)),
                     std::sqrt(std::max(aim_cov(1,1),0.0)),
                     std::sqrt(std::max(aim_cov(2,2),0.0)));
    }

    aim.yaw_std_deg = sigma[0] * RAD2DEG;
    aim.pitch_std_deg = sigma[1] * RAD2DEG;
    aim.distance_std_m = sigma[2];
    aim.trusted = (aim.yaw_std_deg <= AIM_TRUST_DEG && aim.pitch_std_deg <= AIM_TRUST_DEG);

    return aim;
}

bool angle_delta_from_imu_reference(const TrackResult& track,
                                    const std::array<double, 4>& q,
                                    int armor_id, double& yaw_delta, double& pitch_delta) {
    if (armor_id < 0) armor_id = track.matched_id;
    const Vec3& target = track.plates[armor_id].t;
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(target[i])) return false;

    double target_yaw = std::atan2(target[1], target[0]);
    double target_pitch = std::atan2(-target[2], std::max(std::hypot(target[0], target[1]), 1e-9));

    Mat3 rotation = quat_to_R(q[0], q[1], q[2], q[3]);
    // chip +X forward -> EKF (forward, right, down)
    Vec3 forward(rotation(0,0), -rotation(1,0), -rotation(2,0));
    double current_yaw = std::atan2(forward[1], forward[0]);
    double current_pitch = std::atan2(-forward[2], std::max(std::hypot(forward[0], forward[1]), 1e-9));

    yaw_delta = wrap_angle(target_yaw - current_yaw);
    pitch_delta = target_pitch - current_pitch;
    return true;
}

bool angle_delta_from_imu_reference_predict(const TrackResult& track,
                                            const ArmorTracker* tracker,
                                            double v0_mps, double fly_time_override_s,
                                            double latency_s, double gravity_mps2,
                                            const std::array<double, 4>& q,
                                            int armor_id,
                                            double& yaw_delta, double& pitch_delta,
                                            double& fly_time_used) {
    (void)armor_id;
    if (!tracker) {
        // 无跟踪器: 退化为直接瞄准当前观测位置(无预测)
        Vec3 target = track.plates[std::max(0, armor_id < 0 ? track.matched_id : armor_id)].t;
        if (!std::isfinite(target[0]) || !std::isfinite(target[1]) || !std::isfinite(target[2]))
            return false;
        double ty = std::atan2(target[1], target[0]);
        double tp = std::atan2(-target[2], std::max(std::hypot(target[0], target[1]), 1e-9));
        Mat3 rotation = quat_to_R(q[0], q[1], q[2], q[3]);
        Vec3 forward(rotation(0,0), -rotation(1,0), -rotation(2,0));
        yaw_delta = wrap_angle(ty - std::atan2(forward[1], forward[0]));
        pitch_delta = tp - std::atan2(-forward[2], std::max(std::hypot(forward[0], forward[1]), 1e-9));
        fly_time_used = 0.0;
        return true;
    }
    double range_m = 0.0;
    return aim_pipeline(track, *tracker, q, latency_s, v0_mps, gravity_mps2, 0.0,
                        fly_time_override_s, yaw_delta, pitch_delta,
                        fly_time_used, range_m);
}

// 二维二次阻力弹道: 从枪口水平发射 (x=0,y=0,vx=v0,vy=0), 用 RK4 积分到水平距离 horiz。
// 与 Air-0000/rm-vision 的 2D RK4 模型一致:
//   dx/dt=vx, dy/dt=vy
//   dvx/dt=-k*|v|*vx, dvy/dt=-g-k*|v|*vy, k=ρCdA/(2m)
// 返回下坠 drop=-y (米, 向下为正) 和飞行时间。k=0 时退化为纯重力。
struct BallisticHorizontalResult {
    double drop_m;
    double fly_s;
};
static BallisticHorizontalResult ballistic_horizontal(double horiz_m, double v0_mps,
                                                      double gravity_mps2, double drag_k) {
    BallisticHorizontalResult out{0.0, 0.0};
    if (!(v0_mps > 0.0) || !(horiz_m > 0.0) || !std::isfinite(horiz_m)) return out;
    if (!(gravity_mps2 > 0.0) && !(drag_k > 0.0)) {
        out.fly_s = horiz_m / v0_mps;
        return out;
    }
    const double dt = 5e-4;
    const double max_t = 3.0;
    double x = 0.0, y = 0.0, vx = v0_mps, vy = 0.0, t = 0.0;
    auto accel = [gravity_mps2, drag_k](double sx, double sy, double& ax, double& ay) {
        const double v = std::sqrt(sx * sx + sy * sy);
        ax = -drag_k * v * sx;
        ay = -gravity_mps2 - drag_k * v * sy;
    };
    while (t < max_t) {
        double k1x = vx, k1y = vy, k1vx, k1vy;
        accel(vx, vy, k1vx, k1vy);
        double x2 = vx + 0.5 * dt * k1vx, y2 = vy + 0.5 * dt * k1vy, k2vx, k2vy;
        accel(x2, y2, k2vx, k2vy);
        double x3 = vx + 0.5 * dt * k2vx, y3 = vy + 0.5 * dt * k2vy, k3vx, k3vy;
        accel(x3, y3, k3vx, k3vy);
        double x4 = vx + dt * k3vx, y4 = vy + dt * k3vy, k4vx, k4vy;
        accel(x4, y4, k4vx, k4vy);
        double k2x = x2, k2y = y2, k3x = x3, k3y = y3, k4x = x4, k4y = y4;
        double xn = x + dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        double yn = y + dt / 6.0 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        double vxn = vx + dt / 6.0 * (k1vx + 2.0 * k2vx + 2.0 * k3vx + k4vx);
        double vyn = vy + dt / 6.0 * (k1vy + 2.0 * k2vy + 2.0 * k3vy + k4vy);
        if (xn >= horiz_m) {
            const double dx = xn - x;
            const double frac = dx > 1e-12 ? (horiz_m - x) / dx : 1.0;
            const double y_hit = y + frac * (yn - y);
            out.drop_m = std::max(0.0, -y_hit);
            out.fly_s = t + frac * dt;
            return out;
        }
        x = xn; y = yn; vx = vxn; vy = vyn; t += dt;
    }
    out.drop_m = std::max(0.0, -y);
    out.fly_s = t;
    return out;
}

// ============================================================================
//  2026-12-27: 改为物理弹道后的“竖直零点残余 Z”表:
//    原始无补偿落点 raw + 物理下坠 drop( v0=18.01, g=9.81, k=0.0206 ) = Z
//    数据: 0.6->7.3989, 1.2->6.8639, 1.8->7.5230, 2.4->10.3548,
//          3.0->14.1887, 3.6->16.6049, 5.0->26.7443 cm
//    代码先按物理模型抬高 drop, 再用本表修正零点残余 Z (target_z -= drop - Z)
//  旧表为“无弹道补偿时的原始落点高度”:
//    数据 (距离 m -> 落点相对装甲板中心水平面的高度 cm, 正=偏高):
//      0.6 -> 6.85, 1.2 -> 4.65, 1.8 -> 2.50, 2.4 -> 1.35, 3.0 -> 0.00, 3.6 -> -4.00
//      5.0 -> -13.80  (在旧补偿(查表 d=5.0: f=-20.80cm -> 抬高 20.80cm)下实测落点 +7cm 偏高
//                      => 原始落点 = 7 - 20.80 = -13.80cm; 旧 5.4->-29.10 来自更早两次残差反推,
//                      与本次直接测量矛盾, 已从拟合中剔除)
//    三次最小二乘拟合 (R^2 = 0.9962, 最大残差 0.76cm):
//      f(d) = -0.239109 d^3 + 2.981615 d^2 - 5.517216 d + 9.604082   [cm]
//    区间外按端点斜率线性外推(避免三次多项式远处的病态外推)。
//  注意: 上面的 d 是“炮口→装甲板”距离; 代码里传入的 d 必须先减去炮口前伸量
//        aim_comp_range_offset_m (EKF原点到炮口约 0.645m)。
//  返回值: 把瞄准点抬高多少米 (正=抬高)。零点残余偏高(f>0) -> 需要压低 -> 返回负值。
// ============================================================================
static double aim_height_compensation_m(double d_m, const AimCompTable* t) {
    const double a3 = t ? t->a3 : -0.239109;
    const double a2 = t ? t->a2 : 2.981615;
    const double a1 = t ? t->a1 : -5.517216;
    const double a0 = t ? t->a0 : 9.604082;
    const double d_lo = t ? t->d_lo : 0.6, d_hi = t ? t->d_hi : 5.0;
    auto f = [a3, a2, a1, a0](double d) {
        return ((a3 * d + a2) * d + a1) * d + a0;
    };
    auto fp = [a3, a2, a1](double d) {
        return (3.0 * a3 * d + 2.0 * a2) * d + a1;
    };
    const double d = std::max(0.05, d_m);
    double f_cm;
    if (d < d_lo)      f_cm = f(d_lo) + fp(d_lo) * (d - d_lo);
    else if (d > d_hi) f_cm = f(d_hi) + fp(d_hi) * (d - d_hi);
    else               f_cm = f(d);
    return -f_cm * 0.01;   // cm -> m, 且转成“抬高为正”
}

bool aim_pipeline(const TrackResult& track, const ArmorTracker& tracker,
                  const std::array<double, 4>& quat,
                  double latency_s, double v0_mps, double gravity_mps2,
                  double drag_k, double target_dt_floor_s,
                  double& yaw_delta, double& pitch_delta,
                  double& fly_time_used, double& range_m,
                  double target_z_offset_m, bool aim_comp_enable, double aim_comp_sign,
                  double aim_comp_range_offset_m, const AimCompTable* comp_table) {
    yaw_delta = pitch_delta = fly_time_used = 0.0;
    range_m = 0.0;
    const double lat = std::max(0.0, latency_s);
    const double dt_floor = std::max(0.0, target_dt_floor_s);

    // 瞄准的板: 必须正对相机(本帧观测板), 否则预测没有意义
    const int aim_id = track.matched_id;
    // 瞄准起点 = 跟踪器的观测锚点(本帧实测的瞄准板位置), 首次观测还没进 EKF 时退回 track
    Vec3 obs = track.plates[aim_id].t;
    if (tracker.has_anchor()) obs = tracker.anchor_position();
    double horiz0 = std::hypot(obs[0], obs[1]);

    double fly = 0.0;
    Vec3 target = obs;
    if (v0_mps > 0.0) {
        fly = std::max(horiz0 / v0_mps, dt_floor);
        for (int it = 0; it < 5; ++it) {
            // 发射瞬间开始转动: 锚点板(此刻正对相机的那块)转到哪打到哪(转 90° 即打下一块),
            // 不是"飞到 dt 点后还打原来那块板"
            target = tracker.predict_anchor_plate(lat + fly);
            double horiz = std::hypot(target[0], target[1]);
            BallisticHorizontalResult ball =
                ballistic_horizontal(horiz, v0_mps, gravity_mps2, drag_k);
            double drop = ball.drop_m;
            // EKF 系 z 向下为正; 子弹会下坠 drop -> 要命中目标, 瞄准点必须抬高 drop,
            // 即 z(向下) 减去 drop。 (Gitee 原实现写成 += drop, 会瞄得更低, 已修正)
            target[2] -= drop;
            double t_new = ball.fly_s;
            t_new = std::max(t_new, dt_floor);
            if (std::abs(t_new - fly) < 1e-4) { fly = t_new; break; }
            fly = t_new;
        }
        range_m = std::hypot(target[0], target[1]);
    } else {
        // 无初速: 只做帧龄+处理延迟预测(不编造飞行时间), 同样从发射瞬间的锚点板出发
        fly = 0.0;
        target = tracker.predict_anchor_plate(lat);
        range_m = std::hypot(target[0], target[1]);
    }
    fly_time_used = fly;

    // 竖直修正: 手动偏置(正=抬高) + 实测距离查表补偿(aim_comp_*).
    // EKF 系 z 向下为正 -> 抬高 = 减小 z.
    double comp_up_m = 0.0;
    if (aim_comp_enable) {
        const double d_horiz = std::hypot(target[0], target[1]);
        // 拟合表用的是炮口→装甲板距离; EKF 距离(相机/云台原点→目标)比它多枪口前伸量
        const double d_muzzle = std::max(0.05, d_horiz - aim_comp_range_offset_m);
        comp_up_m = aim_comp_sign * aim_height_compensation_m(d_muzzle, comp_table);
    }
    if (target_z_offset_m != 0.0 || comp_up_m != 0.0) target[2] -= (target_z_offset_m + comp_up_m);

    if (!std::isfinite(target[0]) || !std::isfinite(target[1]) || !std::isfinite(target[2]))
        return false;

    double target_yaw = std::atan2(target[1], target[0]);
    double target_pitch = std::atan2(-target[2], std::max(std::hypot(target[0], target[1]), 1e-9));

    Mat3 rotation = quat_to_R(quat[0], quat[1], quat[2], quat[3]);
    Vec3 forward(rotation(0,0), -rotation(1,0), -rotation(2,0));
    double current_yaw = std::atan2(forward[1], forward[0]);
    double current_pitch = std::atan2(-forward[2], std::max(std::hypot(forward[0], forward[1]), 1e-9));

    yaw_delta = wrap_angle(target_yaw - current_yaw);
    pitch_delta = target_pitch - current_pitch;
    return true;
}

bool FireArbiter::update(bool should_fire) {
    if (should_fire) { on_count_++; off_count_ = 0; }
    else { off_count_++; on_count_ = 0; }

    if (!state_ && on_count_ >= FIRE_DEBOUNCE_ON) state_ = true;
    else if (state_ && off_count_ >= FIRE_DEBOUNCE_OFF) state_ = false;
    return state_;
}

void FireArbiter::reset() {
    on_count_ = 0;
    off_count_ = 0;
    state_ = false;
}

bool fire_decision(const Aim& aim, double yaw_delta, double pitch_delta) {
    if (!aim.valid || !aim.trusted) return false;
    if (aim.distance_m < FIRE_DIST_MIN_M || aim.distance_m > FIRE_DIST_MAX_M) return false;
    if (std::abs(yaw_delta * RAD2DEG) > FIRE_ANGLE_DEG) return false;
    if (std::abs(pitch_delta * RAD2DEG) > FIRE_ANGLE_DEG) return false;
    return true;
}

} // namespace armor

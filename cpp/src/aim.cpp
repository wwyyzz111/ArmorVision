// ============================================================================
//  aim.cpp —— 瞄准输出 + 开火裁决 + IMU 参考系变换
// ============================================================================

#include "aim.h"

#include <cmath>

namespace armor {

// 纯重力弹道解算（参考 Tongji SuperPower tools/trajectory.cpp，MIT）：
// d = 水平距离, h = 目标相对枪口高度(向上为正), v0 = 弹丸初速, g = 重力。
// 返回抬头为正的 pitch 与弹丸飞行时间；不可解返回 false。
// 物理: 抛物线方程  y = x*tanθ - g*x²/(2*v0²*cos²θ), 令 y(x=d)=h 解 θ。
static bool gravity_pitch(double d, double h, double v0, double g,
                          double& pitch, double& fly_time) {
    if (!(v0 > 1e-6) || !(g > 0.0) || !(d > 1e-6) ||
        !std::isfinite(d) || !std::isfinite(h))
        return false;
    const double a = g * d * d / (2.0 * v0 * v0);
    const double b = -d;
    const double c = a + h;
    const double delta = b * b - 4.0 * a * c;
    if (!(delta >= 0.0)) return false;

    const double s = std::sqrt(delta);
    const double tan1 = (-b + s) / (2.0 * a);
    const double tan2 = (-b - s) / (2.0 * a);
    const double p1 = std::atan(tan1);
    const double p2 = std::atan(tan2);
    const double c1 = std::cos(p1);
    const double c2 = std::cos(p2);
    if (c1 <= 1e-9 || c2 <= 1e-9) return false;
    const double t1 = d / (v0 * c1);
    const double t2 = d / (v0 * c2);
    if (!std::isfinite(t1) || !std::isfinite(t2)) return false;
    // 取飞行时间更短的解(平射解，而非高抛解)
    if (t1 <= t2) { pitch = p1; fly_time = t1; }
    else          { pitch = p2; fly_time = t2; }
    return std::isfinite(pitch) && std::isfinite(fly_time);
}

static double aim_pitch_rad(double d, double h, double v0, double g) {
    double pitch = 0.0, fly_time = 0.0;
    if (gravity_pitch(d, h, v0, g, pitch, fly_time)) return pitch;
    // 无初速/不可解时退回几何瞄准(直线瞄准)
    return std::atan2(h, std::max(d, 1e-9));
}

bool solve_gravity_ballistic(double d, double h, double v0, double g,
                             double& pitch, double& fly_time) {
    return gravity_pitch(d, h, v0, g, pitch, fly_time);
}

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

Aim aim_from_result(const TrackResult& track, int armor_id,
                    double v0_mps, double gravity_mps2) {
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
    // EKF 系 z 向下为正，弹道公式 h 向上为正，故 h = -z；
    // v0_mps>0 时走纯重力弹道补偿，否则退回几何瞄准(和旧逻辑一致)。
    aim.pitch_deg = aim_pitch_rad(horizontal, -z, v0_mps, gravity_mps2) * RAD2DEG;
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
                                    int armor_id, double& yaw_delta, double& pitch_delta,
                                    double v0_mps, double gravity_mps2) {
    if (armor_id < 0) armor_id = track.matched_id;
    const Vec3& target = track.plates[armor_id].t;
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(target[i])) return false;

    double target_yaw = std::atan2(target[1], target[0]);
    double target_pitch = aim_pitch_rad(std::hypot(target[0], target[1]),
                                        -target[2], v0_mps, gravity_mps2);

    double current_yaw = 0.0, current_pitch = 0.0;
    imu_forward_angles(q, current_yaw, current_pitch);

    yaw_delta = wrap_angle(target_yaw - current_yaw);
    pitch_delta = target_pitch - current_pitch;
    return true;
}

void imu_forward_angles(const std::array<double, 4>& q,
                        double& yaw, double& pitch) {
    Mat3 rotation = quat_to_R(q[0], q[1], q[2], q[3]);
    // chip +X forward -> EKF (forward, right, down)
    Vec3 forward(rotation(0,0), -rotation(1,0), -rotation(2,0));
    yaw = std::atan2(forward[1], forward[0]);
    pitch = std::atan2(-forward[2], std::max(std::hypot(forward[0], forward[1]), 1e-9));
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

ShooterGate::ShooterGate(double first_tolerance_deg, double second_tolerance_deg,
                           double judge_distance_m)
    : first_tolerance_(first_tolerance_deg / 57.29577951308232),
      second_tolerance_(second_tolerance_deg / 57.29577951308232),
      judge_distance_m_(judge_distance_m) {}

void ShooterGate::reset() {
    last_valid_ = false;
    last_command_yaw_ = 0.0;
}

bool ShooterGate::update(double gimbal_yaw, double command_yaw, double distance_m,
                         bool aim_valid) {
    const double tolerance = distance_m > judge_distance_m_ ? second_tolerance_ : first_tolerance_;
    const bool command_stable =
        last_valid_ &&
        std::abs(wrap_angle(last_command_yaw_ - command_yaw)) < tolerance * 2.0;
    const bool gimbal_followed =
        last_valid_ &&
        std::abs(wrap_angle(gimbal_yaw - last_command_yaw_)) < tolerance;
    const bool shoot = aim_valid && command_stable && gimbal_followed;
    last_command_yaw_ = command_yaw;
    last_valid_ = true;
    return shoot;
}

bool fire_decision(const Aim& aim, double yaw_delta, double pitch_delta,
                   double fire_angle_deg) {
    if (!(fire_angle_deg > 0.0)) return false;
    if (!aim.valid || !aim.trusted) return false;
    if (aim.distance_m < FIRE_DIST_MIN_M || aim.distance_m > FIRE_DIST_MAX_M) return false;
    if (std::abs(yaw_delta * RAD2DEG) > fire_angle_deg) return false;
    if (std::abs(pitch_delta * RAD2DEG) > fire_angle_deg) return false;
    return true;
}

} // namespace armor

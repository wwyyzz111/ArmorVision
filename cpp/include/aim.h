#pragma once
// ============================================================================
//  aim.h —— 瞄准输出 + 开火裁决 + IMU 参考系变换
//  对应 Python main.py 的 aim_from_result / fire_decision / FireArbiter /
//  angle_delta_from_imu_reference / imu_transform_to_ref
// ============================================================================

#include "common.h"
#include "tracker.h"

namespace armor {

// IMU 四元数 -> 相机局部 EKF -> 静止参考 EKF 的刚体变换
// 对应 imu_transform_to_ref()
void imu_transform_to_ref(const std::array<double, 4>& q,
                          const Mat3& R_cam2chip, const Vec3& t_cam2chip,
                          Mat3& rotation, Vec3& translation);

// 从跟踪结果生成瞄准量(含标准差与 trusted)
// 对应 aim_from_result()
Aim aim_from_result(const TrackResult& track, int armor_id = -1,
                    double v0_mps = 0.0, double gravity_mps2 = 9.80665);

// 目标 yaw/pitch 增量(相对当前 IMU 姿态)
// 对应 angle_delta_from_imu_reference()
bool angle_delta_from_imu_reference(const TrackResult& track,
                                    const std::array<double, 4>& q,
                                    int armor_id, double& yaw_delta, double& pitch_delta,
                                    double v0_mps = 0.0, double gravity_mps2 = 9.80665);

// 当前 IMU 前向在 EKF 参考系下的 yaw/pitch（抬头为正）
void imu_forward_angles(const std::array<double, 4>& q,
                        double& yaw, double& pitch);

// 纯重力弹道解算：输入水平距离、目标相对高度(抬头为正)、初速和重力，
// 输出抬头为正的 pitch 与弹丸飞行时间；不可解返回 false。
bool solve_gravity_ballistic(double d, double h, double v0, double g,
                             double& pitch, double& fly_time);

// 开火裁决器(去抖)
class FireArbiter {
public:
    bool update(bool should_fire);
    void reset();
    bool state() const { return state_; }
private:
    int on_count_ = 0;
    int off_count_ = 0;
    bool state_ = false;
};

// 逐帧判断是否满足开火条件
// ShooterGate (ported from Tongji sp_vision_25 Shooter): command stability + gimbal follow.
class ShooterGate {
public:
    ShooterGate(double first_tolerance_deg, double second_tolerance_deg, double judge_distance_m);
    bool update(double gimbal_yaw, double command_yaw, double distance_m, bool aim_valid);
    void reset();
private:
    double first_tolerance_;
    double second_tolerance_;
    double judge_distance_m_;
    bool last_valid_ = false;
    double last_command_yaw_ = 0.0;
};

bool fire_decision(const Aim& aim, double yaw_delta, double pitch_delta,
                   double fire_angle_deg = FIRE_ANGLE_DEG);

} // namespace armor

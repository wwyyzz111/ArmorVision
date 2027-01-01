#pragma once
// ============================================================================
//  tracker.h —— 整车 8 维 EKF + 慢变量在线学习
//  对应 Python main.py 的 ArmorTracker 类
//  状态: [cx, vx, cy, vy, cz, vz, 角度, 角速度]
// ============================================================================

#include "common.h"
#include <array>
#include <tuple>
#include <vector>

namespace armor {

class ArmorTracker {
public:
    explicit ArmorTracker(double armor_radius = DEFAULT_ARMOR_RADIUS, int armor_num = ARMOR_NUM);

    void reset();

    // 输入该帧全部 PnP 结果，返回滤波后的目标位姿。无结果返回 nullptr。
    // detections: (位置, yaw, 重投影误差)，位置/角度在 EKF 系
    const TrackResult* update(double timestamp, const std::vector<Detection>& detections);

    // 主程序用于丢目标判断的只读访问器（不改变 EKF 逻辑）
    double last_measurement_time() const { return last_measurement_timestamp_; }

    // 当前半径(在线学习)
    double radius() const { return radius_; }
    const std::array<double, 4>& plate_dz() const { return plate_dz_; }
    const std::array<double, 4>& plate_da() const { return plate_da_; }
    double yaw_state() const { return x_[6]; }

    // 不改 EKF 状态，按当前 8 维状态外推某一装甲板在 dt_s 后的位置(用于弹丸飞行时间提前量)。
    // 只读 x_，运动模型与 predict() 的 F 矩阵严格一致。
    Vec3 predict_armor_position(int armor_id, double dt_s) const;

private:
    int armor_num_;
    double radius_;

    Vec8 x_ = Vec8::Zero();
    Mat8 P_ = Mat8::Identity();

    std::array<double, 4> plate_dz_{};
    std::array<bool, 4> plate_seen_{};
    std::array<double, 4> plate_da_{};
    std::array<bool, 4> plate_angle_seen_{};

    bool initialized_ = false;
    bool limit_hit_ = false;   // 学到的 plate_dz/plate_da 顶到限幅 -> 重置滤波器
    double last_timestamp_ = 0.0;
    double last_measurement_timestamp_ = -1e9;
    int last_armor_id_ = 0;
    TrackResult last_result_;

    // 内部方法
    double armor_angle(const Vec8& s, int id) const;
    double armor_z(const Vec8& s, int id) const;
    Vec3 armor_position(const Vec8& s, int id) const;
    Eigen::Vector4d measurement_from_state(const Vec8& s, int id) const;
    static Eigen::Vector4d measurement_from_pnp(const Vec3& pos, double yaw);
    Eigen::Matrix<double, 4, 8> measurement_jacobian(const Vec8& s, int id) const;
    Eigen::Matrix<double, 3, 8> aim_jacobian(const Vec8& s, int id) const;
    Vec3 aim_sigma(const Vec8& s, int id) const;
    Mat4 measurement_noise(const Eigen::Vector4d& meas, double reproj_px) const;

    void predict(double dt);
    void initialize(const Vec3& pos, double yaw);
    void learn_plate_height(int id, double z_measured);
    void learn_plate_angle(int id, double yaw_measured);
    void learn_radius(const std::vector<std::tuple<int, Vec3, double>>& matched);

    Eigen::Vector4d residual(const Eigen::Vector4d& meas, int id) const;
    int match(const Eigen::Vector4d& meas, const Mat4& noise,
              const std::vector<int>& used_ids, double& dist_sq) const;
    void apply_update(const Eigen::Vector4d& meas, const Mat4& noise, int id);
    bool diverged() const;
    TrackResult make_result() const;
};

} // namespace armor

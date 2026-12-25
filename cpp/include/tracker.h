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

    // 最近一次 update 使用的输入帧时间戳(预测瞄准/帧龄补偿起点)
    double last_timestamp() const { return last_timestamp_; }
    // 最近一次成功观测(匹配到装甲板)的帧时间戳; 从未观测返回 -1e9
    double last_measurement_time() const { return last_measurement_timestamp_; }
    // 是否已初始化且本帧有观测锚点(锚点 = 实测板位, 供预测/瞄准起点)
    bool has_anchor() const { return anchor_valid_; }
    // 本帧观测锚点(实测瞄准板位置, EKF 系); 无锚点时返回零向量
    Vec3 anchor_position() const { return anchor_valid_ ? anchor_pos_ : Vec3::Zero(); }
    // 锚点板(dt=0 时正对相机的板)的朝向角(EKF 系): 由锚点实测位置相对旋转中心的方位反推,
    // 与 x_/慢变量都无关, 就是本帧实测锚点对应的装甲板方位。
    double anchor_plate_angle() const;
    // 旋转中心速度: x_[1],x_[3] 与"中心位置差分"互补, 抑制小陀螺下中心速度的零点漂移
    Vec3 center_velocity_clean() const;
    // 角速度状态 rad/s
    double angular_velocity() const { return omega_eff_; }
    // 匀速模型预测: 某块装甲板在 dt 秒后的位置(dt = 帧龄 + 处理延迟 + 弹丸飞行时间)。
    // 以本帧观测到的板(anchor)的实测位置为起点做外推; id < 0 表示锚点板(即瞄准板),
    // 指定 id 且该 id 不是锚点板时退回 EKF 状态位置 + 同一外推模型。
    Vec3 predict_position(int id, double dt) const;
    // 锚点板(dt=0 时就被观测到的那块, 即发射瞬间正对镜头的板)在 dt 秒后的位置:
    // 从锚点出发、按锚点板自身绕中心的角速度做圆弧外推; 平移用中心速度 x_[1],x_[3]。
    // 与 predict_position(-1, dt) 的区别: 后者把"锚点板此刻的位置"当成 dt=0 起点,
    // 相当于延后发射; 发射瞬间应已转到锚点板自己的位置(若转了 90° 即换板)。
    Vec3 predict_anchor_plate(double dt) const;
    // 纯位置增量: 旋转中心速度 x_[1],x_[3] 平移 + 板绕中心角速度 x_[7] 的切向位移
    Vec3 predict_displacement(int id, double dt) const;
    // 调试/测试用: 状态里旋转中心的速度 (vx, vy)
    Vec3 center_velocity() const { return Vec3(x_[1], x_[3], 0.0); }
    // 本帧观测到的板 id(无观测返回 -1), 以及更新后状态的板位(未经锚点)
    int last_matched_id() const { return anchor_valid_ ? anchor_id_ : -1; }
    Vec3 state_position(int id) const;

    // 当前半径(在线学习)
    double radius() const { return radius_; }
    const std::array<double, 4>& plate_dz() const { return plate_dz_; }
    const std::array<double, 4>& plate_da() const { return plate_da_; }
    double yaw_state() const { return x_[6]; }

private:
    int armor_num_;
    double radius_;

    Vec8 x_ = Vec8::Zero();
    Mat8 P_ = Mat8::Identity();

    std::array<double, 4> plate_dz_{};
    std::array<bool, 4> plate_seen_{};
    std::array<double, 4> plate_da_{};
    std::array<bool, 4> plate_angle_seen_{};
    bool plate_any_seen_ = false;   // 重置后是否已有第一块板作基准
    int learn_frames_ = 0;          // 重置后的观测帧计数(冻结学习用)
    double omega_eff_ = 0.0;        // 有效角速度: 结合 EKF 角速度与相邻帧角度差分
    bool anchor_valid_ = false;     // 预测锚点: 最近一次匹配板的观测位置
    int anchor_id_ = 0;
    Vec3 anchor_pos_ = Vec3::Zero();
    bool center_valid_ = false;     // 上一帧旋转中心(用于中心速度差分)
    Vec3 center_pos_ = Vec3::Zero();
    double center_alpha_ = 0.0;
    double center_ts_ = 0.0;
    bool last_yaw_valid_ = false;   // 上一帧观测角度(用于差分角速度)
    double last_yaw_ = 0.0;
    double last_yaw_ts_ = 0.0;
    double last_obs_yaw_ = 0.0;
    int last_obs_id_ = -1;

    bool initialized_ = false;
    bool limit_hit_ = false;   // 学到的 plate_dz/plate_da 顶到限幅 -> 重置滤波器
    double last_timestamp_ = 0.0;
    double last_measurement_timestamp_ = -1e9;
    int last_armor_id_ = 0;
    double nik_sum_ = 0.0;   // 上一轮累计 NIS(自适应 Q 用)
    int nik_count_ = 0;
    int match_miss_ = 0;     // 有检测但连续未通过匹配门限的帧数(快速重捕获)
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
    Mat4 measurement_noise(const Eigen::Vector4d& meas, double reproj_px, double q_scale) const;

    void predict(double dt);
    void initialize(const Vec3& pos, double yaw);
    void learn_plate_height(int id, double z_measured);
    void learn_plate_angle(int id, double yaw_measured);
    void learn_radius(const std::vector<std::tuple<int, Vec3, double>>& matched);

    Eigen::Vector4d residual(const Eigen::Vector4d& meas, int id) const;
    int match(const Eigen::Vector4d& meas, const Mat4& noise,
              const std::vector<int>& used_ids, double& dist_sq, int preferred_id = -1) const;
    void apply_update(const Eigen::Vector4d& meas, const Mat4& noise, int id);
    bool diverged() const;
    TrackResult make_result() const;
};

} // namespace armor

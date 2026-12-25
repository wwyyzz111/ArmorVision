// ============================================================================
//  tracker.cpp —— 整车 8 维 EKF 实现
//  逐函数对应 Python main.py 的 ArmorTracker
// ============================================================================

#include "tracker.h"

#include <algorithm>
#include <cstdio>
#include <tuple>

namespace armor {

ArmorTracker::ArmorTracker(double armor_radius, int armor_num)
    : armor_num_(armor_num), radius_(armor_radius) {
    reset();
}

void ArmorTracker::reset() {
    x_ = Vec8::Zero();
    P_ = Mat8::Identity();
    plate_dz_.fill(0.0);
    plate_seen_.fill(false);
    plate_da_.fill(0.0);
    plate_angle_seen_.fill(false);
    plate_any_seen_ = false;
    learn_frames_ = 0;
    anchor_valid_ = false;
    anchor_id_ = 0;
    anchor_pos_.setZero();
    last_yaw_valid_ = false;
    last_yaw_ = 0.0;
    last_yaw_ts_ = 0.0;
    last_obs_yaw_ = 0.0;
    omega_eff_ = 0.0;
    center_valid_ = false;
    center_pos_.setZero();
    center_alpha_ = 0.0;
    center_ts_ = 0.0;
    initialized_ = false;
    limit_hit_ = false;
    last_timestamp_ = 0.0;
    last_measurement_timestamp_ = -1e9;
    last_armor_id_ = 0;
    nik_sum_ = 0.0;
    nik_count_ = 0;
    match_miss_ = 0;
}

Vec3 ArmorTracker::state_position(int id) const {
    double a = armor_angle(x_, id);
    return Vec3(x_[0] + radius_ * std::cos(a), x_[2] + radius_ * std::sin(a),
                x_[4] + plate_dz_[id]);
}

Vec3 ArmorTracker::predict_displacement(int id, double dt) const {
    if (dt <= 0.0) return Vec3::Zero();
    // 旋转中心按速度匀速平移, 板在半径 R 的圆上以 omega 精确转动(圆弧, 不是切线)
    double a = armor_angle(x_, id);
    // 角速度时间常数衰减: 停转/遮挡时 omega 不该一直空转(0 = 不衰减, 兼容旧行为)
    double w = omega_eff_;
    if (OMEGA_DECAY_TAU_S > 0.0 && dt > 0.0)
        w *= OMEGA_DECAY_TAU_S * (1.0 - std::exp(-dt / OMEGA_DECAY_TAU_S)) / dt;
    double th = w * dt;
    double arc_x = radius_ * (std::cos(a + th) - std::cos(a));
    double arc_y = radius_ * (std::sin(a + th) - std::sin(a));
    return Vec3(x_[1] * dt + arc_x, x_[3] * dt + arc_y, x_[5] * dt);
}

Vec3 ArmorTracker::predict_position(int id, double dt) const {
    // 没有锚点(刚 reset / 本帧无观测): 退回 EKF 状态位置
    if (id < 0) {
        if (!anchor_valid_) return state_position(0);
        return anchor_pos_ + predict_displacement(anchor_id_, std::max(0.0, dt));
    }
    Vec3 base = state_position(id);
    if (anchor_valid_ && anchor_id_ == id) base = anchor_pos_;
    return base + predict_displacement(id, std::max(0.0, dt));
}

double ArmorTracker::anchor_plate_angle() const {
    if (!anchor_valid_) return armor_angle(x_, 0);
    return std::atan2(anchor_pos_[1] - x_[2], anchor_pos_[0] - x_[0]);
}

// 旋转中心速度(旋转目标的平移速度): EKF 的 x_[1],x_[3] 是旋转中心速度, 但小陀螺下
// 中心位置估计会抖(每帧切换观测板), 中心速度也被带出零点漂移(x_[0] 的导数)。对静止
// 旋转目标, 用"旋转中心位置 = 锚点位置 - R*[cos a, sin a]"的一阶差分, 比 x_[1],x_[3]
// 干净得多; 这里用两者互补(若中心速度与差分不一致, 以差分优先)。
Vec3 ArmorTracker::center_velocity_clean() const {
    Vec3 v(x_[1], x_[3], x_[5]);
    if (!center_valid_) return v;
    double dt = last_timestamp_ - center_ts_;
    if (dt <= 1e-4 || dt > 0.2) return v;
    double cx = anchor_pos_[0] - radius_ * std::cos(center_alpha_);
    double cy = anchor_pos_[1] - radius_ * std::sin(center_alpha_);
    Vec3 diff((cx - center_pos_[0]) / dt, (cy - center_pos_[1]) / dt, 0.0);
    if (!std::isfinite(diff[0]) || !std::isfinite(diff[1])) return v;
    if (std::hypot(diff[0] - v[0], diff[1] - v[1]) > 2.0) return v;   // 换板/跳变, 不用差分
    return Vec3(diff[0], diff[1], v[2]);
}

Vec3 ArmorTracker::predict_anchor_plate(double dt) const {
    dt = std::max(0.0, dt);
    if (!anchor_valid_) return state_position(0);
    double w = omega_eff_;
    if (OMEGA_DECAY_TAU_S > 0.0 && dt > 0.0)
        w *= OMEGA_DECAY_TAU_S * (1.0 - std::exp(-dt / OMEGA_DECAY_TAU_S)) / dt;
    // 角度起点必须取锚点板实测位置对应的方位角, 而不是只由 EKF yaw 推出的几何角:
    // 小陀螺下 EKF 的 yaw 状态与观测板有相位差(慢变量), 用几何角会把起点的切向方向转偏。
    double a = anchor_plate_angle();
    double th = w * dt;
    double arc_x = radius_ * (std::cos(a + th) - std::cos(a));
    double arc_y = radius_ * (std::sin(a + th) - std::sin(a));
    Vec3 vc = center_velocity_clean();
    return anchor_pos_ + Vec3(vc[0] * dt + arc_x, vc[1] * dt + arc_y, vc[2] * dt);
}

double ArmorTracker::armor_angle(const Vec8& s, int id) const {
    return wrap_angle(s[6] + id * 2.0 * PI / armor_num_ + plate_da_[id]);
}

double ArmorTracker::armor_z(const Vec8& s, int id) const {
    return s[4] + plate_dz_[id];
}

Vec3 ArmorTracker::armor_position(const Vec8& s, int id) const {
    double a = armor_angle(s, id);
    return Vec3(s[0] + radius_ * std::cos(a),
                s[2] + radius_ * std::sin(a),
                armor_z(s, id));
}

Eigen::Vector4d ArmorTracker::measurement_from_state(const Vec8& s, int id) const {
    Vec3 p = armor_position(s, id);
    double horiz_sq = p[0]*p[0] + p[1]*p[1];
    double horiz = std::sqrt(std::max(horiz_sq, 1e-12));
    double dist = std::sqrt(std::max(horiz_sq + p[2]*p[2], 1e-12));
    return Eigen::Vector4d(std::atan2(p[1], p[0]),
                           std::atan2(p[2], horiz),
                           dist,
                           armor_angle(s, id));
}

Eigen::Vector4d ArmorTracker::measurement_from_pnp(const Vec3& pos, double yaw) {
    double x = pos[0], y = pos[1], z = pos[2];
    double horiz_sq = x*x + y*y;
    double horiz = std::sqrt(std::max(horiz_sq, 1e-12));
    double dist = std::sqrt(std::max(horiz_sq + z*z, 1e-12));
    return Eigen::Vector4d(std::atan2(y, x), std::atan2(z, horiz), dist, yaw);
}

Eigen::Matrix<double, 4, 8> ArmorTracker::measurement_jacobian(const Vec8& s, int id) const {
    double a = armor_angle(s, id);
    double sa = std::sin(a), ca = std::cos(a);
    Vec3 p = armor_position(s, id);
    double rho_sq = std::max(p[0]*p[0] + p[1]*p[1], 1e-12);
    double rho = std::sqrt(rho_sq);
    double dist = std::sqrt(std::max(rho_sq + p[2]*p[2], 1e-12));

    double dx_da = -radius_ * sa;
    double dy_da = radius_ * ca;

    // H_xyz_angle: 4x8
    Eigen::Matrix<double, 4, 8> H_xyz = Eigen::Matrix<double, 4, 8>::Zero();
    H_xyz(0, 0) = 1.0;  H_xyz(0, 6) = dx_da;
    H_xyz(1, 2) = 1.0;  H_xyz(1, 6) = dy_da;
    H_xyz(2, 4) = 1.0;
    H_xyz(3, 6) = 1.0;

    // H_ypd_xyz: 3x3
    double one_plus_slope = 1.0 + p[2]*p[2] / rho_sq;
    Eigen::Matrix<double, 3, 3> H_ypd;
    H_ypd << -p[1]/rho_sq, p[0]/rho_sq, 0.0,
             -p[0]*p[2]/(one_plus_slope*rho_sq*rho),
             -p[1]*p[2]/(one_plus_slope*rho_sq*rho),
             1.0/(one_plus_slope*rho),
             p[0]/dist, p[1]/dist, p[2]/dist;

    // H_ypda_xyz: 4x4
    Eigen::Matrix4d H_ypda = Eigen::Matrix4d::Zero();
    H_ypda.block<3,3>(0,0) = H_ypd;
    H_ypda(3, 3) = 1.0;

    return H_ypda * H_xyz;
}

Eigen::Matrix<double, 3, 8> ArmorTracker::aim_jacobian(const Vec8& s, int id) const {
    double a = armor_angle(s, id);
    double sa = std::sin(a), ca = std::cos(a);
    Vec3 p = armor_position(s, id);
    double rho_sq = std::max(p[0]*p[0] + p[1]*p[1], 1e-12);
    double rho = std::sqrt(rho_sq);
    double one_plus_slope = 1.0 + p[2]*p[2] / rho_sq;

    double dx_da = -radius_ * sa;
    double dy_da = radius_ * ca;

    // j_xyz_angle: 4x8
    Eigen::Matrix<double, 4, 8> j_xyz = Eigen::Matrix<double, 4, 8>::Zero();
    j_xyz(0, 0) = 1.0;  j_xyz(0, 6) = dx_da;
    j_xyz(1, 2) = 1.0;  j_xyz(1, 6) = dy_da;
    j_xyz(2, 4) = 1.0;
    j_xyz(3, 6) = 1.0;

    // j_aim_xyz: 3x3
    Eigen::Matrix<double, 3, 3> j_aim;
    j_aim << -p[1]/rho_sq, p[0]/rho_sq, 0.0,
             p[0]*p[2]/(one_plus_slope*rho_sq*rho),
             p[1]*p[2]/(one_plus_slope*rho_sq*rho),
             -1.0/(one_plus_slope*rho),
             p[0]/rho, p[1]/rho, 0.0;

    // j_aim_xyz @ j_xyz[:3, :]
    return j_aim * j_xyz.block<3, 8>(0, 0);
}

Vec3 ArmorTracker::aim_sigma(const Vec8& s, int id) const {
    auto J = aim_jacobian(s, id);
    Mat3 cov = J * P_ * J.transpose();
    return Vec3(std::sqrt(std::max(cov(0,0), 0.0)),
                std::sqrt(std::max(cov(1,1), 0.0)),
                std::sqrt(std::max(cov(2,2), 0.0)));
}

Mat4 ArmorTracker::measurement_noise(const Eigen::Vector4d& meas, double reproj_px,
                                     double q_scale) const {
    double los_yaw = meas[0], distance = meas[2], armor_yaw = meas[3];
    double delta = wrap_angle(armor_yaw - los_yaw - PI);
    double face_sq = std::cos(delta) * std::cos(delta);

    double distance_var = DISTANCE_VAR_BASE / std::max(face_sq, MIN_FACE_SQ);
    double armor_yaw_var = ARMOR_YAW_VAR_BASE + ARMOR_YAW_VAR_PER_METER * distance;

    // 自适应: 目标高机动(急停/急转/小陀螺变速)时增大观测噪声, 让模型更相信动力学
    double scale = (1.0 + std::pow(reproj_px / REPROJECTION_ERROR_SCALE_PX, 2.0)) / q_scale;

    Mat4 R = Mat4::Zero();
    R(0,0) = BEARING_VAR_BASE;
    R(1,1) = BEARING_VAR_BASE;
    R(2,2) = distance_var;
    R(3,3) = armor_yaw_var;
    return R * scale;
}

void ArmorTracker::predict(double dt) {
    dt = std::min(std::max(dt, 0.0), MAX_PREDICT_DT);
    if (dt <= 0.0) return;

    double decay;
    if (VERTICAL_VELOCITY_TIME_CONSTANT_S > 0.0)
        decay = std::exp(-dt / VERTICAL_VELOCITY_TIME_CONSTANT_S);
    else
        decay = 1.0;

    Mat8 F = Mat8::Identity();
    F(0,1) = dt;
    F(2,3) = dt;
    F(4,5) = dt * 0.5 * (1.0 + decay);
    F(5,5) = decay;
    F(6,7) = dt;

    double a = std::pow(dt, 4) / 4.0;
    double b = std::pow(dt, 3) / 2.0;
    double c = dt * dt;

    Mat8 Q = Mat8::Zero();
    // 三个位置/速度对
    Q(0,0) = a * PROCESS_ACCEL_VAR; Q(0,1) = b * PROCESS_ACCEL_VAR;
    Q(1,0) = b * PROCESS_ACCEL_VAR; Q(1,1) = c * PROCESS_ACCEL_VAR;
    Q(2,2) = a * PROCESS_ACCEL_VAR; Q(2,3) = b * PROCESS_ACCEL_VAR;
    Q(3,2) = b * PROCESS_ACCEL_VAR; Q(3,3) = c * PROCESS_ACCEL_VAR;
    Q(4,4) = a * PROCESS_ACCEL_VAR_Z; Q(4,5) = b * PROCESS_ACCEL_VAR_Z;
    Q(5,4) = b * PROCESS_ACCEL_VAR_Z; Q(5,5) = c * PROCESS_ACCEL_VAR_Z;
    // 角度/角速度
    Q(6,6) = a * PROCESS_ANGULAR_ACCEL_VAR; Q(6,7) = b * PROCESS_ANGULAR_ACCEL_VAR;
    Q(7,6) = b * PROCESS_ANGULAR_ACCEL_VAR; Q(7,7) = c * PROCESS_ANGULAR_ACCEL_VAR;

    x_ = F * x_;
    x_[6] = wrap_angle(x_[6]);
    P_ = F * P_ * F.transpose() + Q;
}

void ArmorTracker::initialize(const Vec3& pos, double yaw) {
    double angle = yaw;
    // Eigen 3.3(Jetson 自带)不支持向量变参构造, 逐元素赋值
    x_ = Vec8::Zero();
    x_[0] = pos[0] - radius_ * std::cos(angle);
    x_[1] = 0.0;
    x_[2] = pos[1] - radius_ * std::sin(angle);
    x_[3] = 0.0;
    x_[4] = pos[2];
    x_[5] = 0.0;
    x_[6] = angle;
    x_[7] = 0.0;
    P_ = initial_covariance();

    plate_dz_.fill(0.0);
    plate_seen_.fill(false);
    plate_seen_[0] = true;
    plate_da_.fill(0.0);
    plate_angle_seen_.fill(false);
    plate_angle_seen_[0] = true;
    plate_any_seen_ = false;
    learn_frames_ = 0;

    initialized_ = true;
    last_armor_id_ = 0;
}

void ArmorTracker::learn_plate_height(int id, double z_measured) {
    if (!PLATE_HEIGHT_TRACKING) return;
    // 刚初始化/重置后没有"相对基准": 第一块被观测的板只占位不累积(否则初始化板被当成
    // 0 偏移, 后续板相对它学出偏差, 稳定小陀螺会反复顶限幅 reset);
    // 并且冻结学习若干帧, 等 EKF 收敛后再学, 避免初始化瞬态把慢变量带偏。
    // 学习门控: 只用"本帧观测板 == 状态的匹配板"且残差在门内(常态小残差)时学;
    // 残差大时(初始化/换板/发散恢复中)不学, 避免把瞬态写进慢变量顶到限幅触发 reset。
    if (!plate_any_seen_) { plate_seen_[id] = true; plate_any_seen_ = true; return; }
    if (learn_frames_ < 30) return;   // 等 EKF 收敛(小陀螺下 omega 收敛约 1s)再学慢变量

    double residual = z_measured - armor_z(x_, id);
    if (std::abs(residual) > 0.02) return;   // 只学常态小残差(安装误差 ~几度), 瞬态/发散不学
    plate_dz_[id] += PLATE_HEIGHT_LEARN_RATE * residual;
    plate_seen_[id] = true;

    int seen_count = 0;
    double sum = 0;
    for (int i = 0; i < armor_num_; ++i)
        if (plate_seen_[i]) { seen_count++; sum += plate_dz_[i]; }

    if (seen_count >= 2) {
        double mean = sum / seen_count;
        for (int i = 0; i < armor_num_; ++i)
            if (plate_seen_[i]) plate_dz_[i] -= mean;
    } else {
        plate_dz_[id] = 0.0;
    }

    for (int i = 0; i < armor_num_; ++i)
        plate_dz_[i] = std::max(-PLATE_HEIGHT_LIMIT_M, std::min(PLATE_HEIGHT_LIMIT_M, plate_dz_[i]));
    // 限幅检查放在去均值/钳位之后(原来的检查在去均值前, 单块板刚过限幅就被复位)
    for (int i = 0; i < armor_num_; ++i)
        if (std::abs(plate_dz_[i]) >= PLATE_HEIGHT_LIMIT_M - 1e-9) limit_hit_ = true;
}

void ArmorTracker::learn_plate_angle(int id, double yaw_measured) {
    if (!PLATE_ANGLE_TRACKING) return;
    if (!plate_any_seen_) { plate_angle_seen_[id] = true; return; }
    if (learn_frames_ < 30) return;

    double residual = wrap_angle(yaw_measured - armor_angle(x_, id));
    if (std::abs(residual) > 0.02) return;
    plate_da_[id] += PLATE_ANGLE_LEARN_RATE * residual;
    plate_angle_seen_[id] = true;

    int seen_count = 0;
    double sum = 0;
    for (int i = 0; i < armor_num_; ++i)
        if (plate_angle_seen_[i]) { seen_count++; sum += plate_da_[i]; }

    if (seen_count >= 2) {
        double mean = sum / seen_count;
        for (int i = 0; i < armor_num_; ++i)
            if (plate_angle_seen_[i]) plate_da_[i] -= mean;
    } else {
        plate_da_[id] = 0.0;
    }

    double limit = PLATE_ANGLE_LIMIT_DEG * DEG2RAD;
    for (int i = 0; i < armor_num_; ++i)
        plate_da_[i] = std::max(-limit, std::min(limit, plate_da_[i]));
    for (int i = 0; i < armor_num_; ++i)
        if (std::abs(plate_da_[i]) >= limit - 1e-9) limit_hit_ = true;
}

void ArmorTracker::learn_radius(const std::vector<std::tuple<int, Vec3, double>>& matched) {
    if (!RADIUS_TRACKING || matched.size() < 2) return;

    std::vector<double> estimates;
    for (size_t i = 0; i < matched.size(); ++i) {
        for (size_t j = i + 1; j < matched.size(); ++j) {
            const Vec3& pa = std::get<1>(matched[i]);
            const Vec3& pb = std::get<1>(matched[j]);
            double ya = std::get<2>(matched[i]);
            double yb = std::get<2>(matched[j]);

            double delta = std::abs(wrap_angle(yb - ya));
            double spread = 2.0 * std::sin(delta * 0.5);
            if (spread < 0.3) continue;

            double tolerance = RADIUS_PAIR_TOLERANCE_DEG * DEG2RAD;
            if (std::abs(delta - PI * 0.5) > tolerance &&
                std::abs(delta - PI) > tolerance) continue;

            double d = std::hypot(pa[0]-pb[0], pa[1]-pb[1]);
            estimates.push_back(d / spread);
        }
    }

    if (estimates.empty()) return;
    double mean = 0;
    for (double e : estimates) mean += e;
    mean /= estimates.size();

    if (mean < RADIUS_LIMIT_MIN_M || mean > RADIUS_LIMIT_MAX_M) return;

    radius_ += RADIUS_LEARN_RATE * (mean - radius_);
    radius_ = std::max(RADIUS_LIMIT_MIN_M, std::min(RADIUS_LIMIT_MAX_M, radius_));
}

Eigen::Vector4d ArmorTracker::residual(const Eigen::Vector4d& meas, int id) const {
    Eigen::Vector4d pred = measurement_from_state(x_, id);
    Eigen::Vector4d r = meas - pred;
    r[0] = wrap_angle(r[0]);
    r[1] = wrap_angle(r[1]);
    r[3] = wrap_angle(r[3]);
    return r;
}

int ArmorTracker::match(const Eigen::Vector4d& meas, const Mat4& noise,
                        const std::vector<int>& used_ids, double& dist_sq,
                        int preferred_id) const {
    int best_id = -1;
    double best_d2 = 1e30;

    for (int id = 0; id < armor_num_; ++id) {
        if (std::find(used_ids.begin(), used_ids.end(), id) != used_ids.end()) continue;

        Eigen::Vector4d r = residual(meas, id);
        auto H = measurement_jacobian(x_, id);
        Mat4 S = H * P_ * H.transpose() + noise;

        Eigen::Vector4d solved = S.ldlt().solve(r);
        double d2 = r.dot(solved);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_id = id;
        }
    }
    // 板身份只由几何决定(马氏距离最小): 小陀螺转过 90° 后观测的是另一块板, 不能偏爱
    // 上一帧的板——把观测硬挂到上一帧的板头上会注入 90° 角度跳变, 把 yaw/omega 甩飞
    // (实测 spin14 下 omega 被甩到 -13.7 rad/s)。preferred_id 保留只为接口兼容。
    (void)preferred_id;
    dist_sq = best_d2;
    return best_id;
}

void ArmorTracker::apply_update(const Eigen::Vector4d& meas, const Mat4& noise, int id) {
    Eigen::Vector4d r = residual(meas, id);
    auto H = measurement_jacobian(x_, id);
    Mat4 S = H * P_ * H.transpose() + noise;

    // K = (H P)^T S^{-1}
    Eigen::Matrix<double, 8, 4> K = (S.ldlt().solve(H * P_)).transpose();

    x_ += K * r;
    x_[6] = wrap_angle(x_[6]);

    Mat8 I_KH = Mat8::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * noise * K.transpose();
    P_ = (P_ + P_.transpose()) * 0.5;
}

bool ArmorTracker::diverged() const {
    // 逐元素检查有限性(兼容旧版 Eigen，无 allFinite)
    for (int i = 0; i < 8; ++i)
        if (!std::isfinite(x_[i])) return true;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            if (!std::isfinite(P_(i, j))) return true;
    if (std::abs(x_[7]) > OMEGA_MAX) return true;
    return false;
}

TrackResult ArmorTracker::make_result() const {
    TrackResult r;
    r.matched_id = last_armor_id_;
    for (int id = 0; id < armor_num_; ++id) {
        double a = armor_angle(x_, id);
        r.plates[id].R = rotation_z(a) * rotation_y(ARMOR_PITCH_RAD);
        r.plates[id].t = armor_position(x_, id);
        r.plate_z[id] = armor_z(x_, id);
        r.plate_sigma[id] = aim_sigma(x_, id);
    }
    // 每块板位置协方差
    for (int id = 0; id < armor_num_; ++id) {
        double a = armor_angle(x_, id);
        Eigen::Matrix<double, 3, 8> J = Eigen::Matrix<double, 3, 8>::Zero();
        J(0,0) = 1.0; J(1,2) = 1.0; J(2,4) = 1.0;
        J(0,6) = -radius_ * std::sin(a);
        J(1,6) = radius_ * std::cos(a);
        r.plate_position_covariance[id] = J * P_ * J.transpose();
    }
    return r;
}

const TrackResult* ArmorTracker::update(double timestamp, const std::vector<Detection>& detections) {
    // 乱序保护
    if (initialized_ && timestamp <= last_timestamp_)
        return initialized_ ? &last_result_ : nullptr;

    if (initialized_)
        predict(timestamp - last_timestamp_);
    last_timestamp_ = timestamp;

    // 按重投影误差排序
    std::vector<Detection> items = detections;
    std::sort(items.begin(), items.end(),
              [](const Detection& a, const Detection& b) { return a.error_px < b.error_px; });

    std::vector<int> used_ids;

    if (!initialized_) {
        if (items.empty()) return nullptr;
        // 初始化的板固定为 id0(其朝向角 = 观测 yaw 本身)。EKF 状态把它当"朝向角 0"来建模,
        // 若直接拿观测 yaw 初始化, 状态 yaw 会落到任意非 0 值, 状态里"对每块板的身份归属"
        // 与观测的板朝向就错位(180° 时状态位置与观测一致, 但其它板身份全错位, 小陀螺下
        // 状态位置会立刻漂离观测)。因此初始状态 yaw = 0, 第一帧用标准量测更新把位置带入。
        initialize(items[0].position, 0.0);
        last_measurement_timestamp_ = timestamp;
        // 初始化板记为锚点(预测起点), 同时走一次正常更新, 避免"首帧状态在旧位置"的空窗
        anchor_id_ = last_armor_id_;
        anchor_pos_ = items[0].position;
        anchor_valid_ = true;
        const Detection& d0 = items[0];
        Eigen::Vector4d m0 = measurement_from_pnp(d0.position, d0.yaw);
        // 首帧多次更新让 yaw 状态贴近观测(否则 yaw 滞后约 90°)
        for (int it = 0; it < 6; ++it)
            apply_update(m0, measurement_noise(m0, d0.error_px, 1.0), last_armor_id_);
        last_obs_yaw_ = d0.yaw;
        used_ids.push_back(last_armor_id_);
        items.erase(items.begin());
    }

    // 自适应 Q 缩放: 用上一轮累计的归一化新息平方(NIS)判断目标是否在高机动
    // NIS 高 -> 调大观测噪声(等效放大过程噪声), 让状态更快跟上急停/急转
    double q_scale = 1.0;
    if (nik_count_ >= 3) {
        double nis = nik_sum_ / nik_count_;
        q_scale = std::max(0.25, std::min(4.0, nis / 4.0));
    }
    nik_sum_ = 0.0;
    nik_count_ = 0;

    std::vector<std::tuple<int, Vec3, double>> matched;
    for (const auto& det : items) {
        Eigen::Vector4d meas = measurement_from_pnp(det.position, det.yaw);
        Mat4 noise = measurement_noise(meas, det.error_px, q_scale);

        double d2;
        int id = match(meas, noise, used_ids, d2, last_armor_id_);
        if (id < 0 || d2 > MATCH_GATE_CHI2) continue;
        nik_sum_ += d2;
        nik_count_++;

        // 先学慢变量，再更新滤波器
        if (learn_frames_ < 1000) learn_frames_++;
        learn_plate_height(id, det.position[2]);
        learn_plate_angle(id, det.yaw);
        if (limit_hit_) {
            std::fprintf(stderr, "\n[EKF] plate_dz/plate_da 顶到限幅, reset tracker\n");
            reset();
            return nullptr;
        }

        apply_update(meas, noise, id);
        // 记录该帧实际观测作为预测锚点
        anchor_id_ = id;
        anchor_pos_ = det.position;
        last_obs_yaw_ = det.yaw;
        anchor_valid_ = true;
        used_ids.push_back(id);
        last_armor_id_ = id;
        last_measurement_timestamp_ = timestamp;
        matched.emplace_back(id, det.position, det.yaw);

        if (diverged()) {
            reset();
            return nullptr;
        }
    }

    // 快速重新捕获: 有检测但连续 N 帧没有任何板通过马氏门限 -> 立刻重置,
    // 下一帧用当前检测重新初始化(不等 LOST_TIMEOUT 0.3s), 避免状态长时间滞后
    if (!items.empty()) {
        if (nik_count_ == 0) {
            if (++match_miss_ >= MATCH_MISS_RESET_FRAMES) {
                std::fprintf(stderr, "\n[EKF] 连续 %d 帧检测未匹配, reset tracker (快速重捕获)\n",
                             match_miss_);
                reset();
                return nullptr;
            }
        } else {
            match_miss_ = 0;
        }
    } else {
        match_miss_ = 0;
    }

    // 有效角速度 = EKF 角速度与"相邻帧观测角度差分"的加权(tracker 内已用观测 yaw 做过更新,
    // 此处仅做平滑, 防止单帧观测跳变把 x_[7] 拉偏导致预测漂移)
    if (last_yaw_valid_ && timestamp > last_yaw_ts_ + 1e-6) {
        // 角度差分只认"同一块板"的相邻帧: 换板时角度差包含 90° 跳变, 不能直接做差分
        double om_diff = wrap_angle(last_obs_yaw_ - last_yaw_) / (timestamp - last_yaw_ts_);
        bool same_plate = (anchor_id_ == last_obs_id_);
        if (same_plate && std::abs(om_diff) < 2.0 * OMEGA_MAX)
            omega_eff_ = 0.7 * x_[7] + 0.3 * om_diff;
        else
            omega_eff_ = x_[7];
    } else {
        omega_eff_ = x_[7];
    }
    if (anchor_valid_) {
        last_yaw_ = last_obs_yaw_;
        last_yaw_ts_ = timestamp;
        last_obs_id_ = anchor_id_;
        last_yaw_valid_ = true;
        // 旋转中心差分基准: 中心 = 锚点 - R*[cos a, sin a] (a = 锚点实测方位)
        double aa = std::atan2(anchor_pos_[1] - x_[2], anchor_pos_[0] - x_[0]);
        center_pos_ = Vec3(anchor_pos_[0] - radius_ * std::cos(aa),
                           anchor_pos_[1] - radius_ * std::sin(aa), 0.0);
        center_alpha_ = aa;
        center_ts_ = timestamp;
        center_valid_ = true;
    }

    learn_radius(matched);

    if (last_measurement_timestamp_ > -1e9) {
        if (timestamp - last_measurement_timestamp_ > LOST_TIMEOUT_S) {
            reset();
            return nullptr;
        }
    }

    if (!initialized_) return nullptr;

    last_result_ = make_result();
    return &last_result_;
}

} // namespace armor

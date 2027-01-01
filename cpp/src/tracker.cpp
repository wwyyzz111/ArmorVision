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
    initialized_ = false;
    limit_hit_ = false;
    last_timestamp_ = 0.0;
    last_measurement_timestamp_ = -1e9;
    last_armor_id_ = 0;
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

Mat4 ArmorTracker::measurement_noise(const Eigen::Vector4d& meas, double reproj_px) const {
    double los_yaw = meas[0], distance = meas[2], armor_yaw = meas[3];
    double delta = wrap_angle(armor_yaw - los_yaw - PI);
    double face_sq = std::cos(delta) * std::cos(delta);

    double distance_var = DISTANCE_VAR_BASE / std::max(face_sq, MIN_FACE_SQ);
    double armor_yaw_var = ARMOR_YAW_VAR_BASE + ARMOR_YAW_VAR_PER_METER * distance;

    double scale = 1.0 + std::pow(reproj_px / REPROJECTION_ERROR_SCALE_PX, 2.0);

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

    initialized_ = true;
    last_armor_id_ = 0;
}

void ArmorTracker::learn_plate_height(int id, double z_measured) {
    if (!PLATE_HEIGHT_TRACKING) return;

    double residual = z_measured - armor_z(x_, id);
    plate_dz_[id] += PLATE_HEIGHT_LEARN_RATE * residual;
    // 去掉 limit_hit_ 触发: 顶到限幅只钳位, 不重置整个 tracker(避免频繁 reset 导致跟踪断续)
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
}

void ArmorTracker::learn_plate_angle(int id, double yaw_measured) {
    if (!PLATE_ANGLE_TRACKING) return;

    double residual = wrap_angle(yaw_measured - armor_angle(x_, id));
    plate_da_[id] += PLATE_ANGLE_LEARN_RATE * residual;
    // 去掉 limit_hit_ 触发: 顶到限幅只钳位, 不重置整个 tracker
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
                        const std::vector<int>& used_ids, double& dist_sq) const {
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
    // 选"外法线最朝向相机"的板作为目标板(matched_id)：
    // 旋转中的装甲板，该打的是那块正对相机(外法线指向相机)的板，而不是"最后被处理的板"。
    // 判据: 板子外法线单位向量 n 与「板子->相机」方向单位向量 d 的点积最大。
    double best_dot = -1e30;
    int best_id = last_armor_id_;
    for (int id = 0; id < armor_num_; ++id) {
        double a = armor_angle(x_, id);
        Vec3 p = armor_position(x_, id);
        double plen = std::hypot(p[0], p[1]);
        if (plen < 1e-9) continue;
        double nx = std::cos(a), ny = std::sin(a);          // 外法线(径向朝外)
        double dx = -p[0] / plen, dy = -p[1] / plen;         // 板子->相机(指向原点)
        double dot = nx * dx + ny * dy;
        if (dot > best_dot) { best_dot = dot; best_id = id; }
    }
    r.matched_id = best_id;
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

Vec3 ArmorTracker::predict_armor_position(int armor_id, double dt_s) const {
    if (!initialized_ || armor_id < 0 || armor_id >= armor_num_ ||
        !std::isfinite(dt_s) || dt_s <= 0.0)
        return armor_position(x_, armor_id);

    // 只做输出外推，不修改 EKF 的 x_/P_/last_timestamp_；
    // 运动模型与 predict() 的 F 矩阵严格一致：
    //   x[0] += x[1]*dt  (cx)
    //   x[2] += x[3]*dt  (cy)
    //   x[4] += x[5]*dt*0.5*(1+decay)  (cz, 竖直速度带衰减)
    //   x[6] += x[7]*dt  (角度)
    dt_s = std::min(dt_s, MAX_PREDICT_DT);
    double decay = 1.0;
    if (VERTICAL_VELOCITY_TIME_CONSTANT_S > 0.0)
        decay = std::exp(-dt_s / VERTICAL_VELOCITY_TIME_CONSTANT_S);

    Vec8 s = x_;
    s[0] = x_[0] + x_[1] * dt_s;
    s[2] = x_[2] + x_[3] * dt_s;
    s[4] = x_[4] + x_[5] * dt_s * 0.5 * (1.0 + decay);
    s[6] = wrap_angle(x_[6] + x_[7] * dt_s);
    return armor_position(s, armor_id);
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
        initialize(items[0].position, items[0].yaw);
        last_measurement_timestamp_ = timestamp;
        used_ids.push_back(last_armor_id_);
        items.erase(items.begin());
    }

    std::vector<std::tuple<int, Vec3, double>> matched;
    for (const auto& det : items) {
        Eigen::Vector4d meas = measurement_from_pnp(det.position, det.yaw);
        Mat4 noise = measurement_noise(meas, det.error_px);

        double d2;
        int id = match(meas, noise, used_ids, d2);
        if (id < 0 || d2 > MATCH_GATE_CHI2) continue;

        // 先学慢变量，再更新滤波器
        learn_plate_height(id, det.position[2]);
        learn_plate_angle(id, det.yaw);
        // 去掉 limit_hit_ -> reset: plate_dz/plate_da 顶限幅时已在 learn 内钳位,
        // 不再重置整个 tracker(避免频繁 reset 导致跟踪断续、预测框对不上)。

        apply_update(meas, noise, id);
        used_ids.push_back(id);
        last_armor_id_ = id;
        last_measurement_timestamp_ = timestamp;
        matched.emplace_back(id, det.position, det.yaw);

        if (diverged()) {
            reset();
            return nullptr;
        }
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

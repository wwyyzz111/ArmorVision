#pragma once
// ============================================================================
//  common.h —— 公共数学工具、常量、结构体
//  对应 Python main.py 里的 _wrap_angle / _rotation_z / _rotation_y /
//  to_ekf_axis / to_camera_axis / to_ekf_rotation / to_camera_rotation /
//  以及所有调参常量(调参总入口 ①~⑨)
// ============================================================================

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <vector>
#include <array>
#include <string>
#include <cstdint>

namespace armor {

// ———— 类型别名 ————
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;
using Vec8 = Eigen::Matrix<double, 8, 1>;
using Mat8 = Eigen::Matrix<double, 8, 8>;
using Quat = Eigen::Quaterniond;

// ———— 常量 ————
constexpr double PI = 3.14159265358979323846;
constexpr double DEG2RAD = PI / 180.0;
constexpr double RAD2DEG = 180.0 / PI;

// ============================================================================
// ① 相机参数
// ============================================================================
constexpr double EXPOSURE_TIME_US   = 11000.0;
constexpr double GAIN_DB            = 14.0;
constexpr double CAMERA_GAMMA       = 0.7;
constexpr int    TARGET_FPS         = 60;
constexpr int    IMAGE_WIDTH        = 1440;
constexpr int    IMAGE_HEIGHT       = 1080;

// ============================================================================
// ② 检测参数
// ============================================================================
constexpr double DETECTION_CONFIDENCE = 0.05;
constexpr int    DETECTION_IMAGE_SIZE = 768;
constexpr int    DETECTION_MAX_TARGETS = 3;
// 模型文件路径(可被 params.json 覆盖)
inline std::string DETECTION_MODEL = "best.engine";

// ============================================================================
// ③ 角点细化参数
// ============================================================================
constexpr double ROI_MARGIN_RATIO   = 0.35;
constexpr int    ROI_MARGIN_MIN_PX  = 10;
constexpr int    ROI_MARGIN_MAX_PX  = 80;
constexpr int    MIN_ROI_SIDE_PX    = 24;
constexpr int    CONTOURS_PER_METHOD = 3;
constexpr double MIN_CONTOUR_AREA_PX = 60.0;
constexpr double AREA_RATIO_MIN     = 0.25;
constexpr double AREA_RATIO_MAX     = 2.50;
constexpr double SHIFT_RATIO_MAX    = 0.35;
constexpr double EDGE_RATIO_MIN     = 0.10;
constexpr double COST_AREA_WEIGHT   = 0.50;
constexpr double MAX_COST           = 0.70;

// ============================================================================
// ④ PnP 解算参数
// ============================================================================
constexpr double YAW_RANGE_DEG       = 90.0;
constexpr double YAW_STEP_DEG        = 1.0;
constexpr double MEAN_REPROJECTION_ERROR_LIMIT_PX = 2.0;
constexpr double MAX_SINGLE_CORNER_ERROR_LIMIT_PX = 5.0;
constexpr double MIN_QUAD_AREA_PX    = 200.0;

// ============================================================================
// ⑤ 几何标定
// ============================================================================
// 2026-12-27 实测白色数字面板四角宽×高为 57×90 mm（不是整块装甲外板 140×120 mm）
constexpr double DIGIT_WIDTH_M   = 0.057;
constexpr double DIGIT_HEIGHT_M  = 0.090;
// 小装甲板外形尺寸(只用于开火命中窗口/面朝门限, 不参与 PnP; 2026-12-27 实测 宽140mm 高120mm)
constexpr double ARMOR_PLATE_WIDTH_M  = 0.140;
constexpr double ARMOR_PLATE_HEIGHT_M = 0.120;
constexpr int    ARMOR_NUM       = 4;
constexpr double DEFAULT_ARMOR_RADIUS = 0.30;
constexpr double ARMOR_PITCH_DEG = 15.0;
constexpr double ARMOR_PITCH_RAD = ARMOR_PITCH_DEG * DEG2RAD;

// 数字四角(米)，顺序 左上->右上->右下->左下，装甲板系 x=外法线
inline const std::array<Vec3, 4>& object_points() {
    static const std::array<Vec3, 4> pts = {{
        Vec3(0.0, +DIGIT_WIDTH_M * 0.5, -DIGIT_HEIGHT_M * 0.5),
        Vec3(0.0, -DIGIT_WIDTH_M * 0.5, -DIGIT_HEIGHT_M * 0.5),
        Vec3(0.0, -DIGIT_WIDTH_M * 0.5, +DIGIT_HEIGHT_M * 0.5),
        Vec3(0.0, +DIGIT_WIDTH_M * 0.5, +DIGIT_HEIGHT_M * 0.5),
    }};
    return pts;
}

// ============================================================================
// ⑥ 观测噪声
// ============================================================================
constexpr double BEARING_VAR_BASE    = 4.0e-3;
constexpr double DISTANCE_VAR_BASE   = 4.0e-2;
constexpr double ARMOR_YAW_VAR_BASE  = 5.0e-2;
constexpr double MIN_FACE_SQ         = 0.02;
constexpr double ARMOR_YAW_VAR_PER_METER = 2.0e-2;
constexpr double REPROJECTION_ERROR_SCALE_PX = 2.0;

// ============================================================================
// ⑦ 过程噪声与门限
// ============================================================================
inline Mat8 initial_covariance() {
    Mat8 P = Mat8::Zero();
    P(0,0)=1.0; P(1,1)=64.0; P(2,2)=1.0; P(3,3)=64.0;
    P(4,4)=0.25; P(5,5)=4.0; P(6,6)=0.4; P(7,7)=110.0;
    return P;
}
constexpr double PROCESS_ACCEL_VAR          = 100.0;
constexpr double PROCESS_ANGULAR_ACCEL_VAR  = 400.0;
constexpr double PROCESS_ACCEL_VAR_Z        = 4.0;
constexpr double VERTICAL_VELOCITY_TIME_CONSTANT_S = 0.25;
constexpr double MAX_PREDICT_DT             = 0.5;   // 帧龄+延迟+飞行时间可能超过 0.1s(3m@25m/s≈0.12s)
constexpr double OMEGA_DECAY_TAU_S          = 0.0;   // >0: 预测时角速度按 exp(-dt/tau) 衰减(停转场景用)
constexpr double LOST_TIMEOUT_S             = 0.3;
constexpr double MATCH_GATE_CHI2            = 15.0;
constexpr int    MATCH_MISS_RESET_FRAMES    = 3;    // 有检测但连续 N 帧未匹配 -> 立即重置重捕获
constexpr double OMEGA_MAX                  = 40.0;

// ============================================================================
// ⑧ 慢变量学习
// ============================================================================
constexpr bool   PLATE_HEIGHT_TRACKING    = true;
constexpr double PLATE_HEIGHT_LEARN_RATE  = 0.10;
constexpr double PLATE_HEIGHT_LIMIT_M     = 0.08;   // 收紧: 原 0.35, 学歪了整车高度会散
constexpr bool   PLATE_ANGLE_TRACKING     = true;
constexpr double PLATE_ANGLE_LEARN_RATE   = 0.08;
constexpr double PLATE_ANGLE_LIMIT_DEG    = 4.0;    // 收紧: 原 12, 学歪了板间不再 90°
constexpr bool   RADIUS_TRACKING          = false;  // 关掉在线半径学习, 固定 0.30
constexpr double RADIUS_LEARN_RATE        = 0.02;
constexpr double RADIUS_LIMIT_MIN_M       = 0.15;
constexpr double RADIUS_LIMIT_MAX_M       = 0.45;
constexpr double RADIUS_PAIR_TOLERANCE_DEG = 25.0;

// ============================================================================
// ⑨ 瞄准输出 / 开火裁决
// ============================================================================
constexpr double AIM_TRUST_DEG        = 3.0;
constexpr double FIRE_ANGLE_DEG       = 2.0;
constexpr double FIRE_DIST_MIN_M      = 0.5;
constexpr double FIRE_DIST_MAX_M      = 6.0;
constexpr int    FIRE_DEBOUNCE_ON     = 3;   // 98fps 下 ≈30ms
constexpr int    FIRE_DEBOUNCE_OFF    = 2;   // ≈20ms

// ============================================================================
// 数学工具
// ============================================================================
// 角度归一化到 [-pi, pi]
inline double wrap_angle(double a) {
    return std::atan2(std::sin(a), std::cos(a));
}

// 绕 z 轴旋转(yaw)
inline Mat3 rotation_z(double a) {
    double c = std::cos(a), s = std::sin(a);
    Mat3 R;
    R << c, -s, 0.0,
         s,  c, 0.0,
         0.0,0.0,1.0;
    return R;
}

// 绕 y 轴旋转(pitch)
inline Mat3 rotation_y(double a) {
    double c = std::cos(a), s = std::sin(a);
    Mat3 R;
    R <<  c, 0.0, s,
         0.0, 1.0,0.0,
        -s,  0.0, c;
    return R;
}

// ———— 坐标换序 ————
// 相机系(右,下,前) <-> EKF 系(前,右,下)
inline Vec3 to_ekf_axis(const Vec3& v) { return Vec3(v[2], v[0], v[1]); }
inline Vec3 to_camera_axis(const Vec3& v) { return Vec3(v[1], v[2], v[0]); }
inline Mat3 to_ekf_rotation(const Mat3& R) {
    Mat3 out;
    out.row(0) = R.row(2);
    out.row(1) = R.row(0);
    out.row(2) = R.row(1);
    return out;
}
inline Mat3 to_camera_rotation(const Mat3& R) {
    Mat3 out;
    out.row(0) = R.row(1);
    out.row(1) = R.row(2);
    out.row(2) = R.row(0);
    return out;
}

// 四元数 [w,x,y,z] -> 旋转矩阵(与 imu_serial.quat_to_R 一致)
inline Mat3 quat_to_R(double w, double x, double y, double z) {
    double n = std::sqrt(w*w + x*x + y*y + z*z);
    if (n < 1e-12) return Mat3::Identity();
    w/=n; x/=n; y/=n; z/=n;
    Mat3 R;
    R << 1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y),
         2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x),
         2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y);
    return R;
}

// ============================================================================
// 数据结构
// ============================================================================

// 一块装甲板的检测结果：(EKF系位置, yaw角, 重投影误差px)
struct Detection {
    Vec3 position;
    double yaw;
    double error_px;
    double cam_yaw = 0.0;   // 相机系 yaw (solve_pnp 诊断输出用)
};

// 一块装甲板的位姿：(R_armor2ekf, T_armor2ekf)
struct Plate {
    Mat3 R;
    Vec3 t;
};

// 跟踪结果
struct TrackResult {
    int matched_id = 0;
    std::array<Plate, ARMOR_NUM> plates;
    std::array<double, ARMOR_NUM> plate_z{};
    std::array<Vec3, ARMOR_NUM> plate_sigma{};  // (方位角std, 抬头角std, 水平距离std)
    std::array<Mat3, ARMOR_NUM> plate_position_covariance{};
    Mat3 rotation_to_ref = Mat3::Identity();
    Vec3 translation_to_ref = Vec3::Zero();
    bool has_ref = false;
};

// 瞄准结果
struct Aim {
    bool valid = false;
    double yaw_deg = 0.0;
    double pitch_deg = 0.0;
    double distance_m = 0.0;
    double yaw_std_deg = 0.0;
    double pitch_std_deg = 0.0;
    double distance_std_m = 0.0;
    bool trusted = false;
    int armor_id = 0;
};

// 实测距离-落点补偿表（来自 aim_comp.json，由 tools/fit_aim_comp.py 生成）
// f(d) = a3*d^3 + a2*d^2 + a1*d + a0  [cm]，d=炮口→装甲板距离(m)，正=落点偏高
struct AimCompTable {
    double a3 = -0.262256, a2 = 1.477767, a1 = -5.528305, a0 = 9.608481;
    double d_lo = 0.6, d_hi = 5.0;
};

} // namespace armor

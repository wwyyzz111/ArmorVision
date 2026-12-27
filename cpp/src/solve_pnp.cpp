// ============================================================================
//  solve_pnp.cpp —— PnP 解算实现
//  对应 Python main.py 的 solve_armor / _refine / build_detection
// ============================================================================

#include "solve_pnp.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>

namespace armor {

// ———— 全局内参/外参单例 ————
static Intrinsics g_intrinsics;
static Extrinsic g_extrinsic;

const Intrinsics& Intrinsics::instance() { return g_intrinsics; }
void Intrinsics::set(const Mat3& K, const std::array<double, 5>& D) {
    g_intrinsics.K = K;
    g_intrinsics.Kinv = K.inverse();
    g_intrinsics.D = D;
    g_intrinsics.loaded = true;
}

const Extrinsic& Extrinsic::instance() { return g_extrinsic; }
void Extrinsic::set(const Mat3& R, const Vec3& t) {
    g_extrinsic.R_cam2chip = R;
    g_extrinsic.t_cam2chip = t;
    g_extrinsic.loaded = true;
}

// ———— 角点排序(左上->右上->右下->左下) ————
void order_corners(std::vector<cv::Point2f>& pts) {
    if (pts.size() != 4) return;
    cv::Point2f center(0, 0);
    for (auto& p : pts) center += p;
    center *= 0.25f;

    // 按角度排序
    std::sort(pts.begin(), pts.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
        return std::atan2(a.y - center.y, a.x - center.x) <
               std::atan2(b.y - center.y, b.x - center.x);
    });

    // 有向面积(正 = 顺时针, 图像坐标 y 向下)
    double signed_area = 0;
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        signed_area += pts[i].x * pts[j].y - pts[i].y * pts[j].x;
    }
    if (signed_area < 0) std::reverse(pts.begin(), pts.end());

    // 左上角 = x+y 最小，放到首位
    int start = 0;
    double min_sum = pts[0].x + pts[0].y;
    for (int i = 1; i < 4; ++i) {
        double s = pts[i].x + pts[i].y;
        if (s < min_sum) { min_sum = s; start = i; }
    }
    std::rotate(pts.begin(), pts.begin() + start, pts.end());
}

double quad_area(const std::vector<cv::Point2f>& pts) {
    if (pts.size() != 4) return 0.0;
    return std::abs(cv::contourArea(pts));
}

// ———— 预计算枚举朝向(启动时一次) ————
struct YawPoseTable {
    std::vector<Mat3> rotations;          // 每个朝向的 R_armor2camera
    std::vector<std::array<Vec3, 4>> projected;  // 每个朝向下 K R P 的逐点结果
};

static YawPoseTable build_yaw_poses(const Mat3& K) {
    YawPoseTable table;
    int step = std::max(static_cast<int>(YAW_STEP_DEG), 1);
    int range = static_cast<int>(YAW_RANGE_DEG);
    const auto& obj = object_points();

    for (int offset = -range; offset <= range; offset += step) {
        double psi = PI + offset * DEG2RAD;
        // 对应 Python: to_camera_rotation(_rotation_z(psi) @ _rotation_y(ARMOR_PITCH_RAD))
        Mat3 R_armor2ekf = rotation_z(psi) * rotation_y(ARMOR_PITCH_RAD);
        Mat3 R_armor2camera = to_camera_rotation(R_armor2ekf);

        std::array<Vec3, 4> proj;
        for (int i = 0; i < 4; ++i) {
            proj[i] = K * (R_armor2camera * obj[i]);
        }
        table.rotations.push_back(R_armor2camera);
        table.projected.push_back(proj);
    }
    return table;
}

// 最小二乘求平移的预计算(对应 _least_squares_plan)
// 给定理想点(去畸变后)，求解 3x8 伪逆
static void least_squares_plan(const std::vector<cv::Point2f>& ideal,
                               Eigen::MatrixXd& pinv,
                               Eigen::Matrix<double, 3, 8>& translation_pinv) {
    const auto& K = Intrinsics::instance().K;
    Mat3 Kinv = K.inverse();
    int n = static_cast<int>(ideal.size());
    // A: 2n x 3, 每点两行 [1,0,-u] 和 [0,1,-v]
    Eigen::MatrixXd A(2 * n, 3);
    for (int i = 0; i < n; ++i) {
        double u = ideal[i].x, v = ideal[i].y;
        A(2*i, 0) = 1.0; A(2*i, 1) = 0.0; A(2*i, 2) = -u;
        A(2*i+1, 0) = 0.0; A(2*i+1, 1) = 1.0; A(2*i+1, 2) = -v;
    }
    pinv = A.completeOrthogonalDecomposition().pseudoInverse();  // 3x2n
    // translation_pinv = Kinv @ pinv  (3x2n)
    translation_pinv = Kinv * pinv;
}

PnPSolution solve_armor(const std::vector<cv::Point2f>& image_points) {
    PnPSolution result;
    if (image_points.size() != 4) return result;

    const auto& intr = Intrinsics::instance();
    if (!intr.loaded) return result;

    // 1. 去畸变(对应 cv2.undistortPoints)
    cv::Mat pts_in(1, 4, CV_32FC2);
    for (int i = 0; i < 4; ++i) {
        pts_in.at<cv::Vec2f>(0, i) = cv::Vec2f(image_points[i].x, image_points[i].y);
    }
    cv::Mat K_cv(3, 3, CV_64F), D_cv(1, 5, CV_64F);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            K_cv.at<double>(r, c) = intr.K(r, c);
    for (int i = 0; i < 5; ++i) D_cv.at<double>(0, i) = intr.D[i];

    cv::Mat ideal_cv;
    cv::undistortPoints(pts_in, ideal_cv, K_cv, D_cv, cv::noArray(), K_cv);
    std::vector<cv::Point2f> ideal(4);
    for (int i = 0; i < 4; ++i) {
        ideal[i] = cv::Point2f(ideal_cv.at<cv::Vec2f>(0, i)[0], ideal_cv.at<cv::Vec2f>(0, i)[1]);
    }

    // 2. 预计算
    Eigen::MatrixXd pinv;                     // 3x8
    Eigen::Matrix<double, 3, 8> translation_pinv;
    least_squares_plan(ideal, pinv, translation_pinv);

    static YawPoseTable table = build_yaw_poses(intr.K);
    const size_t n_poses = table.rotations.size();
    if (n_poses == 0) return result;

    // 3. 枚举所有朝向，算重投影误差
    const auto& obj = object_points();
    double best_error = 1e30;
    int best_idx = -1;
    Vec3 best_translation = Vec3::Zero();

    for (size_t k = 0; k < n_poses; ++k) {
        // rhs: 8x1, 每点两行 [u*m2 - m0, v*m2 - m1]
        Eigen::Matrix<double, 8, 1> rhs;
        bool all_depth_pos = true;
        for (int i = 0; i < 4; ++i) {
            Vec3 m = table.projected[k][i];  // K R P
            double u = ideal[i].x, v = ideal[i].y;
            rhs(2*i)   = u * m[2] - m[0];
            rhs(2*i+1) = v * m[2] - m[1];
        }

        // translation = translation_pinv @ rhs  (3x1)
        Vec3 translation = translation_pinv * rhs;

        // 重投影误差
        // 注意: m = K·R·P 是像素单位, translation = t 是米单位,
        // 要得到 K(RP+t) 必须用 K·t(像素), 不能直接 m + t(像素+米, 单位错)。
        // Python 里 homogeneous = YAW_PROJECTED + pinv@rhs, 其中 pinv@rhs = K·t。
        Vec3 Kt = intr.K * translation;
        double sum_err = 0;
        bool depth_pos = true;
        for (int i = 0; i < 4; ++i) {
            Vec3 m = table.projected[k][i];
            Vec3 h = m + Kt;  // K(RP + t)
            double depth = h[2];
            if (depth <= 0.0) { depth_pos = false; break; }
            double px = h[0] / depth, py = h[1] / depth;
            double dx = px - ideal[i].x, dy = py - ideal[i].y;
            sum_err += std::sqrt(dx*dx + dy*dy);
        }
        if (!depth_pos) continue;

        double mean_err = sum_err / 4.0;

        // 外法线必须朝向相机: R 第一列(外法线)点乘 translation < 0
        Vec3 normal = table.rotations[k].col(0);
        if (normal.dot(translation) >= 0.0) continue;

        if (mean_err < best_error) {
            best_error = mean_err;
            best_idx = static_cast<int>(k);
            best_translation = translation;
        }
    }

    if (best_idx < 0) return result;

    Mat3 R_best = table.rotations[best_idx];
    Vec3 t_best = best_translation;

    // 4. solvePnP 精修(对应 _refine)
    cv::Mat obj_cv(4, 1, CV_64FC3), img_cv(4, 1, CV_64FC2);
    for (int i = 0; i < 4; ++i) {
        obj_cv.at<cv::Vec3d>(i, 0) = cv::Vec3d(obj[i][0], obj[i][1], obj[i][2]);
        img_cv.at<cv::Vec2d>(i, 0) = cv::Vec2d(image_points[i].x, image_points[i].y);
    }
    cv::Mat rvec, tvec;
    // Eigen Mat3 -> cv::Mat(cv::Rodrigues / solvePnP 只接受 cv 类型)
    cv::Mat R_cv(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R_cv.at<double>(r, c) = R_best(r, c);
    cv::Mat rvec_init;
    cv::Rodrigues(R_cv, rvec_init);
    cv::Mat tvec_init(3, 1, CV_64F);
    for (int i = 0; i < 3; ++i) tvec_init.at<double>(i, 0) = t_best[i];

    // cv::solvePnP 没有"单独传初值"的重载: 初值塞进 rvec/tvec 本身,
    // 并置 useExtrinsicGuess=true。
    rvec = rvec_init.clone();
    tvec = tvec_init.clone();
    bool ok = cv::solvePnP(obj_cv, img_cv, K_cv, D_cv, rvec, tvec,
                           true, cv::SOLVEPNP_ITERATIVE);
    double refined_error = best_error;
    Mat3 R_refined = R_best;
    Vec3 t_refined = t_best;

    if (ok) {
        Vec3 t_r;
        for (int i = 0; i < 3; ++i) t_r[i] = tvec.at<double>(i, 0);
        if (t_r[2] > 0.0) {
            // 重投影误差
            cv::Mat proj;
            cv::projectPoints(obj_cv, rvec, tvec, K_cv, D_cv, proj);
            double sum = 0, max_err = 0;
            for (int i = 0; i < 4; ++i) {
                cv::Vec2d p = proj.at<cv::Vec2d>(i, 0);
                double dx = p[0] - image_points[i].x;
                double dy = p[1] - image_points[i].y;
                double e = std::sqrt(dx*dx + dy*dy);
                sum += e;
                max_err = std::max(max_err, e);
            }
            double mean = sum / 4.0;
            if (std::isfinite(mean) && mean < best_error &&
                mean <= MEAN_REPROJECTION_ERROR_LIMIT_PX &&
                max_err <= MAX_SINGLE_CORNER_ERROR_LIMIT_PX) {
                refined_error = mean;
                cv::Mat R_cv;
                cv::Rodrigues(rvec, R_cv);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        R_refined(r, c) = R_cv.at<double>(r, c);
                t_refined = t_r;
            }
        }
    }

    // 精修失败/没变好，用枚举解(但必须达标)
    if (refined_error <= MEAN_REPROJECTION_ERROR_LIMIT_PX) {
        result.valid = true;
        result.R = R_refined;
        result.t = t_refined;
        result.mean_error_px = refined_error;
    } else if (best_error <= MEAN_REPROJECTION_ERROR_LIMIT_PX) {
        result.valid = true;
        result.R = R_best;
        result.t = t_best;
        result.mean_error_px = best_error;
    }

    return result;
}

bool build_detection(const std::vector<cv::Point2f>& corners,
                     const Mat3* rotation_to_ref, const Vec3* translation_to_ref,
                     Detection& out) {
    if (corners.size() != 4) return false;
    if (quad_area(corners) < MIN_QUAD_AREA_PX) return false;

    auto sol = solve_armor(corners);
    if (!sol.valid) return false;

    Mat3 R_armor2ekf = to_ekf_rotation(sol.R);
    Vec3 position = to_ekf_axis(sol.t);

    if (rotation_to_ref != nullptr) {
        R_armor2ekf = (*rotation_to_ref) * R_armor2ekf;
        Vec3 offset = (translation_to_ref != nullptr) ? *translation_to_ref : Vec3::Zero();
        position = (*rotation_to_ref) * position + offset;
    }

    double yaw = wrap_angle(std::atan2(R_armor2ekf(1, 0), R_armor2ekf(0, 0)));
    out.position = position;
    out.yaw = yaw;
    out.error_px = sol.mean_error_px;
    return true;
}

} // namespace armor

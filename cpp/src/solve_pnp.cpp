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

void order_corners_stack(std::array<cv::Point2f, 4>& pts) {
    cv::Point2f center(0, 0);
    for (int i = 0; i < 4; ++i) center += pts[i];
    center *= 0.25f;
    // 按 atan2 升序; 4 元素插入排序(避免分配 lambda/sort 开销无关紧要, 但更短)
    float ang[4];
    for (int i = 0; i < 4; ++i)
        ang[i] = std::atan2(pts[i].y - center.y, pts[i].x - center.x);
    for (int i = 1; i < 4; ++i) {
        cv::Point2f p = pts[i];
        float a = ang[i];
        int j = i - 1;
        while (j >= 0 && ang[j] > a) {
            pts[j + 1] = pts[j];
            ang[j + 1] = ang[j];
            --j;
        }
        pts[j + 1] = p;
        ang[j + 1] = a;
    }
    double signed_area = 0;
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        signed_area += pts[i].x * pts[j].y - pts[i].y * pts[j].x;
    }
    if (signed_area < 0) std::reverse(pts.begin(), pts.end());
    int start = 0;
    double min_sum = pts[0].x + pts[0].y;
    for (int i = 1; i < 4; ++i) {
        double s = pts[i].x + pts[i].y;
        if (s < min_sum) { min_sum = s; start = i; }
    }
    if (start > 0) {
        std::array<cv::Point2f, 4> tmp = pts;
        for (int i = 0; i < 4; ++i) pts[i] = tmp[(i + start) % 4];
    }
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
// A 是 2n x 3, n=4 固定; 用固定大小矩阵 + 闭式正规方程求伪逆, 避免每帧
// completeOrthogonalDecomposition 的堆分配/KL 分解。数学上等价于 numpy pinv 的最小范数解,
// 但由于 A 的行空间中 -u/-v 对应的列可逆(ideal 点不共线), 正规方程 A^T A 可逆, 解唯一。
// 这里直接解 3x3 正规方程 (A^T A) X = A^T (伪逆 = (A^T A)^-1 A^T), 再乘 Kinv。
static void least_squares_plan(const std::array<cv::Point2f, 4>& ideal,
                               Eigen::Matrix<double, 3, 8>& translation_pinv) {
    const Mat3& K = Intrinsics::instance().K;
    // A: 8x3
    Eigen::Matrix<double, 8, 3> A;
    for (int i = 0; i < 4; ++i) {
        double u = ideal[i].x, v = ideal[i].y;
        A(2*i, 0) = 1.0;   A(2*i, 1) = 0.0;   A(2*i, 2) = -u;
        A(2*i+1, 0) = 0.0; A(2*i+1, 1) = 1.0; A(2*i+1, 2) = -v;
    }
    Eigen::Matrix3d AtA = A.transpose() * A;
    // pinv = (AtA)^-1 A^T  (3x8)
    Eigen::Matrix<double, 3, 8> pinv = AtA.inverse() * A.transpose();
    translation_pinv = K.inverse() * pinv;
}

PnPSolution solve_armor(const std::vector<cv::Point2f>& image_points) {
    PnPSolution result;
    if (image_points.size() != 4) return result;
    const auto& intr = Intrinsics::instance();
    if (!intr.loaded) return result;

    // 1) 去畸变: 用固定 1x4 矩阵 + 内部缓存, 不复用 cv::Mat 临时
    std::array<cv::Point2f, 4> ideal;
    {
        cv::Mat pts_in(1, 4, CV_32FC2);
        for (int i = 0; i < 4; ++i)
            pts_in.at<cv::Vec2f>(0, i) = cv::Vec2f(image_points[i].x, image_points[i].y);
        static cv::Mat K_cv, D_cv;
        static bool init = false;
        if (!init) {
            K_cv = cv::Mat(3, 3, CV_64F);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) K_cv.at<double>(r, c) = intr.K(r, c);
            D_cv = cv::Mat(1, 5, CV_64F);
            for (int i = 0; i < 5; ++i) D_cv.at<double>(0, i) = intr.D[i];
            init = true;
        }
        cv::Mat ideal_cv;
        cv::undistortPoints(pts_in, ideal_cv, K_cv, D_cv, cv::noArray(), K_cv);
        for (int i = 0; i < 4; ++i)
            ideal[i] = cv::Point2f(ideal_cv.at<cv::Vec2f>(0, i)[0],
                                   ideal_cv.at<cv::Vec2f>(0, i)[1]);
    }

    // 2) 预计算 translation_pinv (3x8)
    Eigen::Matrix<double, 3, 8> translation_pinv;
    least_squares_plan(ideal, translation_pinv);

    static YawPoseTable table = build_yaw_poses(intr.K);
    const size_t n_poses = table.rotations.size();
    if (n_poses == 0) return result;

    // 3) 枚举所有朝向, 算重投影误差 (181 个朝向, 全部固定大小 Eigen, 无堆分配)
    const auto& obj = object_points();
    double best_error = 1e30;
    int best_idx = -1;
    Vec3 best_translation = Vec3::Zero();

    for (size_t k = 0; k < n_poses; ++k) {
        const auto& proj = table.projected[k];
        Eigen::Matrix<double, 8, 1> rhs;
        for (int i = 0; i < 4; ++i) {
            const Vec3& m = proj[i];
            const double u = ideal[i].x, v = ideal[i].y;
            rhs(2*i)   = u * m[2] - m[0];
            rhs(2*i+1) = v * m[2] - m[1];
        }
        Vec3 translation = translation_pinv * rhs;

        double sum_err = 0;
        bool depth_pos = true;
        for (int i = 0; i < 4; ++i) {
            const Vec3& m = proj[i];
            const double hx = m[0] + translation[0];
            const double hy = m[1] + translation[1];
            const double depth = m[2] + translation[2];
            if (depth <= 0.0) { depth_pos = false; break; }
            const double dx = hx / depth - ideal[i].x;
            const double dy = hy / depth - ideal[i].y;
            sum_err += std::sqrt(dx*dx + dy*dy);
        }
        if (!depth_pos) continue;
        const double mean_err = sum_err * 0.25;
        // 外法线必须朝向相机: R 第一列点乘 translation < 0
        if (table.rotations[k].col(0).dot(translation) >= 0.0) continue;
        if (mean_err < best_error) {
            best_error = mean_err;
            best_idx = static_cast<int>(k);
            best_translation = translation;
        }
    }
    if (best_idx < 0) return result;

    // NOTE: 与 Python 保持一致 —— 枚举阶段不做误差门限提前返回!
    // 枚举只搜 yaw, 板子带几度滚转/俯仰时枚举解误差本来就可能 > 2px,
    // 必须交给 solvePnP 精修后再判门限(之前加的提前 return 会把大量有效解误杀)。
    Mat3 R_best = table.rotations[best_idx];
    Vec3 t_best = best_translation;

    // 5) solvePnP 精修(对应 _refine)
    cv::Mat obj_cv(4, 1, CV_64FC3), img_cv(4, 1, CV_64FC2);
    for (int i = 0; i < 4; ++i) {
        obj_cv.at<cv::Vec3d>(i, 0) = cv::Vec3d(obj[i][0], obj[i][1], obj[i][2]);
        img_cv.at<cv::Vec2d>(i, 0) = cv::Vec2d(image_points[i].x, image_points[i].y);
    }
    static cv::Mat K_cv_s, D_cv_s;
    if (K_cv_s.empty()) {
        K_cv_s = cv::Mat(3, 3, CV_64F);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) K_cv_s.at<double>(r, c) = intr.K(r, c);
        D_cv_s = cv::Mat(1, 5, CV_64F);
        for (int i = 0; i < 5; ++i) D_cv_s.at<double>(0, i) = intr.D[i];
    }
    cv::Mat R_cv(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R_cv.at<double>(r, c) = R_best(r, c);
    cv::Mat rvec, rvec_init;
    cv::Mat tvec(3, 1, CV_64F);
    cv::Mat rvec_out;
    {
        cv::Mat rvec_out_tmp;
        cv::Rodrigues(R_cv, rvec_out_tmp);
        rvec_out = rvec_out_tmp.clone();
        rvec = rvec_out_tmp.clone();
    }
    for (int i = 0; i < 3; ++i) tvec.at<double>(i, 0) = t_best[i];
    bool ok = cv::solvePnP(obj_cv, img_cv, K_cv_s, D_cv_s, rvec, tvec,
                           true, cv::SOLVEPNP_ITERATIVE);

    double refined_error = best_error;
    Mat3 R_refined = R_best;
    Vec3 t_refined = t_best;

    if (ok) {
        Vec3 t_r;
        for (int i = 0; i < 3; ++i) t_r[i] = tvec.at<double>(i, 0);
        if (t_r[2] > 0.0) {
            cv::Mat proj;
            cv::projectPoints(obj_cv, rvec, tvec, K_cv_s, D_cv_s, proj);
            double sum = 0, max_err = 0;
            for (int i = 0; i < 4; ++i) {
                const cv::Vec2d p = proj.at<cv::Vec2d>(i, 0);
                const double dx = p[0] - image_points[i].x;
                const double dy = p[1] - image_points[i].y;
                const double e = std::sqrt(dx*dx + dy*dy);
                sum += e;
                max_err = std::max(max_err, e);
            }
            const double mean = sum * 0.25;
            if (std::isfinite(mean) && mean < best_error &&
                mean <= MEAN_REPROJECTION_ERROR_LIMIT_PX &&
                max_err <= MAX_SINGLE_CORNER_ERROR_LIMIT_PX) {
                refined_error = mean;
                cv::Mat R_cv2;
                cv::Rodrigues(rvec, R_cv2);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        R_refined(r, c) = R_cv2.at<double>(r, c);
                t_refined = t_r;
            }
        }
    }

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

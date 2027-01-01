#pragma once
// ============================================================================
//  solve_pnp.h —— PnP 解算(暴力枚举朝向 + solvePnP 精修) + 角点排序
//  对应 Python main.py 的 solve_armor / _refine / build_detection,
//  以及 armorDetect.py 的 order_corners
//
//  2026-12 Jetson 架构重构: 181 朝向枚举改成可并行(ThreadPool 分段枚举,
//  各段独立算局部最优后归并) —— 单块板也能吃多核; 结果与串行枚举一致。
// ============================================================================

#include "common.h"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace armor {

// 相机内参(加载后全局持有)
struct Intrinsics {
    Mat3 K = Mat3::Identity();
    Mat3 Kinv = Mat3::Identity();
    std::array<double, 5> D{0, 0, 0, 0, 0};
    bool loaded = false;

    static const Intrinsics& instance();
    static void set(const Mat3& K, const std::array<double, 5>& D);
};

// 相机↔IMU 手眼外参
struct Extrinsic {
    Mat3 R_cam2chip = Mat3::Identity();
    Vec3 t_cam2chip = Vec3::Zero();
    bool loaded = false;

    static const Extrinsic& instance();
    static void set(const Mat3& R, const Vec3& t);
};

// 角点排序: 左上->右上->右下->左下 (与 armorDetect.order_corners 一致)
void order_corners(std::vector<cv::Point2f>& pts);
// 固定 4 点栈版排序(供后处理热路径用, 无堆分配)
void order_corners_stack(std::array<cv::Point2f, 4>& pts);

// 四边形图像面积
double quad_area(const std::vector<cv::Point2f>& pts);

// PnP 解算: 输入 4 个角点(图像坐标, 顺序任意, 内部会排序),
// 返回 (成功, R_armor2camera, T_armor2camera, mean_error_px)
struct PnPSolution {
    bool valid = false;
    Mat3 R = Mat3::Identity();   // R_armor2camera
    Vec3 t = Vec3::Zero();       // T_armor2camera
    double mean_error_px = 0.0;
};

PnPSolution solve_armor(const std::vector<cv::Point2f>& image_points);

// 并行版: 181 朝向分段枚举(需要 ThreadPool; pool 为 nullptr/1 线程时退化串行)
class ThreadPool;
PnPSolution solve_armor_parallel(const std::vector<cv::Point2f>& image_points,
                                 ThreadPool* pool);

// 把角点变成 EKF 检测 (位置, yaw, 误差)
// 对应 build_detection()
bool build_detection(const std::vector<cv::Point2f>& corners,
                     const Mat3* rotation_to_ref, const Vec3* translation_to_ref,
                     Detection& out);

// 并行版 build_detection(内部 solve_armor_parallel)
bool build_detection_parallel(const std::vector<cv::Point2f>& corners,
                              const Mat3* rotation_to_ref, const Vec3* translation_to_ref,
                              ThreadPool* pool,
                              Detection& out);

// 朝向枚举并行开关(默认关: 实测 NX 上并行慢于串行, 见 solve_pnp.cpp)
bool pnp_set_parallel_enabled(bool enable);
bool pnp_parallel_enabled();

} // namespace armor

// ============================================================================
//  refine.h —— 角点细化 (移植自 Python main.py 的 refine_corners)
// ============================================================================
#pragma once

#include <opencv2/core.hpp>
#include <array>
#include <string>
#include <vector>

namespace armor {

struct RefineInfo {
    std::string method;        // adaptive / otsu_inv / otsu / canny / off / roi / none
    double cost = 0.0;
    double area_ratio = 0.0;
    double shift_ratio = 0.0;
    bool accept = false;
};

// 用检测框外扩出 ROI, 找数字的最小外接矩形; 找不到合格的返回原角点。
// corners 为图像坐标(4 点), box 为 (x0,y0,x1,y1)。
std::vector<cv::Point2f> refine_corners(const cv::Mat& frame,
                                        const std::array<double, 4>& box,
                                        const std::vector<cv::Point2f>& corners,
                                        RefineInfo& info);

// 同上但角点以常量引用传入、结果写入 out(避免调用方 copy; 语义与 refine_corners 完全一致)
void refine_corners_into(const cv::Mat& frame,
                         const std::array<double, 4>& box,
                         const std::vector<cv::Point2f>& corners,
                         RefineInfo& info,
                         std::vector<cv::Point2f>& out);

// ———— 2026-12 Jetson 并行版 ————
// 一次调用处理多个检测框: 各框 refine 互相独立, 线程池并行(框间并行)。
// 结果与逐框串行调用完全一致。
struct RefineRequest {
    std::array<double, 4> box{0, 0, 0, 0};       // xyxy
    std::vector<cv::Point2f> corners;            // 4 点(检测关键点)
};
struct RefineResult {
    std::vector<cv::Point2f> corners;            // 细化后的角点(或原角点)
    RefineInfo info;
};

class ThreadPool;
// 用线程池并行处理一批框。pool 为空或线程数=1 时退化为串行。
void refine_batch(const cv::Mat& frame,
                  const std::vector<RefineRequest>& requests,
                  std::vector<RefineResult>& results,
                  ThreadPool* pool);

// ———— ROI 降采样阈值(可调, 按平台设置) ————
// refine_impl 里: ROI 长边 > down1 -> 先降采样 0.5; > down2 -> 再降采样到 0.25。
// Xavier NX(单核弱)默认 256/512; Orin(A78AE 单核快)可设为 0/0 = 不降采样(精度更高)。
// 与 GPU refine 无关, 只影响 CPU refine 路径。
void refine_set_downsample(int down1, int down2);
void refine_get_downsample(int& down1, int& down2);

// ———— GPU refine(可选, 默认关闭) ————
// 把 4 路二值化 + 3x3 闭运算搬到 CUDA kernel(见 src/refine_gpu.cu)。
// 轮廓/最小外接矩形仍用 CPU 的 process_binary 评分逻辑。
// 结果语义与 CPU 版一致; 用于多目标/大 ROI 场景进一步降低 CPU 占用。
bool refine_set_gpu_enabled(bool enable);
bool refine_gpu_enabled();

// GPU 版批量 refine(若 GPU 不可用或未启用则自动回退 CPU 版本)
void refine_batch_gpu(const cv::Mat& frame,
                      const std::vector<RefineRequest>& requests,
                      std::vector<RefineResult>& results,
                      ThreadPool* pool);

} // namespace armor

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

} // namespace armor

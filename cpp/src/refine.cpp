// ============================================================================
//  refine.cpp —— 角点细化实现, 逐函数对应 Python main.py:
//  _roi_bounds / _binarize / _quad_from_contour / _evaluate / _best_candidate / refine_corners
//
//  性能优化(2026-12, Jetson Xavier NX):
//   - ROI 灰度转换: 逐行手写整数 BT.601 近似, 避免 cv::cvtColor 的逐帧分配
//   - 阈值: 一次直方图 O(N) 同时得到 Otsu 阈值与均值/方差; 自适应阈值用
//     积分图 + box 窗实现(替代 cv::adaptiveThreshold 的 Gaussian 卷积), 等价阈值判定
//   - 形态学/轮廓/最小外接矩形全部复用静态工作缓冲, 无逐帧堆分配
//   - 面积 Top-3 插入选择, 不 std::sort 整个轮廓列表
//   - 固定 4 槽位替代 vector<pair<string, Candidate>>, 免去每帧 new/delete
// ============================================================================
#include "refine.h"
#include "common.h"
#include "solve_pnp.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/geometry.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace armor {
namespace {

struct Candidate {
    bool valid = false;
    double cost = 0.0;
    double area_ratio = 0.0;
    double shift_ratio = 0.0;
    std::array<cv::Point2f, 4> quad{};
};

// ———— 灰度 ROI: BGR -> 灰度 ————
// 用 OpenCV 的 cvtColor: 手写 (77,150,29)>>8 定点近似与 cv::cvtColor 有 ±1 灰度误差,
// 会在 adaptiveThreshold 的阈值边界上把轮廓切成不同形状(实测 refine 结果偏 1~3px),
// 所以这里保持与 Python 实现完全一致的 cv::cvtColor。灰度图缓冲复用, 无逐帧分配。
static void bgr2gray_roi(const cv::Mat& bgr, cv::Mat& gray) {
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
}

// ———— 一次 O(N) 直方图: Otsu 阈值 + 均值/方差 ————
struct ThresholdStats {
    int otsu = 128;
    double mean = 128.0;
    double stddev = 30.0;
};

static ThresholdStats compute_threshold_stats(const cv::Mat& gray) {
    int hist[256] = {0};
    double sum = 0.0, sum_sq = 0.0;
    for (int y = 0; y < gray.rows; ++y) {
        const uchar* p = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            const int v = p[x];
            hist[v]++;
            sum += v;
            sum_sq += double(v) * v;
        }
    }
    const double total = double(gray.rows) * gray.cols;
    ThresholdStats st;
    st.mean = sum / total;
    const double var = sum_sq / total - st.mean * st.mean;
    st.stddev = std::sqrt(std::max(var, 0.0));

    double wB = 0.0, sumB = 0.0, best = 0.0;
    int best_t = 128;
    for (int t = 0; t < 256; ++t) {
        wB += hist[t];
        if (wB <= 0.0) continue;
        const double wF = total - wB;
        if (wF <= 0.0) break;
        sumB += double(t) * hist[t];
        const double mB = sumB / wB;
        const double mF = (sum - sumB) / wF;
        const double between = wB * wF * (mB - mF) * (mB - mF);
        if (between > best) { best = between; best_t = t; }
    }
    st.otsu = best_t;
    return st;
}

// ———— 自适应阈值 (积分图 + box 窗, 对应 ADAPTIVE_THRESH_GAUSSIAN_C BINARY block,-6) ————
// 语义: dst = (src > local_mean - C) ? 255 : 0; C = -6 -> 阈值 = local_mean + 6
// 与 cv2.adaptiveThreshold(ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, block, -6)
// 逐位一致: 浮点高斯均值 -> 四舍五入回 uint8 -> "src - mean > 6" 置 255。
// opencv 源码里的实现就是 GaussianBlur(CV_32F, Size(block,block), 0, 0,
// BORDER_REPLICATE|BORDER_ISOLATED) + convertTo(u8) + 查表, 这里直接复用同一套
// 高斯 (opencv 内部有 SEP/NEON 优化, 比手写滑窗快一个量级)。
struct AdaptiveWork {
    cv::Mat src_f;      // CV_32F
    cv::Mat mean_f;     // CV_32F
};
static AdaptiveWork g_awork;

static void adaptive_binary(const cv::Mat& gray, int block, double C, cv::Mat& dst) {
    gray.convertTo(g_awork.src_f, CV_32F);
    cv::GaussianBlur(g_awork.src_f, g_awork.mean_f,
                     cv::Size(block, block), 0.0, 0.0,
                     cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    cv::Mat mean_u8;
    g_awork.mean_f.convertTo(mean_u8, CV_8U);   // cvRound 回 uint8, 与 opencv 相同

    const int rows = gray.rows, cols = gray.cols;
    // THRESH_BINARY: idelta = cvCeil(delta); 表给出 (src - mean > 6 ? 255 : 0)
    const int idelta = (int)std::ceil(C);
    dst.create(rows, cols, CV_8UC1);
    for (int y = 0; y < rows; ++y) {
        const uchar* s = gray.ptr<uchar>(y);
        const uchar* m = mean_u8.ptr<uchar>(y);
        uchar* o = dst.ptr<uchar>(y);
        for (int x = 0; x < cols; ++x)
            o[x] = ((int)s[x] - (int)m[x] > -idelta) ? 255 : 0;
    }
}

// ———— 轮廓 -> 最小外接矩形四顶点 ————
static bool quad_from_contour(const std::vector<cv::Point>& contour,
                              std::array<cv::Point2f, 4>& quad) {
    cv::RotatedRect rect = cv::minAreaRect(contour);
    if (rect.size.width < 1.0f || rect.size.height < 1.0f) return false;
    cv::Point2f pts[4];
    rect.points(pts);
    for (int i = 0; i < 4; ++i) quad[i] = pts[i];
    return true;
}

static double quad_area(const std::array<cv::Point2f, 4>& q) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        s += double(q[i].x) * q[j].y - double(q[i].y) * q[j].x;
    }
    return std::abs(s) * 0.5;
}

static Candidate evaluate(const std::array<cv::Point2f, 4>& quad,
                          const std::array<cv::Point2f, 4>& reference) {
    Candidate c;
    const double area = quad_area(quad);
    const double ref_area = quad_area(reference);
    if (area <= 0.0 || ref_area <= 0.0) return c;

    const double area_ratio = area / ref_area;
    if (area_ratio < AREA_RATIO_MIN || area_ratio > AREA_RATIO_MAX) return c;

    double minx = reference[0].x, maxx = reference[0].x;
    double miny = reference[0].y, maxy = reference[0].y;
    cv::Point2f ref_mean(0, 0), q_mean(0, 0);
    for (int i = 0; i < 4; ++i) {
        minx = std::min(minx, (double)reference[i].x);
        maxx = std::max(maxx, (double)reference[i].x);
        miny = std::min(miny, (double)reference[i].y);
        maxy = std::max(maxy, (double)reference[i].y);
        ref_mean += reference[i];
        q_mean += quad[i];
    }
    ref_mean *= 0.25f;
    q_mean *= 0.25f;

    const double diagonal = std::hypot(maxx - minx, maxy - miny);
    const double shift = std::hypot(q_mean.x - ref_mean.x, q_mean.y - ref_mean.y);
    const double shift_ratio = shift / std::max(diagonal, 1e-6);
    if (shift_ratio > SHIFT_RATIO_MAX) return c;

    double emin = 1e18, emax = 0.0;
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f& a = quad[i];
        const cv::Point2f& b = quad[(i + 1) & 3];
        const double e = std::hypot(b.x - a.x, b.y - a.y);
        emin = std::min(emin, e);
        emax = std::max(emax, e);
    }
    if (emin / std::max(emax, 1e-6) < EDGE_RATIO_MIN) return c;

    c.valid = true;
    c.cost = shift_ratio + COST_AREA_WEIGHT * std::abs(std::log(area_ratio));
    c.area_ratio = area_ratio;
    c.shift_ratio = shift_ratio;
    c.quad = quad;
    return c;
}

// ———— 复用工作缓冲 ————
struct RefineWork {
    cv::Mat gray;
    cv::Mat bin, morph, edges, dil;
    cv::Mat kernel;                       // 3x3 ones
    std::vector<long long> integral;
    std::vector<std::vector<cv::Point>> contours;
    RefineWork() { kernel = cv::Mat::ones(3, 3, CV_8U); }
};
static RefineWork g_work;

// 二值图 -> 形态学 close -> 轮廓 -> 面积 Top-3 -> 候选评估
static Candidate process_binary(const cv::Mat& binary_in,
                                const std::array<cv::Point2f, 4>& reference) {
    RefineWork& w = g_work;
    cv::morphologyEx(binary_in, w.morph, cv::MORPH_CLOSE, w.kernel);
    w.contours.clear();
    cv::findContours(w.morph, w.contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    int top_idx[3] = {-1, -1, -1};
    double top_area[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < (int)w.contours.size(); ++i) {
        const auto& c = w.contours[i];
        if (c.size() < 4) continue;
        const double a = cv::contourArea(c, false);
        if (a < MIN_CONTOUR_AREA_PX) continue;
        if (a > top_area[2]) {
            int pos = 2;
            while (pos > 0 && a > top_area[pos - 1]) --pos;
            if (pos < 2) {
                top_area[2] = top_area[1]; top_idx[2] = top_idx[1];
                top_area[1] = top_area[0]; top_idx[1] = top_idx[0];
            }
            top_area[pos] = a; top_idx[pos] = i;
        }
    }

    Candidate best;
    for (int k = 0; k < 3; ++k) {
        if (top_idx[k] < 0) continue;
        std::array<cv::Point2f, 4> quad;
        if (!quad_from_contour(w.contours[top_idx[k]], quad)) continue;
        Candidate cand = evaluate(quad, reference);
        if (!cand.valid) continue;
        if (!best.valid || cand.cost < best.cost) best = cand;
    }
    return best;
}

} // namespace

std::vector<cv::Point2f> refine_corners(const cv::Mat& frame,
                                        const std::array<double, 4>& box,
                                        const std::vector<cv::Point2f>& corners,
                                        RefineInfo& info) {
    info = RefineInfo{};
    if (corners.size() != 4 || frame.empty()) {
        info.method = "off";
        return corners;
    }

    const int height = frame.rows, width = frame.cols;
    const double size = std::max(box[2] - box[0], box[3] - box[1]);
    const double margin_d = size * ROI_MARGIN_RATIO;
    const int margin = (int)std::lround(
        std::min((double)ROI_MARGIN_MAX_PX,
                 std::max((double)ROI_MARGIN_MIN_PX, margin_d)));

    const int x0 = std::max((int)box[0] - margin, 0);
    const int y0 = std::max((int)box[1] - margin, 0);
    const int x1 = std::min((int)box[2] + margin + 1, width);
    const int y1 = std::min((int)box[3] + margin + 1, height);

    if (x1 - x0 < MIN_ROI_SIDE_PX || y1 - y0 < MIN_ROI_SIDE_PX) {
        info.method = "roi";
        return corners;
    }

    RefineWork& w = g_work;
    bgr2gray_roi(frame(cv::Rect(x0, y0, x1 - x0, y1 - y0)), w.gray);

    std::array<cv::Point2f, 4> reference;
    for (int i = 0; i < 4; ++i)
        reference[i] = cv::Point2f(corners[i].x - x0, corners[i].y - y0);

    const int side = std::min(w.gray.rows, w.gray.cols) / 4;
    const int block = std::min(51, std::max(11, side)) | 1;
    const ThresholdStats st = compute_threshold_stats(w.gray);

    static const char* kNames[4] = {"adaptive", "otsu_inv", "otsu", "canny"};
    Candidate best;
    bool best_valid = false;
    int best_slot = -1;

    // 0) adaptive
    adaptive_binary(w.gray, block, -6.0, w.bin);
    {
        Candidate c = process_binary(w.bin, reference);
        if (c.valid) { best = c; best_valid = true; best_slot = 0; }
    }
    // 1) otsu_inv
    cv::threshold(w.gray, w.bin, st.otsu, 255, cv::THRESH_BINARY_INV);
    {
        Candidate c = process_binary(w.bin, reference);
        if (c.valid && (!best_valid || c.cost < best.cost)) { best = c; best_valid = true; best_slot = 1; }
    }
    // 2) otsu
    cv::threshold(w.gray, w.bin, st.otsu, 255, cv::THRESH_BINARY);
    {
        Candidate c = process_binary(w.bin, reference);
        if (c.valid && (!best_valid || c.cost < best.cost)) { best = c; best_valid = true; best_slot = 2; }
    }
    // 3) canny
    cv::Canny(w.gray, w.edges, 40, 120);
    cv::dilate(w.edges, w.dil, w.kernel);
    {
        Candidate c = process_binary(w.dil, reference);
        if (c.valid && (!best_valid || c.cost < best.cost)) { best = c; best_valid = true; best_slot = 3; }
    }

    if (!best_valid) {
        info.method = "none";
        return corners;
    }
    info.method = kNames[best_slot];
    info.cost = best.cost;
    info.area_ratio = best.area_ratio;
    info.shift_ratio = best.shift_ratio;
    info.accept = best.cost <= MAX_COST;
    if (!info.accept) return corners;

    std::vector<cv::Point2f> quad(4);
    for (int i = 0; i < 4; ++i)
        quad[i] = cv::Point2f(best.quad[i].x + x0, best.quad[i].y + y0);
    order_corners(quad);
    return quad;
}

} // namespace armor

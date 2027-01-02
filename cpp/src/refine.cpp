// ============================================================================
//  refine.cpp —— 角点细化实现, 逐函数对应 Python main.py:
//  _roi_bounds / _binarize / _quad_from_contour / _evaluate / _best_candidate / refine_corners
//
//  2026-12 Jetson Xavier NX 架构重构(CPU 段并行化):
//   - 旧版用全局 static 工作缓冲 g_work/g_awork: 6 核只有 1 核在干活, 且不可并行
//   - 新版: 每线程独立工作缓冲(thread_local), 多框之间可并行(refine_batch)
//   - 语义与旧版逐位一致: 同样的阈值/形态学/轮廓/评分逻辑, 只改调度
// ============================================================================
#include "refine.h"
#include "common.h"
#include "solve_pnp.h"
#include "thread_pool.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

// GPU refine(见 refine_gpu.cu): 需 CUDA 运行时(与 refine_gpu.cu 同属 armor 命名空间)
namespace armor {
bool gpu_refine_roi(const unsigned char* src_bgr_device, int src_w, int src_h,
                    int x0, int y0, int rw, int rh,
                    int otsu_thresh, int block, int radius,
                    unsigned char* out4_host);
}

namespace armor {
static std::atomic<bool> g_refine_gpu{false};
bool refine_set_gpu_enabled(bool enable) { g_refine_gpu.store(enable); return enable; }
bool refine_gpu_enabled() { return g_refine_gpu.load(); }
namespace {

static constexpr double REFINE_UPSCALE = 4.0;

struct Candidate {
    bool valid = false;
    double cost = 0.0;
    double area_ratio = 0.0;
    double shift_ratio = 0.0;
    std::array<cv::Point2f, 4> quad{};
};

// ———— 灰度 ROI: BGR -> 灰度 ————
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

// ———— 自适应阈值 (积分图 + box 窗) ————
struct AdaptiveWork {
    cv::Mat src_f;      // CV_32F
    cv::Mat mean_f;     // CV_32F
};

static void adaptive_binary(const cv::Mat& gray, int block, double C,
                            cv::Mat& dst, AdaptiveWork& aw) {
    gray.convertTo(aw.src_f, CV_32F);
    cv::GaussianBlur(aw.src_f, aw.mean_f,
                     cv::Size(block, block), 0.0, 0.0,
                     cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    cv::Mat mean_u8;
    aw.mean_f.convertTo(mean_u8, CV_8U);

    const int rows = gray.rows, cols = gray.cols;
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

// ———— 每线程复用工作缓冲 ————
struct RefineWork {
    cv::Mat gray;
    cv::Mat bin[4], morph[4], edges, dil;
    cv::Mat kernel;                       // 3x3 ones
    std::vector<std::vector<cv::Point>> contours[4];
    AdaptiveWork aw;
    RefineWork() { kernel = cv::Mat::ones(3, 3, CV_8U); }
};
static thread_local RefineWork t_work;

// 二值图 -> 形态学 close -> 轮廓 -> 面积 Top-3 -> 候选评估
static Candidate process_binary(const cv::Mat& binary_in,
                                const std::array<cv::Point2f, 4>& reference,
                                int lane = 0,
                                double min_area = MIN_CONTOUR_AREA_PX,
                                double max_area = 1e18) {
    RefineWork& w = t_work;
    cv::morphologyEx(binary_in, w.morph[lane], cv::MORPH_CLOSE, w.kernel);
    auto& contours = w.contours[lane];
    contours.clear();
    cv::findContours(w.morph[lane], contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    int top_idx[3] = {-1, -1, -1};
    double top_area[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < (int)contours.size(); ++i) {
        const auto& c = contours[i];
        if (c.size() < 4) continue;
        const double a = cv::contourArea(c, false);
        if (a < min_area) continue;
        if (a > max_area) continue;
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
        if (!quad_from_contour(contours[top_idx[k]], quad)) continue;
        Candidate cand = evaluate(quad, reference);
        if (!cand.valid) continue;
        if (!best.valid || cand.cost < best.cost) best = cand;
    }
    return best;
}

static Candidate pick_best(const Candidate cands[4], int& best_slot) {
    Candidate best;
    bool best_valid = false;
    best_slot = -1;
    for (int s = 0; s < 4; ++s) {
        if (!cands[s].valid) continue;
        if (!best_valid || cands[s].cost < best.cost) {
            best = cands[s];
            best_valid = true;
            best_slot = s;
        }
    }
    return best;
}

// 核心: 单框 refine(4 路串行, 使用调用线程的 thread_local 工作区)
static void refine_impl(const cv::Mat& frame,
                        const std::array<double, 4>& box,
                        const std::vector<cv::Point2f>& corners,
                        RefineInfo& info,
                        std::vector<cv::Point2f>& out) {
    info = RefineInfo{};
    if (corners.size() != 4 || frame.empty()) {
        info.method = "off";
        out = corners;
        return;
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
        out = corners;
        return;
    }

    RefineWork& w = t_work;
    const cv::Mat roi_bgr = frame(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    cv::Mat roi_up;
    cv::resize(roi_bgr, roi_up, cv::Size(), REFINE_UPSCALE, REFINE_UPSCALE,
               cv::INTER_CUBIC);
    bgr2gray_roi(roi_up, w.gray);
    static thread_local cv::Ptr<cv::CLAHE> clahe =
        cv::createCLAHE(2.0, cv::Size(8, 8));
    clahe->apply(w.gray, w.gray);
    cv::medianBlur(w.gray, w.gray, 3);

    std::array<cv::Point2f, 4> reference;
    for (int i = 0; i < 4; ++i)
        reference[i] = cv::Point2f((corners[i].x - x0) * REFINE_UPSCALE,
                                   (corners[i].y - y0) * REFINE_UPSCALE);
    const double min_area = MIN_CONTOUR_AREA_PX * REFINE_UPSCALE * REFINE_UPSCALE;
    const double max_area = 1e18;

    const int side = std::min(w.gray.rows, w.gray.cols) / 4;
    const int block = std::min(51, std::max(11, side)) | 1;
    const ThresholdStats st = compute_threshold_stats(w.gray);

    static const char* kNames[4] = {"adaptive", "otsu_inv", "otsu", "canny"};
    Candidate cands[4];

    adaptive_binary(w.gray, block, -6.0, w.bin[0], w.aw);
    cands[0] = process_binary(w.bin[0], reference, 0, min_area, max_area);

    cv::threshold(w.gray, w.bin[1], st.otsu, 255, cv::THRESH_BINARY_INV);
    cands[1] = process_binary(w.bin[1], reference, 1, min_area, max_area);

    cv::threshold(w.gray, w.bin[2], st.otsu, 255, cv::THRESH_BINARY);
    cands[2] = process_binary(w.bin[2], reference, 2, min_area, max_area);

    cv::Canny(w.gray, w.edges, 40, 120);
    cv::dilate(w.edges, w.dil, w.kernel);
    for (int lane = 0; lane < 4; ++lane) {
        info.debug_binaries[lane] = w.morph[lane].clone();
        if (cands[lane].valid) {
            info.debug_quads[lane] = cands[lane].quad;
            info.debug_quad_valid[lane] = true;
            const auto& q = cands[lane].quad;
            info.debug_rect_w[lane] = std::hypot(q[1].x - q[0].x, q[1].y - q[0].y);
            info.debug_rect_h[lane] = std::hypot(q[2].x - q[1].x, q[2].y - q[1].y);
        }
    }

    int best_slot = -1;
    Candidate best = pick_best(cands, best_slot);
    if (best_slot < 0) {
        info.method = "none";
        out = corners;
        return;
    }
    info.method = kNames[best_slot];
    info.cost = best.cost;
    info.area_ratio = best.area_ratio;
    info.shift_ratio = best.shift_ratio;
    info.accept = best.cost <= MAX_COST;
    info.debug_binary = w.morph[best_slot].clone();
    for (int i = 0; i < 4; ++i) info.debug_quad[i] = best.quad[i];
    if (!info.accept) {
        out = corners;
        return;
    }

    out.resize(4);
    for (int i = 0; i < 4; ++i)
        out[i] = cv::Point2f(best.quad[i].x / REFINE_UPSCALE + x0,
                             best.quad[i].y / REFINE_UPSCALE + y0);
    order_corners(out);
}

} // namespace

std::vector<cv::Point2f> refine_corners(const cv::Mat& frame,
                                        const std::array<double, 4>& box,
                                        const std::vector<cv::Point2f>& corners,
                                        RefineInfo& info) {
    std::vector<cv::Point2f> out;
    refine_impl(frame, box, corners, info, out);
    return out;
}

void refine_corners_into(const cv::Mat& frame,
                         const std::array<double, 4>& box,
                         const std::vector<cv::Point2f>& corners,
                         RefineInfo& info,
                         std::vector<cv::Point2f>& out) {
    refine_impl(frame, box, corners, info, out);
}

void refine_batch(const cv::Mat& frame,
                  const std::vector<RefineRequest>& requests,
                  std::vector<RefineResult>& results,
                  ThreadPool* pool) {
    const int n = (int)requests.size();
    results.resize(n);
    if (n == 0) return;

    if (!pool || pool->threads() <= 1 || n == 1) {
        for (int i = 0; i < n; ++i) {
            results[i].corners = requests[i].corners;
            refine_impl(frame, requests[i].box, requests[i].corners,
                        results[i].info, results[i].corners);
        }
        return;
    }

    // 按框并行: 每个 worker 处理一个框(各自 thread_local 工作区, 线程安全)
    pool->parallel_for(n, [&](int i) {
        results[i].corners = requests[i].corners;
        refine_impl(frame, requests[i].box, requests[i].corners,
                    results[i].info, results[i].corners);
    });
}

// ============================================================================
//  GPU refine 路径(可选): 4 路二值化 + 3x3 闭运算在 CUDA kernel 上跑,
//  轮廓/最小外接矩形/评分仍复用 CPU 的 process_binary(ROI 很小, CPU 很快)。
//  整帧 BGR 只 H2D 一次(常驻 device), 每个 ROI 结果很小 4*rw*rh D2H。
// ============================================================================
namespace {

// GPU 版单框: 返回 true 表示 GPU 路径完成(结果写进 out); false 表示失败/不适配
static bool refine_one_gpu(const cv::Mat& frame,
                           const std::array<double, 4>& box,
                           const std::vector<cv::Point2f>& corners,
                           RefineInfo& info,
                           std::vector<cv::Point2f>& out) {
    info = RefineInfo{};
    if (corners.size() != 4 || frame.empty()) { info.method = "off"; out = corners; return true; }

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
        out = corners;
        return true;
    }
    const int rw = x1 - x0, rh = y1 - y0;

    // 1) 先算 Otsu/自适应参数(需要 ROI 灰度): CPU 上只需灰度 ROI 小图, 快
    //    这里复用 CPU 版读灰度, 但只用来算 otsu 阈值与 block
    cv::Mat gray_roi;
    bgr2gray_roi(frame(cv::Rect(x0, y0, rw, rh)), gray_roi);
    const int side = std::min(rh, rw) / 4;
    const int block = std::min(51, std::max(11, side)) | 1;
    const ThresholdStats st = compute_threshold_stats(gray_roi);
    const int radius = block / 2;

    // 2) 整帧 BGR 常驻 device(thread_local 缓冲, 按帧尺寸惰性分配)
    {
        thread_local unsigned char* d_src = nullptr;
        thread_local size_t d_bytes = 0;
        thread_local int d_w = 0, d_h = 0;
        const size_t need = (size_t)width * height * 3;
        if (!d_src || d_bytes < need || d_w != width || d_h != height) {
            if (d_src) { cudaFree(d_src); d_src = nullptr; }
            if (cudaMalloc(&d_src, need) != cudaSuccess) return false;
            d_bytes = need; d_w = width; d_h = height;
        }
        // H2D 整帧(每帧一次; 与检测器各自的 device 缓冲独立)
        if (cudaMemcpy(d_src, frame.data, need, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;

        // 3) GPU: 4 路二值化 + 闭运算(结果 4*rw*rh 字节)
        std::vector<unsigned char> out4((size_t)rw * rh * 4);
        if (!gpu_refine_roi(d_src, width, height, x0, y0, rw, rh,
                            st.otsu, block, radius, out4.data()))
            return false;

        // 4) CPU: 用与串行版相同的 process_binary 评分(每路一张 ROI 图)
        //    把 GPU 结果包装成 cv::Mat(lane 连续), 用 process_binary 选最优
        std::array<cv::Point2f, 4> reference;
        for (int i = 0; i < 4; ++i)
            reference[i] = cv::Point2f(corners[i].x - x0, corners[i].y - y0);

        static const char* kNames[4] = {"adaptive", "otsu_inv", "otsu", "canny"};
        Candidate cands[4];
        const size_t plane = (size_t)rw * rh;
        for (int lane = 0; lane < 4; ++lane) {
            cv::Mat bm(rh, rw, CV_8UC1, out4.data() + lane * plane);
            cands[lane] = process_binary(bm, reference, lane);
        }
        int best_slot = -1;
        Candidate best = pick_best(cands, best_slot);
        if (best_slot < 0) { info.method = "none"; out = corners; return true; }
        info.method = kNames[best_slot];
        info.cost = best.cost;
        info.area_ratio = best.area_ratio;
        info.shift_ratio = best.shift_ratio;
        info.accept = best.cost <= MAX_COST;
        info.debug_binary = cv::Mat(rh, rw, CV_8UC1, out4.data() + best_slot * plane).clone();
        for (int i = 0; i < 4; ++i) info.debug_quad[i] = best.quad[i];
        if (!info.accept) { out = corners; return true; }
        out.resize(4);
        for (int i = 0; i < 4; ++i)
            out[i] = cv::Point2f(best.quad[i].x + x0, best.quad[i].y + y0);
        order_corners(out);
        return true;
    }
}

} // namespace

void refine_batch_gpu(const cv::Mat& frame,
                      const std::vector<RefineRequest>& requests,
                      std::vector<RefineResult>& results,
                      ThreadPool* pool) {
    const int n = (int)requests.size();
    results.resize(n);
    if (n == 0) return;

    if (!refine_gpu_enabled()) {
        refine_batch(frame, requests, results, pool);
        return;
    }

    bool all_ok = true;
    for (int i = 0; i < n; ++i) {
        results[i].corners = requests[i].corners;
        if (!refine_one_gpu(frame, requests[i].box, requests[i].corners,
                            results[i].info, results[i].corners)) {
            all_ok = false;
            break;
        }
    }
    if (!all_ok) {
        // GPU 路径失败: 回退 CPU 并行版本
        refine_batch(frame, requests, results, pool);
    }
}

} // namespace armor

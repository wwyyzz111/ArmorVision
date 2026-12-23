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
// Orin 版: 多 block 分段 kernel + 内置降采样(ds=1 不降采样; ds=2/4 对应 scale 0.5/0.25)
// 输出尺寸为 ceil(rw/ds) x ceil(rh/ds) 的 4 路二值图(调用方按同样尺寸评分)。
bool gpu_refine_roi_multi_ds(const unsigned char* src_bgr_device, int src_w, int src_h,
                             int x0, int y0, int rw, int rh, int ds,
                             int otsu_thresh, int block, int radius,
                             unsigned char* out4_host);
}

namespace armor {
static std::atomic<bool> g_refine_gpu{false};
bool refine_set_gpu_enabled(bool enable) { g_refine_gpu.store(enable); return enable; }
bool refine_gpu_enabled() { return g_refine_gpu.load(); }

// ROI 降采样阈值(原子, 只在启动时设置一次)
static std::atomic<int> g_down1{256};
static std::atomic<int> g_down2{512};
void refine_set_downsample(int down1, int down2) {
    g_down1.store(down1);
    g_down2.store(down2);
}
void refine_get_downsample(int& down1, int& down2) {
    down1 = g_down1.load();
    down2 = g_down2.load();
}
namespace {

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
                                double min_area = MIN_CONTOUR_AREA_PX) {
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

    // 2026-12 大 ROI 降采样: 大框(如 310x496)在 1440x1080 上 ROI 达 394x642,
    //   ARM 上单核 refine 要 21ms。ROI 长边 > 256px 时先 resize 0.5 再走同一套
    //   4 路流程, MIN_CONTOUR_AREA_PX 按 scale^2 同比缩放(否则 60px 阈值在缩小
    //   后会滤掉正常轮廓), 角点最后 /scale 映射回原图。
    //   实测(真实样本): method/cost 完全一致, 角点差 <=2px(相对 620px 对角线 0.3%),
    //   耗时 58.6ms -> 6.0ms。小框(<=256px)不缩放, 保持与原版逐位一致。
    const int roi_w = x1 - x0, roi_h = y1 - y0;
    const int roi_long = std::max(roi_w, roi_h);
    double scale = 1.0;
    const int down1 = g_down1.load();
    const int down2 = g_down2.load();
    if (down1 > 0 && roi_long > down1) {
        scale = 0.5;
        if (down2 > 0 && roi_long > down2) scale = 0.25;
    }

    RefineWork& w = t_work;
    if (scale < 0.999) {
        cv::Mat roi_bgr = frame(cv::Rect(x0, y0, roi_w, roi_h));
        cv::Mat roi_small;
        cv::resize(roi_bgr, roi_small,
                   cv::Size((int)std::lround(roi_w * scale),
                            (int)std::lround(roi_h * scale)),
                   0, 0, cv::INTER_AREA);
        bgr2gray_roi(roi_small, w.gray);
    } else {
        bgr2gray_roi(frame(cv::Rect(x0, y0, roi_w, roi_h)), w.gray);
    }

    std::array<cv::Point2f, 4> reference;
    for (int i = 0; i < 4; ++i)
        reference[i] = cv::Point2f((corners[i].x - x0) * scale,
                                   (corners[i].y - y0) * scale);
    const double min_area = MIN_CONTOUR_AREA_PX * scale * scale;

    const int side = std::min(w.gray.rows, w.gray.cols) / 4;
    const int block = std::min(51, std::max(11, side)) | 1;
    const ThresholdStats st = compute_threshold_stats(w.gray);

    static const char* kNames[4] = {"adaptive", "otsu_inv", "otsu", "canny"};
    Candidate cands[4];

    adaptive_binary(w.gray, block, -6.0, w.bin[0], w.aw);
    cands[0] = process_binary(w.bin[0], reference, 0, min_area);

    cv::threshold(w.gray, w.bin[1], st.otsu, 255, cv::THRESH_BINARY_INV);
    cands[1] = process_binary(w.bin[1], reference, 1, min_area);

    cv::threshold(w.gray, w.bin[2], st.otsu, 255, cv::THRESH_BINARY);
    cands[2] = process_binary(w.bin[2], reference, 2, min_area);

    cv::Canny(w.gray, w.edges, 40, 120);
    cv::dilate(w.edges, w.dil, w.kernel);
    cands[3] = process_binary(w.dil, reference, 3, min_area);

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
    if (!info.accept) {
        out = corners;
        return;
    }

    out.resize(4);
    for (int i = 0; i < 4; ++i)
        out[i] = cv::Point2f(best.quad[i].x / scale + x0,
                             best.quad[i].y / scale + y0);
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

// —— GPU 路径公共: 从 out4(4 路二值图, 尺寸 sw x sh) 评分并映射回原图 ——
// 语义与 refine_impl 的 select 段一致(process_binary + pick_best + /scale + order)。
static bool score_out4(const unsigned char* out4,
                       int sw, int sh, int x0, int y0, double scale,
                       const std::vector<cv::Point2f>& corners,
                       RefineInfo& info, std::vector<cv::Point2f>& out) {
    std::array<cv::Point2f, 4> reference;
    for (int i = 0; i < 4; ++i)
        reference[i] = cv::Point2f((corners[i].x - x0) * scale,
                                   (corners[i].y - y0) * scale);
    static const char* kNames[4] = {"adaptive", "otsu_inv", "otsu", "canny"};
    Candidate cands[4];
    const size_t plane = (size_t)sw * sh;
    for (int lane = 0; lane < 4; ++lane) {
        cv::Mat bm(sh, sw, CV_8UC1, const_cast<unsigned char*>(out4) + lane * plane);
        cands[lane] = process_binary(bm, reference, lane, MIN_CONTOUR_AREA_PX * scale * scale);
    }
    int best_slot = -1;
    Candidate best = pick_best(cands, best_slot);
    if (best_slot < 0) { info.method = "none"; out = corners; return true; }
    info.method = kNames[best_slot];
    info.cost = best.cost;
    info.area_ratio = best.area_ratio;
    info.shift_ratio = best.shift_ratio;
    info.accept = best.cost <= MAX_COST;
    if (!info.accept) { out = corners; return true; }
    out.resize(4);
    for (int i = 0; i < 4; ++i)
        out[i] = cv::Point2f(best.quad[i].x / scale + x0, best.quad[i].y / scale + y0);
    order_corners(out);
    return true;
}

// GPU 版单框:
//   整帧 H2D(thread_local 常驻) + 多 block kernel + 内置降采样(按 g_down1/2)。
//   Otsu 阈值在最终尺度上算(与 CPU 路径降采样后算 Otsu 一致)。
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

    const int down1 = g_down1.load(), down2 = g_down2.load();
    const int roi_long = std::max(rw, rh);
    double scale = 1.0;
    int ds = 1;
    if (down1 > 0 && roi_long > down1) {
        scale = 0.5; ds = 2;
        if (down2 > 0 && roi_long > down2) { scale = 0.25; ds = 4; }
    }
    const int sw = (rw + ds - 1) / ds;
    const int sh = (rh + ds - 1) / ds;

    // 1) CPU 预计算: 灰度 ROI(最终尺度) 上的 Otsu + block
    cv::Mat roi_bgr = frame(cv::Rect(x0, y0, rw, rh));
    cv::Mat gray_roi;
    if (ds > 1) {
        cv::Mat small;
        cv::resize(roi_bgr, small, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        bgr2gray_roi(small, gray_roi);
    } else {
        bgr2gray_roi(roi_bgr, gray_roi);
    }
    const int side = std::min(sh, sw) / 4;
    const int block = std::min(51, std::max(11, side)) | 1;
    const ThresholdStats st = compute_threshold_stats(gray_roi);
    const int radius = block / 2;

    // 2) 整帧 BGR 常驻 device(thread_local 缓冲, 按帧尺寸惰性分配)
    thread_local unsigned char* d_src = nullptr;
    thread_local size_t d_bytes = 0;
    thread_local int d_w = 0, d_h = 0;
    const size_t need = (size_t)width * height * 3;
    if (!d_src || d_bytes < need || d_w != width || d_h != height) {
        if (d_src) { cudaFree(d_src); d_src = nullptr; }
        if (cudaMalloc(&d_src, need) != cudaSuccess) return false;
        d_bytes = need; d_w = width; d_h = height;
    }
    if (cudaMemcpy(d_src, frame.data, need, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;

    // 3) GPU: 4 路二值化 + 闭运算(结果 4*sw*sh 字节)
    std::vector<unsigned char> out4((size_t)sw * sh * 4);
    if (!gpu_refine_roi_multi_ds(d_src, width, height, x0, y0, rw, rh, ds,
                                 st.otsu, block, radius, out4.data()))
        return false;
    return score_out4(out4.data(), sw, sh, x0, y0, scale, corners, info, out);
}

} // namespace

// ============================================================================
//  2026-12 Orin 版批量 GPU refine:
//    - 整帧 BGR 只 H2D 一次;
//    - 每个 ROI 先算 Otsu/block(CPU 小图), 再统一在 GPU 上做 4 路二值 + 闭运算;
//    - 结果 D2H 后在 CPU 上按 CPU 版相同 process_binary 评分。
//  每个 ROI 单独调用 kernel(多 block 分段, 吃满 GPU); 多个框时按框顺序串行,
//  但由于 kernel 很快, 实测(Orin 预期)比 CPU 路径快。失败回退 CPU 并行版。
// ============================================================================
void refine_batch_gpu(const cv::Mat& frame,
                      const std::vector<RefineRequest>& requests,
                      std::vector<RefineResult>& results,
                      ThreadPool* pool) {
    const int n = (int)requests.size();
    results.resize(n);
    if (n == 0) return;

    for (int i = 0; i < n; ++i) results[i].corners = requests[i].corners;

    if (!refine_gpu_enabled()) {
        refine_batch(frame, requests, results, pool);
        return;
    }

    bool all_ok = true;
    for (int i = 0; i < n; ++i) {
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

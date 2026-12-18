// ============================================================================
//  refine.cpp —— 角点细化实现, 逐函数对应 Python main.py:
//  _roi_bounds / _binarize / _quad_from_contour / _evaluate / _best_candidate / refine_corners
// ============================================================================
#include "refine.h"
#include "common.h"
#include "solve_pnp.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace armor {
namespace {

struct Candidate {
    bool valid = false;
    double cost = 0.0;
    double area_ratio = 0.0;
    double shift_ratio = 0.0;
    std::vector<cv::Point2f> quad;
};

std::vector<std::pair<std::string, cv::Mat>> binarize(const cv::Mat& gray) {
    std::vector<std::pair<std::string, cv::Mat>> out;
    int side = std::min(gray.rows, gray.cols) / 4;
    int block = std::min(51, std::max(11, side)) | 1;

    cv::Mat m1, m2, m3, edges, dil;
    cv::adaptiveThreshold(gray, m1, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                          cv::THRESH_BINARY, block, -6);
    out.emplace_back("adaptive", m1);

    cv::threshold(gray, m2, 0, 255, cv::THRESH_BINARY_INV + cv::THRESH_OTSU);
    out.emplace_back("otsu_inv", m2);

    cv::threshold(gray, m3, 0, 255, cv::THRESH_BINARY + cv::THRESH_OTSU);
    out.emplace_back("otsu", m3);

    cv::Canny(gray, edges, 40, 120);
    cv::dilate(edges, dil, cv::Mat::ones(3, 3, CV_8U));
    out.emplace_back("canny", dil);
    return out;
}

bool quad_from_contour(const std::vector<cv::Point>& contour,
                       std::vector<cv::Point2f>& quad) {
    cv::RotatedRect rect = cv::minAreaRect(contour);
    if (rect.size.width < 1.0f || rect.size.height < 1.0f) return false;
    cv::Point2f pts[4];
    rect.points(pts);
    quad.assign(pts, pts + 4);
    return true;
}

Candidate evaluate(const std::vector<cv::Point2f>& quad,
                   const std::vector<cv::Point2f>& reference) {
    Candidate c;
    double area = std::abs(cv::contourArea(quad));
    double ref_area = std::abs(cv::contourArea(reference));
    if (area <= 0.0 || ref_area <= 0.0) return c;

    double area_ratio = area / ref_area;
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

    double diagonal = std::hypot(maxx - minx, maxy - miny);
    double shift = std::hypot(q_mean.x - ref_mean.x, q_mean.y - ref_mean.y);
    double shift_ratio = shift / std::max(diagonal, 1e-6);
    if (shift_ratio > SHIFT_RATIO_MAX) return c;

    double emin = 1e18, emax = 0.0;
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f& a = quad[i];
        const cv::Point2f& b = quad[(i + 1) % 4];
        double e = std::hypot(b.x - a.x, b.y - a.y);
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

    int height = frame.rows, width = frame.cols;
    double size = std::max(box[2] - box[0], box[3] - box[1]);
    double margin_d = size * ROI_MARGIN_RATIO;
    int margin = (int)std::lround(
        std::min((double)ROI_MARGIN_MAX_PX,
                 std::max((double)ROI_MARGIN_MIN_PX, margin_d)));

    int x0 = std::max((int)box[0] - margin, 0);
    int y0 = std::max((int)box[1] - margin, 0);
    int x1 = std::min((int)box[2] + margin + 1, width);
    int y1 = std::min((int)box[3] + margin + 1, height);

    if (x1 - x0 < MIN_ROI_SIDE_PX || y1 - y0 < MIN_ROI_SIDE_PX) {
        info.method = "roi";
        return corners;
    }

    cv::Mat gray;
    cv::cvtColor(frame(cv::Rect(x0, y0, x1 - x0, y1 - y0)), gray, cv::COLOR_BGR2GRAY);

    std::vector<cv::Point2f> reference(4);
    for (int i = 0; i < 4; ++i)
        reference[i] = cv::Point2f(corners[i].x - x0, corners[i].y - y0);

    std::vector<std::pair<std::string, Candidate>> results;
    for (auto& nb : binarize(gray)) {
        cv::Mat binary;
        cv::morphologyEx(nb.second, binary, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U));
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        std::sort(contours.begin(), contours.end(),
                  [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
                      return cv::contourArea(a) > cv::contourArea(b);
                  });
        if (contours.size() > (size_t)CONTOURS_PER_METHOD)
            contours.resize(CONTOURS_PER_METHOD);

        Candidate best;
        for (auto& contour : contours) {
            if (cv::contourArea(contour) < MIN_CONTOUR_AREA_PX) continue;
            std::vector<cv::Point2f> quad;
            if (!quad_from_contour(contour, quad)) continue;
            Candidate cand = evaluate(quad, reference);
            if (!cand.valid) continue;
            if (!best.valid || cand.cost < best.cost) best = cand;
        }
        results.emplace_back(nb.first, best);
    }

    const Candidate* best = nullptr;
    std::string best_name;
    for (auto& r : results) {
        if (!r.second.valid) continue;
        // 严格小于: 代价打平时优先靠前的方法
        if (best == nullptr || r.second.cost < best->cost) {
            best = &r.second;
            best_name = r.first;
        }
    }

    if (best == nullptr) {
        info.method = "none";
        return corners;
    }

    info.method = best_name;
    info.cost = best->cost;
    info.area_ratio = best->area_ratio;
    info.shift_ratio = best->shift_ratio;
    info.accept = best->cost <= MAX_COST;
    if (!info.accept) return corners;

    std::vector<cv::Point2f> quad(4);
    for (int i = 0; i < 4; ++i)
        quad[i] = cv::Point2f(best->quad[i].x + x0, best->quad[i].y + y0);
    order_corners(quad);
    return quad;
}

} // namespace armor

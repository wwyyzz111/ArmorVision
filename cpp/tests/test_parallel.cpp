// ============================================================================
//  test_parallel.cpp —— 并行化重构一致性自测(纯 CPU, 不需要相机/TRT)
//    1) refine_batch(pool) vs 逐框 refine_corners: 角点/method/cost 完全一致
//    2) solve_armor_parallel(pool) vs solve_armor: R/t/error 一致
//    3) build_detection_parallel vs build_detection
//    4) 线程池压力: 多次 parallel_for 无死锁
//    5) 并行提速观测
// 编译(板上/cpp 目录):
//    g++ -O3 -funroll-loops -fno-math-errno -march=native -std=gnu++17 \
//        -Iinclude -I/usr/include/opencv4 -I/usr/local/cuda/include \
//        tests/test_parallel.cpp src/refine.cpp src/solve_pnp.cpp src/thread_pool.cpp \
//        build/CMakeFiles/armor_vision.dir/src/refine_gpu.cu.o \
//        -L/usr/local/cuda/lib64 -lcudart -lopencv_imgproc -lopencv_calib3d -lopencv_core \
//        -I/usr/include/eigen3 -lpthread -o /tmp/test_parallel
// ============================================================================
#include "common.h"
#include "refine.h"
#include "solve_pnp.h"
#include "thread_pool.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>

using namespace armor;

static double ms_now() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    Mat3 K;
    K << 800.0, 0, 720.0,
         0, 800.0, 540.0,
         0, 0, 1.0;
    std::array<double, 5> D{0.0, 0.0, 0.0, 0.0, 0.0};
    Intrinsics::set(K, D);

    // ———— 合成一帧 1440x1080 带 "装甲板" 的图 ————
    cv::Mat frame(1080, 1440, CV_8UC3, cv::Scalar(120, 130, 140));
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dx(150, 1250), dy(120, 950);
    std::uniform_real_distribution<float> angd(-30.0f, 30.0f);

    struct BoxCase { std::array<double,4> box; std::vector<cv::Point2f> corners; };
    std::vector<BoxCase> cases;
    for (int t = 0; t < 6; ++t) {
        int cx = dx(rng), cy = dy(rng);
        float w = 70.0f, h = 40.0f, ang = angd(rng);
        cv::RotatedRect rr(cv::Point2f((float)cx, (float)cy), cv::Size2f(w, h), ang);
        cv::Point2f pts[4];
        rr.points(pts);
        std::vector<cv::Point> poly;
        for (int i = 0; i < 4; ++i) poly.push_back(cv::Point((int)pts[i].x, (int)pts[i].y));
        cv::fillConvexPoly(frame, poly, cv::Scalar(20, 20, 20));
        cv::RotatedRect inner(cv::Point2f((float)cx, (float)cy), cv::Size2f(w*0.5f, h*0.5f), ang);
        cv::Point2f ip[4]; inner.points(ip);
        std::vector<cv::Point> ipoly;
        for (int i = 0; i < 4; ++i) ipoly.push_back(cv::Point((int)ip[i].x, (int)ip[i].y));
        cv::fillConvexPoly(frame, ipoly, cv::Scalar(230, 230, 230));
        double minx=1e9,maxx=-1e9,miny=1e9,maxy=-1e9;
        for (int i = 0; i < 4; ++i) {
            minx = std::min(minx, (double)pts[i].x); maxx = std::max(maxx, (double)pts[i].x);
            miny = std::min(miny, (double)pts[i].y); maxy = std::max(maxy, (double)pts[i].y);
        }
        BoxCase bc;
        bc.box = {minx, miny, maxx, maxy};
        for (int i = 0; i < 4; ++i) bc.corners.emplace_back(pts[i].x, pts[i].y);
        cases.push_back(bc);
    }

    // ———— 合理四边形生成器: 从真实 3D 装甲板位姿(绕 y 轴朝向角 + 平移)投影到图像 ————
    //  必须用真实投影点: 随机畸变四边形会让 OpenCV 的 solvePnP(ITERATIVE) 内部崩溃
    auto make_quad = [&](std::mt19937& g) -> std::vector<cv::Point2f> {
        const auto& obj = object_points();
        std::uniform_real_distribution<double> u_ang(0.0, 2*PI);
        std::uniform_real_distribution<double> u_z(1.5, 5.0);
        std::uniform_real_distribution<double> u_t(-0.5, 0.5);
        double yaw = u_ang(g);
        // R: 装甲板绕 y 轴(竖直)转 yaw, 再加一点俯仰
        Mat3 R = rotation_y(yaw);
        Vec3 t(u_t(g), u_t(g)*0.5, u_z(g));
        std::vector<cv::Point2f> pts;
        for (int i = 0; i < 4; ++i) {
            Vec3 p = R * obj[i] + t;
            double u = K(0,0) * p[0] / p[2] + K(0,2);
            double v = K(1,1) * p[1] / p[2] + K(1,2);
            pts.emplace_back((float)u, (float)v);
        }
        order_corners(pts);
        return pts;
    };

    // 1) refine_batch vs 串行 refine_corners
    {
        ThreadPool pool(6);
        std::vector<RefineRequest> reqs;
        for (auto& c : cases) { RefineRequest rq; rq.box = c.box; rq.corners = c.corners; reqs.push_back(rq); }
        std::vector<RefineResult> ser, par;
        refine_batch(frame, reqs, ser, nullptr);
        refine_batch(frame, reqs, par, &pool);
        int bad = 0; double maxd = 0;
        for (size_t i = 0; i < ser.size(); ++i) {
            if (ser[i].corners.size() != par[i].corners.size()) { bad++; continue; }
            for (size_t k = 0; k < ser[i].corners.size(); ++k) {
                double dd = std::hypot(ser[i].corners[k].x - par[i].corners[k].x,
                                       ser[i].corners[k].y - par[i].corners[k].y);
                maxd = std::max(maxd, dd);
                if (dd > 1e-6) bad++;
            }
            if (ser[i].info.method != par[i].info.method) bad++;
            if (std::fabs(ser[i].info.cost - par[i].info.cost) > 1e-12) bad++;
        }
        std::printf("[1] refine_batch 一致性: %s (不一致项 %d, max_diff %.3g) 例:method=%s cost=%.3f\n",
                    bad == 0 ? "PASS" : "FAIL", bad, maxd,
                    ser.empty() ? "-" : ser[0].info.method.c_str(),
                    ser.empty() ? 0.0 : ser[0].info.cost);
    }

    // 2) PnP 并行 vs 串行(真实投影四边形)
    {
        ThreadPool pool(6);
        int bad = 0, nvalid = 0;
        for (int t = 0; t < 200; ++t) {
            auto pts = make_quad(rng);
            auto s = solve_armor(pts);
            auto p = solve_armor_parallel(pts, &pool);
            if (s.valid) nvalid++;
            if (s.valid != p.valid) { bad++; continue; }
            if (s.valid) {
                if ((s.R - p.R).norm() > 1e-9 || (s.t - p.t).norm() > 1e-9 ||
                    std::fabs(s.mean_error_px - p.mean_error_px) > 1e-9) bad++;
            }
        }
        std::printf("[2] solve_armor_parallel 一致性: %s (不一致 %d/200, valid %d)\n",
                    bad == 0 ? "PASS" : "FAIL", bad, nvalid);
    }

    // 3) build_detection_parallel vs build_detection
    {
        ThreadPool pool(6);
        int bad = 0, n = 0;
        for (int t = 0; t < 50; ++t) {
            auto pts = make_quad(rng);
            Detection d1, d2;
            bool o1 = build_detection(pts, nullptr, nullptr, d1);
            bool o2 = build_detection_parallel(pts, nullptr, nullptr, &pool, d2);
            n++;
            if (o1 != o2) { bad++; continue; }
            if (o1 && ((d1.position - d2.position).norm() > 1e-9 ||
                       std::fabs(d1.yaw - d2.yaw) > 1e-9)) bad++;
        }
        std::printf("[3] build_detection_parallel 一致性: %s (不一致 %d/%d)\n",
                    bad == 0 ? "PASS" : "FAIL", bad, n);
    }

    // 4) 线程池压力
    {
        ThreadPool pool(6);
        const int N = 200;
        int acc = 0;
        for (int r = 0; r < N; ++r) {
            std::vector<int> out(64, 0);
            pool.parallel_for(64, [&](int i) { out[i] = i * 2 + 1; });
            acc += out[63];
        }
        std::printf("[4] ThreadPool 压力: %s (acc=%d 期望 %d)\n",
                    acc == N * 127 ? "PASS" : "FAIL", acc, N * 127);
    }

    // 5) 并行提速观测(refine 批)
    {
        ThreadPool pool(6);
        std::vector<RefineRequest> reqs;
        for (int rep = 0; rep < 8; ++rep)
            for (auto& c : cases) { RefineRequest rq; rq.box = c.box; rq.corners = c.corners; reqs.push_back(rq); }
        std::vector<RefineResult> res;
        double t0 = ms_now();
        refine_batch(frame, reqs, res, nullptr);
        double t_ser = ms_now() - t0;
        t0 = ms_now();
        refine_batch(frame, reqs, res, &pool);
        double t_par = ms_now() - t0;
        std::printf("[5] refine %zu 框: 串行 %.1fms 并行 %.1fms (加速 %.2fx)\n",
                    reqs.size(), t_ser, t_par, t_ser / std::max(t_par, 1e-6));
    }

    // 6) PnP 并行提速观测(真实投影四边形 × 40)
    {
        ThreadPool pool(6);
        std::vector<std::vector<cv::Point2f>> quads;
        for (int t = 0; t < 40; ++t) quads.push_back(make_quad(rng));
        double t0 = ms_now();
        for (auto& q : quads) { auto s = solve_armor(q); (void)s; }
        double t_ser = ms_now() - t0;
        t0 = ms_now();
        for (auto& q : quads) { auto s = solve_armor_parallel(q, &pool); (void)s; }
        double t_par = ms_now() - t0;
        std::printf("[6] PnP %zu 次: 串行 %.1fms 并行 %.1fms (加速 %.2fx)\n",
                    quads.size(), t_ser, t_par, t_ser / std::max(t_par, 1e-6));
    }
    return 0;
}

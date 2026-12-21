#pragma once
// ============================================================================
//  camera.h —— 相机取流封装
//  对应 Python HikCamera.py (海康 MV-CS016-10UC, USB3.0, 160万像素)
//
//  设计: MVS SDK 是「可加」的。定义了 HAVE_MVS_SDK 宏时编译海康 SDK 实现，
//  否则回退到 OpenCV VideoCapture(V4L2/GStreamer)。这样任何机器都能编译。
// ============================================================================

#include "common.h"
#include <opencv2/core.hpp>
#include <string>
#include <mutex>

namespace armor {

// 相机参数(与 HikCamera.py 顶部一致)
// 2026-12 调优: target_fps 30 -> 90, 曝光必须 < 帧周期 (80fps 下不可超过 12.5ms)
struct CameraParams {
    double exposure_us = 5000.0;   // 5ms 曝光, 支持到 150fps
    double gain_db = 14.0;
    int    target_fps = 90;        // 相机帧率上限(原 30 是 USB 掉链时的保守值)
    int    width = IMAGE_WIDTH;
    int    height = IMAGE_HEIGHT;
    double gamma = 0.7;
    int    grab_timeout_ms = 50;
};

class HikCamera {
public:
    explicit HikCamera(const CameraParams& p = CameraParams());
    ~HikCamera();

    // 打开相机。成功返回 true。
    bool open();

    // 阻塞读一帧(BGR + 单调时间戳)。frame 为空表示取流失败。
    bool read(cv::Mat& frame, double& timestamp);

    void close();
    bool is_open() const { return opened_; }

    // 自检报告
    void report(int sample = 15);

private:
    struct Impl;
    Impl* impl_ = nullptr;

    CameraParams params_;
    bool opened_ = false;
    std::mutex io_lock_;
};

} // namespace armor

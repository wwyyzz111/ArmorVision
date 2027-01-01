#pragma once
// ============================================================================
//  detector.h —— TensorRT YOLO Pose 检测
//  对应 Python armorDetect.py
//  优先加载 .engine，失败则从 .onnx 现场 build(跨设备上板必须)
// ============================================================================

#include "common.h"
#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

// 前向声明 TensorRT 类型，避免头文件暴露 NvInfer.h
namespace nvinfer1 {
    class ICudaEngine;
    class IExecutionContext;
    class IRuntime;
    class ILogger;
}

namespace armor {

// 一次检测结果: 框 + 4 角点
struct BoxWithCorners {
    std::array<double, 4> box{0,0,0,0};     // xyxy
    std::array<cv::Point2f, 4> corners;      // 4 角点(已排序 左上->右上->右下->左下)
};

class Detector {
public:
    struct Config {
        std::string engine_path = "best.engine";
        std::string onnx_path = "best.onnx";
        float confidence = static_cast<float>(DETECTION_CONFIDENCE);
        int image_size = DETECTION_IMAGE_SIZE;
        int max_targets = DETECTION_MAX_TARGETS;
        int num_keypoints = 4;   // YOLO Pose 输出每目标 4 个关键点
    };

    Detector();
    ~Detector();

    // 初始化(加载 engine 或从 onnx build)。成功返回 true。
    bool init(const Config& cfg);

    // warmup: 跑一次空图，避免首帧卡顿
    void warmup();

    // 检测一帧 BGR 图，返回 (框, 角点) 列表
    std::vector<BoxWithCorners> detect(const cv::Mat& bgr);

    // 异步流水线(双缓冲): submit 提交一帧(预处理+H2D+推理+D2H, 不等待) -> 槽位;
    // collect 等该槽位完成并后处理。slot 取 0/1, 调用方交替使用; 复用槽位前必须先 collect。
    bool submit(const cv::Mat& bgr, int slot);
    std::vector<BoxWithCorners> collect(int slot);

    bool ready() const { return engine_ != nullptr && context_[0] != nullptr; }

private:
    bool load_engine(const std::string& path);
    bool build_engine_from_onnx(const std::string& onnx_path, const std::string& engine_path);

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    static constexpr int kSlots = 2;
    std::unique_ptr<nvinfer1::IExecutionContext> context_[kSlots];

    Config cfg_;
    void* input_buf_[kSlots] = {nullptr, nullptr};    // device
    void* output_buf_[kSlots] = {nullptr, nullptr};   // device
    size_t input_size_ = 0;
    size_t output_size_ = 0;
    float* input_host_[kSlots] = {nullptr, nullptr};  // pinned host
    float* output_host_[kSlots] = {nullptr, nullptr}; // pinned host
    void* stream_ = nullptr;                          // cudaStream_t
    void* done_ev_[kSlots] = {nullptr, nullptr};      // cudaEvent_t
    float slot_scale_[kSlots] = {0, 0};
    float slot_pad_x_[kSlots] = {0, 0};
    float slot_pad_y_[kSlots] = {0, 0};
    const char* in_name_ = nullptr;
    std::vector<const char*> out_names_;
    int input_w_ = 0, input_h_ = 0;  // 模型输入尺寸
    int num_outputs_ = 0;
    std::vector<int> output_dims_;   // 每个输出的元素数

    // 预处理: letterbox + 归一化
    void preprocess(const cv::Mat& bgr, int slot, float& scale, float& pad_x, float& pad_y);
    // 后处理: 解析 YOLO Pose 输出
    std::vector<BoxWithCorners> postprocess(int slot, float scale, float pad_x, float pad_y);
};

} // namespace armor

#pragma once
// ============================================================================
//  detector.h —— TensorRT YOLO Pose 检测
//  对应 Python armorDetect.py
//  优先加载 .engine，失败则从 .onnx 现场 build(跨设备上板必须)
//
//  2026-12 性能优化(Jetson Xavier NX 80fps 目标):
//   - device 输入/输出 + pinned host 缓冲, 不再逐帧分配
//   - CUDA stream 显式同步(替代默认流隐式同步)
//   - 预处理整型快速路径: resize -> (可选 cvtColor) -> convertTo(1/255) ->
//     split 成 3 个连续通道平面 (替代逐像素 float 循环)
//   - 后处理: Top-K 截断 + nth_element(替代全量 sort) + 跳过空结果
//   - 关键点/框直接在栈数组处理, 不再每框建 vector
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
typedef struct CUstream_st* cudaStream_t;

namespace armor {

// 一次检测结果: 框 + 4 角点
struct BoxWithCorners {
    std::array<double, 4> box{0,0,0,0};     // xyxy
    std::array<cv::Point2f, 4> corners;      // 4 角点(已排序 左上->右上->右下->左下)
    float conf = 0.0f;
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
        int top_k = 512;         // 置信度 Top-K 候选数(超过则 nth_element 截断)
    };

    Detector();
    ~Detector();

    // 初始化(加载 engine 或从 onnx build)。成功返回 true。
    bool init(const Config& cfg);

    // warmup: 跑一次空图，避免首帧卡顿
    void warmup();

    // 检测一帧 BGR 图，返回 (框, 角点) 列表
    std::vector<BoxWithCorners> detect(const cv::Mat& bgr);

    bool ready() const { return engine_ != nullptr && context_ != nullptr; }

private:
    bool load_engine(const std::string& path);
    bool build_engine_from_onnx(const std::string& onnx_path, const std::string& engine_path);

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    Config cfg_;
    void* input_buf_ = nullptr;      // device
    void* output_buf_ = nullptr;     // device
    float* input_host_ = nullptr;    // pinned host 输入缓冲(CHW 连续)
    float* output_host_ = nullptr;   // pinned host 输出缓冲
    size_t input_size_ = 0;
    size_t output_size_ = 0;
    int input_w_ = 0, input_h_ = 0;  // 模型输入尺寸
    int num_outputs_ = 0;
    std::vector<int> output_dims_;   // 每个输出的元素数

    // IO 名字在 init 时缓存, detect 里不再遍历 engine
    const char* in_name_ = nullptr;
    std::vector<const char*> out_names_;

    cudaStream_t stream_ = nullptr;

    // 预处理中间缓冲(复用, 避免逐帧分配)
    cv::Mat resized_u8_;
    cv::Mat canvas_u8_;
    cv::Mat rgb_u8_;
    cv::Mat f_buf_;      // 临时: 3 通道 float

    // 预处理: letterbox + 归一化(整型快速路径) -> input_host_
    void preprocess(const cv::Mat& bgr, float& scale, float& pad_x, float& pad_y);
    // 后处理: 解析 YOLO Pose 输出
    std::vector<BoxWithCorners> postprocess(float scale, float pad_x, float pad_y);
};

} // namespace armor

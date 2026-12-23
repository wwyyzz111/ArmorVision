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

// GPU 预处理（实现在 src/preprocess.cu，nvcc 编译）：
// letterbox 双线性 + BGR->RGB + 除以 255 + CHW 连续平面，一次 kernel 完成。
// src_bgr = 已 H2D 到 device 的原图 BGR（pitch 对齐），dst_chw = 模型 device 输入。
void gpu_preprocess(const unsigned char* src_bgr, int src_w, int src_h, size_t src_pitch,
                    float* dst_chw, int in_w, int in_h,
                    float scale, float pad_x, float pad_y, cudaStream_t stream);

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
        bool preprocess_gpu = true;  // true=GPU 预处理(CUDA kernel); false=CPU 预处理
        // —— Jetson Orin: DLA 离线卸载(Orin NX 有 1× NVDLA v2; Xavier NX 的 DLA 不支持 INT8) ——
        // 用 trtexec --useDLACore=0 --allowGPUFallback 生成 DLA 引擎加载即可;
        // 若 engine 实际跑在 DLA 上, TRT 8.5/10 的 deserialize 会自动激活 DLA(Fallback 到 GPU 的层也自动)。
        // dlacore = -1 不启用(默认); >=0 时 build 阶段强制用该 DLA; detect 阶段读引擎内置的 DLA 配置。
        int dlacore = -1;
        bool dlafallback = true;     // 允许 DLA 不支持的层回落到 GPU
        bool int8 = true;            // 从 ONNX 现场 build 时是否用 INT8(默认) 还是 FP16
    };

    Detector();
    ~Detector();

    // 初始化(加载 engine 或从 onnx build)。成功返回 true。
    bool init(const Config& cfg);

    // warmup: 跑一次空图，避免首帧卡顿
    void warmup();

    // 检测一帧 BGR 图，返回 (框, 角点) 列表（同步：预处理→H2D→推理→D2H→后处理）
    std::vector<BoxWithCorners> detect(const cv::Mat& bgr);

    // ———— 异步流水接口（2026-12 新增）————
    //   submit(frame): 预处理本帧 + 把 H2D / enqueueV3 / D2H 排进私有 stream，不等 GPU；
    //   collect_ready(out): 非阻塞查询（cudaStreamQuery）；算完了才做后处理并返回 true。
    //   主循环拿到新帧立刻 submit，然后用"上一轮已 collect 出来的框"跑 refine/PnP/EKF/瞄准/串口：
    //   GPU 算当前帧的同时 CPU 干整段链路，单帧墙钟 ≈ max(推理, CPU 段)。
    //   约定：pending_（busy()）为 true 时不要再 submit（pinned 输出缓冲会被覆盖）——
    //         先 collect_ready 取走结果；collect_ready 返回 false 只表示"还没算完"，不要当失败。
    bool submit(const cv::Mat& bgr);
    // 零拷贝提交(2026-12): 直接给 pinned host BGR 指针 + 行距,
    //   H2D 直接 cudaMemcpy2DAsync 从该内存发出, 不再经过 cv::Mat 中转拷贝。
    //   调用方须保证在 collect_ready() 返回 true 之前, 这块内存不被改写/释放。
    bool submit_raw(const unsigned char* bgr, int width, int height, size_t step);
    bool collect_ready(std::vector<BoxWithCorners>& out);
    bool busy() const { return pending_; }

    bool ready() const { return engine_ != nullptr && context_ != nullptr; }

private:
    bool load_engine(const std::string& path);
    bool build_engine_from_onnx(const std::string& onnx_path, const std::string& engine_path);

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::unique_ptr<void, void(*)(void*)> calib_{nullptr, [](void*){}};   // INT8 校准器(建引擎期间存活)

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

    // 异步流水状态：pending_ = 已提交、尚未被 collect_ready 取走的那一帧
    bool pending_ = false;
    float pending_scale_ = 1.0f, pending_pad_x_ = 0.0f, pending_pad_y_ = 0.0f;

    // 预处理中间缓冲(复用, 避免逐帧分配)
    cv::Mat resized_u8_;
    cv::Mat canvas_u8_;

    // GPU 预处理: 原图 BGR 的 device 缓冲(pitch 对齐, 按帧尺寸惰性分配)
    unsigned char* src_device_ = nullptr;
    size_t src_pitch_ = 0;
    int src_dev_w_ = 0, src_dev_h_ = 0;
    void ensure_src_buffer(int w, int h);

    // 预处理: letterbox + 归一化(整型快速路径) -> input_host_
    void preprocess(const cv::Mat& bgr, float& scale, float& pad_x, float& pad_y);
    // letterbox 参数: scale / pad_x / pad_y（CPU/GPU 预处理共用）
    void letterbox_params(int src_w, int src_h, float& scale, float& pad_x, float& pad_y);
    // 后处理: 解析 YOLO Pose 输出
    std::vector<BoxWithCorners> postprocess(float scale, float pad_x, float pad_y);
};

} // namespace armor

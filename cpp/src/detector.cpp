// ============================================================================
//  detector.cpp —— TensorRT YOLO Pose 检测实现
//  对应 Python armorDetect.py
// ============================================================================

#include "detector.h"
#include "solve_pnp.h"

#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace armor {

using namespace nvinfer1;

// ———— TRT Logger ————
class TrtLogger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::fprintf(stderr, "[TRT] %s\n", msg);
    }
};
static TrtLogger g_logger;

Detector::Detector() = default;

Detector::~Detector() {
    if (input_buf_) cudaFree(input_buf_);
    if (output_buf_) cudaFree(output_buf_);
}

bool Detector::load_engine(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;
    f.seekg(0, std::ios::end);
    size_t size = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> data(size);
    f.read(data.data(), size);

    runtime_.reset(createInferRuntime(g_logger));
    if (!runtime_) return false;
    engine_.reset(runtime_->deserializeCudaEngine(data.data(), size));
    if (!engine_) return false;
    context_.reset(engine_->createExecutionContext());
    if (!context_) return false;
    return true;
}

bool Detector::build_engine_from_onnx(const std::string& onnx_path, const std::string& engine_path) {
    std::fprintf(stderr, "[TRT] 未找到 engine，尝试从 ONNX 构建: %s\n", onnx_path.c_str());
    std::ifstream f(onnx_path, std::ios::binary);
    if (!f.good()) {
        std::fprintf(stderr, "[TRT] 找不到 ONNX 模型: %s\n", onnx_path.c_str());
        return false;
    }

    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(g_logger));
    if (!builder) return false;
    const auto explicit_batch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(explicit_batch));
    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, g_logger));

    if (!parser->parseFromFile(onnx_path.c_str(), 1)) {
        std::fprintf(stderr, "[TRT] ONNX 解析失败\n");
        return false;
    }

    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);  // 1GB
    if (builder->platformHasFastFp16())
        config->setFlag(BuilderFlag::kFP16);

    auto plan = std::unique_ptr<IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        std::fprintf(stderr, "[TRT] engine 构建失败\n");
        return false;
    }

    // 写回 engine 文件(下次直接加载)
    {
        std::ofstream out(engine_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(plan->data()), plan->size());
    }
    std::fprintf(stderr, "[TRT] engine 已保存: %s\n", engine_path.c_str());

    runtime_.reset(createInferRuntime(g_logger));
    engine_.reset(runtime_->deserializeCudaEngine(plan->data(), plan->size()));
    if (!engine_) return false;
    context_.reset(engine_->createExecutionContext());
    return context_ != nullptr;
}

bool Detector::init(const Config& cfg) {
    cfg_ = cfg;

    if (!load_engine(cfg.engine_path)) {
        if (!build_engine_from_onnx(cfg.onnx_path, cfg.engine_path)) {
            std::fprintf(stderr, "[TRT] 检测器初始化失败\n");
            return false;
        }
    }

    // 获取输入输出 tensor 信息
    int num_io = engine_->getNbIOTensors();
    num_outputs_ = 0;
    input_w_ = input_h_ = 0;
    input_size_ = output_size_ = 0;

    for (int i = 0; i < num_io; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto dims = engine_->getTensorShape(name);
        auto mode = engine_->getTensorIOMode(name);

        if (mode == TensorIOMode::kINPUT) {
            // 输入 [1, 3, H, W]
            input_h_ = dims.d[2];
            input_w_ = dims.d[3];
            input_size_ = 1;
            for (int d = 0; d < dims.nbDims; ++d) input_size_ *= dims.d[d];
            input_size_ *= sizeof(float);
        } else {
            // 输出
            size_t elems = 1;
            for (int d = 0; d < dims.nbDims; ++d) elems *= dims.d[d];
            output_dims_.push_back(static_cast<int>(elems));
            output_size_ += elems * sizeof(float);
            num_outputs_++;
        }
    }

    if (input_size_ == 0 || output_size_ == 0) {
        std::fprintf(stderr, "[TRT] 无法确定输入/输出尺寸\n");
        return false;
    }

    cudaMalloc(&input_buf_, input_size_);
    cudaMalloc(&output_buf_, output_size_);
    input_host_.resize(input_size_ / sizeof(float));
    output_host_.resize(output_size_ / sizeof(float));

    std::fprintf(stderr, "[TRT] 检测器就绪: 输入 %dx%d, %d 个输出\n",
                 input_w_, input_h_, num_outputs_);
    return true;
}

void Detector::warmup() {
    cv::Mat dummy(input_h_, input_w_, CV_8UC3, cv::Scalar(0,0,0));
    detect(dummy);
}

void Detector::preprocess(const cv::Mat& bgr, float& scale, float& pad_x, float& pad_y) {
    int w = bgr.cols, h = bgr.rows;
    // letterbox: 等比缩放 + 居中
    scale = std::min(static_cast<float>(input_w_) / w, static_cast<float>(input_h_) / h);
    int new_w = static_cast<int>(w * scale);
    int new_h = static_cast<int>(h * scale);
    pad_x = (input_w_ - new_w) / 2.0f;
    pad_y = (input_h_ - new_h) / 2.0f;

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(new_w, new_h));
    cv::Mat canvas(input_h_, input_w_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(static_cast<int>(pad_x), static_cast<int>(pad_y), new_w, new_h)));

    // BGR -> RGB, 归一化到 [0,1]，CHW 排布
    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0f / 255.0f);

    // 填充 host 缓冲(CHW)
    int c = input_w_ * input_h_;
    for (int y = 0; y < input_h_; ++y) {
        const float* row = rgb.ptr<float>(y);
        for (int x = 0; x < input_w_; ++x) {
            input_host_[0 * c + y * input_w_ + x] = row[x * 3 + 0];
            input_host_[1 * c + y * input_w_ + x] = row[x * 3 + 1];
            input_host_[2 * c + y * input_w_ + x] = row[x * 3 + 2];
        }
    }
}

std::vector<BoxWithCorners> Detector::postprocess(float scale, float pad_x, float pad_y) {
    std::vector<BoxWithCorners> results;
    // YOLO Pose 输出: [1, N, 4+1+num_keypoints*3] 其中每个关键点 (x, y, conf)
    // 这里假设单输出 tensor，layout [N, 6 + kpt*3] (xywh + cls_conf + kpts)
    int kpt = cfg_.num_keypoints;
    int dim = 6 + kpt * 3;  // xywh(4) + conf(1) + [x,y,conf]*kpt

    // output_h_ 是拼接后的所有输出；单输出时 num_outputs_ == 1
    if (num_outputs_ == 1 && output_dims_.size() == 1) {
        int N = output_dims_[0] / dim;
        const float* out = output_host_.data();

        struct Cand { float conf; int idx; };
        std::vector<Cand> cands;
        for (int i = 0; i < N; ++i) {
            float obj_conf = out[i * dim + 4];
            if (obj_conf < cfg_.confidence) continue;
            cands.push_back({obj_conf, i});
        }
        // 按置信度排序取前 max_targets
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.conf > b.conf; });
        if (cands.size() > static_cast<size_t>(cfg_.max_targets))
            cands.resize(cfg_.max_targets);

        for (auto& cd : cands) {
            const float* row = out + cd.idx * dim;
            float cx = row[0], cy = row[1], w = row[2], h = row[3];

            // 还原到原图坐标
            float x0 = (cx - w / 2 - pad_x) / scale;
            float y0 = (cy - h / 2 - pad_y) / scale;
            float x1 = (cx + w / 2 - pad_x) / scale;
            float y1 = (cy + h / 2 - pad_y) / scale;

            BoxWithCorners bc;
            bc.box = {x0, y0, x1, y1};

            std::vector<cv::Point2f> pts;
            pts.reserve(kpt);
            bool ok = true;
            for (int k = 0; k < kpt; ++k) {
                float px = row[6 + k * 3 + 0];
                float py = row[6 + k * 3 + 1];
                float pc = row[6 + k * 3 + 2];
                (void)pc;
                if (!std::isfinite(px) || !std::isfinite(py)) { ok = false; break; }
                pts.emplace_back((px - pad_x) / scale, (py - pad_y) / scale);
            }
            if (!ok || pts.size() != 4) continue;

            order_corners(pts);
            std::copy(pts.begin(), pts.end(), bc.corners.begin());
            results.push_back(bc);
        }
    }
    return results;
}

std::vector<BoxWithCorners> Detector::detect(const cv::Mat& bgr) {
    if (!ready()) return {};

    float scale, pad_x, pad_y;
    preprocess(bgr, scale, pad_x, pad_y);

    cudaMemcpy(input_buf_, input_host_.data(), input_size_, cudaMemcpyHostToDevice);

    // 设置 tensor 地址并推理
    const char* in_name = nullptr;
    std::vector<const char*> out_names;
    int num_io = engine_->getNbIOTensors();
    for (int i = 0; i < num_io; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        if (mode == TensorIOMode::kINPUT) in_name = name;
        else out_names.push_back(name);
    }
    context_->setTensorAddress(in_name, input_buf_);
    // 多个输出拼接在一个连续缓冲里，按序分配偏移
    size_t offset = 0;
    for (size_t i = 0; i < out_names.size(); ++i) {
        context_->setTensorAddress(out_names[i],
            reinterpret_cast<char*>(output_buf_) + offset);
        offset += output_dims_[i] * sizeof(float);
    }

    context_->enqueueV3(nullptr);

    cudaMemcpy(output_host_.data(), output_buf_, output_size_, cudaMemcpyDeviceToHost);
    return postprocess(scale, pad_x, pad_y);
}

} // namespace armor

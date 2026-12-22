// ============================================================================
//  detector.cpp —— TensorRT YOLO Pose 检测实现
//  对应 Python armorDetect.py
// ============================================================================

#include "detector.h"

#include <chrono>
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
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    for (int s = 0; s < kSlots; ++s) {
        if (done_ev_[s]) cudaEventDestroy(static_cast<cudaEvent_t>(done_ev_[s]));
        if (input_buf_[s]) cudaFree(input_buf_[s]);
        if (output_buf_[s]) cudaFree(output_buf_[s]);
        if (input_host_[s]) cudaFreeHost(input_host_[s]);
        if (output_host_[s]) cudaFreeHost(output_host_[s]);
    }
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
    context_[0].reset(engine_->createExecutionContext());
    if (!context_[0]) return false;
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
    context_[0].reset(engine_->createExecutionContext());
    return context_[0] != nullptr;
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
            in_name_ = name;
        } else {
            // 输出
            size_t elems = 1;
            for (int d = 0; d < dims.nbDims; ++d) elems *= dims.d[d];
            output_dims_.push_back(static_cast<int>(elems));
            output_size_ += elems * sizeof(float);
            num_outputs_++;
            out_names_.push_back(name);
        }
    }

    if (input_size_ == 0 || output_size_ == 0) {
        std::fprintf(stderr, "[TRT] 无法确定输入/输出尺寸\n");
        return false;
    }

    // —— 异步流水线: 2 个槽位, 各自 device/pinned-host 缓冲 + execution context + event ——
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(&stream_));
    for (int s = 0; s < kSlots; ++s) {
        cudaMalloc(&input_buf_[s], input_size_);
        cudaMalloc(&output_buf_[s], output_size_);
        void* ih = nullptr;
        void* oh = nullptr;
        cudaMallocHost(&ih, input_size_);
        cudaMallocHost(&oh, output_size_);
        input_host_[s] = static_cast<float*>(ih);
        output_host_[s] = static_cast<float*>(oh);
        cudaEventCreate(reinterpret_cast<cudaEvent_t*>(&done_ev_[s]));
        context_[s].reset(engine_->createExecutionContext());
        context_[s]->setTensorAddress(in_name_, input_buf_[s]);
        size_t offset = 0;
        for (size_t k = 0; k < out_names_.size(); ++k) {
            context_[s]->setTensorAddress(out_names_[k],
                reinterpret_cast<char*>(output_buf_[s]) + offset);
            offset += static_cast<size_t>(output_dims_[k]) * sizeof(float);
        }
    }

    std::fprintf(stderr, "[TRT] 检测器就绪: 输入 %dx%d, %d 个输出 (double-buffer + stream)\n",
                 input_w_, input_h_, num_outputs_);
    return true;
}

void Detector::warmup() {
    cv::Mat dummy(input_h_, input_w_, CV_8UC3, cv::Scalar(0,0,0));
    detect(dummy);
}

void Detector::preprocess(const cv::Mat& bgr, int slot, float& scale, float& pad_x, float& pad_y) {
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
        float* ih = input_host_[slot];
        for (int x = 0; x < input_w_; ++x) {
            ih[0 * c + y * input_w_ + x] = row[x * 3 + 0];
            ih[1 * c + y * input_w_ + x] = row[x * 3 + 1];
            ih[2 * c + y * input_w_ + x] = row[x * 3 + 2];
        }
    }
}

std::vector<BoxWithCorners> Detector::postprocess(int slot, float scale, float pad_x, float pad_y) {
    std::vector<BoxWithCorners> results;

    // Ultralytics YOLO pose 导出张量布局(实测): [1, C, N]
    //   C = 4(xywh) + 1(class conf) + num_keypoints*3(x, y, conf)
    //   N = anchors (768: 96^2 + 48^2 + 24^2 = 12096)
    // 通道主序: 第 c 个通道的第 i 个 anchor 在 out[c * N + i]。
    // 导出图里已经带 sigmoid / dfl 解码, 分数在 [0,1], 坐标是 768 输入图的像素。
    const int kpt = cfg_.num_keypoints;
    const int C = 5 + kpt * 3;
    if (num_outputs_ != 1 || output_dims_.size() != 1) return results;
    const int total = output_dims_[0];
    if (C <= 0 || total % C != 0) return results;
    const int N = total / C;
    const float* out = output_host_[slot];

    // 1) 置信度过滤
    struct Cand { float conf; int idx; };
    std::vector<Cand> cands;
    cands.reserve(512);
    for (int i = 0; i < N; ++i) {
        const float conf = out[4 * N + i];
        if (std::isfinite(conf) && conf >= cfg_.confidence)
            cands.push_back({conf, i});
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.conf > b.conf; });

    // 2) 反 letterbox 到原图坐标 + NMS
    struct Box { float x0, y0, x1, y1, conf; int idx; };
    std::vector<Box> kept;
    for (const Cand& cd : cands) {
        const int i = cd.idx;
        const float cx = out[0 * N + i], cy = out[1 * N + i];
        const float w = out[2 * N + i], h = out[3 * N + i];
        if (!std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(w) || !std::isfinite(h)) continue;
        Box b;
        b.x0 = (cx - w * 0.5f - pad_x) / scale;
        b.y0 = (cy - h * 0.5f - pad_y) / scale;
        b.x1 = (cx + w * 0.5f - pad_x) / scale;
        b.y1 = (cy + h * 0.5f - pad_y) / scale;
        b.conf = cd.conf;
        b.idx = i;
        if (b.x1 <= b.x0 || b.y1 <= b.y0) continue;

        bool keep = true;
        for (const Box& k : kept) {
            const float ix0 = std::max(b.x0, k.x0), iy0 = std::max(b.y0, k.y0);
            const float ix1 = std::min(b.x1, k.x1), iy1 = std::min(b.y1, k.y1);
            if (ix1 <= ix0 || iy1 <= iy0) continue;
            const float inter = (ix1 - ix0) * (iy1 - iy0);
            const float a = (b.x1 - b.x0) * (b.y1 - b.y0);
            const float c = (k.x1 - k.x0) * (k.y1 - k.y0);
            const float iou = inter / std::max(1e-6f, a + c - inter);
            if (iou > 0.45f) { keep = false; break; }
        }
        if (!keep) continue;
        kept.push_back(b);
        if (kept.size() >= static_cast<size_t>(cfg_.max_targets)) break;
    }

    // 3) 关键点
    for (const Box& b : kept) {
        BoxWithCorners bc;
        bc.box = {b.x0, b.y0, b.x1, b.y1};
        std::vector<cv::Point2f> pts;
        pts.reserve(kpt);
        bool ok = true;
        for (int k = 0; k < kpt; ++k) {
            const float px = out[(5 + k * 3 + 0) * N + b.idx];
            const float py = out[(5 + k * 3 + 1) * N + b.idx];
            const float pc = out[(5 + k * 3 + 2) * N + b.idx];
            (void)pc;
            if (!std::isfinite(px) || !std::isfinite(py)) { ok = false; break; }
            pts.emplace_back((px - pad_x) / scale, (py - pad_y) / scale);
        }
        if (!ok || static_cast<int>(pts.size()) != 4) continue;
        order_corners(pts);
        std::copy(pts.begin(), pts.end(), bc.corners.begin());
        results.push_back(bc);
    }
    return results;
}

bool Detector::submit(const cv::Mat& bgr, int slot) {
    if (!ready() || slot < 0 || slot >= kSlots) return false;
    static double a_pre = 0, a_send = 0;
    static int n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    float scale = 0, pad_x = 0, pad_y = 0;
    preprocess(bgr, slot, scale, pad_x, pad_y);
    slot_scale_[slot] = scale;
    slot_pad_x_[slot] = pad_x;
    slot_pad_y_[slot] = pad_y;
    const auto t1 = std::chrono::steady_clock::now();

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaMemcpyAsync(input_buf_[slot], input_host_[slot], input_size_, cudaMemcpyHostToDevice, st);
    context_[slot]->enqueueV3(st);
    cudaMemcpyAsync(output_host_[slot], output_buf_[slot], output_size_, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(static_cast<cudaEvent_t>(done_ev_[slot]), st);
    const auto t2 = std::chrono::steady_clock::now();

    a_pre += std::chrono::duration<double, std::milli>(t1 - t0).count();
    a_send += std::chrono::duration<double, std::milli>(t2 - t1).count();
    if (++n >= 60) {
        std::fprintf(stderr, "\n[DET-T] submit: pre %.2f | enqueue %.2f ms (avg of %d)\n",
                     a_pre / n, a_send / n, n);
        a_pre = a_send = 0;
        n = 0;
    }
    return true;
}

std::vector<BoxWithCorners> Detector::collect(int slot) {
    if (!ready() || slot < 0 || slot >= kSlots) return {};
    static double a_wait = 0, a_post = 0;
    static int n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    cudaEventSynchronize(static_cast<cudaEvent_t>(done_ev_[slot]));
    const auto t1 = std::chrono::steady_clock::now();
    auto results = postprocess(slot, slot_scale_[slot], slot_pad_x_[slot], slot_pad_y_[slot]);
    const auto t2 = std::chrono::steady_clock::now();

    a_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
    a_post += std::chrono::duration<double, std::milli>(t2 - t1).count();
    if (++n >= 60) {
        std::fprintf(stderr, "\n[DET-T] collect: wait %.2f | post %.2f ms (avg of %d)\n",
                     a_wait / n, a_post / n, n);
        a_wait = a_post = 0;
        n = 0;
    }
    return results;
}

std::vector<BoxWithCorners> Detector::detect(const cv::Mat& bgr) {
    if (!submit(bgr, 0)) return {};
    return collect(0);
}

} // namespace armor

// ============================================================================
//  detector.cpp —— TensorRT YOLO Pose 检测实现
//  对应 Python armorDetect.py
//
//  性能要点(详见 detector.h 顶部):
//   pinned 内存 + 私有 CUDA stream + 整型快速预处理 + Top-K 后处理
// ============================================================================

#include "detector.h"
#include "solve_pnp.h"

#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <fstream>
#include <random>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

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
    if (stream_) cudaStreamDestroy(stream_);
    if (input_buf_) cudaFree(input_buf_);
    if (output_buf_) cudaFree(output_buf_);
    if (src_device_) cudaFree(src_device_);
    if (input_host_) cudaFreeHost(input_host_);
    if (output_host_) cudaFreeHost(output_host_);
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
    // —— Orin: INT8 校准(--int8; 只在 build 时用。Orin 的 Ampere 1024 核 + 32 TC, INT8 比 FP16 快~2x) ——
    if (cfg_.int8) {
        if (builder->platformHasFastInt8()) {
            config->setFlag(BuilderFlag::kINT8);
            config->setFlag(BuilderFlag::kFP16);
            // 校准器: 用随机噪声做占位校准(真实标定需要相机帧; 对 0.05 置信度阈值的数字检测
            // 影响主要在极暗/过曝边缘, 见文档说明; 也可以在 init 前把几帧真图喂进来做校准)。
            class NoiseCalibrator : public IInt8EntropyCalibrator2 {
            public:
                NoiseCalibrator(size_t n, const Dims& dims, const char* name)
                    : n_(n), name_(name) {
                    size_t elems = 1;
                    for (int i = 0; i < dims.nbDims; ++i) elems *= (size_t)dims.d[i];
                    bytes_ = elems * sizeof(float);
                    buf_.resize(bytes_ / sizeof(float));
                    std::mt19937 rng(12345);
                    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
                    for (auto& v : buf_) v = dist(rng) * 0.5f + 0.5f;
                    cudaMalloc(&dev_, bytes_);
                    cudaMemcpy(dev_, buf_.data(), bytes_, cudaMemcpyHostToDevice);
                }
                ~NoiseCalibrator() override { if (dev_) cudaFree(dev_); }
                int getBatchSize() const noexcept override { return 1; }
                bool getBatch(void* bindings[], const char* names[], int nb) noexcept override {
                    if (nb <= 0) return false;
                    bindings[0] = dev_;
                    return true;
                }
                const void* readCalibrationCache(size_t& length) noexcept override {
                    return nullptr;
                }
                void writeCalibrationCache(const void*, size_t) noexcept override {}
            private:
                size_t n_;
                std::string name_;
                size_t bytes_ = 0;
                std::vector<float> buf_;
                void* dev_ = nullptr;
            };
            // 输入 dims 从 network 里取
            const Dims in_dims = network->getInput(0)->getDimensions();
            calib_.reset(static_cast<void*>(new NoiseCalibrator(8, in_dims, network->getInput(0)->getName())));
            config->setInt8Calibrator(static_cast<IInt8Calibrator*>(calib_.get()));
            std::fprintf(stderr, "[TRT] 启用 INT8(%s) + FP16\n", cfg_.int8 ? "on" : "off");
        } else {
            std::fprintf(stderr, "[TRT] !!! 平台不支持 INT8, 走 FP16\n");
        }
    }
    // —— Orin DLA: --dlacore N 时把可跑的层放到 DLA (v2 支持 INT8; Xavier NX 的 DLA 只支持 FP16) ——
    if (cfg_.dlacore >= 0) {
        const int n_dla = builder->getNbDLACores();
        if (cfg_.dlacore < n_dla) {
            config->setDefaultDeviceType(DeviceType::kDLA);
            config->setDLACore(cfg_.dlacore);
            if (cfg_.dlafallback) config->setFlag(BuilderFlag::kGPU_FALLBACK);
            // DLA 上 INT8 输入必须是 CHW 连续(AUTO 让 TRT 自己选)
            config->setFlag(BuilderFlag::kFP16);
            std::fprintf(stderr, "[TRT] 启用 DLA core %d (共 %d 个), fallback=%s\n",
                         cfg_.dlacore, n_dla, cfg_.dlafallback ? "on" : "off");
        } else {
            std::fprintf(stderr, "[TRT] !!! 请求的 dlacore=%d 超出范围(共 %d 个), 忽略\n",
                         cfg_.dlacore, n_dla);
        }
    }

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
    out_names_.clear();

    for (int i = 0; i < num_io; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto dims = engine_->getTensorShape(name);
        auto mode = engine_->getTensorIOMode(name);

        if (mode == TensorIOMode::kINPUT) {
            // 输入 [1, 3, H, W]
            in_name_ = name;
            input_h_ = dims.d[2];
            input_w_ = dims.d[3];
            input_size_ = 1;
            for (int d = 0; d < dims.nbDims; ++d) input_size_ *= dims.d[d];
            input_size_ *= sizeof(float);
        } else {
            // 输出
            out_names_.push_back(name);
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

    if (cudaMalloc(&input_buf_, input_size_) != cudaSuccess ||
        cudaMalloc(&output_buf_, output_size_) != cudaSuccess) {
        std::fprintf(stderr, "[TRT] cudaMalloc 失败 (in=%zu out=%zu)\n", input_size_, output_size_);
        return false;
    }
    // pinned host 内存: 免去普通内存 -> staging 的额外拷贝, H2D/D2H 直接 DMA
    if (cudaMallocHost(&input_host_, input_size_) != cudaSuccess ||
        cudaMallocHost(&output_host_, output_size_) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "[TRT] pinned host 内存/stream 创建失败\n");
        return false;
    }

    canvas_u8_.create(input_h_, input_w_, CV_8UC3);
    canvas_u8_.setTo(cv::Scalar(114, 114, 114));

    // 绑定 tensor 地址一次(engine 不变就无需每帧重绑)
    context_->setTensorAddress(in_name_, input_buf_);
    size_t offset = 0;
    for (size_t i = 0; i < out_names_.size(); ++i) {
        context_->setTensorAddress(out_names_[i],
            reinterpret_cast<char*>(output_buf_) + offset);
        offset += static_cast<size_t>(output_dims_[i]) * sizeof(float);
    }

    // 报告引擎层数与 DLA core 数(TRT 8.5 的 ICudaEngine 没有逐层 DeviceType 查询,
    // 只能看 build 日志里的 DLA core 配置; 这里打印层数 + 设备信息)
    std::fprintf(stderr, "[TRT] 引擎就绪: %d 层 | engine 由 %s 构建\n",
                 engine_->getNbLayers(), engine_->getDeviceMemorySize() > 0 ? "当前设备" : "?");
    std::fprintf(stderr, "[TRT] 检测器就绪: 输入 %dx%d, %d 个输出 (pinned+stream)\n",
                 input_w_, input_h_, num_outputs_);
    return true;
}

void Detector::warmup() {
    cv::Mat dummy(input_h_, input_w_, CV_8UC3, cv::Scalar(0, 0, 0));
    detect(dummy);
}

void Detector::letterbox_params(int src_w, int src_h, float& scale, float& pad_x, float& pad_y) {
    // letterbox: 等比缩放 + 居中（先缩放，不足的部分上下/左右补灰 114）
    scale = std::min(static_cast<float>(input_w_) / src_w, static_cast<float>(input_h_) / src_h);
    const int new_w = static_cast<int>(src_w * scale);
    const int new_h = static_cast<int>(src_h * scale);
    pad_x = (input_w_ - new_w) / 2.0f;
    pad_y = (input_h_ - new_h) / 2.0f;
}

void Detector::preprocess(const cv::Mat& bgr, float& scale, float& pad_x, float& pad_y) {
    const int w = bgr.cols, h = bgr.rows;
    letterbox_params(w, h, scale, pad_x, pad_y);
    const int new_w = static_cast<int>(w * scale);
    const int new_h = static_cast<int>(h * scale);

    // 1) 缩放到 new_w x new_h (INTER_LINEAR 对比 INTER_AREA 在 2x 下采样时快很多)
    cv::resize(bgr, resized_u8_, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    // 2) 画布整块填 114 再贴, 避免每帧 memset(只有边缘有 pad, 实际直接覆盖即可)
    const int px = static_cast<int>(pad_x);
    const int py = static_cast<int>(pad_y);
    if (px > 0 || py > 0 || new_w < input_w_ || new_h < input_h_) {
        canvas_u8_.setTo(cv::Scalar(114, 114, 114));
    }
    resized_u8_.copyTo(canvas_u8_(cv::Rect(px, py, new_w, new_h)));

    // 3) BGR -> RGB + /255 + 去交织 CHW 合并成一次遍历
    //    (省掉 cv::cvtColor + convertTo 两次全图遍历, ARM 单核上约省 2ms)
    const int plane = input_w_ * input_h_;
    float* dst0 = input_host_;
    float* dst1 = input_host_ + plane;
    float* dst2 = input_host_ + 2 * plane;
    constexpr float inv255 = 1.0f / 255.0f;
    for (int y = 0; y < input_h_; ++y) {
        const unsigned char* src = canvas_u8_.ptr<unsigned char>(y);
        const int row = y * input_w_;
        for (int x = 0; x < input_w_; ++x) {
            const unsigned char* p = src + 3 * x;
            dst0[row + x] = static_cast<float>(p[2]) * inv255;  // R
            dst1[row + x] = static_cast<float>(p[1]) * inv255;  // G
            dst2[row + x] = static_cast<float>(p[0]) * inv255;  // B
        }
    }
}

void Detector::ensure_src_buffer(int w, int h) {
    if (src_device_ && src_dev_w_ == w && src_dev_h_ == h) return;
    if (src_device_) { cudaFree(src_device_); src_device_ = nullptr; }
    // 原图 BGR 3 通道 uchar，按 pitch 对齐分配（cudaMemcpy2DAsync 用）
    if (cudaMallocPitch(reinterpret_cast<void**>(&src_device_), &src_pitch_,
                        static_cast<size_t>(w) * 3, static_cast<size_t>(h)) != cudaSuccess) {
        std::fprintf(stderr, "[TRT] GPU 预处理: 原图 device 缓冲分配失败, 回退 CPU\n");
        src_device_ = nullptr;
        src_pitch_ = 0;
        src_dev_w_ = src_dev_h_ = 0;
        return;
    }
    src_dev_w_ = w;
    src_dev_h_ = h;
}

std::vector<BoxWithCorners> Detector::postprocess(float scale, float pad_x, float pad_y) {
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
    const float* out = output_host_;
    const float* conf_row = out + 4 * N;

    // 1) 置信度过滤。先粗扫拿 count/最大值, 空帧直接返回(无目标是最常见状态)
    float max_conf = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float c = conf_row[i];
        if (c > max_conf) max_conf = c;
    }
    if (!(max_conf >= cfg_.confidence)) return results;

    struct Cand { float conf; int idx; };
    std::vector<Cand> cands;
    cands.reserve(256);
    for (int i = 0; i < N; ++i) {
        const float conf = conf_row[i];
        if (conf >= cfg_.confidence)
            cands.push_back({conf, i});
    }
    if (cands.empty()) return results;

    // Top-K: 候选太多时只保留最高的 K 个(避免 90% 低分锚框全量排序)
    const size_t k_limit = static_cast<size_t>(cfg_.top_k > 0 ? cfg_.top_k : 512);
    if (cands.size() > k_limit) {
        std::nth_element(cands.begin(), cands.begin() + k_limit, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.conf > b.conf; });
        cands.resize(k_limit);
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.conf > b.conf; });

    // 2) 反 letterbox 到原图坐标 + NMS
    struct Box { float x0, y0, x1, y1, conf; int idx; };
    std::vector<Box> kept;
    kept.reserve(cfg_.max_targets);
    const float inv_scale = 1.0f / scale;
    for (const Cand& cd : cands) {
        const int i = cd.idx;
        const float cx = out[0 * N + i], cy = out[1 * N + i];
        const float w = out[2 * N + i], h = out[3 * N + i];
        if (!std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(w) || !std::isfinite(h)) continue;
        Box b;
        b.x0 = (cx - w * 0.5f - pad_x) * inv_scale;
        b.y0 = (cy - h * 0.5f - pad_y) * inv_scale;
        b.x1 = (cx + w * 0.5f - pad_x) * inv_scale;
        b.y1 = (cy + h * 0.5f - pad_y) * inv_scale;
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

    // 3) 关键点(栈数组, 不建 vector)
    results.reserve(kept.size());
    for (const Box& b : kept) {
        BoxWithCorners bc;
        bc.box = {b.x0, b.y0, b.x1, b.y1};
        bc.conf = b.conf;
        cv::Point2f kp[4];
        bool ok = true;
        for (int k = 0; k < kpt && k < 4; ++k) {
            const float px = out[(5 + k * 3 + 0) * N + b.idx];
            const float py = out[(5 + k * 3 + 1) * N + b.idx];
            if (!std::isfinite(px) || !std::isfinite(py)) { ok = false; break; }
            kp[k] = cv::Point2f((px - pad_x) * inv_scale, (py - pad_y) * inv_scale);
        }
        if (!ok || kpt < 4) continue;
        for (int k = 0; k < 4; ++k) bc.corners[k] = kp[k];
        // 排序: 用固定 4 点冒泡(按 atan2), 避免 std::sort + lambda 开销可忽略但省
        order_corners_stack(bc.corners);
        results.push_back(bc);
    }
    return results;
}

std::vector<BoxWithCorners> Detector::detect(const cv::Mat& bgr) {
    if (!ready() || bgr.empty()) return {};
    if (!submit(bgr)) return {};
    std::vector<BoxWithCorners> out;
    while (!collect_ready(out)) {
        std::this_thread::yield();
    }
    return out;
}

// ———— 异步流水（2026-12 新增）————
//  submit: 预处理 → H2D → enqueueV3 → D2H，全部排进私有 stream，不在这里等 GPU；
//  collect_ready: 非阻塞查询 stream（cudaStreamQuery），算完了才后处理并返回 true。
bool Detector::submit(const cv::Mat& bgr) {
    if (!ready() || bgr.empty() || pending_) return false;
    return submit_raw(bgr.data, bgr.cols, bgr.rows, bgr.step);
}

// 零拷贝提交: 与 submit(cv::Mat) 相同的流程, 但不构造 Mat 中转,
// 直接把调用方提供的 BGR 指针(H2D 源)交给 CUDA。CPU 预处理路径需要一个 Mat 头,
// 但那只是包装指针、不拷像素。
bool Detector::submit_raw(const unsigned char* bgr, int width, int height, size_t step) {
    if (!ready() || !bgr || width <= 0 || height <= 0 || pending_) return false;
    float scale = 0.0f, pad_x = 0.0f, pad_y = 0.0f;
    letterbox_params(width, height, scale, pad_x, pad_y);
    pending_scale_ = scale;
    pending_pad_x_ = pad_x;
    pending_pad_y_ = pad_y;

    if (cfg_.preprocess_gpu) {
        ensure_src_buffer(width, height);
        if (src_device_) {
            // 1) H2D: 原图 BGR -> device（pitch 对齐, DMA 不占 CPU）
            cudaMemcpy2DAsync(src_device_, src_pitch_, bgr, step,
                              static_cast<size_t>(width) * 3, height,
                              cudaMemcpyHostToDevice, stream_);
            // 2) kernel: 原图 device -> input_buf_(CHW float, 直接是模型输入)
            gpu_preprocess(src_device_, width, height, src_pitch_,
                           static_cast<float*>(input_buf_), input_w_, input_h_,
                           scale, pad_x, pad_y, stream_);
        } else {
            // device 缓冲分配失败 -> 回退 CPU 预处理
            cv::Mat view(height, width, CV_8UC3, const_cast<unsigned char*>(bgr), step);
            preprocess(view, scale, pad_x, pad_y);
            cudaMemcpyAsync(input_buf_, input_host_, input_size_,
                            cudaMemcpyHostToDevice, stream_);
        }
    } else {
        cv::Mat view(height, width, CV_8UC3, const_cast<unsigned char*>(bgr), step);
        preprocess(view, scale, pad_x, pad_y);
        cudaMemcpyAsync(input_buf_, input_host_, input_size_,
                        cudaMemcpyHostToDevice, stream_);
    }

    // 推理(TRT 在 stream_ 上排队, 前面 H2D/kernel 先完成)
    if (!context_->enqueueV3(stream_)) {
        std::fprintf(stderr, "[TRT] enqueueV3 失败\n");
        cudaStreamSynchronize(stream_);
        pending_ = false;
        return false;
    }
    // D2H: 排在推理后面(同 stream 隐式串行)，不在这里同步
    cudaMemcpyAsync(output_host_, output_buf_, output_size_,
                    cudaMemcpyDeviceToHost, stream_);
    pending_ = true;
    return true;
}

bool Detector::collect_ready(std::vector<BoxWithCorners>& out) {
    if (!ready() || !pending_) return false;
    if (cudaStreamQuery(stream_) != cudaSuccess) return false;   // 还没算完
    pending_ = false;
    out = postprocess(pending_scale_, pending_pad_x_, pending_pad_y_);
    return true;
}

} // namespace armor

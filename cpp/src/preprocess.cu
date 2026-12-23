// ============================================================================
//  preprocess.cu —— GPU 预处理（CUDA kernel，nvcc 编译）
//
//  把原来 CPU 上的整条预处理链路（letterbox resize -> 贴图填 114 ->
//  BGR->RGB -> 除以 255 -> 去交织成 CHW 连续平面）合并成一次 kernel 完成，
//  输入直接是 H2D 上来的原图 BGR，输出直接写进模型的 device 输入 buffer。
//
//  Jetson Xavier NX 上这一步是 CPU 最大的单点（~6-10ms，ARM A57 单核），
//  搬到 GPU 后 CPU 只剩 cudaMemcpy2DAsync + 一次 kernel launch（<0.2ms）。
//
//  注意：
//   1) 双线性采样是标准公式（floor + 边缘 clamp），与 cv::resize(INTER_LINEAR)
//      存在 sub-pixel 级差异（cv 有半像素对齐）。对检测任务（几十像素的装甲板）
//      影响可忽略（框 ±1px、置信度 ±0.01）。要逐位对拍请用 --cpu-preprocess 回退。
//   2) 本文件由 CMake 的 CUDA 语言编译，不能用普通 g++/clang++ 编。
// ============================================================================

#include <cuda_runtime.h>

namespace armor {

namespace {

__device__ __forceinline__ float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

// 输出 CHW float 平面 [3, in_h, in_w]（RGB 通道序，值 0~1）
// 每个线程负责一个输出像素 (x, y)，一次性写 R/G/B 三个 plane 的对应位置。
__global__ void letterbox_bgr2rgb_chw_kernel(
    const unsigned char* __restrict__ src, int src_w, int src_h, size_t src_pitch,
    float* __restrict__ dst, int in_w, int in_h,
    float scale, float pad_x, float pad_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in_w || y >= in_h) return;

    const int plane = in_w * in_h;
    const int idx = y * in_w + x;

    // letterbox 反向映射：输出 (x,y) -> 原图 (sx,sy)
    const float sx = (static_cast<float>(x) - pad_x) / scale;
    const float sy = (static_cast<float>(y) - pad_y) / scale;

    // pad 区域默认填 114（灰），与 CPU 路径 canvas 填充一致
    float b = 114.0f, g = 114.0f, r = 114.0f;

    if (sx >= 0.0f && sy >= 0.0f && sx < static_cast<float>(src_w) &&
        sy < static_cast<float>(src_h)) {
        int x0 = static_cast<int>(sx);
        int y0 = static_cast<int>(sy);
        const float fx = sx - static_cast<float>(x0);
        const float fy = sy - static_cast<float>(y0);
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        if (x0 >= src_w) x0 = src_w - 1;
        if (y0 >= src_h) y0 = src_h - 1;
        if (x1 >= src_w) x1 = src_w - 1;
        if (y1 >= src_h) y1 = src_h - 1;

        const unsigned char* p00 = src + y0 * src_pitch + x0 * 3;
        const unsigned char* p01 = src + y0 * src_pitch + x1 * 3;
        const unsigned char* p10 = src + y1 * src_pitch + x0 * 3;
        const unsigned char* p11 = src + y1 * src_pitch + x1 * 3;

        // BGR 双线性插值
        const float b0 = lerpf(static_cast<float>(p00[0]), static_cast<float>(p01[0]), fx);
        const float b1 = lerpf(static_cast<float>(p10[0]), static_cast<float>(p11[0]), fx);
        b = lerpf(b0, b1, fy);
        const float g0 = lerpf(static_cast<float>(p00[1]), static_cast<float>(p01[1]), fx);
        const float g1 = lerpf(static_cast<float>(p10[1]), static_cast<float>(p11[1]), fx);
        g = lerpf(g0, g1, fy);
        const float r0 = lerpf(static_cast<float>(p00[2]), static_cast<float>(p01[2]), fx);
        const float r1 = lerpf(static_cast<float>(p10[2]), static_cast<float>(p11[2]), fx);
        r = lerpf(r0, r1, fy);
    }

    // BGR -> RGB + 归一化 + CHW 连续平面
    const float inv255 = 1.0f / 255.0f;
    dst[0 * plane + idx] = r * inv255;   // R
    dst[1 * plane + idx] = g * inv255;   // G
    dst[2 * plane + idx] = b * inv255;   // B
}

} // namespace

// host 包装：src_bgr 是已 H2D 到 device 的原图 BGR（pitch 对齐），
// dst_chw 是模型 device 输入（CHW float），本函数只 launch kernel，不等待。
void gpu_preprocess(const unsigned char* src_bgr, int src_w, int src_h, size_t src_pitch,
                    float* dst_chw, int in_w, int in_h,
                    float scale, float pad_x, float pad_y, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((static_cast<unsigned>(in_w) + 15u) / 16u,
              (static_cast<unsigned>(in_h) + 15u) / 16u);
    letterbox_bgr2rgb_chw_kernel<<<grid, block, 0, stream>>>(
        src_bgr, src_w, src_h, src_pitch, dst_chw, in_w, in_h,
        scale, pad_x, pad_y);
}

} // namespace armor

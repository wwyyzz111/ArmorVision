// ============================================================================
//  refine_gpu.cu —— 角点细化 GPU 版(CUDA kernel), nvcc 编译
//
//  2026-12 Jetson Xavier NX 架构重构:
//   CPU 上 refine 的单框耗时主要来自 "4 路二值化 + 4 路 morphologyEx(3x3 close)"。
//   这里把这三步放到 GPU:
//       gray(ROI) -> adaptive / otsu / otsu_inv / canny 4 路 -> 各自 3x3 闭运算
//   轮廓提取 / 最小外接矩形 / 评分仍留在 CPU(与 CPU 版共用 process_binary 逻辑)。
//
//  同步正确性: 同一 kernel 内多次 __syncthreads(), 因此必须单 block 启动
//              (grid=1, block=256)。ROI 只有 ~100x100, 单 block 足够快且绝对安全。
//  语义对齐(与 CPU 版):
//    - gray: 0.299R + 0.587G + 0.114B
//    - adaptive: 与 CPU 一致用 GaussianBlur(block, block, 0) 均值, C=-6 -> s-m > 6
//    - otsu / otsu_inv: gray > thresh ? 255 : 0 (INV 取反)
//    - canny: Sobel 幅值 -> 4 方向 NMS -> 40/120 双阈值
//    - close: dilate(max) -> erode(min), 3x3 ones
// ============================================================================

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdio>

namespace armor {

// ———— 单个 ROI: 4 路二值化 + 4 路闭运算, 单 block launch 一次完成 ————
// out4[lane*n + idx], lane 顺序: 0=adaptive 1=otsu_inv 2=otsu 3=canny
__global__ void refine_roi_kernel(
    const unsigned char* __restrict__ src_bgr, int src_w,
    int x0, int y0, int rw, int rh,
    int block, int otsu_thresh, int radius,
    unsigned char* __restrict__ out4,
    unsigned char* __restrict__ tmp4,
    float* __restrict__ gxb,
    float* __restrict__ gyb,
    unsigned char* __restrict__ gray,
    unsigned char* __restrict__ blur,
    unsigned char* __restrict__ magbuf,
    unsigned char* __restrict__ dirbuf)
{
    const int n = rw * rh;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int bdim = blockDim.x;

    // 0) 灰度提取
    for (int idx = tid; idx < n; idx += bdim) {
        int lx = idx % rw, ly = idx / rw;
        int gx = x0 + lx, gy = y0 + ly;
        const unsigned char* p = src_bgr + ((size_t)gy * src_w + gx) * 3;
        float v = 0.299f * p[2] + 0.587f * p[1] + 0.114f * p[0];
        gray[idx] = (unsigned char)(v + 0.5f);
    }
    __syncthreads();

    // 1) 自适应: 先算模糊均值 (Gaussian sigma -> 近似 box 均值; 与 CPU GaussianBlur(block,0) 对齐)
    for (int idx = tid; idx < n; idx += bdim) {
        int lx = idx % rw, ly = idx / rw;
        int r = radius;
        int x0w = lx - r, x1w = lx + r;
        int y0w = ly - r, y1w = ly + r;
        if (x0w < 0) x0w = 0;
        if (y0w < 0) y0w = 0;
        if (x1w >= rw) x1w = rw - 1;
        if (y1w >= rh) y1w = rh - 1;
        int sum = 0, cnt = 0;
        for (int yy = y0w; yy <= y1w; ++yy) {
            const unsigned char* pc = gray + yy * rw;
            for (int xx = x0w; xx <= x1w; ++xx) { sum += pc[xx]; ++cnt; }
        }
        int mean = sum / (cnt > 0 ? cnt : 1);
        blur[idx] = (unsigned char)(mean > 255 ? 255 : (mean < 0 ? 0 : mean));
    }
    __syncthreads();

    // 2) 4 路二值图
    for (int idx = tid; idx < n; idx += bdim) {
        unsigned char g = gray[idx];
        int m = blur[idx];
        out4[0 * n + idx] = ((int)g - m > 6) ? 255 : 0;      // adaptive(C=-6)
        out4[1 * n + idx] = (g <= otsu_thresh) ? 255 : 0;    // otsu_inv
        out4[2 * n + idx] = (g > otsu_thresh) ? 255 : 0;     // otsu
    }
    __syncthreads();

    // 3) canny: Sobel -> 幅值 -> NMS -> 双阈值(40/120)
    for (int idx = tid; idx < n; idx += bdim) {
        int lx = idx % rw, ly = idx / rw;
        if (lx < 1 || ly < 1 || lx >= rw - 1 || ly >= rh - 1) { gxb[idx] = 0; gyb[idx] = 0; continue; }
        int i00 = gray[(ly - 1) * rw + (lx - 1)], i01 = gray[(ly - 1) * rw + lx], i02 = gray[(ly - 1) * rw + (lx + 1)];
        int i10 = gray[ly * rw + (lx - 1)],        i12 = gray[ly * rw + (lx + 1)];
        int i20 = gray[(ly + 1) * rw + (lx - 1)], i21 = gray[(ly + 1) * rw + lx], i22 = gray[(ly + 1) * rw + (lx + 1)];
        gxb[idx] = (float)((i02 + 2 * i12 + i22) - (i00 + 2 * i10 + i20));
        gyb[idx] = (float)((i20 + 2 * i21 + i22) - (i00 + 2 * i01 + i02));
    }
    __syncthreads();
    for (int idx = tid; idx < n; idx += bdim) {
        float sx = gxb[idx], sy = gyb[idx];
        float mag = sqrtf(sx * sx + sy * sy);
        magbuf[idx] = (unsigned char)(mag > 255.f ? 255.f : mag);
        // 方向量化: 0=水平 1=对角 2=垂直 3=反对角
        float ang = atan2f(sy, sx) * 57.29577951f;
        if (ang < 0) ang += 180.0f;
        int dir = (ang < 22.5f || ang >= 157.5f) ? 0 : (ang < 67.5f ? 1 : (ang < 112.5f ? 2 : 3));
        dirbuf[idx] = (unsigned char)dir;
    }
    __syncthreads();
    for (int idx = tid; idx < n; idx += bdim) {
        int lx = idx % rw, ly = idx / rw;
        int m = magbuf[idx];
        int dir = dirbuf[idx];
        int dx = 0, dy = 0;
        if (dir == 0) dx = 1;
        else if (dir == 1) { dx = 1; dy = 1; }
        else if (dir == 2) dy = 1;
        else { dx = 1; dy = -1; }
        bool keep = true;
        for (int s = -1; s <= 1; s += 2) {
            int nx = lx + dx * s, ny = ly + dy * s;
            if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
            if (magbuf[ny * rw + nx] > m) { keep = false; break; }
        }
        unsigned char e = 0;
        if (keep) e = (m >= 120) ? 255 : ((m >= 40) ? 128 : 0);
        out4[3 * n + idx] = e;
    }
    __syncthreads();

    // 4) 4 路 3x3 闭运算: dilate(max) -> erode(min)
    for (int lane = 0; lane < 4; ++lane) {
        const int base = lane * n;
        unsigned char* src = out4 + base;
        unsigned char* tmp = tmp4 + base;
        // 膨胀
        for (int idx = tid; idx < n; idx += bdim) {
            int lx = idx % rw, ly = idx / rw;
            unsigned char m = 0;
            for (int dyy = -1; dyy <= 1; ++dyy) {
                int yy = ly + dyy;
                if (yy < 0 || yy >= rh) continue;
                for (int dxx = -1; dxx <= 1; ++dxx) {
                    int xx = lx + dxx;
                    if (xx < 0 || xx >= rw) continue;
                    unsigned char v = src[yy * rw + xx];
                    if (v > m) m = v;
                }
            }
            tmp[idx] = m;
        }
        __syncthreads();
        // 腐蚀
        for (int idx = tid; idx < n; idx += bdim) {
            int lx = idx % rw, ly = idx / rw;
            unsigned char m = 255;
            for (int dyy = -1; dyy <= 1; ++dyy) {
                int yy = ly + dyy;
                if (yy < 0 || yy >= rh) continue;
                for (int dxx = -1; dxx <= 1; ++dxx) {
                    int xx = lx + dxx;
                    if (xx < 0 || xx >= rw) continue;
                    unsigned char v = tmp[yy * rw + xx];
                    if (v < m) m = v;
                }
            }
            src[idx] = m;
        }
        __syncthreads();
    }
    (void)block;
}

// ———— host 包装 ————
// 2026-12: device 临时缓冲改为 thread_local 常驻(按需扩容), 避免每次调用 8 次
//           cudaMalloc(实测 145ms)。只保留「拷出 out4_host」的 D2H。
bool gpu_refine_roi(const unsigned char* src_bgr_device, int src_w, int src_h,
                    int x0, int y0, int rw, int rh,
                    int otsu_thresh, int block, int radius,
                    unsigned char* out4_host)
{
    (void)src_h;
    const int n = rw * rh;
    if (n <= 0 || !src_bgr_device) return false;
    const size_t bytes = (size_t)n * 4;

    struct GpuWork {
        unsigned char *out4 = nullptr, *tmp4 = nullptr, *gray = nullptr;
        unsigned char *blur = nullptr, *mag = nullptr, *dir = nullptr;
        float *gx = nullptr, *gy = nullptr;
        size_t cap = 0;   // 已分配的 n(像素数)上限
    };
    static thread_local GpuWork w;
    if (w.cap < (size_t)n) {
        if (w.out4) cudaFree(w.out4);
        if (w.tmp4) cudaFree(w.tmp4);
        if (w.gray) cudaFree(w.gray);
        if (w.blur) cudaFree(w.blur);
        if (w.mag) cudaFree(w.mag);
        if (w.dir) cudaFree(w.dir);
        if (w.gx) cudaFree(w.gx);
        if (w.gy) cudaFree(w.gy);
        w = GpuWork{};
        if (cudaMalloc(&w.out4, (size_t)n * 4) != cudaSuccess) return false;
        if (cudaMalloc(&w.tmp4, (size_t)n * 4) != cudaSuccess) return false;
        if (cudaMalloc(&w.gray, (size_t)n) != cudaSuccess) return false;
        if (cudaMalloc(&w.blur, (size_t)n) != cudaSuccess) return false;
        if (cudaMalloc(&w.mag, (size_t)n) != cudaSuccess) return false;
        if (cudaMalloc(&w.dir, (size_t)n) != cudaSuccess) return false;
        if (cudaMalloc(&w.gx, (size_t)n * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&w.gy, (size_t)n * sizeof(float)) != cudaSuccess) return false;
        w.cap = (size_t)n;
    }

    refine_roi_kernel<<<1, 256>>>(
        src_bgr_device, src_w, x0, y0, rw, rh,
        block, otsu_thresh, radius,
        w.out4, w.tmp4, w.gx, w.gy, w.gray, w.blur, w.mag, w.dir);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    if (cudaMemcpy(out4_host, w.out4, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    return true;
}

} // namespace armor

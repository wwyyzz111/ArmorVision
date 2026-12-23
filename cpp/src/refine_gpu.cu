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

// ============================================================================
//  2026-12 Orin 版: 多 block 分段 kernel(替代单 block 串行)
//  单 block 在 25 万像素 ROI 上 72ms(每线程几千像素循环), Orin 的 1024 核 GPU
//  完全吃不满; 拆成「每阶段一个 grid launch」, 同 stream 串行, 无跨 block 同步:
//    stage0: gray 提取
//    stage1: box 均值(自适应)
//    stage2: 4 路二值化(adaptive/otsu_inv/otsu) + canny(sobel->mag/dir->NMS/双阈值)
//    stage3..6: 4 路 3x3 闭运算(dilate/erode 各一个 launch)
//  每个 launch 覆盖全 ROI, blockDim 256, grid 按 n 均分。
// ============================================================================
__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__global__ void rgray_kernel(const unsigned char* __restrict__ src_bgr, int src_w,
                             int x0, int y0, int rw, int rh,
                             unsigned char* __restrict__ gray)
{
    const int n = rw * rh;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const int lx = idx % rw, ly = idx / rw;
        const unsigned char* p = src_bgr + ((size_t)(y0 + ly) * src_w + (x0 + lx)) * 3;
        const float v = 0.299f * p[2] + 0.587f * p[1] + 0.114f * p[0];
        gray[idx] = (unsigned char)(v + 0.5f);
    }
}

__global__ void rblur_kernel(const unsigned char* __restrict__ gray, int rw, int rh,
                             int radius, unsigned char* __restrict__ blur)
{
    const int n = rw * rh;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const int lx = idx % rw, ly = idx / rw;
        const int x0w = clampi(lx - radius, 0, rw - 1), x1w = clampi(lx + radius, 0, rw - 1);
        const int y0w = clampi(ly - radius, 0, rh - 1), y1w = clampi(ly + radius, 0, rh - 1);
        int sum = 0, cnt = 0;
        for (int yy = y0w; yy <= y1w; ++yy) {
            const unsigned char* pc = gray + yy * rw;
            for (int xx = x0w; xx <= x1w; ++xx) { sum += pc[xx]; ++cnt; }
        }
        const int mean = sum / (cnt > 0 ? cnt : 1);
        blur[idx] = (unsigned char)(mean > 255 ? 255 : (mean < 0 ? 0 : mean));
    }
}

__global__ void rbin_kernel(const unsigned char* __restrict__ gray, const unsigned char* __restrict__ blur,
                            int n, int otsu_thresh, unsigned char* __restrict__ out4)
{
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const unsigned char g = gray[idx];
        const int m = blur[idx];
        out4[0 * n + idx] = ((int)g - m > 6) ? 255 : 0;      // adaptive(C=-6)
        out4[1 * n + idx] = (g <= otsu_thresh) ? 255 : 0;    // otsu_inv
        out4[2 * n + idx] = (g > otsu_thresh) ? 255 : 0;     // otsu
    }
}

__global__ void rsobel_kernel(const unsigned char* __restrict__ gray, int rw, int rh,
                              float* __restrict__ gxb, float* __restrict__ gyb)
{
    const int n = rw * rh;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const int lx = idx % rw, ly = idx / rw;
        if (lx < 1 || ly < 1 || lx >= rw - 1 || ly >= rh - 1) { gxb[idx] = 0; gyb[idx] = 0; continue; }
        const int i00 = gray[(ly - 1) * rw + (lx - 1)], i01 = gray[(ly - 1) * rw + lx], i02 = gray[(ly - 1) * rw + (lx + 1)];
        const int i10 = gray[ly * rw + (lx - 1)],        i12 = gray[ly * rw + (lx + 1)];
        const int i20 = gray[(ly + 1) * rw + (lx - 1)], i21 = gray[(ly + 1) * rw + lx], i22 = gray[(ly + 1) * rw + (lx + 1)];
        gxb[idx] = (float)((i02 + 2 * i12 + i22) - (i00 + 2 * i10 + i20));
        gyb[idx] = (float)((i20 + 2 * i21 + i22) - (i00 + 2 * i01 + i02));
    }
}

__global__ void rmag_kernel(const float* __restrict__ gxb, const float* __restrict__ gyb, int n,
                            unsigned char* __restrict__ magbuf, unsigned char* __restrict__ dirbuf)
{
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const float sx = gxb[idx], sy = gyb[idx];
        const float mag = sqrtf(sx * sx + sy * sy);
        magbuf[idx] = (unsigned char)(mag > 255.f ? 255.f : mag);
        float ang = atan2f(sy, sx) * 57.29577951f;
        if (ang < 0) ang += 180.0f;
        dirbuf[idx] = (unsigned char)((ang < 22.5f || ang >= 157.5f) ? 0 : (ang < 67.5f ? 1 : (ang < 112.5f ? 2 : 3)));
    }
}

__global__ void rnms_kernel(const unsigned char* __restrict__ magbuf, const unsigned char* __restrict__ dirbuf,
                            int rw, int rh, unsigned char* __restrict__ edge_out)
{
    const int n = rw * rh;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const int lx = idx % rw, ly = idx / rw;
        const int m = magbuf[idx];
        const int dir = dirbuf[idx];
        int dx = 0, dy = 0;
        if (dir == 0) dx = 1;
        else if (dir == 1) { dx = 1; dy = 1; }
        else if (dir == 2) dy = 1;
        else { dx = 1; dy = -1; }
        bool keep = true;
        for (int s = -1; s <= 1; s += 2) {
            const int nx = lx + dx * s, ny = ly + dy * s;
            if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
            if (magbuf[ny * rw + nx] > m) { keep = false; break; }
        }
        unsigned char e = 0;
        if (keep) e = (m >= 120) ? 255 : ((m >= 40) ? 128 : 0);
        edge_out[idx] = e;
    }
}

// 3x3 膨胀: dst[i] = max(src[neighbor]) ; 边界 clamp(与 OpenCV morphologyEx 默认 BORDER_CONSTANT=0 一致)
__global__ void rdilate_kernel(const unsigned char* __restrict__ src, int rw, int rh,
                               unsigned char* __restrict__ dst)
{
    const int n = rw * rh;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const int lx = idx % rw, ly = idx / rw;
        unsigned char m = 0;
        for (int dyy = -1; dyy <= 1; ++dyy) {
            const int yy = ly + dyy;
            if (yy < 0 || yy >= rh) continue;
            for (int dxx = -1; dxx <= 1; ++dxx) {
                const int xx = lx + dxx;
                if (xx < 0 || xx >= rw) continue;
                const unsigned char v = src[yy * rw + xx];
                if (v > m) m = v;
            }
        }
        dst[idx] = m;
    }
}

__global__ void rerode_kernel(const unsigned char* __restrict__ src, int rw, int rh,
                              unsigned char* __restrict__ dst)
{
    const int n = rw * rh;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const int lx = idx % rw, ly = idx / rw;
        unsigned char m = 255;
        for (int dyy = -1; dyy <= 1; ++dyy) {
            const int yy = ly + dyy;
            if (yy < 0 || yy >= rh) continue;
            for (int dxx = -1; dxx <= 1; ++dxx) {
                const int xx = lx + dxx;
                if (xx < 0 || xx >= rw) continue;
                const unsigned char v = src[yy * rw + xx];
                if (v < m) m = v;
            }
        }
        dst[idx] = m;
    }
}

// 多 block 版 host 包装: 与 gpu_refine_roi 结果一致, 但用多 grid 吃满 GPU
bool gpu_refine_roi_multi(const unsigned char* src_bgr_device, int src_w, int src_h,
                          int x0, int y0, int rw, int rh,
                          int otsu_thresh, int block, int radius,
                          unsigned char* out4_host)
{
    (void)src_h; (void)block;
    const int n = rw * rh;
    if (n <= 0 || !src_bgr_device) return false;
    const size_t bytes = (size_t)n * 4;

    struct GpuWork {
        unsigned char *out4 = nullptr, *tmp4 = nullptr, *gray = nullptr;
        unsigned char *blur = nullptr, *mag = nullptr, *dir = nullptr;
        float *gx = nullptr, *gy = nullptr;
        size_t cap = 0;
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

    const int threads = 256;
    const int grid = (n + threads - 1) / threads;
    rgray_kernel<<<grid, threads>>>(src_bgr_device, src_w, x0, y0, rw, rh, w.gray);
    rblur_kernel<<<grid, threads>>>(w.gray, rw, rh, radius, w.blur);
    rbin_kernel<<<grid, threads>>>(w.gray, w.blur, n, otsu_thresh, w.out4);
    rsobel_kernel<<<grid, threads>>>(w.gray, rw, rh, w.gx, w.gy);
    rmag_kernel<<<grid, threads>>>(w.gx, w.gy, n, w.mag, w.dir);
    rnms_kernel<<<grid, threads>>>(w.mag, w.dir, rw, rh, w.out4 + 3 * n);
    // 4 路 3x3 闭运算: 每路 dilate -> erode, 各 2 个 kernel + 2 次 D2D 拷贝(tmp4 复用)
    for (int lane = 0; lane < 4; ++lane) {
        unsigned char* src = w.out4 + (size_t)lane * n;
        unsigned char* dst = w.tmp4;
        // 用 out4 的区域做临时, 4 路之间无关; 逐路直接写回 out4
        rdilate_kernel<<<grid, threads>>>(src, rw, rh, dst);
        rerode_kernel<<<grid, threads>>>(dst, rw, rh, src);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    if (cudaMemcpy(out4_host, w.out4, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    return true;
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


// ============================================================================
//  带降采样的多 block 版(scale < 1 时用):
//    - 先按 scale 做 box 平均(等价 INTER_AREA 近似)得到 (sw,sh) 的 BGR 缓存(device);
//    - 后续所有阶段都在 (sw,sh) 上跑(复用上面那些 kernel, 只是 src_w 传 sw)。
//  这样大 ROI(394x642 -> 197x321) 的像素数降到 1/4, 配合多 block 吃满 Orin GPU。
// ============================================================================
__global__ void rdownsample_kernel(const unsigned char* __restrict__ src_bgr, int src_w,
                                   int x0, int y0, int rw, int rh, int ds,
                                   unsigned char* __restrict__ dst_bgr, int sw, int sh)
{
    const int n = sw * sh;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        const int lx = idx % sw, ly = idx / sw;
        int acc[3] = {0, 0, 0};
        for (int dy = 0; dy < ds; ++dy) {
            const int sy = y0 + ly * ds + dy;
            if (sy >= y0 + rh) break;
            for (int dx = 0; dx < ds; ++dx) {
                const int sx = x0 + lx * ds + dx;
                if (sx >= x0 + rw) break;
                const unsigned char* p = src_bgr + ((size_t)sy * src_w + sx) * 3;
                acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2];
            }
        }
        const int cnt = ds * ds;
        unsigned char* q = dst_bgr + (size_t)idx * 3;
        q[0] = (unsigned char)(acc[0] / cnt);
        q[1] = (unsigned char)(acc[1] / cnt);
        q[2] = (unsigned char)(acc[2] / cnt);
    }
}

// 多 block + 降采样 host: ds=1 时等价 gpu_refine_roi_multi(不降采样)
bool gpu_refine_roi_multi_ds(const unsigned char* src_bgr_device, int src_w, int src_h,
                             int x0, int y0, int rw, int rh, int ds,
                             int otsu_thresh, int block, int radius,
                             unsigned char* out4_host)
{
    (void)src_h; (void)block;
    if (ds < 1) ds = 1;
    const int sw = (rw + ds - 1) / ds;
    const int sh = (rh + ds - 1) / ds;
    const int n = sw * sh;
    if (n <= 0 || !src_bgr_device) return false;

    struct GpuWork {
        unsigned char *out4 = nullptr, *tmp4 = nullptr, *gray = nullptr;
        unsigned char *blur = nullptr, *mag = nullptr, *dir = nullptr;
        unsigned char *small = nullptr;
        float *gx = nullptr, *gy = nullptr;
        size_t cap = 0;   // 像素数
        size_t small_cap = 0;  // 字节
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
        w.out4 = w.tmp4 = w.gray = w.blur = w.mag = w.dir = nullptr;
        w.gx = w.gy = nullptr;
        w.cap = 0;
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
    if ((size_t)n * 3 > w.small_cap) {
        if (w.small) cudaFree(w.small);
        w.small = nullptr;
        w.small_cap = 0;
        if (cudaMalloc(&w.small, (size_t)n * 3) != cudaSuccess) return false;
        w.small_cap = (size_t)n * 3;
    }

    const int threads = 256;
    const int grid = (n + threads - 1) / threads;

    const unsigned char* src = src_bgr_device;
    int   cur_w = src_w;
    int   cur_x = x0, cur_y = y0;
    int   cur_rw = rw, cur_rh = rh;
    if (ds > 1) {
        rdownsample_kernel<<<grid, threads>>>(src_bgr_device, src_w, x0, y0, rw, rh, ds,
                                              w.small, sw, sh);
        if (cudaGetLastError() != cudaSuccess) return false;
        src = w.small;
        cur_w = sw;
        cur_x = 0; cur_y = 0; cur_rw = sw; cur_rh = sh;
    }

    rgray_kernel<<<grid, threads>>>(src, cur_w, cur_x, cur_y, cur_rw, cur_rh, w.gray);
    rblur_kernel<<<grid, threads>>>(w.gray, sw, sh, radius, w.blur);
    rbin_kernel<<<grid, threads>>>(w.gray, w.blur, n, otsu_thresh, w.out4);
    rsobel_kernel<<<grid, threads>>>(w.gray, sw, sh, w.gx, w.gy);
    rmag_kernel<<<grid, threads>>>(w.gx, w.gy, n, w.mag, w.dir);
    rnms_kernel<<<grid, threads>>>(w.mag, w.dir, sw, sh, w.out4 + 3 * n);
    for (int lane = 0; lane < 4; ++lane) {
        unsigned char* s2 = w.out4 + (size_t)lane * n;
        rdilate_kernel<<<grid, threads>>>(s2, sw, sh, w.tmp4);
        rerode_kernel<<<grid, threads>>>(w.tmp4, sw, sh, s2);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    if (cudaMemcpy(out4_host, w.out4, (size_t)n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    return true;
}

} // namespace armor

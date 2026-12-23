#pragma once
// ============================================================================
//  thread_pool.h —— 固定大小线程池 + parallel_for
//
//  2026-12 Jetson Xavier NX 架构重构:
//   原实现把 refine(4 路二值化) / PnP(181 朝向枚举) / EKF 全串行在调用线程
//   (主循环线程), 6 核 Carmel 只用了 1 核。本模块提供轻量并行原语, 把相互
//   独立的 CPU 段任务摊到 6 核上:
//       - 按框并行: 多个检测框的 refine+PnP 同时跑
//       - 按通道并行: 单个框的 4 路二值化同时跑
//       - 按朝向并行: 单块板的 181 朝向枚举分段同时跑
//
//  设计约束:
//   1) 调用方必须保证各任务写入互不重叠的输出(任务粒度由调用方切分)
//   2) 主线程也参与干活(worker 数 = n_threads - 1), 避免主线程干等
//   3) parallel_for 内部任务函数必须是纯函数(不共享可变全局状态),
//      因为旧的 static 工作缓冲(g_work/g_awork)已改为 per-thread。
// ============================================================================

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace armor {

class ThreadPool {
public:
    explicit ThreadPool(int n_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int threads() const { return n_threads_; }

    // 并行执行 f(i), i ∈ [0, count); 主线程参与。阻塞直到全部完成。
    // 小任务(count <= 1 或 n_threads <= 1)直接内联, 无锁开销。
    void parallel_for(int count, const std::function<void(int)>& f);

    // 并行执行 f(i) 恰好使用调用线程 + 池中 worker; 允许嵌套(内部判断)。
    // 与 parallel_for 的区别: 调用线程必定参与, 适合"主线程是瓶颈"的场景。
    void parallel_for_main(int count, const std::function<void(int)>& f);

private:
    struct Job {
        const std::function<void(int)>* fn = nullptr;
        int count = 0;
        std::atomic<int> next{0};
        int done = 0;            // 仅在 mtx_ 保护下读写
        int active = 0;          // 正在本轮 job 内的执行者数, 仅在 mtx_ 保护下读写
    };

    void worker_loop(int idx);
    void run_job(Job& job);

    int n_threads_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    Job* current_ = nullptr;
    bool stop_ = false;
    std::mutex exec_mtx_;   // 保证同一时刻只有一个 parallel_for 在跑
};

} // namespace armor

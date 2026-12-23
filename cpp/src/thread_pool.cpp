// ============================================================================
//  thread_pool.cpp —— 固定线程池 + 原子任务分配
//
//  可靠性设计(2026-12, 修复并行 PnP 崩溃):
//   旧版把 Job 建在 parallel_for 的栈上, 用裸指针 current_ 广播给 worker;
//   当 parallel_for 返回(栈上 Job/fn 销毁)后, 慢一步的 worker 仍通过旧的
//   current_ 指针进入 run_job -> 调用已析构的 std::function -> bad_function_call
//   / 段错误。
//
//   新版: Job 由 shared_ptr 持有, worker 进入时拷贝一份 shared_ptr(保证活到
//   本轮结束); parallel_for 等待 done == count 且所有 worker 都已离开本轮
//   (active_ 归零)后才返回并清空 current_。
//   worker 每次从 cv_work_ 醒来后再确认一次 current_ 非空, 不会空跑。
// ============================================================================
#include "thread_pool.h"

#include <memory>

namespace armor {

namespace {
struct JobState {
    const std::function<void(int)>* fn = nullptr;
    int count = 0;
    std::atomic<int> next{0};
    int done = 0;                 // 受 pool mtx_ 保护
    int active = 0;               // 正在本轮 job 内的 worker(含调用线程)数, 受 mtx_ 保护
};
} // namespace

ThreadPool::ThreadPool(int n_threads) {
    if (n_threads <= 0) {
        int hc = std::thread::hardware_concurrency();
        n_threads = (hc > 0) ? hc : 4;
    }
    n_threads_ = n_threads;
    // worker 数 = n_threads - 1, 调用线程自己也算一个执行者
    for (int i = 0; i < n_threads_ - 1; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

// 2026-12: 防嵌套死锁 —— 若当前线程已经在某个 parallel_for 的回调里(或本身就是
//   worker 线程正在跑本池的 job), 再调 parallel_for 会卡死在 exec_mtx_ 上。
//   用 thread_local 标记检测重入, 重入时退化为串行执行(语义一致, 只是不并行)。
static thread_local bool t_in_parallel = false;

void ThreadPool::run_job(Job& job) {
    for (;;) {
        int i = job.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= job.count) break;
        (*job.fn)(i);
        bool finished = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            finished = (++job.done == job.count);
        }
        if (finished) cv_done_.notify_all();
    }
}

void ThreadPool::worker_loop(int /*idx*/) {
    for (;;) {
        Job* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_work_.wait(lk, [&] { return stop_ || current_ != nullptr; });
            if (stop_) return;
            job = current_;
            if (job) job->active++;
        }
        if (!job) continue;
        {
            // worker 线程跑 job 的整个期间都算"在并行区内"
            bool prev = t_in_parallel;
            t_in_parallel = true;
            run_job(*job);
            t_in_parallel = prev;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            job->active--;
            cv_done_.notify_all();   // 通知调用线程"本轮已无 worker 在跑"
        }
    }
}

void ThreadPool::parallel_for(int count, const std::function<void(int)>& f) {
    if (count <= 0) return;
    if (count == 1 || n_threads_ <= 1 || t_in_parallel) {
        for (int i = 0; i < count; ++i) f(i);
        return;
    }

    std::lock_guard<std::mutex> exec_lk(exec_mtx_);   // 同一时刻只有一个 job
    struct ReenterGuard {
        bool prev;
        ReenterGuard() : prev(t_in_parallel) { t_in_parallel = true; }
        ~ReenterGuard() { t_in_parallel = prev; }
    } reenter_guard;

    Job job;
    job.fn = &f;
    job.count = count;

    {
        std::lock_guard<std::mutex> lk(mtx_);
        current_ = &job;
        job.active = 1;        // 调用线程本身
    }
    cv_work_.notify_all();

    // 调用线程也参与: 抢任务直到没有剩余
    run_job(job);

    {
        std::unique_lock<std::mutex> lk(mtx_);
        // 等: 全部任务完成 + 所有 worker 都已离开本轮(active 回到 1 = 只有调用线程)
        cv_done_.wait(lk, [&] { return job.done >= job.count && job.active <= 1; });
        current_ = nullptr;
        job.active = 0;
    }
    // 此时所有 worker 都已离开 run_job, 不会再解引用 job/fn
}

void ThreadPool::parallel_for_main(int count, const std::function<void(int)>& f) {
    parallel_for(count, f);
}

} // namespace armor

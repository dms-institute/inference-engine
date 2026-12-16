#pragma once
// Minimal persistent thread pool for data-parallel loops. Workers spin briefly between jobs (an
// LLM forward pass issues hundreds of short parallel loops per token), then sleep.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DMSI_PAUSE() _mm_pause()
#else
#define DMSI_PAUSE() std::this_thread::yield()
#endif

namespace dmsi {

class ThreadPool {
public:
    explicit ThreadPool(int n_threads = 0) {
        if (n_threads <= 0) n_threads = int(std::thread::hardware_concurrency());
        n_ = n_threads;
        for (int i = 1; i < n_; ++i) workers_.emplace_back([this, i] { worker(i); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
            gen_.fetch_add(1);
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }

    // Calls fn(begin, end) over [0, n) in chunks of `chunk`, on all threads (caller included).
    void parallel_for(int64_t n, int64_t chunk, const std::function<void(int64_t, int64_t)>& fn) {
        if (n <= 0) return;
        if (n_ == 1 || n <= chunk) {
            fn(0, n);
            return;
        }
        fn_ = &fn;
        total_ = n;
        chunk_ = chunk;
        next_.store(0);
        pending_.store(n_ - 1);
        {
            std::lock_guard<std::mutex> lk(m_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        run_chunks();
        while (pending_.load(std::memory_order_acquire) != 0) DMSI_PAUSE();
    }

private:
    void run_chunks() {
        for (;;) {
            int64_t b = next_.fetch_add(chunk_);
            if (b >= total_) break;
            (*fn_)(b, std::min(total_, b + chunk_));
        }
    }
    void worker(int) {
        uint64_t seen = gen_.load();
        for (;;) {
            // spin for a while, then block
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen && spins < 200000) {
                DMSI_PAUSE();
                ++spins;
            }
            if (gen_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return gen_.load() != seen; });
            }
            seen = gen_.load(std::memory_order_acquire);
            if (stop_) return;
            run_chunks();
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int64_t> next_{0};
    std::atomic<int> pending_{0};
    const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
    int64_t total_ = 0, chunk_ = 1;
    bool stop_ = false;
};

}  // namespace dmsi

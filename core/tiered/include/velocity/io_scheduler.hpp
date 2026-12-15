#pragma once

#include "velocity/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace velocity {

struct HddSchedulerConfig {
    // Maximum byte gap between two HDD reads to merge them into a single sequential read.
    size_t max_coalesce_gap_bytes = 256 * 1024; // 256 KB
    // Maximum total bytes for a single coalesced HDD read batch.
    size_t max_batch_bytes = 4 * 1024 * 1024;   // 4 MB
    // Brief micro-batch window (microseconds) to gather nearby requests before issuing a seek.
    uint32_t gather_window_us = 250;
};

struct IoReadRequest {
    int fd = -1;
    uint64_t offset = 0;
    uint32_t size = 0;
    Priority priority = Priority::Normal;
    // Callback receives (success, buffer_copy_of_requested_slice).
    std::function<void(bool, std::vector<uint8_t>&&)> on_complete;
};

// Single-spindle HDD-aware C-SCAN elevator scheduler with gap-tolerant read coalescing.
// Prevents head thrashing by sweeping offsets monotonically and merging nearby 64 KB
// tile reads into large sequential reads (1-4 MB).
class HddElevatorScheduler {
public:
    HddElevatorScheduler(HddSchedulerConfig config, AtomicStreamingStats* stats);
    ~HddElevatorScheduler();

    HddElevatorScheduler(const HddElevatorScheduler&) = delete;
    HddElevatorScheduler& operator=(const HddElevatorScheduler&) = delete;

    void submit(IoReadRequest req);
    void submit_batch(std::vector<IoReadRequest>&& reqs);
    void stop();

    size_t pending_count() const;

private:
    struct CoalescedBatch {
        int fd = -1;
        uint64_t start_offset = 0;
        uint64_t end_offset = 0;
        std::vector<IoReadRequest> items;
    };

    void worker_loop();
    CoalescedBatch build_next_batch(std::vector<IoReadRequest>& pending);

    HddSchedulerConfig config_;
    AtomicStreamingStats* stats_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<IoReadRequest> queue_;
    bool stop_ = false;

    uint64_t last_head_offset_ = 0;
    int last_fd_ = -1;
    std::thread worker_;
};

} // namespace velocity

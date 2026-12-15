#include "velocity/io_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unistd.h>

namespace velocity {

namespace {

bool pread_exact(int fd, uint8_t* dst, size_t len, uint64_t offset) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

} // namespace

HddElevatorScheduler::HddElevatorScheduler(HddSchedulerConfig config, AtomicStreamingStats* stats)
    : config_(config), stats_(stats) {
    worker_ = std::thread([this]() { worker_loop(); });
}

HddElevatorScheduler::~HddElevatorScheduler() {
    stop();
}

void HddElevatorScheduler::submit(IoReadRequest req) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back(std::move(req));
    }
    cv_.notify_one();
}

void HddElevatorScheduler::submit_batch(std::vector<IoReadRequest>&& reqs) {
    if (reqs.empty()) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.reserve(queue_.size() + reqs.size());
        for (auto& r : reqs) {
            queue_.push_back(std::move(r));
        }
    }
    cv_.notify_one();
}

void HddElevatorScheduler::stop() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_) return;
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

size_t HddElevatorScheduler::pending_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return queue_.size();
}

HddElevatorScheduler::CoalescedBatch HddElevatorScheduler::build_next_batch(
    std::vector<IoReadRequest>& pending) {
    CoalescedBatch batch;
    if (pending.empty()) return batch;

    // 1. Find the highest priority (lowest numeric value) currently waiting.
    Priority top_prio = Priority::Low;
    for (const auto& r : pending) {
        if (static_cast<uint8_t>(r.priority) < static_cast<uint8_t>(top_prio)) {
            top_prio = r.priority;
        }
    }

    // 2. Partition candidates: if Realtime is waiting, focus on Realtime + High;
    // otherwise include all requests so C-SCAN coalescing maximizes sequential throughput.
    std::vector<size_t> candidate_idx;
    candidate_idx.reserve(pending.size());
    for (size_t i = 0; i < pending.size(); ++i) {
        if (top_prio == Priority::Realtime) {
            if (pending[i].priority == Priority::Realtime || pending[i].priority == Priority::High) {
                candidate_idx.push_back(i);
            }
        } else {
            candidate_idx.push_back(i);
        }
    }

    // 3. Sweep (fd, offset) in order, continuing to the next file when the
    // current file is exhausted. Wrapping straight to the lowest fd here can
    // starve every later file when earlier queues replenish their reads.
    auto cmp_offset = [&](size_t a, size_t b) {
        if (pending[a].fd != pending[b].fd) return pending[a].fd < pending[b].fd;
        return pending[a].offset < pending[b].offset;
    };
    std::sort(candidate_idx.begin(), candidate_idx.end(), cmp_offset);

    size_t start_pos = 0;
    bool found_ahead = false;
    for (size_t i = 0; i < candidate_idx.size(); ++i) {
        const auto& r = pending[candidate_idx[i]];
        if (r.fd > last_fd_ || (r.fd == last_fd_ && r.offset >= last_head_offset_)) {
            start_pos = i;
            found_ahead = true;
            break;
        }
    }
    if (!found_ahead) {
        start_pos = 0;
    }

    // 4. Coalesce consecutive reads on the same fd within max_coalesce_gap_bytes and max_batch_bytes.
    std::vector<bool> taken(pending.size(), false);
    const size_t first_idx = candidate_idx[start_pos];
    batch.fd = pending[first_idx].fd;
    batch.start_offset = pending[first_idx].offset;
    batch.end_offset = pending[first_idx].offset + pending[first_idx].size;
    batch.items.push_back(std::move(pending[first_idx]));
    taken[first_idx] = true;

    for (size_t i = start_pos + 1; i < candidate_idx.size(); ++i) {
        const size_t idx = candidate_idx[i];
        const auto& r = pending[idx];
        if (r.fd != batch.fd) break;

        const uint64_t req_end = r.offset + r.size;
        const uint64_t gap = (r.offset > batch.end_offset) ? (r.offset - batch.end_offset) : 0;
        const uint64_t new_end = std::max(batch.end_offset, req_end);
        const uint64_t new_span = new_end - batch.start_offset;

        if (gap <= config_.max_coalesce_gap_bytes && new_span <= config_.max_batch_bytes) {
            batch.end_offset = new_end;
            batch.items.push_back(std::move(pending[idx]));
            taken[idx] = true;
        } else {
            break;
        }
    }

    // Remove taken items from pending.
    std::vector<IoReadRequest> remaining;
    remaining.reserve(pending.size() - batch.items.size());
    for (size_t i = 0; i < pending.size(); ++i) {
        if (!taken[i]) {
            remaining.push_back(std::move(pending[i]));
        }
    }
    pending = std::move(remaining);

    last_fd_ = batch.fd;
    last_head_offset_ = batch.end_offset;
    return batch;
}

void HddElevatorScheduler::worker_loop() {
    std::vector<uint8_t> scratch;
    scratch.reserve(config_.max_batch_bytes);
    std::vector<IoReadRequest> local_pending;

    while (true) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (local_pending.empty()) {
                cv_.wait(lock, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;

                // Brief micro-gather window for non-realtime single requests so nearby
                // tiles can coalesce instead of triggering separate HDD seeks.
                if (config_.gather_window_us > 0 && queue_.size() < 4) {
                    bool has_realtime = false;
                    for (const auto& r : queue_) {
                        if (r.priority == Priority::Realtime) {
                            has_realtime = true;
                            break;
                        }
                    }
                    if (!has_realtime) {
                        cv_.wait_for(lock, std::chrono::microseconds(config_.gather_window_us),
                                     [this]() { return stop_ || queue_.size() >= 16; });
                    }
                }
            }

            // Drain any newly submitted requests into local_pending.
            if (!queue_.empty()) {
                local_pending.reserve(local_pending.size() + queue_.size());
                for (auto& r : queue_) {
                    local_pending.push_back(std::move(r));
                }
                queue_.clear();
            }
        }

        if (local_pending.empty()) continue;

        CoalescedBatch batch = build_next_batch(local_pending);
        const size_t span_bytes = static_cast<size_t>(batch.end_offset - batch.start_offset);
        if (scratch.size() < span_bytes) {
            scratch.resize(span_bytes);
        }

        const bool ok = pread_exact(batch.fd, scratch.data(), span_bytes, batch.start_offset);

        // Publish the completed I/O before callbacks can release waiting clients.
        // Otherwise a future may be ready while its HDD statistics still lag.
        size_t useful_bytes = 0;
        for (const auto& item : batch.items) useful_bytes += item.size;
        if (stats_) {
            stats_->hdd_coalesced_batches.fetch_add(1, std::memory_order_relaxed);
            stats_->hdd_reads.fetch_add(batch.items.size(), std::memory_order_relaxed);
            if (ok) {
                stats_->hdd_bytes_read.fetch_add(span_bytes, std::memory_order_relaxed);
                stats_->hdd_useful_bytes.fetch_add(useful_bytes, std::memory_order_relaxed);
            }
        }
        for (auto& item : batch.items) {
            if (ok) {
                const size_t rel_off = static_cast<size_t>(item.offset - batch.start_offset);
                std::vector<uint8_t> slice(scratch.data() + rel_off,
                                           scratch.data() + rel_off + item.size);
                if (item.on_complete) {
                    item.on_complete(true, std::move(slice));
                }
            } else {
                if (item.on_complete) {
                    item.on_complete(false, {});
                }
            }
        }
    }

    // Drain any remaining requests on shutdown.
    for (auto& item : local_pending) {
        if (item.on_complete) item.on_complete(false, {});
    }
}

} // namespace velocity

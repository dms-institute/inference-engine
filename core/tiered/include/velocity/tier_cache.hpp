#pragma once

#include "velocity/types.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace velocity {

struct SsdCacheConfig {
    std::string cache_file_path;
    size_t max_capacity_bytes = 256 * 1024 * 1024; // 256 MB strict cap
    size_t max_pending_promotions = 256;           // Backpressure cap for async HDD -> SSD writes
    bool remove_on_close = false;
};

// Bounded, slot-based NVMe/SSD Tier-2 warm cache.
// Stores ready-to-use (decompressed) 64 KB tiles in fixed 64 KB slots with O(1) LRU eviction
// and a strict byte budget so it never overflows tight SSD partitions.
class SsdTierCache {
public:
    SsdTierCache(SsdCacheConfig config, AtomicStreamingStats* stats);
    ~SsdTierCache();

    SsdTierCache(const SsdTierCache&) = delete;
    SsdTierCache& operator=(const SsdTierCache&) = delete;

    bool is_enabled() const noexcept { return fd_ >= 0 && max_slots_ > 0; }

    // Synchronous thread-safe lookup + pread into `dst` (must be >= kTileSize).
    // Returns true on cache hit and sets `out_size`.
    bool try_read(TileKey key, uint8_t* dst, size_t dst_capacity, size_t& out_size);

    // Enqueues an asynchronous promotion (HDD -> SSD). Drops gracefully if queue is full.
    void promote_async(TileKey key, const uint8_t* data, size_t size);

    // Waits until all queued async promotions have been flushed to the SSD file.
    void flush_promotions();

    void close();

    size_t slot_count() const noexcept { return max_slots_; }
    size_t used_slots() const noexcept;

private:
    struct SlotEntry {
        uint32_t slot_index = 0;
        uint32_t data_size = 0;
        std::list<TileKey>::iterator lru_it;
    };

    struct PromotionItem {
        TileKey key;
        std::vector<uint8_t> data;
    };

    void writer_loop();
    void write_slot(const PromotionItem& item);

    SsdCacheConfig config_;
    AtomicStreamingStats* stats_;
    int fd_ = -1;
    size_t max_slots_ = 0;

    mutable std::mutex index_mu_;
    std::unordered_map<TileKey, SlotEntry, TileKeyHash> index_;
    std::list<TileKey> lru_; // Front = LRU, Back = MRU
    std::vector<uint32_t> free_slots_;

    std::mutex promo_mu_;
    std::condition_variable promo_cv_;
    std::condition_variable flush_cv_;
    std::deque<PromotionItem> promo_queue_;
    bool stop_ = false;
    bool writer_busy_ = false;
    std::thread writer_thread_;
};

} // namespace velocity

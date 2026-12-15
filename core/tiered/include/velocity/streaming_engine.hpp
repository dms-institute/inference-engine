#pragma once

#include "velocity/archive_format.hpp"
#include "velocity/block_allocator.hpp"
#include "velocity/io_scheduler.hpp"
#include "velocity/residency_table.hpp"
#include "velocity/tier_cache.hpp"
#include "velocity/types.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace velocity {

struct StreamingEngineConfig {
    size_t ram_pool_bytes = 128 * 1024 * 1024;  // Tier 1: 128 MB pinned host RAM pool
    size_t vram_pool_bytes = 64 * 1024 * 1024;  // Tier 0: 64 MB simulated VRAM pool
    SsdCacheConfig ssd_cache{};                 // Tier 2: Bounded NVMe/SSD warm cache
    HddSchedulerConfig hdd_scheduler{};         // Tier 3: HDD C-SCAN elevator + coalescing
    size_t worker_threads = 4;                  // Parallel SSD read + decompression pool
    bool promote_hdd_to_ssd = true;             // Async HDD -> SSD warming
    bool verify_checksums = true;               // Verify FNV-1a checksum after decompression
    bool auto_vram_dma = true;                  // If true, RAM -> VRAM upload runs immediately; if false, requires pump_vram_dma()
};

// RAII handle to a pinned 64 KB tile in RAM or VRAM.
// Automatically unpins the block on destruction so it becomes eligible for LRU eviction.
class TileLease {
public:
    TileLease() = default;
    TileLease(RequestStatus status) : status_(status) {}
    TileLease(BlockAllocator* allocator,
              BlockId block_id,
              uint32_t data_size,
              StorageTier tier,
              StorageTier served_from)
        : allocator_(allocator),
          block_id_(block_id),
          data_size_(data_size),
          tier_(tier),
          served_from_(served_from),
          status_(RequestStatus::Ok) {}

    ~TileLease() { release(); }

    TileLease(const TileLease&) = delete;
    TileLease& operator=(const TileLease&) = delete;

    TileLease(TileLease&& other) noexcept
        : allocator_(other.allocator_),
          block_id_(other.block_id_),
          data_size_(other.data_size_),
          tier_(other.tier_),
          served_from_(other.served_from_),
          status_(other.status_) {
        other.allocator_ = nullptr;
        other.block_id_ = kInvalidBlock;
        other.data_size_ = 0;
    }

    TileLease& operator=(TileLease&& other) noexcept {
        if (this != &other) {
            release();
            allocator_ = other.allocator_;
            block_id_ = other.block_id_;
            data_size_ = other.data_size_;
            tier_ = other.tier_;
            served_from_ = other.served_from_;
            status_ = other.status_;
            other.allocator_ = nullptr;
            other.block_id_ = kInvalidBlock;
            other.data_size_ = 0;
        }
        return *this;
    }

    void release() {
        if (allocator_ && block_id_ != kInvalidBlock) {
            allocator_->unpin(block_id_);
            allocator_ = nullptr;
            block_id_ = kInvalidBlock;
        }
    }

    bool ok() const noexcept { return status_ == RequestStatus::Ok && allocator_ != nullptr; }
    RequestStatus status() const noexcept { return status_; }
    StorageTier tier() const noexcept { return tier_; }
    StorageTier served_from() const noexcept { return served_from_; }
    BlockId block_id() const noexcept { return block_id_; }
    size_t size() const noexcept { return data_size_; }
    const uint8_t* data() const noexcept {
        return (allocator_ && block_id_ != kInvalidBlock) ? allocator_->data(block_id_) : nullptr;
    }

private:
    BlockAllocator* allocator_ = nullptr;
    BlockId block_id_ = kInvalidBlock;
    uint32_t data_size_ = 0;
    StorageTier tier_ = StorageTier::Ram;
    StorageTier served_from_ = StorageTier::HddMain;
    RequestStatus status_ = RequestStatus::NotFound;
};

struct TileRequest {
    TileKey key;
    Priority priority = Priority::Normal;
    StorageTier target_tier = StorageTier::Ram;
};

// DirectStorage / Velocity-style multi-tier async streaming engine:
//   Tier 3 (HDD Main Store, C-SCAN + Coalescing)
//     -> Tier 2 (Bounded NVMe/SSD Warm Cache)
//     -> Tier 1 (64 KB Pinned Host RAM Block Pool)
//     -> Tier 0 (64 KB Simulated GPU VRAM Block Pool via DMA ring)
class StreamingEngine {
public:
    explicit StreamingEngine(StreamingEngineConfig config);
    ~StreamingEngine();

    StreamingEngine(const StreamingEngine&) = delete;
    StreamingEngine& operator=(const StreamingEngine&) = delete;

    // Mounts a VPAK archive stored on the primary HDD.
    bool mount_archive(const std::string& vpak_path);

    // Submits a single tile request and returns a future resolving to a pinned TileLease.
    std::future<TileLease> submit(const TileRequest& req);

    // DirectStorage-style batch submission (maximizes HDD elevator coalescing).
    std::vector<std::future<TileLease>> submit_batch(const std::vector<TileRequest>& reqs);

    // Speculative spatial lookahead prefetch (HDD -> SSD -> RAM) at Low priority.
    void prefetch_spatial(AssetId asset_id, TileIndex start_tile, uint32_t count);

    // Transfers pending RAM -> VRAM DMA uploads up to `max_bytes` (for frame-budgeted mode).
    // Returns total bytes uploaded.
    size_t pump_vram_dma(size_t max_bytes);

    // Flushes any queued async HDD -> SSD cache promotions.
    void flush_ssd_cache();

    StreamingStats stats() const noexcept { return stats_.snapshot(); }
    size_t ram_used_blocks() const noexcept { return ram_pool_.used_blocks(); }
    size_t vram_used_blocks() const noexcept { return vram_pool_.used_blocks(); }
    size_t ssd_used_slots() const noexcept { return ssd_cache_ ? ssd_cache_->used_slots() : 0; }

private:
    struct Waiter {
        std::promise<TileLease> promise;
        StorageTier target_tier = StorageTier::Ram;
        Priority priority = Priority::Normal;
    };

    struct InFlightEntry {
        std::vector<Waiter> waiters;
        bool prefetch_only = false;
    };

    struct DmaUploadJob {
        TileKey key;
        BlockId ram_block = kInvalidBlock;
        uint32_t data_size = 0;
        StorageTier served_from = StorageTier::Ram;
        Priority priority = Priority::Normal;
        std::promise<TileLease> promise;
    };

    struct ArchiveLocation {
        int fd = -1;
        VpakTileEntry entry{};
    };

    std::optional<ArchiveLocation> locate_tile(TileKey key) const;
    void enqueue_worker(std::function<void()> task);
    void worker_loop();

    void handle_cache_miss(TileKey key, Priority priority, ArchiveLocation loc);
    void finish_ram_load(TileKey key,
                         RequestStatus status,
                         BlockId ram_block,
                         uint32_t data_size,
                         StorageTier served_from);
    TileLease upload_ram_to_vram(TileKey key,
                                 BlockId ram_block,
                                 uint32_t data_size,
                                 StorageTier served_from);

    StreamingEngineConfig config_;
    AtomicStreamingStats stats_;

    BlockAllocator ram_pool_;
    BlockAllocator vram_pool_;
    ResidencyTable residency_;
    std::unique_ptr<SsdTierCache> ssd_cache_;
    std::unique_ptr<HddElevatorScheduler> hdd_scheduler_;

    mutable std::mutex archives_mu_;
    std::vector<std::unique_ptr<VpakArchive>> archives_;

    std::mutex state_mu_;
    std::unordered_map<TileKey, InFlightEntry, TileKeyHash> inflight_;

    std::mutex dma_mu_;
    std::deque<DmaUploadJob> dma_queue_;

    std::mutex worker_mu_;
    std::condition_variable worker_cv_;
    std::deque<std::function<void()>> worker_tasks_;
    bool stop_workers_ = false;
    std::vector<std::thread> workers_;
};

} // namespace velocity

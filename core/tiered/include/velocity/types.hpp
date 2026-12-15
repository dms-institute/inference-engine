#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>

namespace velocity {

// Standard Xbox Series Sampler Feedback Streaming / DirectStorage 64 KB tile size.
inline constexpr size_t kTileSize = 64 * 1024;
inline constexpr size_t kPageAlignment = 4096;

using AssetId = uint32_t;
using TileIndex = uint32_t;
using BlockId = uint32_t;

inline constexpr BlockId kInvalidBlock = std::numeric_limits<BlockId>::max();

enum class Priority : uint8_t {
    Realtime = 0, // Needed for current frame (highest priority)
    High = 1,     // Imminent visibility / camera-facing
    Normal = 2,   // Background world streaming
    Low = 3,      // Speculative prefetch / HDD -> SSD warming
    Count = 4
};

enum class CompressionCodec : uint8_t {
    None = 0,
    Zstd = 1,
    Deflate = 2
};

enum class StorageTier : uint8_t {
    Vram = 0,     // Tier 0: GPU VRAM resident pages
    Ram = 1,      // Tier 1: Pinned Host RAM staging/page cache
    SsdCache = 2, // Tier 2: Fast NVMe/SSD bounded warm cache
    HddMain = 3   // Tier 3: High-capacity HDD primary backing store
};

struct TileKey {
    AssetId asset_id = 0;
    TileIndex tile_index = 0;

    bool operator==(const TileKey& other) const noexcept = default;
    bool operator<(const TileKey& other) const noexcept {
        if (asset_id != other.asset_id) return asset_id < other.asset_id;
        return tile_index < other.tile_index;
    }
};

struct TileKeyHash {
    size_t operator()(const TileKey& k) const noexcept {
        uint64_t combined = (static_cast<uint64_t>(k.asset_id) << 32) | k.tile_index;
        // SplitMix64 finalizer
        combined ^= combined >> 30;
        combined *= 0xbf58476d1ce4e5b9ULL;
        combined ^= combined >> 27;
        combined *= 0x94d049bb133111ebULL;
        combined ^= combined >> 31;
        return static_cast<size_t>(combined);
    }
};

enum class RequestStatus : uint8_t {
    Ok = 0,
    NotFound,
    IoError,
    DecompressError,
    OutOfMemory,
    Cancelled
};

struct StreamingStats {
    uint64_t total_requests = 0;
    uint64_t deduped_requests = 0;

    uint64_t vram_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t ssd_hits = 0;
    uint64_t hdd_reads = 0;

    uint64_t hdd_coalesced_batches = 0;
    uint64_t hdd_bytes_read = 0;
    uint64_t hdd_useful_bytes = 0;

    uint64_t ssd_promotions = 0;
    uint64_t ssd_evictions = 0;

    uint64_t ram_evictions = 0;
    uint64_t vram_evictions = 0;
    uint64_t vram_dma_uploads = 0;
    uint64_t vram_dma_bytes = 0;

    uint64_t decompressed_tiles = 0;
    uint64_t decompressed_bytes = 0;
    uint64_t prefetch_requests = 0;
    uint64_t errors = 0;
};

struct AtomicStreamingStats {
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> deduped_requests{0};

    std::atomic<uint64_t> vram_hits{0};
    std::atomic<uint64_t> ram_hits{0};
    std::atomic<uint64_t> ssd_hits{0};
    std::atomic<uint64_t> hdd_reads{0};

    std::atomic<uint64_t> hdd_coalesced_batches{0};
    std::atomic<uint64_t> hdd_bytes_read{0};
    std::atomic<uint64_t> hdd_useful_bytes{0};

    std::atomic<uint64_t> ssd_promotions{0};
    std::atomic<uint64_t> ssd_evictions{0};

    std::atomic<uint64_t> ram_evictions{0};
    std::atomic<uint64_t> vram_evictions{0};
    std::atomic<uint64_t> vram_dma_uploads{0};
    std::atomic<uint64_t> vram_dma_bytes{0};

    std::atomic<uint64_t> decompressed_tiles{0};
    std::atomic<uint64_t> decompressed_bytes{0};
    std::atomic<uint64_t> prefetch_requests{0};
    std::atomic<uint64_t> errors{0};

    StreamingStats snapshot() const noexcept {
        StreamingStats s;
        s.total_requests = total_requests.load(std::memory_order_relaxed);
        s.deduped_requests = deduped_requests.load(std::memory_order_relaxed);
        s.vram_hits = vram_hits.load(std::memory_order_relaxed);
        s.ram_hits = ram_hits.load(std::memory_order_relaxed);
        s.ssd_hits = ssd_hits.load(std::memory_order_relaxed);
        s.hdd_reads = hdd_reads.load(std::memory_order_relaxed);
        s.hdd_coalesced_batches = hdd_coalesced_batches.load(std::memory_order_relaxed);
        s.hdd_bytes_read = hdd_bytes_read.load(std::memory_order_relaxed);
        s.hdd_useful_bytes = hdd_useful_bytes.load(std::memory_order_relaxed);
        s.ssd_promotions = ssd_promotions.load(std::memory_order_relaxed);
        s.ssd_evictions = ssd_evictions.load(std::memory_order_relaxed);
        s.ram_evictions = ram_evictions.load(std::memory_order_relaxed);
        s.vram_evictions = vram_evictions.load(std::memory_order_relaxed);
        s.vram_dma_uploads = vram_dma_uploads.load(std::memory_order_relaxed);
        s.vram_dma_bytes = vram_dma_bytes.load(std::memory_order_relaxed);
        s.decompressed_tiles = decompressed_tiles.load(std::memory_order_relaxed);
        s.decompressed_bytes = decompressed_bytes.load(std::memory_order_relaxed);
        s.prefetch_requests = prefetch_requests.load(std::memory_order_relaxed);
        s.errors = errors.load(std::memory_order_relaxed);
        return s;
    }
};

} // namespace velocity

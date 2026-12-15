#pragma once

#include "velocity/types.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace velocity {

// PagedAttention / SFS-style fixed-size (64 KB) aligned physical block pool.
// Supports pinning (refcounts so active DMA/frame tiles cannot be evicted) and
// O(1) LRU eviction of unpinned blocks when capacity is reached.
class BlockAllocator {
public:
    struct AllocationResult {
        BlockId block_id = kInvalidBlock;
        std::optional<TileKey> evicted_key;
    };

    BlockAllocator(size_t capacity_bytes, size_t block_size = kTileSize);
    ~BlockAllocator();

    BlockAllocator(const BlockAllocator&) = delete;
    BlockAllocator& operator=(const BlockAllocator&) = delete;

    // Allocates a free block or evicts the least-recently-used unpinned block.
    // The returned block starts pinned (refcount = 1).
    AllocationResult allocate_and_pin(TileKey owner);

    // Pins an already-allocated block (increments refcount, removes from LRU).
    bool pin(BlockId id);

    // Unpins a block (decrements refcount; when 0, moves to MRU end of evictable LRU).
    void unpin(BlockId id);

    // Marks an unpinned block as most-recently-used.
    void touch(BlockId id);

    // Explicitly frees a block back to the free list.
    void free_block(BlockId id);

    // Raw pointer to block data (valid for the lifetime of BlockAllocator).
    uint8_t* data(BlockId id) noexcept;
    const uint8_t* data(BlockId id) const noexcept;

    size_t block_size() const noexcept { return block_size_; }
    size_t total_blocks() const noexcept { return total_blocks_; }
    size_t used_blocks() const noexcept;
    size_t pinned_blocks() const noexcept;

private:
    struct BlockMeta {
        TileKey owner{};
        uint32_t pin_count = 0;
        bool in_use = false;
        bool in_lru = false;
        std::list<BlockId>::iterator lru_it;
    };

    size_t block_size_;
    size_t total_blocks_;
    uint8_t* slab_ = nullptr;

    mutable std::mutex mu_;
    std::vector<BlockMeta> meta_;
    std::vector<BlockId> free_list_;
    // Front = least recently used (evict first), Back = most recently used.
    std::list<BlockId> lru_;
    size_t used_count_ = 0;
    size_t pinned_count_ = 0;
};

} // namespace velocity

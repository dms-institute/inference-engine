#include "velocity/block_allocator.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace velocity {

BlockAllocator::BlockAllocator(size_t capacity_bytes, size_t block_size)
    : block_size_(block_size),
      total_blocks_(capacity_bytes / block_size) {
    if (block_size_ == 0 || total_blocks_ == 0) {
        throw std::invalid_argument("BlockAllocator capacity must fit at least one block");
    }

    const size_t total_bytes = total_blocks_ * block_size_;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kPageAlignment, total_bytes) != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
    slab_ = static_cast<uint8_t*>(ptr);
    std::memset(slab_, 0, total_bytes);

    meta_.resize(total_blocks_);
    free_list_.reserve(total_blocks_);
    for (BlockId i = static_cast<BlockId>(total_blocks_); i-- > 0;) {
        free_list_.push_back(i);
    }
}

BlockAllocator::~BlockAllocator() {
    if (slab_ != nullptr) {
        std::free(slab_);
        slab_ = nullptr;
    }
}

BlockAllocator::AllocationResult BlockAllocator::allocate_and_pin(TileKey owner) {
    std::lock_guard<std::mutex> lock(mu_);
    AllocationResult res;

    if (!free_list_.empty()) {
        BlockId id = free_list_.back();
        free_list_.pop_back();
        auto& m = meta_[id];
        m.owner = owner;
        m.in_use = true;
        m.pin_count = 1;
        m.in_lru = false;
        ++used_count_;
        ++pinned_count_;
        res.block_id = id;
        return res;
    }

    // Evict LRU unpinned block.
    if (lru_.empty()) {
        return res; // All blocks are currently pinned (OOM).
    }

    BlockId victim = lru_.front();
    lru_.pop_front();

    auto& m = meta_[victim];
    res.evicted_key = m.owner;
    m.owner = owner;
    m.in_use = true;
    m.in_lru = false;
    m.pin_count = 1;
    ++pinned_count_;
    res.block_id = victim;
    return res;
}

bool BlockAllocator::pin(BlockId id) {
    if (id >= total_blocks_) return false;
    std::lock_guard<std::mutex> lock(mu_);
    auto& m = meta_[id];
    if (!m.in_use) return false;
    if (m.pin_count == 0) {
        if (m.in_lru) {
            lru_.erase(m.lru_it);
            m.in_lru = false;
        }
        ++pinned_count_;
    }
    ++m.pin_count;
    return true;
}

void BlockAllocator::unpin(BlockId id) {
    if (id >= total_blocks_) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto& m = meta_[id];
    if (!m.in_use || m.pin_count == 0) return;
    --m.pin_count;
    if (m.pin_count == 0) {
        --pinned_count_;
        lru_.push_back(id);
        m.lru_it = std::prev(lru_.end());
        m.in_lru = true;
    }
}

void BlockAllocator::touch(BlockId id) {
    if (id >= total_blocks_) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto& m = meta_[id];
    if (!m.in_use || !m.in_lru) return;
    lru_.splice(lru_.end(), lru_, m.lru_it);
    m.lru_it = std::prev(lru_.end());
}

void BlockAllocator::free_block(BlockId id) {
    if (id >= total_blocks_) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto& m = meta_[id];
    if (!m.in_use) return;
    if (m.in_lru) {
        lru_.erase(m.lru_it);
        m.in_lru = false;
    }
    if (m.pin_count > 0) {
        --pinned_count_;
        m.pin_count = 0;
    }
    m.in_use = false;
    m.owner = {};
    --used_count_;
    free_list_.push_back(id);
}

uint8_t* BlockAllocator::data(BlockId id) noexcept {
    return slab_ + (static_cast<size_t>(id) * block_size_);
}

const uint8_t* BlockAllocator::data(BlockId id) const noexcept {
    return slab_ + (static_cast<size_t>(id) * block_size_);
}

size_t BlockAllocator::used_blocks() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return used_count_;
}

size_t BlockAllocator::pinned_blocks() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return pinned_count_;
}

} // namespace velocity

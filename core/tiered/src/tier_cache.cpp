#include "velocity/tier_cache.hpp"

#include <fcntl.h>
#include <shared_mutex>
#include <unistd.h>

namespace velocity {

namespace {

bool pread_all(int fd, uint8_t* dst, size_t len, uint64_t offset) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pwrite_all(int fd, const uint8_t* src, size_t len, uint64_t offset) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pwrite(fd, src + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

// Striped RW lock to prevent a slot eviction/overwrite from racing with a concurrent pread.
constexpr size_t kStripeCount = 64;
std::shared_mutex g_slot_stripes[kStripeCount];

} // namespace

SsdTierCache::SsdTierCache(SsdCacheConfig config, AtomicStreamingStats* stats)
    : config_(std::move(config)), stats_(stats) {
    max_slots_ = config_.max_capacity_bytes / kTileSize;
    if (config_.cache_file_path.empty() || max_slots_ == 0) {
        return;
    }

    fd_ = ::open(config_.cache_file_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd_ < 0) {
        max_slots_ = 0;
        return;
    }

    free_slots_.reserve(max_slots_);
    for (uint32_t i = static_cast<uint32_t>(max_slots_); i-- > 0;) {
        free_slots_.push_back(i);
    }

    writer_thread_ = std::thread([this]() { writer_loop(); });
}

SsdTierCache::~SsdTierCache() {
    close();
}

void SsdTierCache::close() {
    {
        std::lock_guard<std::mutex> lock(promo_mu_);
        stop_ = true;
    }
    promo_cv_.notify_all();
    if (writer_thread_.joinable()) {
        writer_thread_.join();
    }

    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
        if (config_.remove_on_close && !config_.cache_file_path.empty()) {
            ::unlink(config_.cache_file_path.c_str());
        }
    }
}

bool SsdTierCache::try_read(TileKey key, uint8_t* dst, size_t dst_capacity, size_t& out_size) {
    if (!is_enabled()) return false;

    uint32_t slot = 0;
    uint32_t sz = 0;
    {
        std::lock_guard<std::mutex> lock(index_mu_);
        auto it = index_.find(key);
        if (it == index_.end()) return false;
        slot = it->second.slot_index;
        sz = it->second.data_size;
        if (sz > dst_capacity) return false;
        // Move to MRU
        lru_.splice(lru_.end(), lru_, it->second.lru_it);
        it->second.lru_it = std::prev(lru_.end());
    }

    // Lock stripe and re-verify key still owns this slot before pread.
    std::shared_lock<std::shared_mutex> stripe_lock(g_slot_stripes[slot % kStripeCount]);
    {
        std::lock_guard<std::mutex> lock(index_mu_);
        auto it = index_.find(key);
        if (it == index_.end() || it->second.slot_index != slot) {
            return false;
        }
    }

    const uint64_t offset = static_cast<uint64_t>(slot) * kTileSize;
    if (!pread_all(fd_, dst, sz, offset)) {
        return false;
    }

    out_size = sz;
    if (stats_) {
        stats_->ssd_hits.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

void SsdTierCache::promote_async(TileKey key, const uint8_t* data, size_t size) {
    if (!is_enabled() || size == 0 || size > kTileSize) return;

    {
        std::lock_guard<std::mutex> lock(index_mu_);
        if (index_.find(key) != index_.end()) return; // Already cached
    }

    {
        std::lock_guard<std::mutex> lock(promo_mu_);
        if (stop_ || promo_queue_.size() >= config_.max_pending_promotions) {
            return; // Apply backpressure by dropping excess promotions
        }
        PromotionItem item;
        item.key = key;
        item.data.assign(data, data + size);
        promo_queue_.push_back(std::move(item));
    }
    promo_cv_.notify_one();
}

void SsdTierCache::flush_promotions() {
    if (!is_enabled()) return;
    std::unique_lock<std::mutex> lock(promo_mu_);
    flush_cv_.wait(lock, [this]() { return stop_ || (promo_queue_.empty() && !writer_busy_); });
}

size_t SsdTierCache::used_slots() const noexcept {
    std::lock_guard<std::mutex> lock(index_mu_);
    return index_.size();
}

void SsdTierCache::writer_loop() {
    while (true) {
        PromotionItem item;
        {
            std::unique_lock<std::mutex> lock(promo_mu_);
            promo_cv_.wait(lock, [this]() { return stop_ || !promo_queue_.empty(); });
            if (stop_ && promo_queue_.empty()) break;
            item = std::move(promo_queue_.front());
            promo_queue_.pop_front();
            writer_busy_ = true;
        }

        write_slot(item);

        {
            std::lock_guard<std::mutex> lock(promo_mu_);
            writer_busy_ = false;
            if (promo_queue_.empty()) {
                flush_cv_.notify_all();
            }
        }
    }
}

void SsdTierCache::write_slot(const PromotionItem& item) {
    uint32_t slot = 0;
    bool evicted = false;

    {
        std::lock_guard<std::mutex> lock(index_mu_);
        if (index_.find(item.key) != index_.end()) return;

        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        } else if (!lru_.empty()) {
            TileKey victim = lru_.front();
            lru_.pop_front();
            auto vit = index_.find(victim);
            slot = vit->second.slot_index;
            index_.erase(vit);
            evicted = true;
        } else {
            return;
        }
    }

    // Exclusive lock on the stripe while writing the physical slot.
    {
        std::unique_lock<std::shared_mutex> stripe_lock(g_slot_stripes[slot % kStripeCount]);
        const uint64_t offset = static_cast<uint64_t>(slot) * kTileSize;
        if (!pwrite_all(fd_, item.data.data(), item.data.size(), offset)) {
            std::lock_guard<std::mutex> lock(index_mu_);
            free_slots_.push_back(slot);
            return;
        }
    }

    {
        std::lock_guard<std::mutex> lock(index_mu_);
        lru_.push_back(item.key);
        SlotEntry entry;
        entry.slot_index = slot;
        entry.data_size = static_cast<uint32_t>(item.data.size());
        entry.lru_it = std::prev(lru_.end());
        index_.emplace(item.key, entry);
    }

    if (stats_) {
        stats_->ssd_promotions.fetch_add(1, std::memory_order_relaxed);
        if (evicted) {
            stats_->ssd_evictions.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

} // namespace velocity

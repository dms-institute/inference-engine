#include "velocity/residency_table.hpp"

namespace velocity {

std::optional<ResidencyRecord> ResidencyTable::lookup(TileKey key) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = table_.find(key);
    if (it == table_.end()) return std::nullopt;
    return it->second;
}

void ResidencyTable::set_ram_block(TileKey key, BlockId block_id, uint32_t data_size) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& rec = table_[key];
    if (rec.ram_block == kInvalidBlock && block_id != kInvalidBlock) {
        ++ram_count_;
    }
    rec.ram_block = block_id;
    rec.data_size = data_size;
}

void ResidencyTable::set_vram_block(TileKey key, BlockId block_id, uint32_t data_size) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& rec = table_[key];
    if (rec.vram_block == kInvalidBlock && block_id != kInvalidBlock) {
        ++vram_count_;
    }
    rec.vram_block = block_id;
    rec.data_size = data_size;
}

void ResidencyTable::clear_ram_block(TileKey key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = table_.find(key);
    if (it == table_.end()) return;
    if (it->second.ram_block != kInvalidBlock) {
        it->second.ram_block = kInvalidBlock;
        --ram_count_;
    }
    if (it->second.ram_block == kInvalidBlock && it->second.vram_block == kInvalidBlock) {
        table_.erase(it);
    }
}

void ResidencyTable::clear_vram_block(TileKey key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = table_.find(key);
    if (it == table_.end()) return;
    if (it->second.vram_block != kInvalidBlock) {
        it->second.vram_block = kInvalidBlock;
        --vram_count_;
    }
    if (it->second.ram_block == kInvalidBlock && it->second.vram_block == kInvalidBlock) {
        table_.erase(it);
    }
}

size_t ResidencyTable::ram_resident_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ram_count_;
}

size_t ResidencyTable::vram_resident_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return vram_count_;
}

} // namespace velocity

#pragma once

#include "velocity/types.hpp"

#include <mutex>
#include <optional>
#include <unordered_map>

namespace velocity {

struct ResidencyRecord {
    BlockId ram_block = kInvalidBlock;
    BlockId vram_block = kInvalidBlock;
    uint32_t data_size = 0;
};

// Logical-to-physical virtual tile table (analogous to Xbox Sampler Feedback Streaming
// and LLM PagedAttention block tables). Tracks where each 64 KB tile resides in RAM/VRAM.
class ResidencyTable {
public:
    std::optional<ResidencyRecord> lookup(TileKey key) const;

    void set_ram_block(TileKey key, BlockId block_id, uint32_t data_size);
    void set_vram_block(TileKey key, BlockId block_id, uint32_t data_size);

    void clear_ram_block(TileKey key);
    void clear_vram_block(TileKey key);

    size_t ram_resident_count() const;
    size_t vram_resident_count() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<TileKey, ResidencyRecord, TileKeyHash> table_;
    size_t ram_count_ = 0;
    size_t vram_count_ = 0;
};

} // namespace velocity

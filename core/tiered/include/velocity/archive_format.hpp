#pragma once

#include "velocity/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace velocity {

#pragma pack(push, 1)
struct VpakHeader {
    char magic[4] = {'V', 'P', 'A', 'K'};
    uint32_t version = 1;
    uint32_t tile_count = 0;
    uint32_t reserved = 0;
    uint64_t index_offset = 0;
};

struct VpakTileEntry {
    AssetId asset_id = 0;
    TileIndex tile_index = 0;
    uint64_t data_offset = 0;
    uint32_t compressed_size = 0;
    uint32_t uncompressed_size = 0;
    uint8_t codec = 0;
    uint8_t pad[3] = {0, 0, 0};
    uint32_t checksum = 0;
};
#pragma pack(pop)

// Simple FNV-1a 32-bit checksum for fast integrity checks.
uint32_t compute_checksum(const uint8_t* data, size_t size) noexcept;

// Builds a VPAK archive file on disk (typically on the primary HDD).
class VpakWriter {
public:
    explicit VpakWriter(const std::string& path);
    ~VpakWriter();

    VpakWriter(const VpakWriter&) = delete;
    VpakWriter& operator=(const VpakWriter&) = delete;

    // Appends a 64 KB (or smaller) tile, compressing with `codec`.
    bool add_tile(TileKey key,
                  const uint8_t* uncompressed_data,
                  size_t uncompressed_size,
                  CompressionCodec codec = CompressionCodec::Zstd,
                  int compression_level = 3);

    // Flushes the tile directory and header to disk.
    bool finalize();

private:
    int fd_ = -1;
    uint64_t cursor_ = 0;
    bool finalized_ = false;
    std::vector<VpakTileEntry> entries_;
};

// Opens a VPAK archive on disk and serves O(1) tile metadata lookups.
class VpakArchive {
public:
    VpakArchive() = default;
    ~VpakArchive();

    VpakArchive(const VpakArchive&) = delete;
    VpakArchive& operator=(const VpakArchive&) = delete;

    bool open(const std::string& path);
    void close();

    bool is_open() const noexcept { return fd_ >= 0; }
    int fd() const noexcept { return fd_; }
    const std::string& path() const noexcept { return path_; }

    const VpakTileEntry* find(TileKey key) const noexcept;
    size_t tile_count() const noexcept { return index_.size(); }
    const std::vector<TileKey>& all_keys() const noexcept { return keys_; }

private:
    int fd_ = -1;
    std::string path_;
    std::unordered_map<TileKey, VpakTileEntry, TileKeyHash> index_;
    std::vector<TileKey> keys_;
};

} // namespace velocity

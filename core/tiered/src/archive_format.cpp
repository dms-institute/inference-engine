#include "velocity/archive_format.hpp"
#include "velocity/decompressor.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

namespace velocity {

namespace {

bool write_all(int fd, const void* buf, size_t len, uint64_t offset) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool read_all(int fd, void* buf, size_t len, uint64_t offset) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

} // namespace

uint32_t compute_checksum(const uint8_t* data, size_t size) noexcept {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 16777619u;
    }
    return hash;
}

VpakWriter::VpakWriter(const std::string& path) {
    fd_ = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open VPAK for writing: " + path);
    }
    VpakHeader placeholder{};
    if (!write_all(fd_, &placeholder, sizeof(placeholder), 0)) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("Failed to write VPAK header placeholder");
    }
    cursor_ = sizeof(VpakHeader);
}

VpakWriter::~VpakWriter() {
    if (fd_ >= 0) {
        if (!finalized_) {
            finalize();
        }
        ::close(fd_);
        fd_ = -1;
    }
}

bool VpakWriter::add_tile(TileKey key,
                          const uint8_t* uncompressed_data,
                          size_t uncompressed_size,
                          CompressionCodec codec,
                          int compression_level) {
    if (fd_ < 0 || finalized_ || uncompressed_size > kTileSize) return false;

    std::vector<uint8_t> compressed;
    CompressionCodec actual_codec = codec;
    if (!Decompressor::supports(codec) ||
        !Decompressor::compress(codec, uncompressed_data, uncompressed_size, compressed, compression_level) ||
        compressed.size() >= uncompressed_size) {
        // Fallback to raw storage if compression doesn't shrink the tile.
        actual_codec = CompressionCodec::None;
        compressed.assign(uncompressed_data, uncompressed_data + uncompressed_size);
    }

    if (!write_all(fd_, compressed.data(), compressed.size(), cursor_)) {
        return false;
    }

    VpakTileEntry entry{};
    entry.asset_id = key.asset_id;
    entry.tile_index = key.tile_index;
    entry.data_offset = cursor_;
    entry.compressed_size = static_cast<uint32_t>(compressed.size());
    entry.uncompressed_size = static_cast<uint32_t>(uncompressed_size);
    entry.codec = static_cast<uint8_t>(actual_codec);
    entry.checksum = compute_checksum(uncompressed_data, uncompressed_size);

    entries_.push_back(entry);
    cursor_ += compressed.size();
    return true;
}

bool VpakWriter::finalize() {
    if (fd_ < 0 || finalized_) return false;

    const uint64_t index_offset = cursor_;
    if (!entries_.empty()) {
        const size_t index_bytes = entries_.size() * sizeof(VpakTileEntry);
        if (!write_all(fd_, entries_.data(), index_bytes, index_offset)) {
            return false;
        }
        cursor_ += index_bytes;
    }

    VpakHeader hdr{};
    hdr.tile_count = static_cast<uint32_t>(entries_.size());
    hdr.index_offset = index_offset;
    if (!write_all(fd_, &hdr, sizeof(hdr), 0)) {
        return false;
    }
    ::fsync(fd_);
    finalized_ = true;
    return true;
}

VpakArchive::~VpakArchive() {
    close();
}

bool VpakArchive::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    path_ = path;

    VpakHeader hdr{};
    if (!read_all(fd_, &hdr, sizeof(hdr), 0)) {
        close();
        return false;
    }
    if (std::memcmp(hdr.magic, "VPAK", 4) != 0 || hdr.version != 1) {
        close();
        return false;
    }

    std::vector<VpakTileEntry> entries(hdr.tile_count);
    if (hdr.tile_count > 0) {
        if (!read_all(fd_, entries.data(), entries.size() * sizeof(VpakTileEntry), hdr.index_offset)) {
            close();
            return false;
        }
    }

    index_.reserve(hdr.tile_count);
    keys_.reserve(hdr.tile_count);
    for (const auto& e : entries) {
        TileKey k{e.asset_id, e.tile_index};
        index_.emplace(k, e);
        keys_.push_back(k);
    }
    return true;
}

void VpakArchive::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    index_.clear();
    keys_.clear();
    path_.clear();
}

const VpakTileEntry* VpakArchive::find(TileKey key) const noexcept {
    auto it = index_.find(key);
    if (it == index_.end()) return nullptr;
    return &it->second;
}

} // namespace velocity

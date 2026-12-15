#include "velocity/archive_format.hpp"
#include "velocity/block_allocator.hpp"
#include "velocity/decompressor.hpp"
#include "velocity/streaming_engine.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

using namespace velocity;

namespace {

std::vector<uint8_t> make_tile_pattern(AssetId asset_id, TileIndex tile_idx) {
    std::vector<uint8_t> buf(kTileSize);
    // Semi-compressible structured pattern (resembles texture/geometry blocks).
    for (size_t i = 0; i < kTileSize; ++i) {
        buf[i] = static_cast<uint8_t>(((asset_id * 31) + (tile_idx * 17) + (i / 16)) & 0xFF);
    }
    return buf;
}

void test_block_allocator() {
    BlockAllocator alloc(3 * kTileSize, kTileSize);
    CHECK(alloc.total_blocks() == 3);

    auto a0 = alloc.allocate_and_pin({1, 0});
    auto a1 = alloc.allocate_and_pin({1, 1});
    auto a2 = alloc.allocate_and_pin({1, 2});
    CHECK(a0.block_id != kInvalidBlock);
    CHECK(a1.block_id != kInvalidBlock);
    CHECK(a2.block_id != kInvalidBlock);
    CHECK(alloc.pinned_blocks() == 3);

    // All pinned -> OOM.
    auto oom = alloc.allocate_and_pin({1, 3});
    CHECK(oom.block_id == kInvalidBlock);

    // Unpin a1 then a0 -> a1 is LRU and should be evicted first.
    alloc.unpin(a1.block_id);
    alloc.unpin(a0.block_id);
    CHECK(alloc.pinned_blocks() == 1);

    auto a3 = alloc.allocate_and_pin({1, 3});
    CHECK(a3.block_id == a1.block_id);
    CHECK(a3.evicted_key.has_value());
    CHECK(*a3.evicted_key == (TileKey{1, 1}));

    std::cout << "[PASS] test_block_allocator\n";
}

void test_decompressor() {
    auto original = make_tile_pattern(7, 42);
    std::vector<uint8_t> compressed;
    std::vector<uint8_t> restored(kTileSize);

    for (CompressionCodec codec : {CompressionCodec::None, CompressionCodec::Zstd, CompressionCodec::Deflate}) {
        if (!Decompressor::supports(codec)) continue;
        CHECK(Decompressor::compress(codec, original.data(), original.size(), compressed, 3));
        size_t out_size = 0;
        CHECK(Decompressor::decompress(codec, compressed.data(), compressed.size(),
                                        restored.data(), restored.size(), out_size));
        CHECK(out_size == original.size());
        CHECK(std::memcmp(original.data(), restored.data(), original.size()) == 0);
    }

    std::cout << "[PASS] test_decompressor\n";
}

void test_hdd_file_sweep_fairness() {
    char first_path[] = "/tmp/velocity-sweep-first-XXXXXX";
    char second_path[] = "/tmp/velocity-sweep-second-XXXXXX";
    const int first_fd = ::mkstemp(first_path), second_fd = ::mkstemp(second_path);
    CHECK(first_fd >= 0 && second_fd > first_fd);
    CHECK(::unlink(first_path) == 0 && ::unlink(second_path) == 0);
    const uint8_t first_byte = 0xa1, second_byte = 0xb2;
    CHECK(::pwrite(first_fd, &first_byte, 1, 0) == 1);
    CHECK(::pwrite(first_fd, &first_byte, 1, 4096) == 1);
    CHECK(::pwrite(second_fd, &second_byte, 1, 0) == 1);
    std::mutex mutex;
    std::condition_variable ready;
    std::vector<int> order;
    bool valid = true;
    AtomicStreamingStats stats;
    {
        HddElevatorScheduler scheduler({}, &stats);
        IoReadRequest prime;
        prime.fd = first_fd;
        prime.offset = 4096;
        prime.size = 1;
        prime.on_complete = [&](bool ok, std::vector<uint8_t>&& data) {
            { std::lock_guard<std::mutex> lock(mutex);
              valid &= ok && data == std::vector<uint8_t>{first_byte};
              valid &= stats.hdd_reads.load() == 1 && stats.hdd_coalesced_batches.load() == 1;
              valid &= stats.hdd_bytes_read.load() == 1 && stats.hdd_useful_bytes.load() == 1;
            }
            std::vector<IoReadRequest> reads;
            for (int fd : {first_fd, second_fd}) {
                IoReadRequest request;
                request.fd = fd;
                request.size = 1;
                request.on_complete = [&, fd](bool success, std::vector<uint8_t>&& bytes) {
                    std::lock_guard<std::mutex> lock(mutex);
                    valid &= success && bytes == std::vector<uint8_t>{fd == first_fd ? first_byte : second_byte};
                    order.push_back(fd);
                    ready.notify_all();
                };
                reads.push_back(std::move(request));
            }
            scheduler.submit_batch(std::move(reads));
        };
        scheduler.submit(std::move(prime));
        std::unique_lock<std::mutex> lock(mutex);
        CHECK(ready.wait_for(lock, std::chrono::seconds(3), [&] { return order.size() == 2; }));
        // Having exhausted this file, visit the next file before wrapping to
        // this file's beginning. Replenished low-fd reads must not starve it.
        CHECK(valid && order[0] == second_fd && order[1] == first_fd);
    }
    ::close(first_fd);
    ::close(second_fd);
    std::cout << "[PASS] test_hdd_file_sweep_fairness\n";
}

void test_full_tiered_streaming() {
    const std::string vpak_path = "/tmp/velocity_test_hdd.vpak";
    const std::string ssd_path = "/tmp/velocity_test_ssd.cache";

    // Build a 64-tile compressed VPAK archive (4 MB uncompressed).
    {
        VpakWriter writer(vpak_path);
        for (TileIndex t = 0; t < 64; ++t) {
            auto data = make_tile_pattern(100, t);
            CompressionCodec codec = (t % 2 == 0) ? CompressionCodec::Zstd : CompressionCodec::Deflate;
            CHECK(writer.add_tile({100, t}, data.data(), data.size(), codec, 3));
        }
        CHECK(writer.finalize());
    }

    // Configure small RAM (8 tiles = 512 KB), small VRAM (4 tiles = 256 KB),
    // and bounded SSD cache (32 tiles = 2 MB) to exercise every tier & eviction path!
    StreamingEngineConfig cfg;
    cfg.ram_pool_bytes = 8 * kTileSize;
    cfg.vram_pool_bytes = 4 * kTileSize;
    cfg.ssd_cache.cache_file_path = ssd_path;
    cfg.ssd_cache.max_capacity_bytes = 32 * kTileSize;
    cfg.ssd_cache.remove_on_close = true;
    cfg.hdd_scheduler.max_coalesce_gap_bytes = 256 * 1024;
    cfg.hdd_scheduler.max_batch_bytes = 2 * 1024 * 1024;
    cfg.worker_threads = 4;
    cfg.auto_vram_dma = false; // Test explicit frame-budgeted DMA pumping.

    {
        StreamingEngine engine(cfg);
        CHECK(engine.mount_archive(vpak_path));

        // 1. Cold batch load of tiles 0..7 from HDD -> RAM.
        std::vector<TileRequest> batch;
        for (TileIndex t = 0; t < 8; ++t) {
            batch.push_back({{100, t}, Priority::High, StorageTier::Ram});
        }
        auto futs = engine.submit_batch(batch);
        for (TileIndex t = 0; t < 8; ++t) {
            TileLease lease = futs[t].get();
            CHECK(lease.ok());
            CHECK(lease.served_from() == StorageTier::HddMain);
            auto expected = make_tile_pattern(100, t);
            CHECK(lease.size() == expected.size());
            CHECK(std::memcmp(lease.data(), expected.data(), expected.size()) == 0);
        }

        // Wait for async HDD -> SSD promotions to land.
        engine.flush_ssd_cache();
        auto s1 = engine.stats();
        CHECK(s1.hdd_reads == 8);
        CHECK(s1.ssd_promotions == 8);

        // 2. Request tile 0 again -> must be a Tier 1 RAM Hit!
        {
            auto lease = engine.submit({{100, 0}, Priority::Realtime, StorageTier::Ram}).get();
            CHECK(lease.ok());
            CHECK(lease.served_from() == StorageTier::Ram);
        }
        CHECK(engine.stats().ram_hits == 1);

        // 3. Evict tiles 0..7 from RAM by loading tiles 8..15 (RAM pool is 8 tiles).
        for (TileIndex t = 8; t < 16; ++t) {
            auto lease = engine.submit({{100, t}, Priority::Normal, StorageTier::Ram}).get();
            CHECK(lease.ok());
        }
        CHECK(engine.stats().ram_evictions >= 8);

        // 4. Re-request tiles 0..3 -> must be Tier 2 SSD Cache Hits (zero new HDD reads)!
        const uint64_t hdd_before = engine.stats().hdd_reads;
        for (TileIndex t = 0; t < 4; ++t) {
            auto lease = engine.submit({{100, t}, Priority::High, StorageTier::Ram}).get();
            CHECK(lease.ok());
            CHECK(lease.served_from() == StorageTier::SsdCache);
            auto expected = make_tile_pattern(100, t);
            CHECK(std::memcmp(lease.data(), expected.data(), expected.size()) == 0);
        }
        CHECK(engine.stats().hdd_reads == hdd_before);
        CHECK(engine.stats().ssd_hits == 4);

        // 5. Test frame-budgeted VRAM DMA upload (2 tiles per frame budget = 128 KB).
        auto vf0 = engine.submit({{100, 0}, Priority::Realtime, StorageTier::Vram});
        auto vf1 = engine.submit({{100, 1}, Priority::High, StorageTier::Vram});
        auto vf2 = engine.submit({{100, 2}, Priority::Normal, StorageTier::Vram});

        size_t pumped1 = engine.pump_vram_dma(2 * kTileSize);
        CHECK(pumped1 == 2 * kTileSize);
        CHECK(vf0.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);
        CHECK(vf1.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);
        CHECK(vf2.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready);

        size_t pumped2 = engine.pump_vram_dma(2 * kTileSize);
        CHECK(pumped2 == kTileSize);
        CHECK(vf2.get().ok());

        // Re-request tile 0 for VRAM -> must be a Tier 0 VRAM Hit!
        {
            auto vlease = engine.submit({{100, 0}, Priority::Realtime, StorageTier::Vram}).get();
            CHECK(vlease.ok());
            CHECK(vlease.tier() == StorageTier::Vram);
            CHECK(vlease.served_from() == StorageTier::Vram);
        }
        CHECK(engine.stats().vram_hits == 1);

        // 6. Test HDD coalescing with SSD disabled on a large batch.
        StreamingEngineConfig hdd_only_cfg;
        hdd_only_cfg.ram_pool_bytes = 64 * kTileSize;
        hdd_only_cfg.vram_pool_bytes = 8 * kTileSize;
        hdd_only_cfg.hdd_scheduler.max_coalesce_gap_bytes = 256 * 1024;
        hdd_only_cfg.hdd_scheduler.max_batch_bytes = 4 * 1024 * 1024;

        StreamingEngine hdd_engine(hdd_only_cfg);
        CHECK(hdd_engine.mount_archive(vpak_path));

        std::vector<TileRequest> scattered;
        // Request 32 tiles in reverse/scrambled order; C-SCAN should sort & coalesce them!
        for (int i = 31; i >= 0; --i) {
            scattered.push_back({{100, static_cast<TileIndex>(i * 2)}, Priority::Normal, StorageTier::Ram});
        }
        auto sfuts = hdd_engine.submit_batch(scattered);
        for (auto& f : sfuts) {
            CHECK(f.get().ok());
        }
        auto hs = hdd_engine.stats();
        CHECK(hs.hdd_reads == 32);
        CHECK(hs.hdd_coalesced_batches < hs.hdd_reads);
        std::cout << "[PASS] test_full_tiered_streaming (32 scattered HDD tiles coalesced into "
                  << hs.hdd_coalesced_batches << " sequential read batch(es))\n";
    }

    ::unlink(vpak_path.c_str());
}

} // namespace

int main() {
    test_block_allocator();
    test_decompressor();
    test_hdd_file_sweep_fairness();
    test_full_tiered_streaming();
    std::cout << "All velocity_stream tests passed!\n";
    return 0;
}

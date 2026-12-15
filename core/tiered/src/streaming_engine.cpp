#include "velocity/streaming_engine.hpp"
#include "velocity/decompressor.hpp"

#include <algorithm>
#include <cstring>

namespace velocity {

StreamingEngine::StreamingEngine(StreamingEngineConfig config)
    : config_(std::move(config)),
      ram_pool_(config_.ram_pool_bytes, kTileSize),
      vram_pool_(config_.vram_pool_bytes, kTileSize) {
    if (!config_.ssd_cache.cache_file_path.empty() && config_.ssd_cache.max_capacity_bytes >= kTileSize) {
        ssd_cache_ = std::make_unique<SsdTierCache>(config_.ssd_cache, &stats_);
    }

    hdd_scheduler_ = std::make_unique<HddElevatorScheduler>(config_.hdd_scheduler, &stats_);

    const size_t num_workers = std::max<size_t>(1, config_.worker_threads);
    workers_.reserve(num_workers);
    for (size_t i = 0; i < num_workers; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
    }
}

StreamingEngine::~StreamingEngine() {
    if (hdd_scheduler_) {
        hdd_scheduler_->stop();
    }

    {
        std::lock_guard<std::mutex> lock(worker_mu_);
        stop_workers_ = true;
    }
    worker_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }

    if (ssd_cache_) {
        ssd_cache_->close();
    }

    // Fail any unpumped DMA jobs cleanly.
    {
        std::lock_guard<std::mutex> lock(dma_mu_);
        while (!dma_queue_.empty()) {
            auto job = std::move(dma_queue_.front());
            dma_queue_.pop_front();
            ram_pool_.unpin(job.ram_block);
            job.promise.set_value(TileLease(RequestStatus::Cancelled));
        }
    }
}

bool StreamingEngine::mount_archive(const std::string& vpak_path) {
    auto arch = std::make_unique<VpakArchive>();
    if (!arch->open(vpak_path)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(archives_mu_);
    archives_.push_back(std::move(arch));
    return true;
}

std::optional<StreamingEngine::ArchiveLocation> StreamingEngine::locate_tile(TileKey key) const {
    std::lock_guard<std::mutex> lock(archives_mu_);
    for (const auto& arch : archives_) {
        if (const auto* entry = arch->find(key)) {
            return ArchiveLocation{arch->fd(), *entry};
        }
    }
    return std::nullopt;
}

void StreamingEngine::enqueue_worker(std::function<void()> task) {
    {
        std::lock_guard<std::mutex> lock(worker_mu_);
        if (stop_workers_) return;
        worker_tasks_.push_back(std::move(task));
    }
    worker_cv_.notify_one();
}

void StreamingEngine::worker_loop() {
    while (true) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(worker_mu_);
            worker_cv_.wait(lock, [this]() { return stop_workers_ || !worker_tasks_.empty(); });
            if (stop_workers_ && worker_tasks_.empty()) break;
            task = std::move(worker_tasks_.front());
            worker_tasks_.pop_front();
        }
        if (task) task();
    }
}

std::future<TileLease> StreamingEngine::submit(const TileRequest& req) {
    stats_.total_requests.fetch_add(1, std::memory_order_relaxed);

    std::promise<TileLease> promise;
    auto future = promise.get_future();

    bool queued_auto_dma = false;
    {
        std::lock_guard<std::mutex> lock(state_mu_);

        // 1. Check Tier 0 (VRAM) and Tier 1 (RAM) residency.
        if (auto rec = residency_.lookup(req.key)) {
            if (req.target_tier == StorageTier::Vram &&
                rec->vram_block != kInvalidBlock &&
                vram_pool_.pin(rec->vram_block)) {
                stats_.vram_hits.fetch_add(1, std::memory_order_relaxed);
                promise.set_value(TileLease(&vram_pool_, rec->vram_block, rec->data_size,
                                            StorageTier::Vram, StorageTier::Vram));
                return future;
            }

            if (rec->ram_block != kInvalidBlock && ram_pool_.pin(rec->ram_block)) {
                stats_.ram_hits.fetch_add(1, std::memory_order_relaxed);
                if (req.target_tier == StorageTier::Ram) {
                    promise.set_value(TileLease(&ram_pool_, rec->ram_block, rec->data_size,
                                                StorageTier::Ram, StorageTier::Ram));
                    return future;
                }

                // Target is VRAM: enqueue DMA upload.
                {
                    std::lock_guard<std::mutex> dlock(dma_mu_);
                    dma_queue_.push_back(DmaUploadJob{
                        req.key, rec->ram_block, rec->data_size,
                        StorageTier::Ram, req.priority, std::move(promise)});
                }
                if (!config_.auto_vram_dma) {
                    return future;
                }
                queued_auto_dma = true;
            }
        }
    }

    if (queued_auto_dma) {
        pump_vram_dma(std::numeric_limits<size_t>::max());
        return future;
    }

    // 2. Locate tile in mounted HDD archives before registering in-flight.
    auto loc = locate_tile(req.key);
    if (!loc.has_value()) {
        stats_.errors.fetch_add(1, std::memory_order_relaxed);
        promise.set_value(TileLease(RequestStatus::NotFound));
        return future;
    }

    // 3. Deduplicate concurrent requests for the same TileKey.
    bool should_dispatch = false;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        auto& entry = inflight_[req.key];
        if (!entry.waiters.empty() || entry.prefetch_only) {
            stats_.deduped_requests.fetch_add(1, std::memory_order_relaxed);
            entry.prefetch_only = false;
            entry.waiters.push_back(Waiter{std::move(promise), req.target_tier, req.priority});
        } else {
            entry.waiters.push_back(Waiter{std::move(promise), req.target_tier, req.priority});
            should_dispatch = true;
        }
    }

    if (should_dispatch) {
        enqueue_worker([this, key = req.key, prio = req.priority, loc = *loc]() {
            handle_cache_miss(key, prio, loc);
        });
    }

    return future;
}

std::vector<std::future<TileLease>> StreamingEngine::submit_batch(
    const std::vector<TileRequest>& reqs) {
    std::vector<std::future<TileLease>> futures;
    futures.reserve(reqs.size());

    std::vector<std::tuple<TileKey, Priority, ArchiveLocation>> hdd_misses;

    for (const auto& req : reqs) {
        stats_.total_requests.fetch_add(1, std::memory_order_relaxed);
        std::promise<TileLease> promise;
        futures.push_back(promise.get_future());

        bool resolved = false;
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            if (auto rec = residency_.lookup(req.key)) {
                if (req.target_tier == StorageTier::Vram &&
                    rec->vram_block != kInvalidBlock &&
                    vram_pool_.pin(rec->vram_block)) {
                    stats_.vram_hits.fetch_add(1, std::memory_order_relaxed);
                    promise.set_value(TileLease(&vram_pool_, rec->vram_block, rec->data_size,
                                                StorageTier::Vram, StorageTier::Vram));
                    resolved = true;
                } else if (rec->ram_block != kInvalidBlock && ram_pool_.pin(rec->ram_block)) {
                    stats_.ram_hits.fetch_add(1, std::memory_order_relaxed);
                    if (req.target_tier == StorageTier::Ram) {
                        promise.set_value(TileLease(&ram_pool_, rec->ram_block, rec->data_size,
                                                    StorageTier::Ram, StorageTier::Ram));
                    } else {
                        std::lock_guard<std::mutex> dlock(dma_mu_);
                        dma_queue_.push_back(DmaUploadJob{
                            req.key, rec->ram_block, rec->data_size,
                            StorageTier::Ram, req.priority, std::move(promise)});
                    }
                    resolved = true;
                }
            }
        }
        if (resolved) continue;

        auto loc = locate_tile(req.key);
        if (!loc.has_value()) {
            stats_.errors.fetch_add(1, std::memory_order_relaxed);
            promise.set_value(TileLease(RequestStatus::NotFound));
            continue;
        }

        bool should_dispatch = false;
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            auto& entry = inflight_[req.key];
            if (!entry.waiters.empty() || entry.prefetch_only) {
                stats_.deduped_requests.fetch_add(1, std::memory_order_relaxed);
                entry.prefetch_only = false;
                entry.waiters.push_back(Waiter{std::move(promise), req.target_tier, req.priority});
            } else {
                entry.waiters.push_back(Waiter{std::move(promise), req.target_tier, req.priority});
                should_dispatch = true;
            }
        }

        if (should_dispatch) {
            hdd_misses.emplace_back(req.key, req.priority, *loc);
        }
    }

    if (config_.auto_vram_dma) {
        pump_vram_dma(reqs.size() * kTileSize);
    }

    // Check SSD cache in parallel or dispatch directly to HDD elevator in a single batch
    // for maximum C-SCAN coalescing!
    std::vector<IoReadRequest> hdd_batch;
    hdd_batch.reserve(hdd_misses.size());

    for (auto& [key, prio, loc] : hdd_misses) {
        // Fast synchronous check if SSD cache is enabled; otherwise batch straight to HDD.
        if (ssd_cache_ && ssd_cache_->is_enabled()) {
            enqueue_worker([this, key, prio, loc]() { handle_cache_miss(key, prio, loc); });
        } else {
            IoReadRequest io_req;
            io_req.fd = loc.fd;
            io_req.offset = loc.entry.data_offset;
            io_req.size = loc.entry.compressed_size;
            io_req.priority = prio;
            io_req.on_complete = [this, key, entry = loc.entry](bool ok, std::vector<uint8_t>&& raw) {
                enqueue_worker([this, key, entry, ok, raw = std::move(raw)]() mutable {
                    if (!ok) {
                        finish_ram_load(key, RequestStatus::IoError, kInvalidBlock, 0, StorageTier::HddMain);
                        return;
                    }

                    BlockAllocator::AllocationResult alloc;
                    {
                        std::lock_guard<std::mutex> lock(state_mu_);
                        alloc = ram_pool_.allocate_and_pin(key);
                        if (alloc.evicted_key.has_value()) {
                            residency_.clear_ram_block(*alloc.evicted_key);
                            stats_.ram_evictions.fetch_add(1, std::memory_order_relaxed);
                        }
                    }

                    if (alloc.block_id == kInvalidBlock) {
                        finish_ram_load(key, RequestStatus::OutOfMemory, kInvalidBlock, 0, StorageTier::HddMain);
                        return;
                    }

                    size_t out_size = 0;
                    const auto codec = static_cast<CompressionCodec>(entry.codec);
                    const bool dec_ok = Decompressor::decompress(
                        codec, raw.data(), raw.size(), ram_pool_.data(alloc.block_id), kTileSize, out_size);

                    if (!dec_ok || out_size != entry.uncompressed_size) {
                        ram_pool_.free_block(alloc.block_id);
                        finish_ram_load(key, RequestStatus::DecompressError, kInvalidBlock, 0, StorageTier::HddMain);
                        return;
                    }

                    if (config_.verify_checksums &&
                        compute_checksum(ram_pool_.data(alloc.block_id), out_size) != entry.checksum) {
                        ram_pool_.free_block(alloc.block_id);
                        finish_ram_load(key, RequestStatus::DecompressError, kInvalidBlock, 0, StorageTier::HddMain);
                        return;
                    }

                    stats_.decompressed_tiles.fetch_add(1, std::memory_order_relaxed);
                    stats_.decompressed_bytes.fetch_add(out_size, std::memory_order_relaxed);

                    finish_ram_load(key, RequestStatus::Ok, alloc.block_id,
                                    static_cast<uint32_t>(out_size), StorageTier::HddMain);
                });
            };
            hdd_batch.push_back(std::move(io_req));
        }
    }

    if (!hdd_batch.empty()) {
        hdd_scheduler_->submit_batch(std::move(hdd_batch));
    }

    return futures;
}

void StreamingEngine::prefetch_spatial(AssetId asset_id, TileIndex start_tile, uint32_t count) {
    std::vector<IoReadRequest> hdd_batch;

    for (uint32_t i = 0; i < count; ++i) {
        TileKey key{asset_id, start_tile + i};
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            if (auto rec = residency_.lookup(key)) {
                if (rec->ram_block != kInvalidBlock || rec->vram_block != kInvalidBlock) {
                    continue; // Already resident
                }
            }
            if (inflight_.find(key) != inflight_.end()) {
                continue; // Already in flight
            }
        }

        auto loc = locate_tile(key);
        if (!loc.has_value()) continue;

        {
            std::lock_guard<std::mutex> lock(state_mu_);
            auto& entry = inflight_[key];
            if (!entry.waiters.empty() || entry.prefetch_only) continue;
            entry.prefetch_only = true;
        }

        stats_.prefetch_requests.fetch_add(1, std::memory_order_relaxed);
        enqueue_worker([this, key, loc = *loc]() {
            handle_cache_miss(key, Priority::Low, loc);
        });
    }
}

void StreamingEngine::handle_cache_miss(TileKey key, Priority priority, ArchiveLocation loc) {
    // Tier 2: Try bounded NVMe/SSD warm cache first.
    if (ssd_cache_ && ssd_cache_->is_enabled()) {
        BlockAllocator::AllocationResult alloc;
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            alloc = ram_pool_.allocate_and_pin(key);
            if (alloc.evicted_key.has_value()) {
                residency_.clear_ram_block(*alloc.evicted_key);
                stats_.ram_evictions.fetch_add(1, std::memory_order_relaxed);
            }
        }

        if (alloc.block_id == kInvalidBlock) {
            finish_ram_load(key, RequestStatus::OutOfMemory, kInvalidBlock, 0, StorageTier::SsdCache);
            return;
        }

        size_t ssd_bytes = 0;
        if (ssd_cache_->try_read(key, ram_pool_.data(alloc.block_id), kTileSize, ssd_bytes)) {
            finish_ram_load(key, RequestStatus::Ok, alloc.block_id,
                            static_cast<uint32_t>(ssd_bytes), StorageTier::SsdCache);
            return;
        }

        // SSD miss: release the temporary RAM block while waiting on HDD I/O.
        ram_pool_.free_block(alloc.block_id);
    }

    // Tier 3: Submit to HDD C-SCAN elevator + coalescing scheduler.
    IoReadRequest io_req;
    io_req.fd = loc.fd;
    io_req.offset = loc.entry.data_offset;
    io_req.size = loc.entry.compressed_size;
    io_req.priority = priority;
    io_req.on_complete = [this, key, entry = loc.entry](bool ok, std::vector<uint8_t>&& raw) {
        enqueue_worker([this, key, entry, ok, raw = std::move(raw)]() mutable {
            if (!ok) {
                finish_ram_load(key, RequestStatus::IoError, kInvalidBlock, 0, StorageTier::HddMain);
                return;
            }

            BlockAllocator::AllocationResult alloc;
            {
                std::lock_guard<std::mutex> lock(state_mu_);
                alloc = ram_pool_.allocate_and_pin(key);
                if (alloc.evicted_key.has_value()) {
                    residency_.clear_ram_block(*alloc.evicted_key);
                    stats_.ram_evictions.fetch_add(1, std::memory_order_relaxed);
                }
            }

            if (alloc.block_id == kInvalidBlock) {
                finish_ram_load(key, RequestStatus::OutOfMemory, kInvalidBlock, 0, StorageTier::HddMain);
                return;
            }

            size_t out_size = 0;
            const auto codec = static_cast<CompressionCodec>(entry.codec);
            const bool dec_ok = Decompressor::decompress(
                codec, raw.data(), raw.size(), ram_pool_.data(alloc.block_id), kTileSize, out_size);

            if (!dec_ok || out_size != entry.uncompressed_size) {
                ram_pool_.free_block(alloc.block_id);
                finish_ram_load(key, RequestStatus::DecompressError, kInvalidBlock, 0, StorageTier::HddMain);
                return;
            }

            if (config_.verify_checksums &&
                compute_checksum(ram_pool_.data(alloc.block_id), out_size) != entry.checksum) {
                ram_pool_.free_block(alloc.block_id);
                finish_ram_load(key, RequestStatus::DecompressError, kInvalidBlock, 0, StorageTier::HddMain);
                return;
            }

            stats_.decompressed_tiles.fetch_add(1, std::memory_order_relaxed);
            stats_.decompressed_bytes.fetch_add(out_size, std::memory_order_relaxed);

            // Asynchronously promote decompressed tile to Tier 2 SSD warm cache.
            if (config_.promote_hdd_to_ssd && ssd_cache_ && ssd_cache_->is_enabled()) {
                ssd_cache_->promote_async(key, ram_pool_.data(alloc.block_id), out_size);
            }

            finish_ram_load(key, RequestStatus::Ok, alloc.block_id,
                            static_cast<uint32_t>(out_size), StorageTier::HddMain);
        });
    };

    hdd_scheduler_->submit(std::move(io_req));
}

void StreamingEngine::finish_ram_load(TileKey key,
                                      RequestStatus status,
                                      BlockId ram_block,
                                      uint32_t data_size,
                                      StorageTier served_from) {
    std::vector<Waiter> waiters;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (status == RequestStatus::Ok && ram_block != kInvalidBlock) {
            residency_.set_ram_block(key, ram_block, data_size);
        }
        auto it = inflight_.find(key);
        if (it != inflight_.end()) {
            waiters = std::move(it->second.waiters);
            inflight_.erase(it);
        }
    }

    if (status != RequestStatus::Ok) {
        stats_.errors.fetch_add(1, std::memory_order_relaxed);
        for (auto& w : waiters) {
            w.promise.set_value(TileLease(status));
        }
        return;
    }

    // Note: `ram_block` currently has pin_count == 1 from allocate_and_pin().
    // For each waiter we pin once more, then unpin the loader's initial pin at the end.
    bool queued_dma = false;
    for (auto& w : waiters) {
        if (w.target_tier == StorageTier::Ram) {
            ram_pool_.pin(ram_block);
            w.promise.set_value(TileLease(&ram_pool_, ram_block, data_size,
                                          StorageTier::Ram, served_from));
        } else {
            ram_pool_.pin(ram_block);
            {
                std::lock_guard<std::mutex> dlock(dma_mu_);
                dma_queue_.push_back(DmaUploadJob{
                    key, ram_block, data_size, served_from, w.priority, std::move(w.promise)});
            }
            queued_dma = true;
        }
    }

    // Release the loader's own pin so unreferenced/prefetched tiles sit cleanly in LRU.
    ram_pool_.unpin(ram_block);

    if (queued_dma && config_.auto_vram_dma) {
        pump_vram_dma(waiters.size() * kTileSize);
    }
}

TileLease StreamingEngine::upload_ram_to_vram(TileKey key,
                                              BlockId ram_block,
                                              uint32_t data_size,
                                              StorageTier served_from) {
    BlockAllocator::AllocationResult alloc;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        // Check if another DMA already uploaded this tile to VRAM.
        if (auto rec = residency_.lookup(key)) {
            if (rec->vram_block != kInvalidBlock && vram_pool_.pin(rec->vram_block)) {
                return TileLease(&vram_pool_, rec->vram_block, rec->data_size,
                                 StorageTier::Vram, served_from);
            }
        }

        alloc = vram_pool_.allocate_and_pin(key);
        if (alloc.evicted_key.has_value()) {
            residency_.clear_vram_block(*alloc.evicted_key);
            stats_.vram_evictions.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (alloc.block_id == kInvalidBlock) {
        return TileLease(RequestStatus::OutOfMemory);
    }

    // Simulate PCIe DMA transfer from pinned host RAM block to VRAM block.
    std::memcpy(vram_pool_.data(alloc.block_id), ram_pool_.data(ram_block), data_size);

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        residency_.set_vram_block(key, alloc.block_id, data_size);
    }

    stats_.vram_dma_uploads.fetch_add(1, std::memory_order_relaxed);
    stats_.vram_dma_bytes.fetch_add(data_size, std::memory_order_relaxed);

    return TileLease(&vram_pool_, alloc.block_id, data_size, StorageTier::Vram, served_from);
}

size_t StreamingEngine::pump_vram_dma(size_t max_bytes) {
    size_t uploaded = 0;

    while (uploaded < max_bytes) {
        DmaUploadJob job;
        {
            std::lock_guard<std::mutex> lock(dma_mu_);
            if (dma_queue_.empty()) break;

            // Pick highest-priority DMA job (Realtime first).
            auto best_it = dma_queue_.begin();
            for (auto it = dma_queue_.begin(); it != dma_queue_.end(); ++it) {
                if (static_cast<uint8_t>(it->priority) < static_cast<uint8_t>(best_it->priority)) {
                    best_it = it;
                    if (best_it->priority == Priority::Realtime) break;
                }
            }

            if (uploaded > 0 && uploaded + best_it->data_size > max_bytes) {
                break;
            }

            job = std::move(*best_it);
            dma_queue_.erase(best_it);
        }

        TileLease lease = upload_ram_to_vram(job.key, job.ram_block, job.data_size, job.served_from);
        ram_pool_.unpin(job.ram_block);
        uploaded += job.data_size;
        job.promise.set_value(std::move(lease));
    }

    return uploaded;
}

void StreamingEngine::flush_ssd_cache() {
    if (ssd_cache_) {
        ssd_cache_->flush_promotions();
    }
}

} // namespace velocity

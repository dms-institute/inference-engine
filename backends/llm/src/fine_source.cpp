#include "fine_source.hpp"

#include "velocity/archive_format.hpp"
#include "velocity/streaming_engine.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace dmsi::llm {
namespace {

using clk = std::chrono::steady_clock;
uint64_t ns_since(clk::time_point t) { return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t).count()); }

const velocity::VpakTileEntry& entry(const velocity::VpakArchive& a, uint32_t asset, int tile) {
    auto* e = a.find({asset, velocity::TileIndex(tile)});
    if (!e) throw std::runtime_error("fine tile missing from archive");
    if (e->codec != uint8_t(velocity::CompressionCodec::None)) throw std::runtime_error("fine tiles must be stored raw");
    return *e;
}

// ---------------------------------------------------------------- resident (mmap)
class ResidentFine final : public FineSource {
public:
    ResidentFine(const std::string& path, const std::vector<FineMatrixInfo>& layout) {
        velocity::VpakArchive a;
        if (!a.open(path)) throw std::runtime_error("cannot open " + path);
        int fd = ::open(path.c_str(), O_RDONLY);
        struct stat st {};
        ::fstat(fd, &st);
        size_ = size_t(st.st_size);
        map_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (map_ == MAP_FAILED) throw std::runtime_error("mmap failed");
        for (auto& m : layout) {
            auto& t = tables_[key(m.layer, m.mat)];
            for (int i = 0; i < m.n_tiles; ++i) t.push_back((const uint8_t*)map_ + entry(a, m.asset, i).data_offset);
        }
    }
    ~ResidentFine() override { ::munmap(map_, size_); }
    void begin_pass() override { ++stats.passes; }
    const uint8_t* const* tiles(int l, int m) override { return tables_[key(l, m)].data(); }
    void end_layer(int) override {}
    void end_pass() override {}
    const char* name() const override { return "resident"; }

private:
    static int key(int l, int m) { return l * 8 + m; }
    void* map_ = nullptr;
    size_t size_ = 0;
    std::map<int, std::vector<const uint8_t*>> tables_;
};

// ---------------------------------------------------------------- direct NVMe stream
class DirectStream final : public FineSource {
public:
    DirectStream(const std::string& path, const std::vector<FineMatrixInfo>& layout, int n_layers, int depth,
                 double limit_mbps)
        : n_layers_(n_layers), slots_(std::max(2, depth + 1)), limit_mbps_(limit_mbps) {
        velocity::VpakArchive a;
        if (!a.open(path)) throw std::runtime_error("cannot open " + path);
        regions_.resize(n_layers);
        for (auto& r : regions_) r.start = UINT64_MAX, r.rel.resize(8);
        for (auto& m : layout) {
            auto& r = regions_[m.layer];
            for (int i = 0; i < m.n_tiles; ++i) {
                auto& e = entry(a, m.asset, i);
                r.start = std::min(r.start, e.data_offset);
                r.end = std::max(r.end, e.data_offset + e.compressed_size);
            }
        }
        size_t max_len = 0;
        for (auto& m : layout) {
            auto& r = regions_[m.layer];
            r.astart = r.start & ~uint64_t(4095);
            for (int i = 0; i < m.n_tiles; ++i) r.rel[m.mat].push_back(entry(a, m.asset, i).data_offset - r.astart);
        }
        for (auto& r : regions_) max_len = std::max(max_len, size_t((r.end - r.astart + 4095) & ~uint64_t(4095)));
        buf_len_ = max_len;
        bufs_.resize(slots_);
        for (auto& b : bufs_) {
            b.data = (uint8_t*)std::aligned_alloc(4096, max_len);
            if (!b.data) throw std::bad_alloc();
        }
        fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_ < 0) fd_ = ::open(path.c_str(), O_RDONLY);  // e.g. tmpfs: no O_DIRECT
        tables_.assign(8, {});
        reader_ = std::thread([this] { run(); });
    }
    ~DirectStream() override {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        reader_.join();
        for (auto& b : bufs_) std::free(b.data);
        if (fd_ >= 0) ::close(fd_);
    }
    void begin_pass() override {
        std::lock_guard<std::mutex> lk(m_);
        ++stats.passes;
        ++pass_;
        next_read_ = 0;
        for (auto& b : bufs_) b.layer = -1, b.ready = false;
        cv_.notify_all();
    }
    const uint8_t* const* tiles(int l, int mat) override {
        Slot& s = bufs_[l % slots_];
        if (cur_layer_ != l) {
            auto t0 = clk::now();
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return s.layer == l && s.ready; });
            stats.wait_ns += ns_since(t0);
            cur_layer_ = l;
        }
        auto& tab = tables_[mat];
        auto& rel = regions_[l].rel[mat];
        tab.resize(rel.size());
        for (size_t i = 0; i < rel.size(); ++i) tab[i] = s.data + rel[i];
        return tab.data();
    }
    void end_layer(int l) override {
        std::lock_guard<std::mutex> lk(m_);
        bufs_[l % slots_].layer = -1;
        bufs_[l % slots_].ready = false;
        cur_layer_ = -1;
        cv_.notify_all();
    }
    void end_pass() override {}
    const char* name() const override { return "direct-stream"; }

private:
    struct Region {
        uint64_t start = 0, end = 0, astart = 0;
        std::vector<std::vector<uint64_t>> rel;
    };
    struct Slot {
        uint8_t* data = nullptr;
        int layer = -1;
        bool ready = false;
    };
    void run() {
        uint64_t my_pass = 0;
        for (;;) {
            int l;
            Slot* s;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] {
                    if (stop_) return true;
                    if (pass_ != my_pass) my_pass = pass_;
                    return next_read_ < n_layers_ && bufs_[next_read_ % slots_].layer == -1;
                });
                if (stop_) return;
                l = next_read_++;
                s = &bufs_[l % slots_];
                s->layer = l;
                s->ready = false;
            }
            auto& r = regions_[l];
            size_t len = size_t((r.end - r.astart + 4095) & ~uint64_t(4095)), done = 0;
            while (done < len) {
                ssize_t n = ::pread(fd_, s->data + done, len - done, off_t(r.astart + done));
                if (n <= 0) break;
                done += size_t(n);
            }
            if (limit_mbps_ > 0) {  // bandwidth cap: a byte budget that refills at limit_mbps
                auto now = clk::now();
                if (next_free_ < now) next_free_ = now;
                next_free_ += std::chrono::nanoseconds(uint64_t(double(r.end - r.start) / (limit_mbps_ * 1e6) * 1e9));
                std::this_thread::sleep_until(next_free_);
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                stats.bytes_read += r.end - r.start;
                s->ready = true;
            }
            cv_.notify_all();
        }
    }
    int n_layers_, slots_;
    double limit_mbps_ = 0;
    clk::time_point next_free_{};
    std::vector<Region> regions_;
    std::vector<Slot> bufs_;
    size_t buf_len_ = 0;
    int fd_ = -1;
    std::vector<std::vector<const uint8_t*>> tables_;
    int cur_layer_ = -1;
    std::mutex m_;
    std::condition_variable cv_;
    std::thread reader_;
    bool stop_ = false;
    uint64_t pass_ = 0;
    int next_read_ = INT32_MAX;
};

// ---------------------------------------------------------------- four-tier stream
class TieredStream final : public FineSource {
public:
    TieredStream(const std::string& path, const std::vector<FineMatrixInfo>& layout, int n_layers, size_t ram,
                 const std::string& ssd_path, size_t ssd_budget)
        : n_layers_(n_layers) {
        keys_.resize(n_layers);
        counts_.resize(n_layers, std::vector<int>(8, 0));
        for (auto& m : layout) {
            counts_[m.layer][m.mat] = m.n_tiles;
            for (int i = 0; i < m.n_tiles; ++i) keys_[m.layer].push_back({m.asset, velocity::TileIndex(i)});
        }
        size_t max_tiles = 0;
        for (auto& k : keys_) max_tiles = std::max(max_tiles, k.size());
        depth_ = 2;
        size_t need = (depth_ + 1) * max_tiles * velocity::kTileSize;
        if (ram < need) ram = need;  // the RAM tier must hold the in-flight layers
        velocity::StreamingEngineConfig cfg;
        cfg.ram_pool_bytes = ram;
        cfg.vram_pool_bytes = velocity::kTileSize * 4;
        cfg.ssd_cache.cache_file_path = ssd_path;
        cfg.ssd_cache.max_capacity_bytes = std::max(ssd_budget, velocity::kTileSize * 4);
        cfg.ssd_cache.remove_on_close = true;
        cfg.promote_hdd_to_ssd = !ssd_path.empty() && ssd_budget > 0;
        cfg.verify_checksums = false;
        cfg.worker_threads = 4;
        engine_ = std::make_unique<velocity::StreamingEngine>(cfg);
        if (!engine_->mount_archive(path)) throw std::runtime_error("cannot mount " + path);
        futs_.resize(n_layers);
        leases_.resize(n_layers);
        tables_.assign(8, {});
    }
    void begin_pass() override {
        ++stats.passes;
        for (int l = 0; l < std::min(depth_, n_layers_); ++l) submit(l);
    }
    const uint8_t* const* tiles(int l, int mat) override {
        if (leases_[l].empty()) {
            auto t0 = clk::now();
            for (auto& f : futs_[l]) {
                leases_[l].push_back(f.get());
                if (!leases_[l].back().ok()) throw std::runtime_error("tier stream: tile load failed");
                stats.bytes_read += leases_[l].back().size();
            }
            futs_[l].clear();
            stats.wait_ns += ns_since(t0);
        }
        int off = 0;
        for (int m = 0; m < mat; ++m) off += counts_[l][m];
        auto& tab = tables_[mat];
        tab.resize(size_t(counts_[l][mat]));
        for (int i = 0; i < counts_[l][mat]; ++i) tab[i] = leases_[l][size_t(off + i)].data();
        return tab.data();
    }
    void end_layer(int l) override {
        leases_[l].clear();  // unpins: the RAM tier may evict them
        if (l + depth_ < n_layers_) submit(l + depth_);
    }
    void end_pass() override {}
    const char* name() const override { return "tiered-stream"; }
    velocity::StreamingStats engine_stats() const { return engine_->stats(); }

private:
    void submit(int l) {
        std::vector<velocity::TileRequest> reqs;
        for (auto& k : keys_[l]) reqs.push_back({k, velocity::Priority::High, velocity::StorageTier::Ram});
        futs_[l] = engine_->submit_batch(reqs);
    }
    int n_layers_, depth_ = 2;
    std::unique_ptr<velocity::StreamingEngine> engine_;
    std::vector<std::vector<velocity::TileKey>> keys_;
    std::vector<std::vector<int>> counts_;
    std::vector<std::vector<std::future<velocity::TileLease>>> futs_;
    std::vector<std::vector<velocity::TileLease>> leases_;
    std::vector<std::vector<const uint8_t*>> tables_;
};

}  // namespace

std::unique_ptr<FineSource> make_resident_fine(const std::string& vpak, const std::vector<FineMatrixInfo>& layout) {
    return std::make_unique<ResidentFine>(vpak, layout);
}
std::unique_ptr<FineSource> make_direct_stream(const std::string& vpak, const std::vector<FineMatrixInfo>& layout,
                                               int n_layers, int depth, double limit_mbps) {
    return std::make_unique<DirectStream>(vpak, layout, n_layers, depth, limit_mbps);
}
std::unique_ptr<FineSource> make_tiered_stream(const std::string& vpak, const std::vector<FineMatrixInfo>& layout,
                                               int n_layers, size_t ram, const std::string& ssd, size_t ssd_budget) {
    return std::make_unique<TieredStream>(vpak, layout, n_layers, ram, ssd, ssd_budget);
}

}  // namespace dmsi::llm

#pragma once
// Where the fine (residual) bits come from during a full-precision pass.
//
//   ResidentFine : all fine tiles memory-mapped in RAM (normal 4-bit inference, no streaming)
//   DirectStream : read layer by layer from NVMe with O_DIRECT, prefetching ahead of compute
//   TieredStream : through the four-tier core (HDD -> SSD cache -> RAM), velocity::StreamingEngine
//
// All three hand the kernels the same pointer tables, so results are bit-identical.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dmsi::llm {

struct FineMatrixInfo {
    int layer = 0, mat = 0;
    uint32_t asset = 0;
    int n_tiles = 0;
};

struct FineStats {
    uint64_t bytes_read = 0;    // bytes pulled from storage (0 for resident)
    uint64_t wait_ns = 0;       // compute stalled waiting for data
    uint64_t passes = 0;
};

class FineSource {
public:
    virtual ~FineSource() = default;
    virtual void begin_pass() = 0;
    // Pointer table for (layer, mat): tiles[g * row_blocks + rb]. Blocks until data is ready.
    virtual const uint8_t* const* tiles(int layer, int mat) = 0;
    virtual void end_layer(int layer) = 0;
    virtual void end_pass() = 0;
    virtual const char* name() const = 0;
    FineStats stats;
};

std::unique_ptr<FineSource> make_resident_fine(const std::string& vpak, const std::vector<FineMatrixInfo>& layout);
std::unique_ptr<FineSource> make_direct_stream(const std::string& vpak, const std::vector<FineMatrixInfo>& layout,
                                               int n_layers, int depth = 2, double limit_mbps = 0);
// limit_mbps > 0 caps the read bandwidth (to emulate slower storage, e.g. SATA SSD ~500, HDD ~150)
std::unique_ptr<FineSource> make_tiered_stream(const std::string& vpak, const std::vector<FineMatrixInfo>& layout,
                                               int n_layers, size_t ram_budget, const std::string& ssd_cache_path,
                                               size_t ssd_budget);

}  // namespace dmsi::llm

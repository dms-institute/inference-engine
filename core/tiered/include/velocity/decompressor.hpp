#pragma once

#include "velocity/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace velocity {

class Decompressor {
public:
    static bool supports(CompressionCodec codec) noexcept;

    // Compresses `src` into `dst`. Returns true on success.
    static bool compress(CompressionCodec codec,
                         const uint8_t* src,
                         size_t src_size,
                         std::vector<uint8_t>& dst,
                         int level = 3);

    // Decompresses `src` into caller-provided `dst` buffer of capacity `dst_capacity`.
    // Writes actual output size into `out_size`. Returns true on success.
    static bool decompress(CompressionCodec codec,
                           const uint8_t* src,
                           size_t src_size,
                           uint8_t* dst,
                           size_t dst_capacity,
                           size_t& out_size);
};

} // namespace velocity

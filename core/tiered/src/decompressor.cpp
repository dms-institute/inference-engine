#include "velocity/decompressor.hpp"

#include <cstring>

#if defined(VELOCITY_HAS_ZSTD)
#include <zstd.h>
#endif

#if defined(VELOCITY_HAS_LIBDEFLATE)
#include <libdeflate.h>
#elif defined(VELOCITY_HAS_ZLIB)
#include <zlib.h>
#endif

namespace velocity {

namespace {

#if defined(VELOCITY_HAS_ZSTD)
struct ZstdThreadCtx {
    ZSTD_DCtx* dctx = nullptr;
    ZSTD_CCtx* cctx = nullptr;
    ZstdThreadCtx() {
        dctx = ZSTD_createDCtx();
        cctx = ZSTD_createCCtx();
    }
    ~ZstdThreadCtx() {
        if (dctx) ZSTD_freeDCtx(dctx);
        if (cctx) ZSTD_freeCCtx(cctx);
    }
};
#endif

#if defined(VELOCITY_HAS_LIBDEFLATE)
struct DeflateThreadCtx {
    libdeflate_decompressor* dec = nullptr;
    DeflateThreadCtx() { dec = libdeflate_alloc_decompressor(); }
    ~DeflateThreadCtx() {
        if (dec) libdeflate_free_decompressor(dec);
    }
};
#endif

} // namespace

bool Decompressor::supports(CompressionCodec codec) noexcept {
    switch (codec) {
        case CompressionCodec::None:
            return true;
        case CompressionCodec::Zstd:
#if defined(VELOCITY_HAS_ZSTD)
            return true;
#else
            return false;
#endif
        case CompressionCodec::Deflate:
#if defined(VELOCITY_HAS_LIBDEFLATE) || defined(VELOCITY_HAS_ZLIB)
            return true;
#else
            return false;
#endif
    }
    return false;
}

bool Decompressor::compress(CompressionCodec codec,
                            const uint8_t* src,
                            size_t src_size,
                            std::vector<uint8_t>& dst,
                            int level) {
    switch (codec) {
        case CompressionCodec::None:
            dst.assign(src, src + src_size);
            return true;

        case CompressionCodec::Zstd: {
#if defined(VELOCITY_HAS_ZSTD)
            thread_local ZstdThreadCtx ctx;
            const size_t bound = ZSTD_compressBound(src_size);
            dst.resize(bound);
            const size_t res = ZSTD_compressCCtx(ctx.cctx, dst.data(), bound, src, src_size, level);
            if (ZSTD_isError(res)) return false;
            dst.resize(res);
            return true;
#else
            (void)level;
            return false;
#endif
        }

        case CompressionCodec::Deflate: {
#if defined(VELOCITY_HAS_LIBDEFLATE)
            libdeflate_compressor* comp = libdeflate_alloc_compressor(level > 0 ? level : 6);
            if (!comp) return false;
            const size_t bound = libdeflate_zlib_compress_bound(comp, src_size);
            dst.resize(bound);
            const size_t res = libdeflate_zlib_compress(comp, src, src_size, dst.data(), bound);
            libdeflate_free_compressor(comp);
            if (res == 0) return false;
            dst.resize(res);
            return true;
#elif defined(VELOCITY_HAS_ZLIB)
            uLongf bound = compressBound(static_cast<uLong>(src_size));
            dst.resize(bound);
            if (compress2(dst.data(), &bound, src, static_cast<uLong>(src_size), level) != Z_OK) {
                return false;
            }
            dst.resize(bound);
            return true;
#else
            (void)level;
            return false;
#endif
        }
    }
    return false;
}

bool Decompressor::decompress(CompressionCodec codec,
                              const uint8_t* src,
                              size_t src_size,
                              uint8_t* dst,
                              size_t dst_capacity,
                              size_t& out_size) {
    switch (codec) {
        case CompressionCodec::None:
            if (src_size > dst_capacity) return false;
            std::memcpy(dst, src, src_size);
            out_size = src_size;
            return true;

        case CompressionCodec::Zstd: {
#if defined(VELOCITY_HAS_ZSTD)
            thread_local ZstdThreadCtx ctx;
            const size_t res = ZSTD_decompressDCtx(ctx.dctx, dst, dst_capacity, src, src_size);
            if (ZSTD_isError(res)) return false;
            out_size = res;
            return true;
#else
            return false;
#endif
        }

        case CompressionCodec::Deflate: {
#if defined(VELOCITY_HAS_LIBDEFLATE)
            thread_local DeflateThreadCtx ctx;
            size_t actual = 0;
            const auto res = libdeflate_zlib_decompress(
                ctx.dec, src, src_size, dst, dst_capacity, &actual);
            if (res != LIBDEFLATE_SUCCESS) return false;
            out_size = actual;
            return true;
#elif defined(VELOCITY_HAS_ZLIB)
            uLongf actual = static_cast<uLongf>(dst_capacity);
            if (uncompress(dst, &actual, src, static_cast<uLong>(src_size)) != Z_OK) {
                return false;
            }
            out_size = static_cast<size_t>(actual);
            return true;
#else
            return false;
#endif
        }
    }
    return false;
}

} // namespace velocity

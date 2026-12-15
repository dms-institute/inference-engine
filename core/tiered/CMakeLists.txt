cmake_minimum_required(VERSION 3.20)
project(dmsi_tiered CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZSTD REQUIRED IMPORTED_TARGET libzstd)
pkg_check_modules(DEFLATE REQUIRED IMPORTED_TARGET libdeflate)
pkg_check_modules(ZLIB REQUIRED IMPORTED_TARGET zlib)

# Four-tier memory hierarchy (from DMSI's Velocity streaming engine):
#   HDD (cold store) -> NVMe/SSD (bounded warm cache) -> pinned RAM -> VRAM
add_library(dmsi_tiered STATIC
    src/block_allocator.cpp
    src/decompressor.cpp
    src/archive_format.cpp
    src/io_scheduler.cpp
    src/tier_cache.cpp
    src/residency_table.cpp
    src/streaming_engine.cpp
)
target_include_directories(dmsi_tiered PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(dmsi_tiered PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
target_link_libraries(dmsi_tiered PUBLIC Threads::Threads PkgConfig::ZSTD PkgConfig::DEFLATE PkgConfig::ZLIB)

enable_testing()
add_executable(tiered_tests tests/test_streaming.cpp)
target_link_libraries(tiered_tests PRIVATE dmsi_tiered)
add_test(NAME tiered_tests COMMAND tiered_tests)

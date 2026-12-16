cmake_minimum_required(VERSION 3.20)
project(dmsi_residual CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The streaming integration test needs the four-tier core.
if(NOT TARGET dmsi_tiered)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../tiered ${CMAKE_CURRENT_BINARY_DIR}/tiered)
endif()

# Residual self-speculation: packed coarse/fine weight format and reference CPU kernels.
find_package(Threads REQUIRED)
add_library(dmsi_residual STATIC src/residual.cpp src/qmatrix.cpp)
target_include_directories(dmsi_residual PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dmsi_residual PUBLIC Threads::Threads)
target_compile_options(dmsi_residual PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3 -march=native>)

enable_testing()
add_executable(residual_tests tests/test_residual.cpp)
target_link_libraries(residual_tests PRIVATE dmsi_residual dmsi_tiered)
add_test(NAME residual_tests COMMAND residual_tests)

add_executable(qmatrix_tests tests/test_qmatrix.cpp)
target_link_libraries(qmatrix_tests PRIVATE dmsi_residual)
add_test(NAME qmatrix_tests COMMAND qmatrix_tests)

add_executable(residual_bench bench/bench_residual.cpp)
target_compile_options(residual_bench PRIVATE $<$<CONFIG:Release>:-O3 -march=native>)
target_link_libraries(residual_bench PRIVATE dmsi_residual)

add_executable(qmatrix_bench bench/bench_qmatrix.cpp)
target_compile_options(qmatrix_bench PRIVATE $<$<CONFIG:Release>:-O3 -march=native>)
target_link_libraries(qmatrix_bench PRIVATE dmsi_residual)

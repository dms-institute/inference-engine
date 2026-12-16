add_library(dmsi_llm STATIC src/model.cpp src/tokenizer.cpp src/fine_source.cpp)
target_include_directories(dmsi_llm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(dmsi_llm PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
target_link_libraries(dmsi_llm PUBLIC dmsi_residual dmsi_tiered)

add_executable(dmsi-convert src/convert.cpp)
target_compile_options(dmsi-convert PRIVATE $<$<CONFIG:Release>:-O3>)
target_link_libraries(dmsi-convert PRIVATE dmsi_llm)

add_executable(dmsi-run src/run.cpp)
target_compile_options(dmsi-run PRIVATE $<$<CONFIG:Release>:-O3>)
target_link_libraries(dmsi-run PRIVATE dmsi_llm)

add_executable(llm_tests tests/test_llm.cpp)
target_link_libraries(llm_tests PRIVATE dmsi_llm)
add_test(NAME llm_tests COMMAND llm_tests)

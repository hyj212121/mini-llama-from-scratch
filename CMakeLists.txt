cmake_minimum_required(VERSION 3.20)
project(mini_llama VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

option(MINI_LLAMA_BUILD_BENCHMARKS "Build the CPU operator and decode microbenchmarks" OFF)
option(MINI_LLAMA_BENCH_COUNT_ALLOCATIONS "Build the decode benchmark with requested-allocation instrumentation" OFF)
if(MINI_LLAMA_BENCH_COUNT_ALLOCATIONS AND NOT MINI_LLAMA_BUILD_BENCHMARKS)
    message(FATAL_ERROR "Allocation instrumentation requires MINI_LLAMA_BUILD_BENCHMARKS")
endif()
option(MINI_LLAMA_ENABLE_SANITIZERS "Enable address and undefined-behavior sanitizers for local tests" OFF)

if(MINI_LLAMA_ENABLE_SANITIZERS AND
   NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    message(FATAL_ERROR "MINI_LLAMA_ENABLE_SANITIZERS requires GCC or Clang")
endif()

function(mini_llama_configure_target target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(${target} PRIVATE cxx_std_20)
    if(MSVC)
        # The tokenizer regressions contain deliberate UTF-8 literals.
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(MINI_LLAMA_ENABLE_SANITIZERS)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        get_target_property(kind ${target} TYPE)
        if(NOT kind STREQUAL "STATIC_LIBRARY")
            target_link_options(${target} PRIVATE -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

# Reusable CPU inference library. The original executable remains a thin client.
add_library(mini_llama_core STATIC
    src/model.cpp
    src/ops.cpp
    src/loader.cpp
    src/tokenizer.cpp
)
add_library(mini_llama::core ALIAS mini_llama_core)
set_target_properties(mini_llama_core PROPERTIES
    EXPORT_NAME core
    POSITION_INDEPENDENT_CODE ON
)
target_compile_features(mini_llama_core PUBLIC cxx_std_20)
target_include_directories(mini_llama_core PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/mini_llama>"
)
mini_llama_configure_target(mini_llama_core)

add_executable(mini_llama main.cpp)
target_link_libraries(mini_llama PRIVATE mini_llama::core)
target_compile_definitions(mini_llama PRIVATE MINI_LLAMA_VERSION="${PROJECT_VERSION}")
mini_llama_configure_target(mini_llama)

if(BUILD_TESTING)
    add_executable(mini_llama_test_ops tests/test_ops.cpp)
    target_link_libraries(mini_llama_test_ops PRIVATE mini_llama::core)
    mini_llama_configure_target(mini_llama_test_ops)
    add_test(NAME ops COMMAND mini_llama_test_ops)

    add_executable(mini_llama_test_gemv tests/test_gemv.cpp)
    target_link_libraries(mini_llama_test_gemv PRIVATE mini_llama::core)
    mini_llama_configure_target(mini_llama_test_gemv)
    add_test(NAME gemv COMMAND mini_llama_test_gemv)

    add_executable(mini_llama_test_inference tests/test_inference.cpp)
    target_link_libraries(mini_llama_test_inference PRIVATE mini_llama::core)
    mini_llama_configure_target(mini_llama_test_inference)
    add_test(NAME inference COMMAND mini_llama_test_inference)

    add_executable(mini_llama_test_checkpoint tests/test_checkpoint.cpp)
    target_link_libraries(mini_llama_test_checkpoint PRIVATE mini_llama::core)
    mini_llama_configure_target(mini_llama_test_checkpoint)
    add_test(NAME checkpoint COMMAND mini_llama_test_checkpoint)

    add_test(NAME cli_help COMMAND mini_llama --help)
    add_test(NAME cli_version COMMAND mini_llama --version)
    # Python is a test-only prerequisite, never a runtime dependency.
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
    add_test(NAME cli_smoke
        COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_smoke.py"
            --exe "$<TARGET_FILE:mini_llama>")
    set_tests_properties(ops gemv inference checkpoint cli_help cli_version cli_smoke
        PROPERTIES TIMEOUT 120)
endif()

if(MINI_LLAMA_BUILD_BENCHMARKS)
    add_executable(mini_llama_bench_ops benchmarks/bench_ops.cpp)
    target_link_libraries(mini_llama_bench_ops PRIVATE mini_llama::core)
    mini_llama_configure_target(mini_llama_bench_ops)

    add_executable(mini_llama_bench_gemv benchmarks/bench_gemv.cpp)
    target_link_libraries(mini_llama_bench_gemv PRIVATE mini_llama::core)
    mini_llama_configure_target(mini_llama_bench_gemv)

    add_executable(mini_llama_bench_decode benchmarks/bench_decode.cpp)
    target_link_libraries(mini_llama_bench_decode PRIVATE mini_llama::core)
    mini_llama_configure_target(mini_llama_bench_decode)

    if(MINI_LLAMA_BENCH_COUNT_ALLOCATIONS)
        # Separately build instrumented requested-allocation measurements.
        # Do not use this target's timings as uninstrumented performance data.
        add_executable(mini_llama_bench_decode_allocations benchmarks/bench_decode.cpp)
        target_compile_definitions(mini_llama_bench_decode_allocations PRIVATE MINI_LLAMA_BENCH_COUNT_ALLOCATIONS=1)
        target_link_libraries(mini_llama_bench_decode_allocations PRIVATE mini_llama::core)
        mini_llama_configure_target(mini_llama_bench_decode_allocations)
    endif()
endif()

# Allow consumers to find_package(mini_llama CONFIG REQUIRED) and link
# mini_llama::core without depending on the command-line executable.
install(TARGETS mini_llama_core EXPORT mini_llamaTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(TARGETS mini_llama RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY include/
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/mini_llama"
    FILES_MATCHING PATTERN "*.h")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/mini_llama")
install(EXPORT mini_llamaTargets
    FILE mini_llamaTargets.cmake
    NAMESPACE mini_llama::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mini_llama")
configure_package_config_file(
    cmake/mini_llamaConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/mini_llamaConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mini_llama")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/mini_llamaConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMinorVersion)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/mini_llamaConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/mini_llamaConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mini_llama")

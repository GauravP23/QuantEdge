cmake_minimum_required(VERSION 3.20)
project(QuantEdge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime root")
if(NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ONNX Runtime headers not found at ${ORT_ROOT}.\n"
        "Run: bash scripts/setup_onnxruntime.sh")
endif()

find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${ORT_ROOT}/lib"
    NO_DEFAULT_PATH
    REQUIRED)
set(CMAKE_BUILD_RPATH "${ORT_ROOT}/lib")
set(CMAKE_INSTALL_RPATH "${ORT_ROOT}/lib")

add_library(quantedge_core STATIC
    cpp/src/features.cpp
    cpp/src/signal.cpp
    cpp/src/execution.cpp
    cpp/src/csv.cpp
    cpp/src/onnx_model.cpp
)
target_include_directories(quantedge_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
    "${ORT_ROOT}/include")
target_link_libraries(quantedge_core PUBLIC "${ONNXRUNTIME_LIBRARY}")
target_compile_options(quantedge_core PRIVATE -O3 -Wall -Wextra)

add_executable(quantedge_replay cpp/src/main_replay.cpp)
target_link_libraries(quantedge_replay PRIVATE quantedge_core)

add_executable(quantedge_features cpp/src/main_features.cpp)
target_link_libraries(quantedge_features PRIVATE quantedge_core)

option(QUANTEDGE_BUILD_TESTS "Build GoogleTest unit tests" ON)
if(QUANTEDGE_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
        GIT_SHALLOW TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    add_executable(quantedge_tests
        cpp/tests/test_features.cpp
        cpp/tests/test_signal.cpp
        cpp/tests/test_execution.cpp
        cpp/tests/test_onnx.cpp
    )
    target_link_libraries(quantedge_tests PRIVATE quantedge_core GTest::gtest_main)
    target_compile_definitions(quantedge_tests PRIVATE
        QUANTEDGE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    include(GoogleTest)
    gtest_discover_tests(quantedge_tests)

    # Matching-engine tests use Catch2, preserving the original 23-case suite.
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.8.1
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(Catch2)
    add_executable(quantedge_matching_tests cpp/tests/matching/test_order_book.cpp)
    target_link_libraries(quantedge_matching_tests PRIVATE Catch2::Catch2WithMain)
    target_include_directories(quantedge_matching_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include")
    include(Catch)
    catch_discover_tests(quantedge_matching_tests)
endif()

# Head impact runtime: C++17 production pipeline for the Jetson Orin Nano.
# Builds on x86 too (no TensorRT / GStreamer): the core (pose, smoother, triggers, events,
# tracker) and its tests run anywhere; capture and TensorRT detection switch on when found.
cmake_minimum_required(VERSION 3.22)
project(head_impact_runtime LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(HI_WITH_TENSORRT "TensorRT detector (Jetson)" AUTO)
option(HI_WITH_GSTREAMER "GStreamer capture + NVENC segments (Jetson)" AUTO)
option(HI_WITH_MQTT "libmosquitto publisher" AUTO)

# yaml-cpp 0.8 declares cmake_minimum_required < 3.5, which CMake 4 rejects without this.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
include(FetchContent)
set(FETCHCONTENT_QUIET ON)
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  FetchContent_Declare(eigen URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_GetProperties(eigen)
  if(NOT eigen_POPULATED)
    FetchContent_Populate(eigen)
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${eigen_SOURCE_DIR})
endif()

FetchContent_Declare(apriltag GIT_REPOSITORY https://github.com/AprilRobotics/apriltag.git
                     GIT_TAG v3.4.3)
set(BUILD_PYTHON_WRAPPER OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING_SAVED ${BUILD_TESTING})
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(apriltag)
set(BUILD_TESTING ${BUILD_TESTING_SAVED} CACHE BOOL "" FORCE)

FetchContent_Declare(yaml-cpp GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git GIT_TAG 0.8.0)
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(yaml-cpp)
# yaml-cpp 0.8.0 misses #include <cstdint> (breaks on GCC >= 13)
target_compile_options(yaml-cpp PRIVATE -include cstdint)

FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
                     DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

find_package(SQLite3 QUIET)
if(NOT SQLite3_FOUND)
  FetchContent_Declare(sqlite URL https://www.sqlite.org/2024/sqlite-amalgamation-3460100.zip
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_GetProperties(sqlite)
  if(NOT sqlite_POPULATED)
    FetchContent_Populate(sqlite)
  endif()
  add_library(sqlite3_amalgamation STATIC ${sqlite_SOURCE_DIR}/sqlite3.c)
  target_include_directories(sqlite3_amalgamation PUBLIC ${sqlite_SOURCE_DIR})
  target_compile_definitions(sqlite3_amalgamation PRIVATE SQLITE_THREADSAFE=1)
  add_library(SQLite::SQLite3 ALIAS sqlite3_amalgamation)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d videoio)
find_package(Threads REQUIRED)

add_library(hi_core
  common/config.cpp
  pose/tag_detector.cpp pose/pose_solver.cpp
  kinematics/smoother.cpp kinematics/impact.cpp
  track/bytetrack.cpp
  events/events.cpp
  clips/clips.cpp
  capture/capture.cpp
  detect/detector.cpp)
target_include_directories(hi_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hi_core PUBLIC Eigen3::Eigen apriltag yaml-cpp::yaml-cpp
  nlohmann_json::nlohmann_json SQLite::SQLite3 ${OpenCV_LIBS} Threads::Threads)

# --- optional Jetson pieces -----------------------------------------------------------
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND AND NOT HI_WITH_GSTREAMER STREQUAL "OFF")
  pkg_check_modules(GST QUIET IMPORTED_TARGET gstreamer-1.0 gstreamer-app-1.0)
  if(GST_FOUND)
    target_link_libraries(hi_core PUBLIC PkgConfig::GST)
    target_compile_definitions(hi_core PUBLIC HI_HAVE_GSTREAMER=1)
    message(STATUS "GStreamer capture: ON")
  endif()
endif()
if(NOT HI_WITH_TENSORRT STREQUAL "OFF")
  find_path(TRT_INCLUDE NvInfer.h PATHS /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu)
  find_library(TRT_LIB nvinfer)
  find_package(CUDAToolkit QUIET)
  if(TRT_INCLUDE AND TRT_LIB AND CUDAToolkit_FOUND)
    target_include_directories(hi_core PUBLIC ${TRT_INCLUDE})
    target_link_libraries(hi_core PUBLIC ${TRT_LIB} CUDA::cudart)
    target_compile_definitions(hi_core PUBLIC HI_HAVE_TENSORRT=1)
    message(STATUS "TensorRT detector: ON")
  endif()
endif()
if(PkgConfig_FOUND AND NOT HI_WITH_MQTT STREQUAL "OFF")
  pkg_check_modules(MOSQ QUIET IMPORTED_TARGET libmosquitto)
  if(MOSQ_FOUND)
    target_link_libraries(hi_core PUBLIC PkgConfig::MOSQ)
    target_compile_definitions(hi_core PUBLIC HI_HAVE_MOSQUITTO=1)
    message(STATUS "MQTT (libmosquitto): ON")
  endif()
endif()

add_executable(head_impact app/main.cpp)
target_link_libraries(head_impact PRIVATE hi_core)

enable_testing()
add_executable(hi_tests tests/test_core.cpp)
target_link_libraries(hi_tests PRIVATE hi_core)
target_compile_definitions(hi_tests PRIVATE HI_REPO_DIR="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME hi_tests COMMAND hi_tests)

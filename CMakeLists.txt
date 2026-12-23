cmake_minimum_required(VERSION 3.25)

# Match Blood's macOS deployment floor unless the caller overrides it.
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin" AND NOT CMAKE_OSX_DEPLOYMENT_TARGET AND "$ENV{MACOSX_DEPLOYMENT_TARGET}" STREQUAL "")
  set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0")
endif()

project(blood_mlx LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  message(FATAL_ERROR "blood-mlx currently requires macOS on Apple silicon")
endif()

include(FetchContent)
set(BUILD_SHARED_LIBS OFF)
set(MLX_C_BUILD_EXAMPLES OFF)
set(MLX_C_USE_SYSTEM_MLX OFF)
set(MLX_BUILD_METAL ON)
set(MLX_BUILD_CPU ON)
set(MLX_BUILD_CUDA OFF)
set(native_dir "${CMAKE_CURRENT_SOURCE_DIR}/mlx/.native")
file(MAKE_DIRECTORY "${native_dir}")
set(MLX_METAL_PATH "${native_dir}")

# mlx-c #148 matches the MLX 0.32.5 attention ABI and fetches that release.
FetchContent_Declare(mlx_c
  GIT_REPOSITORY https://github.com/ml-explore/mlx-c.git
  GIT_TAG c7fb7448013aa46ca8bc7b229426728433255377)
FetchContent_MakeAvailable(mlx_c)

add_library(blood_mlx SHARED native/bridge.c native/storage.cpp)
target_compile_features(blood_mlx PRIVATE cxx_std_20)
target_link_libraries(blood_mlx PRIVATE mlxc mlx)
# Keep MLX C and its process-wide error handler private to this library.
target_link_options(blood_mlx PRIVATE "LINKER:-exported_symbol,_blood_mlx_*")
set_target_properties(blood_mlx PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${native_dir}"
  INSTALL_NAME_DIR "${native_dir}"
  BUILD_WITH_INSTALL_NAME_DIR ON)

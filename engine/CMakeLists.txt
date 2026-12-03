cmake_minimum_required(VERSION 3.24)
project(i2m_fast LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CUDA_ARCHITECTURES "86;89;120a")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo -Xcompiler=-O3,-march=native,-Wall,-Wno-unused-parameter")

set(ENGINE_SOURCES
    src/main.cpp
    src/server.cpp
    src/server_ipc.cpp
    src/kv_cache.cpp
    src/comm.cu
    src/weights.cu
    src/kernels_core.cu
    src/kernels_attn.cu
    src/kernels_moe.cu
    src/dspark_kernels.cu
    src/model.cu
)

add_executable(i2m_engine ${ENGINE_SOURCES})
target_include_directories(i2m_engine PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_link_libraries(i2m_engine PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    CUDA::cuda_driver
    pthread
)

add_executable(i2m_hw_probe src/hw_probe.cu src/comm.cu)
set_target_properties(i2m_hw_probe PROPERTIES CUDA_ARCHITECTURES "86;89;120a")
target_include_directories(i2m_hw_probe PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_link_libraries(i2m_hw_probe PRIVATE
    CUDA::cudart
    CUDA::cuda_driver
    pthread
)

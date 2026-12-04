cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;100;120a")
endif()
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

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo -Xcompiler=-O3,-march=native,-Wall,-Wno-unused-parameter")

set(ENGINE_SOURCES
    src/main.cpp
    src/server.cpp
    src/server_ipc.cpp
    src/kv_cache.cpp
    src/disk_kv.cpp
    src/comm.cu
    src/weights.cu
    src/kernels_core.cu
    src/kernels_attn.cu
    src/kernels_moe.cu
    src/dspark_kernels.cu
    src/dfly2.cu
    src/dflash2.cu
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
target_include_directories(i2m_hw_probe PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_link_libraries(i2m_hw_probe PRIVATE
    CUDA::cudart
    CUDA::cuda_driver
    pthread
)

add_executable(test_kv_cache tests/test_kv_cache.cpp src/kv_cache.cpp)
target_include_directories(test_kv_cache PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(test_kv_cache PRIVATE -UNDEBUG)

add_executable(test_sampling_math tests/test_sampling_math.cpp)
target_include_directories(test_sampling_math PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(test_sampling_math PRIVATE -UNDEBUG)

add_executable(test_server_ipc tests/test_server_ipc.cpp src/server_ipc.cpp)
target_include_directories(test_server_ipc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(test_server_ipc PRIVATE -UNDEBUG)
target_link_libraries(test_server_ipc PRIVATE pthread)

add_executable(test_disk_kv tests/test_disk_kv.cpp src/disk_kv.cpp)
target_include_directories(test_disk_kv PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(test_disk_kv PRIVATE -UNDEBUG)
target_link_libraries(test_disk_kv PRIVATE pthread)
target_link_options(test_disk_kv PRIVATE -Wl,--wrap=open)

add_executable(test_dfly2 tests/test_dfly2.cu src/dfly2.cu src/kernels_core.cu src/comm.cu src/dspark_kernels.cu)
target_include_directories(test_dfly2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CUDAToolkit_INCLUDE_DIRS}")
target_compile_options(test_dfly2 PRIVATE -UNDEBUG)
target_link_libraries(test_dfly2 PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cuda_driver pthread)

add_executable(test_dflash2 tests/test_dflash2.cu src/dflash2.cu src/kernels_core.cu src/comm.cu)
target_include_directories(test_dflash2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CUDAToolkit_INCLUDE_DIRS}")
target_compile_options(test_dflash2 PRIVATE -UNDEBUG)
target_link_libraries(test_dflash2 PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cuda_driver pthread)

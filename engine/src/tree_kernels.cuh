#pragma once
#include <cstdint>
#include <cuda_runtime.h>
namespace i2m {
void launch_build_tree_meta(const int32_t* parent, uint32_t* mask, int16_t* lag, int B, int tree_size, cudaStream_t stream, const int32_t* cu = nullptr);
void launch_adaptive_select(const int32_t*, const int32_t*, const int32_t*, const float*, int32_t*, int32_t*, int32_t*, int, int, int, cudaStream_t);
}

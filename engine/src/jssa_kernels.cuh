#pragma once
#include "kernels_attn.cuh"
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace i2m {
constexpr int kJssaRank = 32;
constexpr int kJssaVisits = 8;
inline size_t jssa_block_bytes(int local_kv_heads) { return size_t(8) * local_kv_heads * 32 * 32; }
using JssaAttentionParams = AttentionParams;
struct JssaWorkspace {
    float* basis = nullptr;
    __nv_fp8_e4m3* projk_pool = nullptr;
    float* q_proj = nullptr;
    float* scores = nullptr;
    uint32_t* score_minmax = nullptr;
    int32_t* sel_idx = nullptr;
    int max_batch = 0, local_kv_heads = 0, max_far_len = 0, max_budget = 0;
};
void launch_jssa_project_packed_tokens(const uint8_t*, const int32_t*, int, const int32_t*, const int32_t*, int, int, int, const float*, __nv_fp8_e4m3*, cudaStream_t, float kv_k_inv_scale = 1.0f);
void launch_jssa_project_prefill(const uint8_t*, const int32_t*, int, const int32_t*, const int32_t*, const int32_t*, int, int, int, int, const float*, __nv_fp8_e4m3*, cudaStream_t, float kv_k_inv_scale = 1.0f);
void launch_jssa_project_accepted(const uint8_t*, const int32_t*, int, const int32_t*, const int32_t*, const int32_t*, int, int, const float*, __nv_fp8_e4m3*, cudaStream_t, float kv_k_inv_scale = 1.0f, uint8_t visit_mask = 0xffu);
void launch_jssa_project_blocks(const uint8_t*, const int32_t*, int, int, const float*, __nv_fp8_e4m3*, cudaStream_t, float kv_k_inv_scale = 1.0f, uint8_t visit_mask = 0xffu);
void launch_jssa_attention(const JssaAttentionParams&, const JssaWorkspace&, int, int, int, float*, cudaStream_t);
}

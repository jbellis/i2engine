#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace i2m {
// Cache must retain every key visible to every query until this launch completes.
struct AttentionParams {
    const __nv_bfloat16 *q, *r, *rel_proj, *gate, *sink;
    const uint8_t *k_cache, *v_cache;
    __nv_bfloat16* out;
    const int *cu_seqlens_q, *seq_ids, *start_pos;
    int batch, max_q_len, local_q_heads, local_kv_heads, kv_stride;
    int total_tokens = 0;
    int sm_count = 0;
    size_t ws_bytes = 0;
    bool is_local, is_ring;
    float kv_k_inv_scale = 1.0f;
    float kv_v_inv_scale = 1.0f;
    const uint8_t* global_kv_pool = nullptr;
    const int32_t* block_table = nullptr;
    int max_blocks_per_seq = 0, global_layer_idx = -1;
    const uint8_t *k_cur = nullptr, *v_cur = nullptr;
    const uint32_t* tree_mask = nullptr;
    const int32_t* tree_depth = nullptr;
};
// Allocate T * local_q_heads * splits * 130 floats. No workspace for T=0.
size_t attention_workspace_bytes(int total_tokens, int local_q_heads, int splits);
void launch_inkling_attention(const AttentionParams& p, int splits, float* workspace, cudaStream_t stream);
// start_pos is the block start; each sequence has at most 8 query tokens.
// q/k must already have NeoX RoPE applied; same cache layout as target attention.
void launch_dspark_block_attention(const AttentionParams& p, int splits, float* workspace, cudaStream_t stream);
}

#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace i2m {
struct MoeWeights {
    const uint8_t *w13, *s13, *w2, *s2;
    const float *g13, *g2; // NVFP4 only
    bool nvfp4;
};
// Buffers are preallocated by caller; capacity P = 8 * max_tokens.
struct MoeWorkspace {
    int *expert_offsets; // E_local+1
    int *sorted_token_ids, *sorted_expert_ids, *sorted_slot_ids; // P each
    float *sorted_weights; // P
    int *active_experts, *num_active; // E_local, 1
    int *chunk_counts, *tile_expert, *tile_base, *tile_len, *num_tiles;
    __half *x_fp16; // max_tokens * 2304
    __half *activated; // P * 1152
    uint8_t *local_route_mask;
    float *w2_slots;
    float *accum; // max_tokens * 2304
};
// topk_ids and topk_weights: [T,8], expert ids are global. out: [T,2304].
void launch_moe(const __nv_bfloat16* x, const int* topk_ids, const float* topk_weights,
                __nv_bfloat16* out, int tokens, int tp_rank, int tp_size, int local_experts,
                const MoeWeights& weights, const MoeWorkspace& workspace, cudaStream_t stream, bool skip_cast_out = false, bool det_w2 = false, bool moe_bf16 = true);
}

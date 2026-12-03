#pragma once

#include "cuda_utils.cuh"

#include <cstdint>

namespace i2m {

// DFlare mix + RMSNorm:
// features: [rows, 4, H] BF16 (4 target features concatenated per token)
// alpha: [4] FP32 (softmax of fuse_weight[row])
// gamma: [H] BF16
// out: [rows, H] BF16
void launch_dspark_mix_rmsnorm(
    const __nv_bfloat16* features,
    const float* alpha,
    const __nv_bfloat16* gamma,
    __nv_bfloat16* out,
    int rows,
    int H,
    float eps,
    cudaStream_t stream);

// Embed DSpark 8-token blocks:
// For each request b in [0, B):
//   slot 0 = rmsnorm(embed[anchor_ids[b]], embed_norm_gamma)
//   slots 1..7 = mask_embed
void launch_dspark_embed_block(
    const int32_t* anchor_ids,
    const __nv_bfloat16* embed,
    const __nv_bfloat16* embed_norm_gamma,
    const __nv_bfloat16* mask_embed,
    __nv_bfloat16* out,
    int B,
    int block_size,
    int H,
    float eps,
    cudaStream_t stream);

// Fused residual add + RMSNorm (in-place on residual):
// residual[t, h] += x[t, h] (in FP32, rounded to BF16)
// out[t, h] = rmsnorm(unrounded_sum, gamma, eps)
void launch_dspark_add_rmsnorm(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* gamma,
    __nv_bfloat16* out,
    int T,
    int H,
    float eps,
    cudaStream_t stream);

// In-place per-head Q/K RMSNorm (BF16-rounded) + NeoX split-half RoPE (theta = 1e6)
// on Q [T, nq, 128] and K [T, nkv, 128] (separate contiguous or strided).
void launch_dspark_qk_norm_rope(
    __nv_bfloat16* Q,
    __nv_bfloat16* K,
    const __nv_bfloat16* q_gamma,
    const __nv_bfloat16* k_gamma,
    const int32_t* positions,
    int T,
    int nq,
    int nkv,
    int head_dim,
    float rope_theta,
    float eps,
    cudaStream_t stream);

// Context K RMSNorm (k_norm_ctx) + NeoX split-half RoPE + write K,V to DSpark KV cache.
void launch_dspark_ctx_kv_store(
    const __nv_bfloat16* K_in,
    const __nv_bfloat16* V_in,
    const __nv_bfloat16* k_norm_ctx_gamma,
    const int32_t* seq_ids,
    const int32_t* positions,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int T,
    int nkv,
    int head_dim,
    int kv_stride,
    bool is_ring,
    float rope_theta,
    float eps,
    cudaStream_t stream);

// Write self-attention K,V (already QK-normed & RoPEd) for 8-token block into DSpark KV cache.
void launch_dspark_self_kv_store(
    const __nv_bfloat16* K_in,
    const __nv_bfloat16* V_in,
    const int32_t* seq_ids,
    const int32_t* positions,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int T,
    int nkv,
    int head_dim,
    int kv_stride,
    bool is_ring,
    cudaStream_t stream);

// Standard SwiGLU: out[t, i] = silu(gate[t, i]) * up[t, i] (separate gate/up or concat [T, 2*I]).
void launch_dspark_silu_mul(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int T,
    int inter,
    cudaStream_t stream);

// Markov recurrent gate step matching vLLM ops/dspark.py `_markov_gate_kernel` (with exact BF16 rounding):
// raw: [B, 3 * rank] FP32
// state_in: [B, rank] BF16
// state_out: [B, rank] BF16
// latent_out: [B, rank] BF16
void launch_dspark_markov_gate(
    const float* raw,
    const __nv_bfloat16* state_in,
    __nv_bfloat16* state_out,
    __nv_bfloat16* latent_out,
    int B,
    int rank,
    cudaStream_t stream);

// Assemble Markov step input: concat [state [B, rank], markov_w1[prev_tokens] [B, rank]] -> [B, 2 * rank] BF16.
void launch_dspark_markov_gather(
    const __nv_bfloat16* state,
    const int32_t* prev_tokens,
    const __nv_bfloat16* markov_w1,
    __nv_bfloat16* out_concat,
    int B,
    int rank,
    cudaStream_t stream);

// Assemble Markov context input: for step s in 0..n_spec-1, req b in 0..B-1:
// out[(s*B + b), 0..H-1] = hidden[b*block + (s+1), :]  (slots 1..7!)
// out[(s*B + b), H..2H-1] = f_rnn[b, :]
void launch_dspark_markov_build_ctx_in(
    const __nv_bfloat16* head_hidden, // [B * block_size, H]
    const __nv_bfloat16* f_rnn,       // [B, H]
    __nv_bfloat16* ctx_in,            // [n_spec * B, 2 * H]
    __nv_bfloat16* sample_hidden,     // [B * n_spec, H] (for base logits)
    int B,
    int block_size,
    int H,
    cudaStream_t stream);

// Fused Markov bias + base_logits + monotonic argmax (eliminates HBM logits write & 3.2MB AllGather!):
// Given base_logits[B, local_vocab] BF16 (for this step i), bias[B, local_vocab] BF16:
// Computes local max of bf16(base + bias) over global_id < unpadded_vocab_size (treating NaN as -inf).
// Outputs local_max_val[B] FP32 and local_max_id[B] int32 (global ID = vocab_offset + local_idx).
void launch_dspark_qkv_packed(const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, const int32_t*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, int, bool, float, float, __nv_bfloat16*, const int32_t*, int, int, cudaStream_t);
void launch_dspark_ctx_packed(const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, const int32_t*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, bool, float, float, __nv_bfloat16*, const int32_t*, int, int, const int32_t*, cudaStream_t);
void launch_dspark_silu_packed(const __nv_bfloat16*, __nv_bfloat16*, int, int, cudaStream_t);

void launch_dspark_markov_add_argmax(
    const __nv_bfloat16* base_logits, // [B, local_vocab] (stride = base_stride)
    int base_stride,
    const __nv_bfloat16* bias,        // [B, local_vocab]
    const __nv_bfloat16* fold_bias,
    float* scratch_val, int32_t* scratch_id,
    float* local_max_val,
    int32_t* local_max_id,
    int B,
    int local_vocab,
    int vocab_offset,
    int unpadded_vocab_size,
    float softcap,
    cudaStream_t stream);

// Parents are sequence-local node indices, with -1 at the root. Nodes must
// be topologically ordered and each tree must contain at most 32 nodes.
void launch_dspark_build_tree_meta(const int32_t* parent, uint32_t* mask,
                                   int16_t* lag, int B, int tree_size,
                                   cudaStream_t stream, const int32_t* cu = nullptr);

// Beam proposal primitives. Scratch partials contain B * Wp * 16 rows.
void launch_dspark_broadcast_ctx(const float*, float*, int, int, int, cudaStream_t);
void launch_dspark_beam_select(const float*, const float*, const int32_t*, const __nv_bfloat16*, __nv_bfloat16*, float*, int32_t*, int32_t*, int32_t*, int32_t*, int, int, int, int, int, int, int, cudaStream_t);

void launch_dspark_base_topL(const __nv_bfloat16*, const __nv_bfloat16*, float*, int32_t*, float*, int32_t*, int, int, int, int, int, cudaStream_t);
void launch_dspark_markov_topL_top8(const __nv_bfloat16*, const __nv_bfloat16*, const float*, const int32_t*, float*, int32_t*, int, int, int, int, int, int, cudaStream_t);
void launch_adaptive_top8(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, float*, int32_t*, float*, int32_t*, int, int, int, int, int, int, int, cudaStream_t);
void launch_adaptive_normalize(const float*, const int32_t*, float*, int32_t*, int, float, float, cudaStream_t);
void launch_adaptive_expand(const float*, const float*, const int32_t*, const int32_t*, const __nv_bfloat16*, __nv_bfloat16*, float*, int32_t*, int32_t*, float*, int32_t*, int32_t*, int32_t*, int, int, int, int, int, cudaStream_t);
void launch_adaptive_select(const int32_t*, const int32_t*, const int32_t*, const float*, int32_t*, int32_t*, int32_t*, int, int, int, cudaStream_t);

} // namespace i2m

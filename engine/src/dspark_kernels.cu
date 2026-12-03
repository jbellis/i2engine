#include "dspark_kernels.cuh"

#include <cmath>

namespace i2m {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) out = warp_reduce_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__global__ void dspark_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ features,
    const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int H,
    float eps) {
    const int row = blockIdx.x;
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
    const __nv_bfloat16* f0 = features + (static_cast<int64_t>(row) * 4 + 0) * H;
    const __nv_bfloat16* f1 = features + (static_cast<int64_t>(row) * 4 + 1) * H;
    const __nv_bfloat16* f2 = features + (static_cast<int64_t>(row) * 4 + 2) * H;
    const __nv_bfloat16* f3 = features + (static_cast<int64_t>(row) * 4 + 3) * H;

    extern __shared__ float s_mixed[];
    float ss = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float m = __bfloat162float(f0[h]) * a0 +
                  __bfloat162float(f1[h]) * a1 +
                  __bfloat162float(f2[h]) * a2 +
                  __bfloat162float(f3[h]) * a3;
        s_mixed[h] = m;
        ss += m * m;
    }
    float total_ss = block_reduce_sum(ss);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(H) + eps);
    __nv_bfloat16* dst = out + static_cast<int64_t>(row) * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        dst[h] = __float2bfloat16_rn(s_mixed[h] * inv_rms * __bfloat162float(gamma[h]));
    }
}

__global__ void dspark_embed_block_kernel(
    const int32_t* __restrict__ anchor_ids,
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ embed_norm_gamma,
    const __nv_bfloat16* __restrict__ mask_embed,
    __nv_bfloat16* __restrict__ out,
    int block_size,
    int H,
    float eps) {
    const int b = blockIdx.x;
    const int slot = blockIdx.y;
    __nv_bfloat16* dst = out + (static_cast<int64_t>(b) * block_size + slot) * H;
    if (slot == 0) {
        int32_t tok = anchor_ids[b];
        const __nv_bfloat16* row = embed + static_cast<int64_t>(tok) * H;
        float ss = 0.0f;
        for (int h = threadIdx.x; h < H; h += blockDim.x) {
            float v = __bfloat162float(row[h]);
            ss += v * v;
        }
        float inv_rms = rsqrtf(block_reduce_sum(ss) / static_cast<float>(H) + eps);
        for (int h = threadIdx.x; h < H; h += blockDim.x) {
            float v = __bfloat162float(row[h]) * inv_rms * __bfloat162float(embed_norm_gamma[h]);
            dst[h] = __float2bfloat16_rn(v);
        }
    } else {
        for (int h = threadIdx.x; h < H; h += blockDim.x) {
            dst[h] = mask_embed[h];
        }
    }
}

__global__ void dspark_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int H,
    float eps) {
    const int t = blockIdx.x;
    const __nv_bfloat16* xp = x + static_cast<int64_t>(t) * H;
    __nv_bfloat16* rp = residual + static_cast<int64_t>(t) * H;
    __nv_bfloat16* op = out + static_cast<int64_t>(t) * H;
    extern __shared__ float s_sum[];
    float ss = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float s = __bfloat162float(rp[h]) + __bfloat162float(xp[h]);
        s_sum[h] = s;
        rp[h] = __float2bfloat16_rn(s);
        ss += s * s;
    }
    float inv_rms = rsqrtf(block_reduce_sum(ss) / static_cast<float>(H) + eps);
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        op[h] = __float2bfloat16_rn(s_sum[h] * inv_rms * __bfloat162float(gamma[h]));
    }
}

__global__ void dspark_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ q_gamma,
    const __nv_bfloat16* __restrict__ k_gamma,
    const int32_t* __restrict__ positions,
    int nq,
    int nkv,
    int head_dim,
    float rope_theta,
    float eps) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const bool is_q = (h < nq);
    const int local_h = is_q ? h : (h - nq);
    __nv_bfloat16* ptr = is_q
        ? (Q + (static_cast<int64_t>(t) * nq + local_h) * head_dim)
        : (K + (static_cast<int64_t>(t) * nkv + local_h) * head_dim);
    const __nv_bfloat16* gamma = is_q ? q_gamma : k_gamma;
    const int half = head_dim >> 1; // 64
    const int d = threadIdx.x;      // 0..63 (64 threads per block)

    float x1 = __bfloat162float(ptr[d]);
    float x2 = __bfloat162float(ptr[d + half]);
    float ss = x1 * x1 + x2 * x2;
    // Block has 64 threads = 2 warps
    __shared__ float wsum[2];
    int lane = d & 31;
    int warp = d >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    float total_ss = wsum[0] + wsum[1];
    float inv = rsqrtf(total_ss / static_cast<float>(head_dim) + eps);

    // Match vLLM ops/dspark.py: norm rounded to bf16 before RoPE
    float n1 = round_bf16_f32(x1 * inv * __bfloat162float(gamma[d]));
    float n2 = round_bf16_f32(x2 * inv * __bfloat162float(gamma[d + half]));

    float pos = static_cast<float>(positions[t]);
    float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    float angle = pos * freq;
    float c, s;
    __sincosf(angle, &s, &c);

    ptr[d] = __float2bfloat16_rn(n1 * c - n2 * s);
    ptr[d + half] = __float2bfloat16_rn(n2 * c + n1 * s);
}

__global__ void dspark_ctx_kv_store_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const __nv_bfloat16* __restrict__ k_gamma,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int nkv,
    int head_dim,
    int kv_stride,
    bool is_ring,
    float rope_theta,
    float eps) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = seq_ids[t];
    const int pos = positions[t];
    const int cache_pos = is_ring ? (pos % kv_stride) : pos;

    const __nv_bfloat16* kin = K_in + (static_cast<int64_t>(t) * nkv + h) * head_dim;
    const __nv_bfloat16* vin = V_in + (static_cast<int64_t>(t) * nkv + h) * head_dim;
    int64_t dst_off = ((static_cast<int64_t>(seq) * kv_stride + cache_pos) * nkv + h) * head_dim;
    __nv_bfloat16* kdst = k_cache + dst_off;
    __nv_bfloat16* vdst = v_cache + dst_off;

    const int half = head_dim >> 1;
    const int d = threadIdx.x; // 0..63

    float x1 = __bfloat162float(kin[d]);
    float x2 = __bfloat162float(kin[d + half]);
    float ss = x1 * x1 + x2 * x2;
    __shared__ float wsum[2];
    int lane = d & 31;
    int warp = d >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    float inv = rsqrtf((wsum[0] + wsum[1]) / static_cast<float>(head_dim) + eps);

    float n1 = round_bf16_f32(x1 * inv * __bfloat162float(k_gamma[d]));
    float n2 = round_bf16_f32(x2 * inv * __bfloat162float(k_gamma[d + half]));

    float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float c, s;
    __sincosf(angle, &s, &c);

    kdst[d] = __float2bfloat16_rn(n1 * c - n2 * s);
    kdst[d + half] = __float2bfloat16_rn(n2 * c + n1 * s);
    vdst[d] = vin[d];
    vdst[d + half] = vin[d + half];
}

__global__ void dspark_self_kv_store_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int nkv,
    int head_dim,
    int kv_stride,
    bool is_ring) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = seq_ids[t];
    const int pos = positions[t];
    const int cache_pos = is_ring ? (pos % kv_stride) : pos;

    const int4* kin = reinterpret_cast<const int4*>(K_in + (static_cast<int64_t>(t) * nkv + h) * head_dim);
    const int4* vin = reinterpret_cast<const int4*>(V_in + (static_cast<int64_t>(t) * nkv + h) * head_dim);
    int64_t dst_off = ((static_cast<int64_t>(seq) * kv_stride + cache_pos) * nkv + h) * head_dim;
    int4* kdst = reinterpret_cast<int4*>(k_cache + dst_off);
    int4* vdst = reinterpret_cast<int4*>(v_cache + dst_off);

    int d = threadIdx.x; // 16 threads handle 128 BF16 = 16 int4
    if (d < (head_dim >> 3)) {
        kdst[d] = kin[d];
        vdst[d] = vin[d];
    }
}

__global__ void dspark_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(g * sig * u);
}

__global__ void dspark_markov_gate_kernel(
    const float* __restrict__ raw,
    const __nv_bfloat16* __restrict__ state_in,
    __nv_bfloat16* __restrict__ state_out,
    __nv_bfloat16* __restrict__ latent_out,
    int rank) {
    const int b = blockIdx.x;
    const int c = threadIdx.x;
    if (c >= rank) return;
    const float* r = raw + static_cast<int64_t>(b) * 3 * rank;
    float gate = round_bf16_f32(r[c]);
    float cand = round_bf16_f32(r[c + rank]);
    float out_v = round_bf16_f32(r[c + 2 * rank]);
    float st = __bfloat162float(state_in[static_cast<int64_t>(b) * rank + c]);

    gate = round_bf16_f32(1.0f / (1.0f + expf(-gate)));
    cand = round_bf16_f32(tanhf(cand));
    float keep = round_bf16_f32(gate * st);
    float upd = round_bf16_f32(round_bf16_f32(1.0f - gate) * cand);
    state_out[static_cast<int64_t>(b) * rank + c] = __float2bfloat16_rn(keep + upd);
    latent_out[static_cast<int64_t>(b) * rank + c] = __float2bfloat16_rn(tanhf(out_v));
}

__global__ void dspark_markov_gather_kernel(
    const __nv_bfloat16* __restrict__ state,
    const int32_t* __restrict__ prev_tokens,
    const __nv_bfloat16* __restrict__ markov_w1,
    __nv_bfloat16* __restrict__ out_concat,
    int rank) {
    const int b = blockIdx.x;
    const int c = threadIdx.x;
    if (c >= rank) return;
    int32_t tok = prev_tokens[b];
    __nv_bfloat16* dst = out_concat + static_cast<int64_t>(b) * (2 * rank);
    dst[c] = state[static_cast<int64_t>(b) * rank + c];
    dst[c + rank] = markov_w1[static_cast<int64_t>(tok) * rank + c];
}

__global__ void dspark_markov_build_ctx_in_kernel(
    const __nv_bfloat16* __restrict__ head_hidden,
    const __nv_bfloat16* __restrict__ f_rnn,
    __nv_bfloat16* __restrict__ ctx_in,
    __nv_bfloat16* __restrict__ sample_hidden,
    int B,
    int block_size,
    int H) {
    const int n_spec = block_size - 1;
    const int b = blockIdx.x;
    const int s = blockIdx.y; // 0..n_spec-1 -> slot s+1
    const __nv_bfloat16* src_h = head_hidden + (static_cast<int64_t>(b) * block_size + (s + 1)) * H;
    const __nv_bfloat16* src_f = f_rnn + static_cast<int64_t>(b) * H;
    __nv_bfloat16* dst_ctx = ctx_in + (static_cast<int64_t>(s) * B + b) * (2 * H);
    __nv_bfloat16* dst_sh = sample_hidden + (static_cast<int64_t>(b) * n_spec + s) * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        __nv_bfloat16 hv = src_h[h];
        dst_ctx[h] = hv;
        dst_ctx[H + h] = src_f[h];
        dst_sh[h] = hv;
    }
}

__global__ void dspark_markov_add_argmax_kernel(
    const __nv_bfloat16* __restrict__ base_logits,
    int base_stride,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ local_max_val,
    int32_t* __restrict__ local_max_id,
    int local_vocab,
    int vocab_offset,
    int unpadded_vocab_size,
    float softcap) {
    const int b = blockIdx.x;
    const __nv_bfloat16* a = base_logits + static_cast<int64_t>(b) * base_stride;
    const __nv_bfloat16* bp = bias + static_cast<int64_t>(b) * local_vocab;

    int valid_n = unpadded_vocab_size - vocab_offset;
    if (valid_n > local_vocab) valid_n = local_vocab;
    if (valid_n < 0) valid_n = 0;

    float best_v = -INFINITY;
    int32_t best_id = vocab_offset;

    for (int i = threadIdx.x; i < valid_n; i += blockDim.x) {
        // Exact vLLM bf16(a + b), monotonic with softcap * tanh(x / softcap), NaN -> -inf
        float sum = round_bf16_f32(__bfloat162float(a[i]) + __bfloat162float(bp[i]));
        if (isnan(sum)) sum = -INFINITY;
        if (sum > best_v || (sum == best_v && (vocab_offset + i) < best_id)) {
            best_v = sum;
            best_id = vocab_offset + i;
        }
    }

    // Warp reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
        if (ov > best_v || (ov == best_v && oi < best_id)) {
            best_v = ov;
            best_id = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ int32_t s_id[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_id[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float v = (lane < nwarps) ? s_val[lane] : -INFINITY;
        int32_t id = (lane < nwarps) ? s_id[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            // Apply softcap only to winning scalar so cross-GPU compare sees exact softcapped scale
            float capped = (softcap > 0.0f && isfinite(v)) ? (softcap * tanhf(v / softcap)) : v;
            local_max_val[b] = capped;
            local_max_id[b] = id;
        }
    }
}

} // namespace

void launch_dspark_mix_rmsnorm(
    const __nv_bfloat16* features, const float* alpha, const __nv_bfloat16* gamma,
    __nv_bfloat16* out, int rows, int H, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    dspark_mix_rmsnorm_kernel<<<rows, 256, H * sizeof(float), stream>>>(
        features, alpha, gamma, out, H, eps);
}

void launch_dspark_embed_block(
    const int32_t* anchor_ids, const __nv_bfloat16* embed, const __nv_bfloat16* embed_norm_gamma,
    const __nv_bfloat16* mask_embed, __nv_bfloat16* out, int B, int block_size, int H, float eps,
    cudaStream_t stream) {
    dim3 grid(B, block_size);
    dspark_embed_block_kernel<<<grid, 256, 0, stream>>>(
        anchor_ids, embed, embed_norm_gamma, mask_embed, out, block_size, H, eps);
}

void launch_dspark_add_rmsnorm(
    const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* gamma,
    __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    if (T <= 0) return;
    dspark_add_rmsnorm_kernel<<<T, 256, H * sizeof(float), stream>>>(
        x, residual, gamma, out, H, eps);
}

void launch_dspark_qk_norm_rope(
    __nv_bfloat16* Q, __nv_bfloat16* K, const __nv_bfloat16* q_gamma, const __nv_bfloat16* k_gamma,
    const int32_t* positions, int T, int nq, int nkv, int head_dim, float rope_theta, float eps,
    cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, nq + nkv);
    dspark_qk_norm_rope_kernel<<<grid, head_dim / 2, 0, stream>>>(
        Q, K, q_gamma, k_gamma, positions, nq, nkv, head_dim, rope_theta, eps);
}

void launch_dspark_ctx_kv_store(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, const __nv_bfloat16* k_norm_ctx_gamma,
    const int32_t* seq_ids, const int32_t* positions,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int nkv, int head_dim, int kv_stride, bool is_ring, float rope_theta, float eps,
    cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, nkv);
    dspark_ctx_kv_store_kernel<<<grid, head_dim / 2, 0, stream>>>(
        K_in, V_in, k_norm_ctx_gamma, seq_ids, positions,
        k_cache, v_cache, nkv, head_dim, kv_stride, is_ring, rope_theta, eps);
}

void launch_dspark_self_kv_store(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    const int32_t* seq_ids, const int32_t* positions,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int nkv, int head_dim, int kv_stride, bool is_ring, cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, nkv);
    dspark_self_kv_store_kernel<<<grid, 32, 0, stream>>>(
        K_in, V_in, seq_ids, positions, k_cache, v_cache, nkv, head_dim, kv_stride, is_ring);
}

void launch_dspark_silu_mul(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    int T, int inter, cudaStream_t stream) {
    int total = T * inter;
    if (total <= 0) return;
    int blocks = (total + 255) / 256;
    dspark_silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, out, total);
}

void launch_dspark_markov_gate(
    const float* raw, const __nv_bfloat16* state_in,
    __nv_bfloat16* state_out, __nv_bfloat16* latent_out,
    int B, int rank, cudaStream_t stream) {
    if (B <= 0) return;
    dspark_markov_gate_kernel<<<B, rank, 0, stream>>>(raw, state_in, state_out, latent_out, rank);
}

void launch_dspark_markov_gather(
    const __nv_bfloat16* state, const int32_t* prev_tokens, const __nv_bfloat16* markov_w1,
    __nv_bfloat16* out_concat, int B, int rank, cudaStream_t stream) {
    if (B <= 0) return;
    dspark_markov_gather_kernel<<<B, rank, 0, stream>>>(state, prev_tokens, markov_w1, out_concat, rank);
}

void launch_dspark_markov_build_ctx_in(
    const __nv_bfloat16* head_hidden, const __nv_bfloat16* f_rnn,
    __nv_bfloat16* ctx_in, __nv_bfloat16* sample_hidden,
    int B, int block_size, int H, cudaStream_t stream) {
    if (B <= 0) return;
    dim3 grid(B, block_size - 1);
    dspark_markov_build_ctx_in_kernel<<<grid, 256, 0, stream>>>(
        head_hidden, f_rnn, ctx_in, sample_hidden, B, block_size, H);
}

void launch_dspark_markov_add_argmax(
    const __nv_bfloat16* base_logits, int base_stride, const __nv_bfloat16* bias,
    float* local_max_val, int32_t* local_max_id,
    int B, int local_vocab, int vocab_offset, int unpadded_vocab_size, float softcap,
    cudaStream_t stream) {
    if (B <= 0) return;
    dspark_markov_add_argmax_kernel<<<B, 512, 0, stream>>>(
        base_logits, base_stride, bias, local_max_val, local_max_id,
        local_vocab, vocab_offset, unpadded_vocab_size, softcap);
}

} // namespace i2m

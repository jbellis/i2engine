#include "dspark_kernels.cuh"
#include "fp4_fp8_ptx.cuh"

#include <cmath>
#include <climits>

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

__global__ void dspark_qkv_packed_kernel(
    const __nv_bfloat16* __restrict__ packed, __nv_bfloat16* __restrict__ Q,
    const int32_t* seq_ids, uint8_t* kc, uint8_t* vc, int stride, bool ring,
    const __nv_bfloat16* __restrict__ q_gamma,
    const __nv_bfloat16* __restrict__ k_gamma,
    const int32_t* __restrict__ positions,
    int nq,
    int nkv,
    int head_dim,
    float rope_theta,
    float eps, uint8_t* pool, const int32_t* table, int blocks, int layer) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const bool is_q = (h < nq);
    const int local_h = is_q ? h : (h - nq);
    const int row_width = (nq + 2*nkv)*head_dim;
    const __nv_bfloat16* ptr = packed + static_cast<int64_t>(t)*row_width + (is_q ? local_h*head_dim : (nq+local_h)*head_dim);
    int posi = positions[t];
    int64_t dst = ((static_cast<int64_t>(seq_ids[t])*stride + (ring ? posi%stride : posi))*nkv+local_h)*head_dim;
    uint8_t* kd = nullptr; uint8_t* vd = nullptr;
    if (!is_q) {
        if (layer >= 0) {
            int blk = table[size_t(seq_ids[t])*blocks + posi/32];
            size_t off = ((size_t(blk)*18 + layer*2)*32 + posi%32)*nkv*head_dim + local_h*head_dim;
            {
                kd = pool + off;
                vd = pool + off + size_t(32)*nkv*head_dim;
            }
        } else {
            kd = kc + dst;
            vd = vc + dst;
        }
    }
    __nv_bfloat16* output = is_q ? Q+(static_cast<int64_t>(t)*nq+local_h)*head_dim : nullptr;
    if (!is_q) {
        const auto* vin = packed+static_cast<int64_t>(t)*row_width+(nq+nkv+local_h)*head_dim;
        {
            int d = threadIdx.x, half = head_dim / 2;
            auto* v = reinterpret_cast<uint8_t*>(vd);
            v[d] = quantize_f32_to_fp8_e4m3(__bfloat162float(vin[d]));
            v[d+half] = quantize_f32_to_fp8_e4m3(__bfloat162float(vin[d+half]));
        }
    }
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

    {
        if (!is_q) {
            auto* out8 = reinterpret_cast<uint8_t*>(kd);
            out8[d] = quantize_f32_to_fp8_e4m3(n1 * c - n2 * s);
            out8[d+half] = quantize_f32_to_fp8_e4m3(n2 * c + n1 * s);
        } else {
            output[d] = __float2bfloat16_rn(n1 * c - n2 * s);
            output[d+half] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
    }
}

__global__ void dspark_ctx_kv_store_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const __nv_bfloat16* __restrict__ k_gamma,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ positions,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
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
    uint8_t* kdst = k_cache + dst_off;
    uint8_t* vdst = v_cache + dst_off;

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

    kdst[d] = quantize_f32_to_fp8_e4m3(n1 * c - n2 * s);
    kdst[d + half] = quantize_f32_to_fp8_e4m3(n2 * c + n1 * s);
    vdst[d] = quantize_f32_to_fp8_e4m3(__bfloat162float(vin[d]));
    vdst[d + half] = quantize_f32_to_fp8_e4m3(__bfloat162float(vin[d + half]));
}

__global__ void dspark_ctx_packed_kernel(
    const __nv_bfloat16* __restrict__ packed,
    const __nv_bfloat16* __restrict__ k_gamma,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ positions,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int nkv,
    int head_dim,
    int kv_stride,
    bool is_ring,
    float rope_theta,
    float eps, uint8_t* pool, const int32_t* table, int blocks, int layer, const int32_t* seq_end_pos) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = seq_ids[t];
    if (seq < 0) return;
    const int pos = positions[t];
    if (is_ring && seq_end_pos && pos + kv_stride <= seq_end_pos[seq]) return;
    const int cache_pos = is_ring ? (pos % kv_stride) : pos;

    const __nv_bfloat16* kin = packed + (static_cast<int64_t>(t) * 2 * nkv + h) * head_dim;
    const __nv_bfloat16* vin = packed + (static_cast<int64_t>(t) * 2 * nkv + nkv + h) * head_dim;
    int64_t dst_off = ((static_cast<int64_t>(seq) * kv_stride + cache_pos) * nkv + h) * head_dim;
    uint8_t* kdst; uint8_t* vdst;
    if (layer >= 0) {
        int blk = table[size_t(seq)*blocks + pos/32];
        size_t off = ((size_t(blk)*18 + layer*2)*32 + pos%32)*nkv*head_dim + h*head_dim;
        {
            kdst = pool + off;
            vdst = pool + off + size_t(32)*nkv*head_dim;
        }
    } else {
        kdst = k_cache + dst_off;
        vdst = v_cache + dst_off;
    }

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

    {
        auto* k = reinterpret_cast<uint8_t*>(kdst); auto* v = reinterpret_cast<uint8_t*>(vdst);
        k[d] = quantize_f32_to_fp8_e4m3(n1 * c - n2 * s);
        k[d+half] = quantize_f32_to_fp8_e4m3(n2 * c + n1 * s);
        v[d] = quantize_f32_to_fp8_e4m3(__bfloat162float(vin[d]));
        v[d+half] = quantize_f32_to_fp8_e4m3(__bfloat162float(vin[d+half]));
    }
}

__global__ void dspark_self_kv_store_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ positions,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int nkv,
    int head_dim,
    int kv_stride,
    bool is_ring) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = seq_ids[t];
    const int pos = positions[t];
    const int cache_pos = is_ring ? (pos % kv_stride) : pos;

    int64_t dst_off = ((static_cast<int64_t>(seq) * kv_stride + cache_pos) * nkv + h) * head_dim;
    int64_t src_off = (static_cast<int64_t>(t) * nkv + h) * head_dim;
    int d = threadIdx.x;
    {
        auto* kdst = reinterpret_cast<uint8_t*>(k_cache) + dst_off;
        auto* vdst = reinterpret_cast<uint8_t*>(v_cache) + dst_off;
        for (int i = d; i < head_dim; i += blockDim.x) {
            kdst[i] = quantize_f32_to_fp8_e4m3(__bfloat162float(K_in[src_off+i]));
            vdst[i] = quantize_f32_to_fp8_e4m3(__bfloat162float(V_in[src_off+i]));
        }
    }
}

__global__ void dspark_silu_packed_kernel(const __nv_bfloat16* packed, __nv_bfloat16* out, int inter) {
 int t=blockIdx.x, v=blockIdx.y*blockDim.x+threadIdx.x, j=v*8;
 if (j>=inter) return;
 int4 g=*reinterpret_cast<const int4*>(packed+static_cast<size_t>(t)*2*inter+j);
 int4 u=*reinterpret_cast<const int4*>(packed+static_cast<size_t>(t)*2*inter+inter+j), o;
 auto gp=reinterpret_cast<const __nv_bfloat16*>(&g); auto up=reinterpret_cast<const __nv_bfloat16*>(&u); auto op=reinterpret_cast<__nv_bfloat16*>(&o);
 for(int r=0;r<8;r++){float x=__bfloat162float(gp[r]); float y=__bfloat162float(up[r]); op[r]=__float2bfloat16_rn(x*(1.f/(1.f+expf(-x)))*y);}
 *reinterpret_cast<int4*>(out+static_cast<size_t>(t)*inter+j)=o;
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

__global__ void dspark_markov_split_kernel(const __nv_bfloat16* base, int stride,
    const __nv_bfloat16* bias, const __nv_bfloat16* fold, float* vals, int32_t* ids,
    int vocab, int offset, int unpadded) {
    int row = blockIdx.x, split = blockIdx.y, tid = threadIdx.x;
    const auto* a = base + static_cast<size_t>(row) * stride;
    const auto* bp = bias + static_cast<size_t>(row) * vocab;
    float best = -INFINITY; int id = offset;
    int vectors = (vocab + 7) / 8;
    for (int v = split * blockDim.x + tid; v < vectors; v += 16 * blockDim.x) {
        int j = v * 8;
        int4 av{}, bv{}, fv{};
        bool packed = j + 7 < vocab && stride % 8 == 0 && vocab % 8 == 0;
        if (packed) { av = *reinterpret_cast<const int4*>(a+j); bv = *reinterpret_cast<const int4*>(bp+j); fv = *reinterpret_cast<const int4*>(fold+j); }
        const auto* ap = reinterpret_cast<const __nv_bfloat16*>(&av);
        const auto* bpp = reinterpret_cast<const __nv_bfloat16*>(&bv);
        const auto* fp = reinterpret_cast<const __nv_bfloat16*>(&fv);
        for (int r = 0; r < 8 && j+r < vocab && offset+j+r < unpadded; ++r) {
            float bias_value = round_bf16_f32(__bfloat162float(packed ? bpp[r] : bp[j+r]) + __bfloat162float(packed ? fp[r] : fold[j+r]));
            float value = round_bf16_f32(__bfloat162float(packed ? ap[r] : a[j+r]) + bias_value);
            if (isnan(value)) value = -INFINITY;
            int candidate = offset+j+r;
            if (value > best || (value == best && candidate < id)) { best = value; id = candidate; }
        }
    }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[tid] = best; si[tid] = id; __syncthreads();
    for (int d=128; d; d>>=1) { if (tid<d && (sv[tid+d]>sv[tid] || (sv[tid+d]==sv[tid] && si[tid+d]<si[tid]))) { sv[tid]=sv[tid+d]; si[tid]=si[tid+d]; } __syncthreads(); }
    if (!tid) { vals[row*16+split]=sv[0]; ids[row*16+split]=si[0]; }
}
__global__ void dspark_markov_finish_kernel(const float* vals, const int32_t* ids,
    float* outval, int32_t* outid, float softcap) {
    int row=blockIdx.x, lane=threadIdx.x;
    float v=lane<16?vals[row*16+lane]:-INFINITY;
    int id=lane<16?ids[row*16+lane]:0x7fffffff;
    for (int d=16; d; d>>=1) { float ov=__shfl_xor_sync(0xffffffffu,v,d); int oi=__shfl_xor_sync(0xffffffffu,id,d); if (ov>v || (ov==v && oi<id)) {v=ov; id=oi;} }
    if (!lane) { outval[row]=(softcap>0.f && isfinite(v))?softcap*tanhf(v/softcap):v; outid[row]=id; }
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
    uint8_t* k_cache, uint8_t* v_cache,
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
    uint8_t* k_cache, uint8_t* v_cache,
    int T, int nkv, int head_dim, int kv_stride, bool is_ring, cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, nkv);
    dspark_self_kv_store_kernel<<<grid, 32, 0, stream>>>(K_in, V_in, seq_ids, positions, k_cache, v_cache, nkv, head_dim, kv_stride, is_ring);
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

void launch_dspark_qkv_packed(const __nv_bfloat16* p, __nv_bfloat16* q, const __nv_bfloat16* qg, const __nv_bfloat16* kg, const int32_t* seq, const int32_t* pos, uint8_t* kc, uint8_t* vc, int T, int nq, int nkv, int dim, int stride, bool ring, float theta, float eps, uint8_t* pool, const int32_t* table, int blocks, int layer, cudaStream_t stream) {
 if(T>0) {
  dspark_qkv_packed_kernel<<<dim3(T,nq+nkv),dim/2,0,stream>>>(p,q,seq,kc,vc,stride,ring,qg,kg,pos,nq,nkv,dim,theta,eps,pool,table,blocks,layer);
 }
}
void launch_dspark_ctx_packed(const __nv_bfloat16* p, const __nv_bfloat16* kg, const int32_t* seq, const int32_t* pos, uint8_t* kc, uint8_t* vc, int T, int nkv, int dim, int stride, bool ring, float theta, float eps, uint8_t* pool, const int32_t* table, int blocks, int layer, const int32_t* seq_end_pos, cudaStream_t stream) {
 if(T>0) {
  dspark_ctx_packed_kernel<<<dim3(T,nkv),dim/2,0,stream>>>(p,kg,seq,pos,kc,vc,nkv,dim,stride,ring,theta,eps,pool,table,blocks,layer,seq_end_pos);
 }
}
void launch_dspark_silu_packed(const __nv_bfloat16* p, __nv_bfloat16* out, int T, int inter, cudaStream_t stream) {
 if(T>0) dspark_silu_packed_kernel<<<dim3(T,(inter/8+255)/256),256,0,stream>>>(p,out,inter);
}

void launch_dspark_markov_add_argmax(
    const __nv_bfloat16* base_logits, int base_stride, const __nv_bfloat16* bias,
    const __nv_bfloat16* fold_bias, float* scratch_val, int32_t* scratch_id,
    float* local_max_val, int32_t* local_max_id,
    int B, int local_vocab, int vocab_offset, int unpadded_vocab_size, float softcap,
    cudaStream_t stream) {
    if (B <= 0) return;
    dspark_markov_split_kernel<<<dim3(B, 16), 256, 0, stream>>>(base_logits, base_stride, bias, fold_bias, scratch_val, scratch_id, local_vocab, vocab_offset, unpadded_vocab_size);
    dspark_markov_finish_kernel<<<B, 32, 0, stream>>>(scratch_val, scratch_id, local_max_val, local_max_id, softcap);
}

__global__ void dspark_build_tree_meta_kernel(const int32_t* parent, uint32_t* mask,
                                               int16_t* lag, int tree_size, const int32_t* cu) {
    const int qi = threadIdx.x;
    const int offset = cu ? cu[blockIdx.x] : blockIdx.x * tree_size;
    const int len = cu ? cu[blockIdx.x + 1] - offset : tree_size;
    if (qi >= len) return;
    int cur = qi;
    uint32_t bits = 0;
    while (cur >= 0) {
        bits |= uint32_t(1) << cur;
        cur = parent[offset + cur];
    }
    mask[offset + qi] = bits;
    cur = qi;
    int hist_step = 0;
    for (int l = 0; l < 3; ++l) {
        if (cur >= 0 && parent[offset + cur] >= 0) {
            cur = parent[offset + cur];
            lag[(offset + qi) * 3 + l] = static_cast<int16_t>(cur);
        } else {
            cur = -1;
            lag[(offset + qi) * 3 + l] = static_cast<int16_t>(--hist_step);
        }
    }
}

void launch_dspark_build_tree_meta(const int32_t* parent, uint32_t* mask,
                                   int16_t* lag, int B, int tree_size,
                                   cudaStream_t stream, const int32_t* cu) {
    if (B <= 0 || tree_size <= 0 || tree_size > 32) return;
    dspark_build_tree_meta_kernel<<<B, 32, 0, stream>>>(parent, mask, lag, tree_size, cu);
}


__global__ void tree_broadcast_ctx(const float* ctx, float* raw, int wp, int cols) {
    int r = blockIdx.x;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) raw[r*cols+j] = ctx[(r/wp)*cols+j];
}
void launch_dspark_broadcast_ctx(const float* ctx, float* raw, int B, int wp, int rank, cudaStream_t stream) {
    if (B > 0) tree_broadcast_ctx<<<B*wp, 256, 0, stream>>>(ctx, raw, wp, 3*rank);
}
__global__ void tree_beam_select(const float* prior,const float* logp,const int32_t* ids,const __nv_bfloat16* state,
    __nv_bfloat16* next_state,float* next_logp,int32_t* next_prev,int32_t* tokens,int32_t* parent,int32_t* depth,
    int wp,int wn,int K,int offprev,int offcur,int step) {
    int b=blockIdx.x; __shared__ int chosen[3];
    if(threadIdx.x==0) { bool used[12]={}; for(int c=0;c<wn;++c) {
        int best=-1; float bs=-INFINITY; int bi=INT_MAX;
        for(int x=0;x<wp*4;++x) {if(used[x]) continue; int p=x/4; int id=ids[(b*wp+p)*4+x%4]; float score=prior[b*wp+p]+logp[(b*wp+p)*4+x%4];
            if(best<0 || score>bs || (score==bs && (p<best/4 || (p==best/4 && id<bi)))) {best=x;bs=score;bi=id;}}
        used[best]=true; chosen[c]=best/4; int index=b*K+offcur+c;
        tokens[index]=bi;parent[index]=offprev+best/4;depth[index]=step+1;next_logp[b*wn+c]=bs;next_prev[b*wn+c]=bi;
    }} __syncthreads();
    for(int c=0;c<wn;++c) next_state[(b*wn+c)*256+threadIdx.x]=state[(b*wp+chosen[c])*256+threadIdx.x];
}
void launch_dspark_beam_select(const float* prior,const float* logp,const int32_t* ids,const __nv_bfloat16* state,
    __nv_bfloat16* next_state,float* next_logp,int32_t* next_prev,int32_t* tokens,int32_t* parent,int32_t* depth,
    int B,int wp,int wn,int K,int offprev,int offcur,int step,cudaStream_t stream) {
    if(B>0) tree_beam_select<<<B,256,0,stream>>>(prior,logp,ids,state,next_state,next_logp,next_prev,tokens,parent,depth,wp,wn,K,offprev,offcur,step);
}


__device__ __forceinline__ void insert8(float v,int id,float* a,int* ids) {
    #pragma unroll
    for(int j=0;j<8;++j) if(v>a[j] || (v==a[j] && id<ids[j])) {
        float old=a[j]; int old_id=ids[j]; a[j]=v; ids[j]=id; v=old; id=old_id;
    }
}
// Approximate shortlist: each partition retains 32 of its threads' best two.
__device__ bool top_before(float a, int ai, float b, int bi) {
    return a > b || (a == b && ai < bi);
}
__device__ void sort512(float* v, int* id) {
    int t=threadIdx.x;
    for (int size=2; size<=512; size<<=1) {
        for (int stride=size>>1; stride; stride>>=1) {
            for (int i=t; i<512; i+=256) {
                int j=i^stride;
                if(j>i) {
                    bool forward=(i&size)==0;
                    bool swap=forward ? top_before(v[j],id[j],v[i],id[i]) : top_before(v[i],id[i],v[j],id[j]);
                    if(swap) {float x=v[i];v[i]=v[j];v[j]=x;int y=id[i];id[i]=id[j];id[j]=y;}
                }
            }
            __syncthreads();
        }
    }
}
__global__ void base_topl_split(const __nv_bfloat16* base,const __nv_bfloat16* fold,float* pv,int32_t* pi,int vocab,int off,int unpadded) {
    int row=blockIdx.x, part=blockIdx.y, tid=threadIdx.x;
    float a=-INFINITY,b=-INFINITY; int ai=INT_MAX,bi=INT_MAX;
    int nv=(vocab+7)/8, begin=nv*part/16, end=nv*(part+1)/16;
    const auto* src=base+int64_t(row)*vocab;
    for(int n=begin+tid;n<end;n+=256) {
        int j=n*8; bool packed=vocab%8==0 && j+8<=vocab; int4 av{},fv{};
        if(packed){av=*reinterpret_cast<const int4*>(src+j);fv=*reinterpret_cast<const int4*>(fold+j);}
        const auto* ap=reinterpret_cast<const __nv_bfloat16*>(&av); const auto* fp=reinterpret_cast<const __nv_bfloat16*>(&fv);
        for(int k=0;k<8 && j+k<vocab && off+j+k<unpadded;++k) {
            int idx=j+k; float v=round_bf16_f32(__bfloat162float(packed?ap[k]:src[idx])+__bfloat162float(packed?fp[k]:fold[idx]));
            if(isnan(v)) continue;
            if(top_before(v,idx,a,ai)){b=a;bi=ai;a=v;ai=idx;} else if(top_before(v,idx,b,bi)){b=v;bi=idx;}
        }
    }
    __shared__ float sv[512]; __shared__ int si[512];
    sv[tid]=a;si[tid]=ai;sv[tid+256]=b;si[tid+256]=bi;__syncthreads();sort512(sv,si);
    if(tid<32){int pos=(row*16+part)*32+tid;pv[pos]=sv[tid];pi[pos]=si[tid];}
}
__global__ void base_topl_finish(const float* pv,const int32_t* pi,float* out,int32_t* ids,int L) {
    int row=blockIdx.x,t=threadIdx.x; __shared__ float sv[512]; __shared__ int si[512];
    for(int i=t;i<512;i+=256){sv[i]=pv[row*512+i];si[i]=pi[row*512+i];} __syncthreads(); sort512(sv,si);
    if(t<L){out[row*L+t]=sv[t];ids[row*L+t]=si[t]==INT_MAX?-1:si[t];}
}
void launch_dspark_base_topL(const __nv_bfloat16* base,const __nv_bfloat16* fold,float* pv,int32_t* pi,float* out,int32_t* ids,int rows,int vocab,int off,int unpadded,int L,cudaStream_t stream) {
    base_topl_split<<<dim3(rows,16),256,0,stream>>>(base,fold,pv,pi,vocab,off,unpadded);
    base_topl_finish<<<rows,256,0,stream>>>(pv,pi,out,ids,L);
}
__global__ void markov_topl(const __nv_bfloat16* latent,const __nv_bfloat16* weight,const float* bv,const int32_t* bi,float* out,int32_t* ids,int wp,int step,int L,int off,int n_markov) {
    int r=blockIdx.x,t=threadIdx.x,lane=t&31,warp=t>>5; __shared__ float lat[256],sv[64]; __shared__ int si[64];
    lat[t]=__bfloat162float(latent[r*256+t]);__syncthreads();
    float v[8];int id[8];for(int k=0;k<8;++k){v[k]=-INFINITY;id[k]=INT_MAX;}
    int row=(r/wp)*n_markov+step;
    for(int c=warp;c<L;c+=8){int ix=bi[row*L+c];if(ix<0)continue;
        int4 w=*reinterpret_cast<const int4*>(weight+int64_t(ix)*256+lane*8);const auto* p=reinterpret_cast<const __nv_bfloat16*>(&w);
        float sum=0;for(int k=0;k<8;++k)sum=fmaf(__bfloat162float(p[k]),lat[lane*8+k],sum);
        sum=warp_reduce_sum(sum);
        if(!lane){float x=round_bf16_f32(bv[row*L+c]+round_bf16_f32(sum));if(!isnan(x))insert8(x,ix+off,v,id);}
    }
    if(!lane)for(int k=0;k<8;++k){sv[warp*8+k]=v[k];si[warp*8+k]=id[k];}__syncthreads();
    if(!t){float x[8];int ix[8];for(int k=0;k<8;++k){x[k]=-INFINITY;ix[k]=INT_MAX;}for(int k=0;k<64;++k)insert8(sv[k],si[k],x,ix);for(int k=0;k<8;++k){out[r*8+k]=x[k];ids[r*8+k]=ix[k];}}
}
void launch_dspark_markov_topL_top8(const __nv_bfloat16* latent,const __nv_bfloat16* weight,const float* bv,const int32_t* bi,float* out,int32_t* ids,int B,int wp,int step,int L,int off,int n_markov,cudaStream_t stream){
    markov_topl<<<B*wp,256,0,stream>>>(latent,weight,bv,bi,out,ids,wp,step,L,off,n_markov);
}
__global__ void adaptive_split(const __nv_bfloat16* base,const __nv_bfloat16* bias,const __nv_bfloat16* fold,float* pv,int32_t* pi,int wp,int step,int vocab,int off,int unpadded,int n_markov) {
    int r=blockIdx.x,part=blockIdx.y,tid=threadIdx.x; float v[8];int id[8];for(int k=0;k<8;++k){v[k]=-INFINITY;id[k]=INT_MAX;}
    const auto* a=base+(int64_t(r/wp)*n_markov+step)*vocab;const auto* b=bias+int64_t(r)*vocab;
    int nv=(vocab+7)/8, begin=nv*part/16,end=nv*(part+1)/16;
    for(int n=begin+tid;n<end;n+=256) {int j=n*8;bool packed=(vocab%8==0 && j+8<=vocab);int4 av{},bv{},fv{};
        if(packed){av=*reinterpret_cast<const int4*>(a+j);bv=*reinterpret_cast<const int4*>(b+j);fv=*reinterpret_cast<const int4*>(fold+j);}
        const auto* ap=reinterpret_cast<const __nv_bfloat16*>(&av);const auto* bp=reinterpret_cast<const __nv_bfloat16*>(&bv);const auto* fp=reinterpret_cast<const __nv_bfloat16*>(&fv);
        #pragma unroll
        for(int k=0;k<8;++k){if(j+k>=vocab || off+j+k>=unpadded) continue; float x=round_bf16_f32(__bfloat162float(packed?bp[k]:b[j+k])+__bfloat162float(packed?fp[k]:fold[j+k]));x=round_bf16_f32(__bfloat162float(packed?ap[k]:a[j+k])+x);if(!isnan(x) && (x>v[7] || (x==v[7] && off+j+k<id[7])))insert8(x,off+j+k,v,id);}
    }
    __shared__ float sv[256][8];__shared__ int si[256][8];for(int k=0;k<8;++k){sv[tid][k]=v[k];si[tid][k]=id[k];}__syncthreads();
    for(int stride=128;stride;stride>>=1){if(tid<stride)for(int k=0;k<8;++k){if(sv[tid+stride][k]<sv[tid][7])break;insert8(sv[tid+stride][k],si[tid+stride][k],sv[tid],si[tid]);}__syncthreads();}
    if(!tid)for(int k=0;k<8;++k){pv[(r*16+part)*8+k]=sv[0][k];pi[(r*16+part)*8+k]=si[0][k];}
}
__global__ void adaptive_finish(const float* pv,const int32_t* pi,float* out,int32_t* ids) {
    if(threadIdx.x)return;int r=blockIdx.x;float v[8];int id[8];for(int k=0;k<8;++k){v[k]=-INFINITY;id[k]=INT_MAX;}
    for(int j=0;j<128;++j)insert8(pv[r*128+j],pi[r*128+j],v,id);
    for(int k=0;k<8;++k){out[r*8+k]=v[k];ids[r*8+k]=id[k];}
}
void launch_adaptive_top8(const __nv_bfloat16* a,const __nv_bfloat16* b,const __nv_bfloat16* f,float* pv,int32_t* pi,float* out,int32_t* ids,int B,int wp,int step,int vocab,int off,int unpadded,int n_markov,cudaStream_t stream) {
    if(B<=0)return;adaptive_split<<<dim3(B*wp,16),256,0,stream>>>(a,b,f,pv,pi,wp,step,vocab,off,unpadded,n_markov);adaptive_finish<<<B*wp,32,0,stream>>>(pv,pi,out,ids);
}
__global__ void adaptive_normalize(const float* in,const int32_t* ids,float* out,int32_t* outid,int n,float cap,float tau) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;float v[8],sum=0;
    for(int k=0;k<8;++k)v[k]=cap*tanhf(in[r*8+k]/cap)/tau;
    for(int k=0;k<8;++k)sum+=expf(v[k]-v[0]);float z=logf(sum);
    for(int k=0;k<8;++k){out[r*8+k]=v[k]-v[0]-z;outid[r*8+k]=ids[r*8+k];}
}
void launch_adaptive_normalize(const float* in,const int32_t* ids,float* out,int32_t* outid,int n,float cap,float tau,cudaStream_t stream) {if(n>0)adaptive_normalize<<<(n+127)/128,128,0,stream>>>(in,ids,out,outid,n,cap,tau);}
// Candidate storage uses a fixed 64-entry row; candidate 0 is the root.
__global__ void adaptive_expand(const float* prior,const float* logp,const int32_t* ids,const int32_t* beamidx,const __nv_bfloat16* st,__nv_bfloat16* nextst,float* nextscore,int32_t* nextprev,int32_t* nextidx,float* scores,int32_t* toks,int32_t* parents,int32_t* depths,int wp,int wn,int step,int offset) {
    int b=blockIdx.x;__shared__ int chosen[4];
    int children = step == 0 ? 4 : 3;
    if(!threadIdx.x){for(int p=0;p<wp;++p)for(int k=0;k<children;++k){int i=offset+p*children+k, r=b*wp+p;scores[b*64+i]=prior[r]+logp[r*8+k];toks[b*64+i]=ids[r*8+k];parents[b*64+i]=beamidx[r];depths[b*64+i]=step+1;}
        unsigned used=0;for(int c=0;c<wn;++c){int best=-1;for(int j=0;j<wp*children;++j){int ix=b*64+offset+j;if(used & (1u<<j))continue;if(best<0 || scores[ix]>scores[b*64+offset+best] || (scores[ix]==scores[b*64+offset+best] && (j/children<best/children || (j/children==best/children && toks[ix]<toks[b*64+offset+best]))))best=j;}
            used|=1u<<best;chosen[c]=best/children;nextidx[b*wn+c]=offset+best;nextscore[b*wn+c]=scores[b*64+offset+best];nextprev[b*wn+c]=toks[b*64+offset+best];}}
    __syncthreads();for(int c=0;c<wn;++c)nextst[(b*wn+c)*256+threadIdx.x]=st[(b*wp+chosen[c])*256+threadIdx.x];
}
void launch_adaptive_expand(const float* prior,const float* logp,const int32_t* ids,const int32_t* beamidx,const __nv_bfloat16* st,__nv_bfloat16* nextst,float* nextscore,int32_t* nextprev,int32_t* nextidx,float* scores,int32_t* toks,int32_t* parents,int32_t* depths,int B,int wp,int wn,int step,int offset,cudaStream_t stream) {if(B>0)adaptive_expand<<<B,256,0,stream>>>(prior,logp,ids,beamidx,st,nextst,nextscore,nextprev,nextidx,scores,toks,parents,depths,wp,wn,step,offset);}
__global__ void adaptive_select(const int32_t* toks,const int32_t* parents,const int32_t* depths,const float* scores,int32_t* out,int32_t* op,int32_t* od,int K,int cand_count) {
    __shared__ bool used[64]; __shared__ int map[64]; if(threadIdx.x)return;int b=blockIdx.x;for(int j=0;j<64;++j) used[j]=false;used[0]=true;map[0]=0;out[b*K]=toks[b*64];op[b*K]=-1;od[b*K]=0;
    for(int c=1;c<K;++c){int best=-1;for(int j=1;j<cand_count;++j){if(used[j])continue;int ix=b*64+j;if(best<0 || scores[ix]>scores[b*64+best] || (scores[ix]==scores[b*64+best] && (depths[ix]<depths[b*64+best] || (depths[ix]==depths[b*64+best] && (parents[ix]<parents[b*64+best] || (parents[ix]==parents[b*64+best] && toks[ix]<toks[b*64+best]))))))best=j;}
        used[best]=true;map[best]=c;int ix=b*64+best;out[b*K+c]=toks[ix];op[b*K+c]=map[parents[ix]];od[b*K+c]=depths[ix];}
}
void launch_adaptive_select(const int32_t* toks,const int32_t* parents,const int32_t* depths,const float* scores,int32_t* out,int32_t* op,int32_t* od,int B,int K,int cand_count,cudaStream_t stream) {if(B>0)adaptive_select<<<B,32,0,stream>>>(toks,parents,depths,scores,out,op,od,K,cand_count);}

} // namespace i2m

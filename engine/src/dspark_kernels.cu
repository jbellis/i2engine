#include "dspark_kernels.cuh"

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
    const int32_t* seq_ids, __nv_bfloat16* kc, __nv_bfloat16* vc, int stride, bool ring,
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
    const int row_width = (nq + 2*nkv)*head_dim;
    const __nv_bfloat16* ptr = packed + static_cast<int64_t>(t)*row_width + (is_q ? local_h*head_dim : (nq+local_h)*head_dim);
    int posi = positions[t];
    int64_t dst = ((static_cast<int64_t>(seq_ids[t])*stride + (ring ? posi%stride : posi))*nkv+local_h)*head_dim;
    __nv_bfloat16* output = is_q ? Q+(static_cast<int64_t>(t)*nq+local_h)*head_dim : kc+dst;
    if (!is_q && threadIdx.x < head_dim/8) reinterpret_cast<int4*>(vc+dst)[threadIdx.x] = reinterpret_cast<const int4*>(packed+static_cast<int64_t>(t)*row_width+(nq+nkv+local_h)*head_dim)[threadIdx.x];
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

    output[d] = __float2bfloat16_rn(n1 * c - n2 * s);
    output[d + half] = __float2bfloat16_rn(n2 * c + n1 * s);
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

__global__ void dspark_ctx_packed_kernel(
    const __nv_bfloat16* __restrict__ packed,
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

    const __nv_bfloat16* kin = packed + (static_cast<int64_t>(t) * 2 * nkv + h) * head_dim;
    const __nv_bfloat16* vin = packed + (static_cast<int64_t>(t) * 2 * nkv + nkv + h) * head_dim;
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
    if (d < head_dim / 8) reinterpret_cast<int4*>(vdst)[d] = reinterpret_cast<const int4*>(vin)[d];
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

void launch_dspark_qkv_packed(const __nv_bfloat16* p, __nv_bfloat16* q, const __nv_bfloat16* qg, const __nv_bfloat16* kg, const int32_t* seq, const int32_t* pos, __nv_bfloat16* kc, __nv_bfloat16* vc, int T, int nq, int nkv, int dim, int stride, bool ring, float theta, float eps, cudaStream_t stream) {
 if(T>0) dspark_qkv_packed_kernel<<<dim3(T,nq+nkv),dim/2,0,stream>>>(p,q,seq,kc,vc,stride,ring,qg,kg,pos,nq,nkv,dim,theta,eps);
}
void launch_dspark_ctx_packed(const __nv_bfloat16* p, const __nv_bfloat16* kg, const int32_t* seq, const int32_t* pos, __nv_bfloat16* kc, __nv_bfloat16* vc, int T, int nkv, int dim, int stride, bool ring, float theta, float eps, cudaStream_t stream) {
 if(T>0) dspark_ctx_packed_kernel<<<dim3(T,nkv),dim/2,0,stream>>>(p,kg,seq,pos,kc,vc,nkv,dim,stride,ring,theta,eps);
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
                                               int16_t* lag, int tree_size) {
    const int qi = threadIdx.x;
    if (qi >= tree_size) return;
    const int offset = blockIdx.x * tree_size;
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
                                   cudaStream_t stream) {
    if (B <= 0 || tree_size <= 0 || tree_size > 32) return;
    dspark_build_tree_meta_kernel<<<B, 32, 0, stream>>>(parent, mask, lag, tree_size);
}


__device__ void tree_insert(float v, int id, float* vals, int* ids) {
    for (int j = 0; j < 4; ++j) {
        if (v > vals[j] || (v == vals[j] && id < ids[j])) {
            for (int k = 3; k > j; --k) { vals[k] = vals[k-1]; ids[k] = ids[k-1]; }
            vals[j] = v; ids[j] = id; break;
        }
    }
}
__device__ void tree_lse_merge(float m, float sum, float& a, float& b) {
    if (sum == 0.f) return;
    if (b == 0.f) { a = m; b = sum; return; }
    float z = fmaxf(a, m);
    b = b * expf(a-z) + sum * expf(m-z); a = z;
}
__global__ void tree_broadcast_ctx(const float* ctx, float* raw, int wp, int cols) {
    int r = blockIdx.x;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) raw[r*cols+j] = ctx[(r/wp)*cols+j];
}
void launch_dspark_broadcast_ctx(const float* ctx, float* raw, int B, int wp, int rank, cudaStream_t stream) {
    if (B > 0) tree_broadcast_ctx<<<B*wp, 256, 0, stream>>>(ctx, raw, wp, 3*rank);
}
__global__ void tree_top4_split(const __nv_bfloat16* base, const __nv_bfloat16* bias,
    const __nv_bfloat16* fold, float* pv, int32_t* pi, float* pm, float* ps,
    int wp, int step, int vocab, int offset, int unpadded, float cap) {
    int r = blockIdx.x, split = blockIdx.y, tid = threadIdx.x;
    float vals[4] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    int ids[4] = {INT_MAX,INT_MAX,INT_MAX,INT_MAX}; float m = -INFINITY, sum = 0;
    const __nv_bfloat16* a = base + (int64_t(r/wp)*7+step)*vocab;
    const __nv_bfloat16* b = bias + int64_t(r)*vocab;
    int vecs = (vocab+7)/8, begin = (vecs*split)/16, end = (vecs*(split+1))/16;
    for (int vec = begin + tid; vec < end; vec += blockDim.x) {
        int j=vec*8; bool packed=j+8<=vocab && (vocab%8)==0;
        int4 av{}, bv{}, fv{};
        if (packed) { av=*reinterpret_cast<const int4*>(a+j); bv=*reinterpret_cast<const int4*>(b+j); fv=*reinterpret_cast<const int4*>(fold+j); }
        const auto* aa=reinterpret_cast<const __nv_bfloat16*>(&av); const auto* bb=reinterpret_cast<const __nv_bfloat16*>(&bv); const auto* ff=reinterpret_cast<const __nv_bfloat16*>(&fv);
        for(int x=0;x<8 && j+x<vocab;++x) {
            int id=offset+j+x; if(id>=unpadded) continue;
            float bv0=round_bf16_f32(__bfloat162float(packed?bb[x]:b[j+x])+__bfloat162float(packed?ff[x]:fold[j+x]));
            float v=cap*tanhf(round_bf16_f32(__bfloat162float(packed?aa[x]:a[j+x])+bv0)/cap);
            if(isnan(v)) continue;
            tree_insert(v,id,vals,ids);
            if(v>m) { sum=sum*expf(m-v)+1.f; m=v; } else if(v>-1e30f) sum+=expf(v-m);
        }
    }
    __shared__ float sv[256][4], sm[256], ss[256]; __shared__ int si[256][4];
    for(int k=0;k<4;++k) { sv[tid][k]=vals[k]; si[tid][k]=ids[k]; } sm[tid]=m; ss[tid]=sum; __syncthreads();
    for(int stride=128;stride;stride>>=1) { if(tid<stride) {
        for(int k=0;k<4;++k) tree_insert(sv[tid+stride][k],si[tid+stride][k],sv[tid],si[tid]);
        tree_lse_merge(sm[tid+stride],ss[tid+stride],sm[tid],ss[tid]);
    } __syncthreads(); }
    if(tid==0) { int x=r*16+split; for(int k=0;k<4;++k) { pv[x*4+k]=sv[0][k]; pi[x*4+k]=si[0][k]; } pm[x]=sm[0]; ps[x]=ss[0]; }
}
__global__ void tree_top4_finish(const float* pv, const int32_t* pi, const float* pm, const float* ps,
    float* outv, int32_t* outi, float* outm, float* outs) {
    if(threadIdx.x) return; int r=blockIdx.x; float v[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    int id[4]={INT_MAX,INT_MAX,INT_MAX,INT_MAX}; float m=-INFINITY, sum=0;
    for(int j=0;j<16;++j) { int x=r*16+j; for(int k=0;k<4;++k) tree_insert(pv[x*4+k],pi[x*4+k],v,id); tree_lse_merge(pm[x],ps[x],m,sum); }
    for(int k=0;k<4;++k) {outv[r*4+k]=v[k]; outi[r*4+k]=id[k];} outm[r]=m; outs[r]=sum;
}
void launch_dspark_markov_top4_lse(const __nv_bfloat16* base,const __nv_bfloat16* bias,const __nv_bfloat16* fold,
    float* pv,int32_t* pi,float* pm,float* ps,float* v,int32_t* id,float* m,float* sum,
    int B,int wp,int step,int vocab,int offset,int unpadded,float cap,cudaStream_t stream) {
    if(B<=0) return; tree_top4_split<<<dim3(B*wp,16),256,0,stream>>>(base,bias,fold,pv,pi,pm,ps,wp,step,vocab,offset,unpadded,cap);
    tree_top4_finish<<<B*wp,32,0,stream>>>(pv,pi,pm,ps,v,id,m,sum);
}
__global__ void tree_finalize_local(const float* v,const int32_t* id,const float* m,const float* sum,float* out,int32_t* outid,int n) {
    int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=n) return; float lse=m[r]+logf(sum[r]);
    for(int k=0;k<4;++k) {out[r*4+k]=v[r*4+k]-lse; outid[r*4+k]=id[r*4+k];}
}
void launch_dspark_top4_lse_finalize_local(const float* v,const int32_t* id,const float* m,const float* sum,float* out,int32_t* outid,int n,cudaStream_t stream) {
    if(n>0) tree_finalize_local<<<(n+127)/128,128,0,stream>>>(v,id,m,sum,out,outid,n);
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


__device__ void insert8(float v,int id,float* a,int* ids) {
    for(int j=0;j<8;++j) if(v>a[j] || (v==a[j] && id<ids[j])) {for(int k=7;k>j;--k){a[k]=a[k-1];ids[k]=ids[k-1];}a[j]=v;ids[j]=id;break;}
}
__global__ void adaptive_split(const __nv_bfloat16* base,const __nv_bfloat16* bias,const __nv_bfloat16* fold,float* pv,int32_t* pi,int wp,int step,int vocab,int off,int unpadded) {
    int r=blockIdx.x,part=blockIdx.y,tid=threadIdx.x; float v[8];int id[8];for(int k=0;k<8;++k){v[k]=-INFINITY;id[k]=INT_MAX;}
    const auto* a=base+(int64_t(r/wp)*7+step)*vocab;const auto* b=bias+int64_t(r)*vocab;
    int nv=(vocab+7)/8, begin=nv*part/16,end=nv*(part+1)/16;
    for(int n=begin+tid;n<end;n+=256) {int j=n*8;bool packed=(vocab%8==0 && j+8<=vocab);int4 av{},bv{},fv{};
        if(packed){av=*reinterpret_cast<const int4*>(a+j);bv=*reinterpret_cast<const int4*>(b+j);fv=*reinterpret_cast<const int4*>(fold+j);}
        const auto* ap=reinterpret_cast<const __nv_bfloat16*>(&av);const auto* bp=reinterpret_cast<const __nv_bfloat16*>(&bv);const auto* fp=reinterpret_cast<const __nv_bfloat16*>(&fv);
        for(int k=0;k<8 && j+k<vocab && off+j+k<unpadded;++k){float x=round_bf16_f32(__bfloat162float(packed?bp[k]:b[j+k])+__bfloat162float(packed?fp[k]:fold[j+k]));x=round_bf16_f32(__bfloat162float(packed?ap[k]:a[j+k])+x);if(!isnan(x))insert8(x,off+j+k,v,id);}
    }
    __shared__ float sv[256][8];__shared__ int si[256][8];for(int k=0;k<8;++k){sv[tid][k]=v[k];si[tid][k]=id[k];}__syncthreads();
    for(int stride=128;stride;stride>>=1){if(tid<stride)for(int k=0;k<8;++k)insert8(sv[tid+stride][k],si[tid+stride][k],sv[tid],si[tid]);__syncthreads();}
    if(!tid)for(int k=0;k<8;++k){pv[(r*16+part)*8+k]=sv[0][k];pi[(r*16+part)*8+k]=si[0][k];}
}
__global__ void adaptive_finish(const float* pv,const int32_t* pi,float* out,int32_t* ids) {
    if(threadIdx.x)return;int r=blockIdx.x;float v[8];int id[8];for(int k=0;k<8;++k){v[k]=-INFINITY;id[k]=INT_MAX;}
    for(int j=0;j<128;++j)insert8(pv[r*128+j],pi[r*128+j],v,id);
    for(int k=0;k<8;++k){out[r*8+k]=v[k];ids[r*8+k]=id[k];}
}
void launch_adaptive_top8(const __nv_bfloat16* a,const __nv_bfloat16* b,const __nv_bfloat16* f,float* pv,int32_t* pi,float* out,int32_t* ids,int B,int wp,int step,int vocab,int off,int unpadded,cudaStream_t stream) {
    if(B<=0)return;adaptive_split<<<dim3(B*wp,16),256,0,stream>>>(a,b,f,pv,pi,wp,step,vocab,off,unpadded);adaptive_finish<<<B*wp,32,0,stream>>>(pv,pi,out,ids);
}
__global__ void adaptive_normalize(const float* in,const int32_t* ids,float* out,int32_t* outid,int n,float cap,float tau) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;float v[8],sum=0;
    for(int k=0;k<8;++k)v[k]=cap*tanhf(in[r*8+k]/cap)/tau;
    for(int k=0;k<8;++k)sum+=expf(v[k]-v[0]);float z=logf(sum);
    for(int k=0;k<8;++k){out[r*8+k]=v[k]-v[0]-z;outid[r*8+k]=ids[r*8+k];}
}
void launch_adaptive_normalize(const float* in,const int32_t* ids,float* out,int32_t* outid,int n,float cap,float tau,cudaStream_t stream) {if(n>0)adaptive_normalize<<<(n+127)/128,128,0,stream>>>(in,ids,out,outid,n,cap,tau);}
// Candidate storage uses a fixed 40-entry row; candidate 0 is the root.
__global__ void adaptive_expand(const float* prior,const float* logp,const int32_t* ids,const int32_t* beamidx,const __nv_bfloat16* st,__nv_bfloat16* nextst,float* nextscore,int32_t* nextprev,int32_t* nextidx,float* scores,int32_t* toks,int32_t* parents,int32_t* depths,int wp,int wn,int step,int offset) {
    int b=blockIdx.x;__shared__ int chosen[3];
    if(!threadIdx.x){for(int p=0;p<wp;++p)for(int k=0;k<3;++k){int i=offset+p*3+k, r=b*wp+p;scores[b*40+i]=prior[r]+logp[r*8+k];toks[b*40+i]=ids[r*8+k];parents[b*40+i]=beamidx[r];depths[b*40+i]=step+1;}
        bool used[9]={};for(int c=0;c<wn;++c){int best=-1;for(int j=0;j<wp*3;++j){int ix=b*40+offset+j;if(used[j])continue;if(best<0 || scores[ix]>scores[b*40+offset+best] || (scores[ix]==scores[b*40+offset+best] && (j/3<best/3 || (j/3==best/3 && toks[ix]<toks[b*40+offset+best]))))best=j;}
            used[best]=true;chosen[c]=best/3;nextidx[b*wn+c]=offset+best;nextscore[b*wn+c]=scores[b*40+offset+best];nextprev[b*wn+c]=toks[b*40+offset+best];}}
    __syncthreads();for(int c=0;c<wn;++c)nextst[(b*wn+c)*256+threadIdx.x]=st[(b*wp+chosen[c])*256+threadIdx.x];
}
void launch_adaptive_expand(const float* prior,const float* logp,const int32_t* ids,const int32_t* beamidx,const __nv_bfloat16* st,__nv_bfloat16* nextst,float* nextscore,int32_t* nextprev,int32_t* nextidx,float* scores,int32_t* toks,int32_t* parents,int32_t* depths,int B,int wp,int wn,int step,int offset,cudaStream_t stream) {if(B>0)adaptive_expand<<<B,256,0,stream>>>(prior,logp,ids,beamidx,st,nextst,nextscore,nextprev,nextidx,scores,toks,parents,depths,wp,wn,step,offset);}
__global__ void adaptive_select(const int32_t* toks,const int32_t* parents,const int32_t* depths,const float* scores,int32_t* out,int32_t* op,int32_t* od,int K) {
    if(threadIdx.x)return;int b=blockIdx.x;bool used[40]={};int map[40];used[0]=true;map[0]=0;out[b*K]=toks[b*40];op[b*K]=-1;od[b*K]=0;
    for(int c=1;c<K;++c){int best=-1;for(int j=1;j<37;++j){if(used[j])continue;int ix=b*40+j;if(best<0 || scores[ix]>scores[b*40+best] || (scores[ix]==scores[b*40+best] && (depths[ix]<depths[b*40+best] || (depths[ix]==depths[b*40+best] && (parents[ix]<parents[b*40+best] || (parents[ix]==parents[b*40+best] && toks[ix]<toks[b*40+best]))))))best=j;}
        used[best]=true;map[best]=c;int ix=b*40+best;out[b*K+c]=toks[ix];op[b*K+c]=map[parents[ix]];od[b*K+c]=depths[ix];}
}
void launch_adaptive_select(const int32_t* toks,const int32_t* parents,const int32_t* depths,const float* scores,int32_t* out,int32_t* op,int32_t* od,int B,int K,cudaStream_t stream) {if(B>0)adaptive_select<<<B,32,0,stream>>>(toks,parents,depths,scores,out,op,od,K);}

} // namespace i2m

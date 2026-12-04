#include "kernels_attn.cuh"
#include "fp4_fp8_ptx.cuh"
#include <algorithm>
#include <cmath>
#include <math_constants.h>
#include <cstdint>
#include <atomic>
#include <mutex>

namespace i2m {
namespace {
constexpr int BQ = 8, BK = 16, STRIDE = 132;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_ca_16(void* dst, const void* src, int bytes) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// FP8 stages occupy the unused second BF16 tile; each row has eight 16-byte chunks.
__device__ __forceinline__ void issue_global_tile_fp8_async(const AttentionParams& p, int b, int kvh, int base,
                                                              int n, uint8_t (*sk)[128], uint8_t (*sv)[128]) {
    int dim=p.local_kv_heads*128;
    int blk=p.block_table[size_t(p.seq_ids[b])*p.max_blocks_per_seq+(base>>5)];
    const uint8_t* kp=reinterpret_cast<const uint8_t*>(p.global_kv_pool)+
        ((size_t(blk)*p.global_kv_planes+p.global_layer_idx*2)*32+(base&31))*dim+kvh*128;
    const uint8_t* vp=kp+size_t(32)*dim;
    for (int i=threadIdx.x; i<n*8; i+=blockDim.x) {
        int kr=i>>3, col=(i&7)*16;
        cp_async_cg_16(&sk[kr][col],kp+size_t(kr)*dim+col);
        cp_async_cg_16(&sv[kr][col],vp+size_t(kr)*dim+col);
    }
    cp_async_commit();
}

__device__ __forceinline__ void unpack_global_tile_fp8(int n, const uint8_t (*sk_fp8)[128],
                                                         const uint8_t (*sv_fp8)[128],
                                                         __nv_bfloat16 (*sk)[136], __nv_bfloat16 (*sv)[136]) {
    for (int i=threadIdx.x; i<n*16; i+=blockDim.x) {
        int kr=i>>4, col=(i&15)*8;
        *reinterpret_cast<uint4*>(&sk[kr][col])=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(&sk_fp8[kr][col]));
        *reinterpret_cast<uint4*>(&sv[kr][col])=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(&sv_fp8[kr][col]));
    }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* ptr) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* ptr) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}


__device__ __forceinline__ const uint8_t* kv_address_fp8(const AttentionParams& p, int b, int pos, int head, int col, bool value) {
    const int dim = p.local_kv_heads * 128;
    if (p.global_layer_idx >= 0) {
        int block = p.block_table[size_t(p.seq_ids[b]) * p.max_blocks_per_seq + pos / 32];
        return reinterpret_cast<const uint8_t*>(p.global_kv_pool) + ((size_t(block) * p.global_kv_planes + p.global_layer_idx * 2 + int(value)) * 32 + pos % 32) * dim + head * 128 + col;
    }
    if (p.k_cur && pos >= p.start_pos[b])
        return reinterpret_cast<const uint8_t*>(value ? p.v_cur : p.k_cur) + size_t(p.cu_seqlens_q[b] + pos - p.start_pos[b]) * dim + head * 128 + col;
    int index = p.is_ring ? pos % p.kv_stride : pos;
    return reinterpret_cast<const uint8_t*>(value ? p.v_cache : p.k_cache) + (size_t(p.seq_ids[b]) * p.kv_stride + index) * dim + head * 128 + col;
}

__device__ __forceinline__ void issue_any_tile_fp8_async(const AttentionParams& p, int b, int kvh, int base,
                                                           int n, uint8_t (*sk)[128], uint8_t (*sv)[128]) {
    for (int i=threadIdx.x; i<n*8; i+=blockDim.x) {
        int kr=i>>3, col=(i&7)*16, pos=base+kr;
        cp_async_cg_16(&sk[kr][col],kv_address_fp8(p,b,pos,kvh,col,false));
        cp_async_cg_16(&sv[kr][col],kv_address_fp8(p,b,pos,kvh,col,true));
    }
    cp_async_commit();
}

__device__ __forceinline__ void unpack_any_tile_fp8(int n, const uint8_t (*sk_fp8)[128],
                                                      const uint8_t (*sv_fp8)[128],
                                                      __nv_bfloat16 (*sk)[136], __nv_bfloat16 (*sv)[136]) {
    for (int i=threadIdx.x; i<16*16; i+=blockDim.x) {
        int kr=i>>4, col=(i&15)*8;
        uint4 k=make_uint4(0,0,0,0), v=k;
        if (kr<n) {
            k=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(&sk_fp8[kr][col]));
            v=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(&sv_fp8[kr][col]));
        }
        *reinterpret_cast<uint4*>(&sk[kr][col])=k;
        *reinterpret_cast<uint4*>(&sv[kr][col])=v;
    }
}

__device__ __forceinline__ float4 unpack(uint2 x) {
    return make_float4(__bfloat162float(__ushort_as_bfloat16(x.x & 0xffff)),
                       __bfloat162float(__ushort_as_bfloat16(x.x >> 16)),
                       __bfloat162float(__ushort_as_bfloat16(x.y & 0xffff)),
                       __bfloat162float(__ushort_as_bfloat16(x.y >> 16)));
}
__device__ __forceinline__ uint2 pack(float4 x) {
    return make_uint2(unsigned(__bfloat16_as_ushort(__float2bfloat16(x.x))) |
                      (unsigned(__bfloat16_as_ushort(__float2bfloat16(x.y))) << 16),
                      unsigned(__bfloat16_as_ushort(__float2bfloat16(x.z))) |
                      (unsigned(__bfloat16_as_ushort(__float2bfloat16(x.w))) << 16));
}
__device__ __forceinline__ void mma_attn(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, float c0, float c1, float c2, float c3) {
    mma_f16_m16n8k16(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,c0,c1,c2,c3);
}
__device__ __forceinline__ uint32_t pack_probs_attn(float a, float b) {
    return pack_probs_f16(a, b);
}

__device__ __forceinline__ void output(AttentionParams p, int t, int h,
                                       int lane, float m, float l, float4 o) {
    constexpr bool draft = false;
    float4 v = make_float4(0, 0, 0, 0);
    int64_t idx = (int64_t(t) * p.local_q_heads + h) * 128 + lane * 4;
    if (l > 0) {
        v = make_float4(o.x / l, o.y / l, o.z / l, o.w / l);
        { v.x *= p.kv_v_inv_scale; v.y *= p.kv_v_inv_scale; v.z *= p.kv_v_inv_scale; v.w *= p.kv_v_inv_scale; }
        if (!draft) {
            float lse = m + logf(l);
            float sink = __bfloat162float(p.sink[int64_t(t) * p.local_q_heads + h]);
            float factor = 1.0f / (1.0f + expf(sink - lse));
            v.x *= factor; v.y *= factor; v.z *= factor; v.w *= factor;
            float4 gate = unpack(*reinterpret_cast<const uint2*>(p.gate + idx));
            v.x *= 1.0f / (1.0f + expf(-gate.x));
            v.y *= 1.0f / (1.0f + expf(-gate.y));
            v.z *= 1.0f / (1.0f + expf(-gate.z));
            v.w *= 1.0f / (1.0f + expf(-gate.w));
        }
    }
    *reinterpret_cast<uint2*>(p.out + idx) = pack(v);
}

__global__ void attention_partial(AttentionParams p, int splits, float* tmp) {
    constexpr bool draft = false;
    int b = blockIdx.y / p.local_kv_heads, kvh = blockIdx.y % p.local_kv_heads;
    int qstart = blockIdx.x * BQ, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int qlen = p.cu_seqlens_q[b + 1] - p.cu_seqlens_q[b];
    if (qstart >= qlen) return; // Uniform across the block.
    int qi = qstart + warp, t = p.cu_seqlens_q[b] + qi;
    bool valid = qi < qlen;
    int pos = p.start_pos[b] + qi;
    int first = p.is_local ? max(0, (draft ? p.start_pos[b] - 1024 : pos - 1023)) : 0;
    int last = draft ? p.start_pos[b] + 7 : pos;
    int blk_first = p.is_local ? max(0, p.start_pos[b] + (draft ? -1024 : qstart - 1023)) : 0;
    int blk_last = draft ? p.start_pos[b] + 7 : p.start_pos[b] + min(qstart + BQ, qlen) - 1;
    int count = blk_last - blk_first + 1, split = blockIdx.z;
    int begin = blk_first + int(int64_t(count) * split / splits);
    int end = blk_first + int(int64_t(count) * (split + 1) / splits);
    if (splits > 1 && p.global_layer_idx >= 0 && blk_first == 0 && count >= splits * 32) {
        int num_pages = (count + 31) / 32;
        begin = int(int64_t(num_pages) * split / splits) * 32;
        end = min(blk_last + 1, int(int64_t(num_pages) * (split + 1) / splits) * 32);
    }
    float4 q[3], o[3]; float m[3], l[3], r[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = kvh * 3 + g;
        q[g] = valid ? unpack(*reinterpret_cast<const uint2*>(p.q + (int64_t(t)*p.local_q_heads+h)*128 + lane*4)) : make_float4(0,0,0,0);
        const float q_scale = 0.12751743082469005f * p.kv_k_inv_scale;
        q[g].x *= q_scale; q[g].y *= q_scale;
        q[g].z *= q_scale; q[g].w *= q_scale;
        r[g] = valid && !draft && lane < 16 ? __bfloat162float(p.r[(int64_t(t)*p.local_q_heads+h)*16+lane]) : 0;
        o[g] = make_float4(0,0,0,0); m[g] = -CUDART_INF_F; l[g] = 0;
    }
    __shared__ __align__(16) uint8_t ks[BK * 128], vs[BK * 128];
    for (int base = begin; base < end; base += BK) {
        int nk = min(BK, end - base);
        for (int i = threadIdx.x; i < nk * 16; i += blockDim.x) {
            int k = base + i / 16;
            {
                reinterpret_cast<uint2*>(ks)[i] = *reinterpret_cast<const uint2*>(kv_address_fp8(p,b,k,kvh,(i%16)*8,false));
                reinterpret_cast<uint2*>(vs)[i] = *reinterpret_cast<const uint2*>(kv_address_fp8(p,b,k,kvh,(i%16)*8,true));
            }
        }
        __syncthreads();
        for (int kk = 0; kk < nk; ++kk) {
            int k = base + kk;
            if (valid && k >= first && k <= last) {
                float4 key, value;
                {
                    key = fp8x4_e4m3_to_float4(*reinterpret_cast<const uint32_t*>(ks+kk*128+lane*4));
                    value = fp8x4_e4m3_to_float4(*reinterpret_cast<const uint32_t*>(vs+kk*128+lane*4));
                }
                float rp = !draft && pos-k < 1024 && lane < 16 ? __bfloat162float(p.rel_proj[(pos-k)*16+lane]) : 0;
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float dot = q[g].x*key.x + q[g].y*key.y + q[g].z*key.z + q[g].w*key.w;
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(FULL, dot, d);
                    float score = dot;
                    if (!draft && pos-k < 1024) {
                        float bias = r[g]*rp;
                        #pragma unroll
                        for (int d = 8; d > 0; d >>= 1) bias += __shfl_xor_sync(FULL, bias, d);
                        score += __shfl_sync(FULL, bias, 0) * 1.4426950408889634f;
                    }
                    float nm = fmaxf(m[g], score), a = exp2f(m[g]-nm), z = exp2f(score-nm);
                    o[g].x = o[g].x*a+z*value.x; o[g].y = o[g].y*a+z*value.y;
                    o[g].z = o[g].z*a+z*value.z; o[g].w = o[g].w*a+z*value.w;
                    l[g] = l[g]*a+z; m[g] = nm;
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            int h = kvh*3+g;
            m[g] = l[g] > 0 ? m[g]*0.6931471805599453f : -CUDART_INF_F;
            if (splits == 1) output(p, t, h, lane, m[g], l[g], o[g]);
            else {
                int64_t off = ((int64_t(t)*p.local_q_heads+h)*splits+split)*STRIDE;
                *reinterpret_cast<float4*>(tmp+off+lane*4) = o[g];
                if (lane == 0) { tmp[off+128] = m[g]; tmp[off+129] = l[g]; }
            }
        }
    }
}
// Compute a 32 x N relative-bias tile. Each warp owns 16 query rows.
__device__ __forceinline__ void relative_mma(const __nv_bfloat16 (*r)[16],
        const __nv_bfloat16 (*rp)[16], float* out, int cols) {
    int warp=threadIdx.x/32, lane=threadIdx.x%32, gid=lane/4, tg=lane%4;
    int row0=warp*16+gid, row1=row0+8;
    uint32_t a0=*reinterpret_cast<const uint32_t*>(&r[row0][tg*2]);
    uint32_t a1=*reinterpret_cast<const uint32_t*>(&r[row1][tg*2]);
    uint32_t a2=*reinterpret_cast<const uint32_t*>(&r[row0][tg*2+8]);
    uint32_t a3=*reinterpret_cast<const uint32_t*>(&r[row1][tg*2+8]);
    for (int col=0; col<cols; col+=8) {
        uint32_t b0=*reinterpret_cast<const uint32_t*>(&rp[col+gid][tg*2]);
        uint32_t b1=*reinterpret_cast<const uint32_t*>(&rp[col+gid][tg*2+8]);
        float x0=0,x1=0,x2=0,x3=0;
        mma_bf16_m16n8k16(x0,x1,x2,x3,a0,a1,a2,a3,b0,b1,x0,x1,x2,x3);
        out[row0*cols+col+tg*2]=x0; out[row0*cols+col+tg*2+1]=x1;
        out[row1*cols+col+tg*2]=x2; out[row1*cols+col+tg*2+1]=x3;
    }
}
__device__ __forceinline__ int seq_eff_splits(const AttentionParams& p, int b, int qstart, int qlen, int splits) {
    constexpr bool draft = false;
    if (splits <= 1 || p.global_layer_idx < 0) return splits;
    bool tree = !draft && p.tree_mask != nullptr;
    int blk_last = draft ? (p.start_pos[b] + 7) : (p.start_pos[b] + (tree ? qlen : min(qstart + BQ, qlen)) - 1);
    int count = blk_last + 1;
    return max(1, min(splits, (count + 1023) / 1024));
}

// Two warps cover eight tokens and their three grouped query heads.
__global__ void attention_tensor(AttentionParams p, int splits, float* tmp) {
    constexpr bool draft = false;
    __shared__ __align__(16) __nv_bfloat16 sq[32][136], skbuf[2][16][136], svbuf[2][16][136];
    __shared__ __align__(16) __nv_bfloat16 sr[32][16], srp[24][16];
    __shared__ __align__(16) __nv_bfloat16 srp_tree[8][16];
    __shared__ float rel[32][24], rel_tree[32][8];
    int b = blockIdx.y / p.local_kv_heads, kvh = blockIdx.y % p.local_kv_heads;
    int qstart = blockIdx.x * BQ, qlen = p.cu_seqlens_q[b+1] - p.cu_seqlens_q[b];
    if (qstart >= qlen) return;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, gid = lane / 4, tg = lane % 4;
    int split = blockIdx.z;
    int eff_splits = seq_eff_splits(p, b, qstart, qlen, splits);
    if (split >= eff_splits) return;
    bool tree = !draft && p.tree_mask != nullptr;
    int blk_first = p.is_local ? max(0, p.start_pos[b] + (draft ? -1024 : (tree ? 0 : qstart) - 1023)) : 0;
    int blk_last = draft ? p.start_pos[b] + 7 : p.start_pos[b] + (tree ? qlen : min(qstart + BQ, qlen)) - 1;
    int count = blk_last - blk_first + 1;
    int begin = blk_first + int(int64_t(count) * split / eff_splits);
    int end = blk_first + int(int64_t(count) * (split + 1) / eff_splits);
    if (eff_splits > 1 && p.global_layer_idx >= 0 && blk_first == 0 && count >= eff_splits * 32) {
        int num_pages = (count + 31) / 32;
        begin = int(int64_t(num_pages) * split / eff_splits) * 32;
        end = min(blk_last + 1, int(int64_t(num_pages) * (split + 1) / eff_splits) * 32);
    }
    for (int i = tid; i < 32 * 16; i += 64) {
        int row = i / 16, col = i % 16, qi = qstart + row / 3;
        uint4 v = make_uint4(0,0,0,0);
        if (row < 24 && qi < qlen) {
            int t = p.cu_seqlens_q[b] + qi, h = kvh * 3 + row % 3;
            v = *reinterpret_cast<const uint4*>(p.q + (int64_t(t)*p.local_q_heads+h)*128 + col*8);
        }
        v = bf16x8_to_f16x8(v);
        *reinterpret_cast<uint4*>(&sq[row][col*8]) = v;
    }
    if (!draft) for (int i = tid; i < 32 * 2; i += 64) {
        int row = i / 2, qi = qstart + row / 3;
        uint4 v = make_uint4(0,0,0,0);
        if (row < 24 && qi < qlen) {
            int t = p.cu_seqlens_q[b] + qi, h = kvh*3 + row%3;
            v = *reinterpret_cast<const uint4*>(p.r + (int64_t(t)*p.local_q_heads+h)*16 + (i%2)*8);
        }
        *reinterpret_cast<uint4*>(&sr[row][(i%2)*8]) = v;
    }
    if (tree) for (int i = tid; i < 8 * 2; i += 64) {
        *reinterpret_cast<uint4*>(&srp_tree[i / 2][(i % 2) * 8]) =
            *reinterpret_cast<const uint4*>(p.rel_proj + (i / 2) * 16 + (i % 2) * 8);
    }
    __syncthreads();
    if (tree) relative_mma(sr, srp_tree, &rel_tree[0][0], 8);
    __syncthreads();
    float o[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, l[2] = {0,0};
    int rows[2] = {warp*16+gid, warp*16+gid+8};
    const float scale = 0.08838834764831845f * 1.4426950408889634f * p.kv_k_inv_scale;
    constexpr float log2e = 1.4426950408889634f;
    int far_end=begin;
    int far_limit=draft ? (p.start_pos[b]-1) : (p.start_pos[b]-1024);
    if (!p.is_local && p.global_layer_idx >= 0 && (begin & 15) == 0 && far_limit >= begin+15 && end >= begin+16) {
        int max_far=min(end,far_limit+1);
        far_end=begin+((max_far-begin)&~15);
    }
    auto sk_fp8=reinterpret_cast<uint8_t (*)[16][128]>(skbuf[1]);
    auto sv_fp8=reinterpret_cast<uint8_t (*)[16][128]>(svbuf[1]);
    if (far_end>begin) {
        issue_global_tile_fp8_async(p,b,kvh,begin,16,sk_fp8[0],sv_fp8[0]);
        cp_async_wait0();
        __syncthreads();
    }
    for (int base=begin; base<far_end; base+=16) {
        int stage=((base-begin)/16)&1;
        auto sk=skbuf[0];
        auto sv=svbuf[0];
        {
            if (base+16<far_end) issue_global_tile_fp8_async(p,b,kvh,base+16,16,sk_fp8[1-stage],sv_fp8[1-stage]);
            unpack_global_tile_fp8(16,sk_fp8[stage],sv_fp8[stage],sk,sv);
            __syncthreads();
        }
        float s[2][4] = {};
        #pragma unroll
        for (int d=0; d<128; d+=16) {
            uint32_t a0,a1,a2,a3;
            ldmatrix_x4(a0,a1,a2,a3,&sq[warp*16+(lane%16)][d+(lane/16)*8]);
            #pragma unroll
            for (int half=0; half<2; half+=2) {
                uint32_t b0,b1,b2,b3;
                ldmatrix_x4(b0,b1,b2,b3,&sk[half*8+(lane/16)*8+(lane%8)][d+((lane/8)%2)*8]);
                mma_attn(s[half][0],s[half][1],s[half][2],s[half][3],a0,a1,a2,a3,b0,b1,s[half][0],s[half][1],s[half][2],s[half][3]);
                mma_attn(s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3],a0,a1,a2,a3,b2,b3,s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3]);
            }
        }
        #pragma unroll
        for (int h=0;h<2;++h) for (int j=0;j<4;++j) s[h][j]*=scale;
        float prob[2][4];
        #pragma unroll
        for (int row=0;row<2;++row) {
            int ix=row*2;
            float rm=fmaxf(fmaxf(s[0][ix],s[0][ix+1]),fmaxf(s[1][ix],s[1][ix+1]));
            rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,1)); rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,2));
            float ps=0;
            float nm=fmaxf(m[row],rm);
            float alpha=(base > begin) ? exp2f(m[row]-nm) : 0.0f;
            l[row]*=alpha;
            #pragma unroll
            for (int dt=0;dt<16;++dt) { o[dt][ix]*=alpha; o[dt][ix+1]*=alpha; }
            #pragma unroll
            for (int j=0;j<4;++j) { prob[row][j]=exp2f(s[j/2][ix+j%2]-nm); ps+=prob[row][j]; }
            ps+=__shfl_xor_sync(FULL,ps,1); ps+=__shfl_xor_sync(FULL,ps,2);
            l[row]+=ps; m[row]=nm;
        }
        uint32_t a0=pack_probs_attn(prob[0][0],prob[0][1]);
        uint32_t a1=pack_probs_attn(prob[1][0],prob[1][1]);
        uint32_t a2=pack_probs_attn(prob[0][2],prob[0][3]);
        uint32_t a3=pack_probs_attn(prob[1][2],prob[1][3]);
        #pragma unroll
        for (int dt=0;dt<16;dt+=2) {
            uint32_t b0,b1,b2,b3;
            ldmatrix_x4_trans(b0,b1,b2,b3,&sv[lane%16][(dt+lane/16)*8]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a0,a1,a2,a3,b0,b1,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
            mma_attn(o[dt+1][0],o[dt+1][1],o[dt+1][2],o[dt+1][3],a0,a1,a2,a3,b2,b3,o[dt+1][0],o[dt+1][1],o[dt+1][2],o[dt+1][3]);
        }
        if (base+16<far_end) { cp_async_wait0(); __syncthreads(); }
    }
    if (far_end>begin && far_end<end) __syncthreads();
    if (far_end < end) {
    int qis[2], depths[2], positions[2], firsts[2], lasts[2];
    uint32_t masks[2];
    #pragma unroll
    for (int row=0; row<2; ++row) {
        int qi=qstart+rows[row]/3;
        qis[row]=qi;
        depths[row]=tree && qi<qlen ? p.tree_depth[p.cu_seqlens_q[b]+qi] : qi;
        masks[row]=tree && qi<qlen ? p.tree_mask[p.cu_seqlens_q[b]+qi] : 0;
        positions[row]=p.start_pos[b]+depths[row];
        firsts[row]=p.is_local ? max(0,draft ? p.start_pos[b]-1024 : positions[row]-1023) : 0;
        lasts[row]=draft ? p.start_pos[b]+7 : positions[row];
    }
    issue_any_tile_fp8_async(p,b,kvh,far_end,min(16,end-far_end),sk_fp8[0],sv_fp8[0]);
    cp_async_wait0(); __syncthreads();
    for (int base=far_end; base<end; base+=16) {
        auto sk=skbuf[0]; auto sv=svbuf[0];
        int nk=min(16,end-base), dlo=p.start_pos[b]+(tree ? 0 : qstart)-(base+15);
        int stage=((base-far_end)/16)&1;
        if (base+16<end) issue_any_tile_fp8_async(p,b,kvh,base+16,min(16,end-base-16),sk_fp8[1-stage],sv_fp8[1-stage]);
        unpack_any_tile_fp8(nk,sk_fp8[stage],sv_fp8[stage],sk,sv);
        bool need_rel = !draft && dlo < 1024 && dlo+22 >= 0;
        if (need_rel) for (int i = tid; i < 24*2; i += 64) {
            int dr = i/2, dist = dlo+dr;
            uint4 v = make_uint4(0,0,0,0);
            if (dr < 23 && dist >= 0 && dist < 1024) v = *reinterpret_cast<const uint4*>(p.rel_proj+dist*16+(i%2)*8);
            *reinterpret_cast<uint4*>(&srp[dr][(i%2)*8]) = v;
        }
        __syncthreads();
        if (need_rel) {
            relative_mma(sr, srp, &rel[0][0], 24);
            __syncthreads();
        }
        float s[2][4] = {};
        #pragma unroll
        for (int d=0; d<128; d+=16) {
            uint32_t a0,a1,a2,a3;
            ldmatrix_x4(a0,a1,a2,a3,&sq[warp*16+(lane%16)][d+(lane/16)*8]);
            #pragma unroll
            for (int half=0; half<2; half+=2) {
                uint32_t b0,b1,b2,b3;
                ldmatrix_x4(b0,b1,b2,b3,&sk[half*8+(lane/16)*8+(lane%8)][d+((lane/8)%2)*8]);
                mma_attn(s[half][0],s[half][1],s[half][2],s[half][3],a0,a1,a2,a3,b0,b1,s[half][0],s[half][1],s[half][2],s[half][3]);
                mma_attn(s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3],a0,a1,a2,a3,b2,b3,s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3]);
            }
        }
        #pragma unroll
        for (int row=0; row<2; ++row) {
            int qr=rows[row], qi=qis[row], depth=depths[row], pos=positions[row];
            uint32_t mask=masks[row];
            int first=firsts[row], last=lasts[row];
            #pragma unroll
            for (int half=0; half<2; ++half) {
                #pragma unroll
                for (int j=0;j<2;++j) {
                    int kk=half*8+tg*2+j, key=base+kk, index=row*2+j;
                    float score=-CUDART_INF_F;
                    int kj = key - p.start_pos[b];
                    bool key_valid = tree ? (kj < 0 ? key >= first :
                        (kj < qlen && ((mask >> kj) & 1u))) : (key >= first && key <= last);
                    if (qr<24 && qi<qlen && kk<nk && key_valid) {
                        score=s[half][index]*scale;
                        int dist=tree && kj >= 0 ? depth - p.tree_depth[p.cu_seqlens_q[b] + kj] : pos-key;
                        if (!draft && dist>=0 && dist<1024) {
                            float bias = tree && kj >= 0 ? rel_tree[qr][dist] : rel[qr][dist-dlo];
                            score += bias*log2e;
                        }
                    }
                    s[half][index]=score;
                }
            }
        }
        float prob[2][4];
        #pragma unroll
        for (int row=0;row<2;++row) {
            int ix=row*2;
            float rm=fmaxf(fmaxf(s[0][ix],s[0][ix+1]),fmaxf(s[1][ix],s[1][ix+1]));
            rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,1)); rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,2));
            float ps=0;
            bool has_val = (rm > -1e30f);
            float nm = has_val ? fmaxf(m[row],rm) : m[row];
            if (has_val) {
                float alpha=l[row]>0 ? exp2f(m[row]-nm) : 0.0f;
                l[row]*=alpha;
                #pragma unroll
                for (int dt=0;dt<16;++dt) { o[dt][ix]*=alpha; o[dt][ix+1]*=alpha; }
                #pragma unroll
                for (int j=0;j<4;++j) { prob[row][j]=exp2f(s[j/2][ix+j%2]-nm); ps+=prob[row][j]; }
            } else {
                #pragma unroll
                for (int j=0;j<4;++j) prob[row][j]=0;
            }
            ps+=__shfl_xor_sync(FULL,ps,1); ps+=__shfl_xor_sync(FULL,ps,2);
            if (has_val) { l[row]+=ps; m[row]=nm; }
        }
        uint32_t a0=pack_probs_attn(prob[0][0],prob[0][1]);
        uint32_t a1=pack_probs_attn(prob[1][0],prob[1][1]);
        uint32_t a2=pack_probs_attn(prob[0][2],prob[0][3]);
        uint32_t a3=pack_probs_attn(prob[1][2],prob[1][3]);
        #pragma unroll
        for (int dt=0;dt<16;dt+=2) {
            uint32_t b0,b1,b2,b3;
            ldmatrix_x4_trans(b0,b1,b2,b3,&sv[lane%16][(dt+lane/16)*8]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a0,a1,a2,a3,b0,b1,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
            mma_attn(o[dt+1][0],o[dt+1][1],o[dt+1][2],o[dt+1][3],a0,a1,a2,a3,b2,b3,o[dt+1][0],o[dt+1][1],o[dt+1][2],o[dt+1][3]);
        }
        if (base+16<end) cp_async_wait0();
        __syncthreads();
    }
    }
    #pragma unroll
    for (int row=0;row<2;++row) {
        int qr=rows[row], qi=qstart+qr/3;
        if (qr>=24 || qi>=qlen) continue;
        int t=p.cu_seqlens_q[b]+qi, h=kvh*3+qr%3;
        float mn=m[row]>-1e30f ? m[row]*0.6931471805599453f : -CUDART_INF_F;
        int64_t off=((int64_t(t)*p.local_q_heads+h)*splits+split)*STRIDE;
        if (eff_splits>1 && tg==0) { tmp[off+128]=mn; tmp[off+129]=l[row]; }
        #pragma unroll
        for (int dt=0;dt<16;++dt) {
            int d=dt*8+tg*2;
            float x=o[dt][row*2], y=o[dt][row*2+1];
            if (eff_splits>1) *reinterpret_cast<float2*>(tmp+off+d)=make_float2(x,y);
            else {
                int64_t idx=(int64_t(t)*p.local_q_heads+h)*128+d;
                {
                    x=l[row]>0 ? x/l[row] : 0; y=l[row]>0 ? y/l[row] : 0;
                    x*=p.kv_v_inv_scale; y*=p.kv_v_inv_scale;
                    if (!draft && l[row]>0) {
                        float sink_factor=1.0f/(1.0f+expf(__bfloat162float(p.sink[int64_t(t)*p.local_q_heads+h])-mn-logf(l[row])));
                        x*=sink_factor; y*=sink_factor;
                    }
                }
                if (!draft) { x*=1.0f/(1.0f+expf(-__bfloat162float(p.gate[idx]))); y*=1.0f/(1.0f+expf(-__bfloat162float(p.gate[idx+1]))); }
                *reinterpret_cast<__nv_bfloat162*>(p.out+idx)=__floats2bfloat162_rn(x,y);
            }
        }
    }
}

// Wide prefill tile: 32 tokens, three query heads and 32 keys per iteration.
__global__ __launch_bounds__(192, 2) void attention_prefill_local(AttentionParams p) {
    __shared__ __align__(16) __nv_bfloat16 sq[96][136], sk[32][136], sv[32][136], srp[68][16];
    int b=blockIdx.y/p.local_kv_heads, kvh=blockIdx.y%p.local_kv_heads;
    int qstart=blockIdx.x*32, qlen=p.cu_seqlens_q[b+1]-p.cu_seqlens_q[b];
    if (qstart>=qlen) return;
    int tid=threadIdx.x, warp=tid/32, lane=tid%32, gid=lane/4, tg=lane%4;
    int rows[2]={warp*16+gid,warp*16+gid+8};
    uint32_t ra[4]={};
    #pragma unroll
    for (int row=0; row<2; ++row) {
        int qi=qstart+rows[row]/3;
        if (qi<qlen) {
            int t=p.cu_seqlens_q[b]+qi, h=kvh*3+rows[row]%3;
            const __nv_bfloat16* r=p.r+(int64_t(t)*p.local_q_heads+h)*16+tg*2;
            ra[row]=*reinterpret_cast<const uint32_t*>(r);
            ra[row+2]=*reinterpret_cast<const uint32_t*>(r+8);
        }
    }
    for (int i = tid; i < 96 * 16; i += 192) {
        int row = i / 16, col = i % 16, qi = qstart + row / 3;
        uint4 v = make_uint4(0,0,0,0);
        if (row < 96 && qi < qlen) {
            int t = p.cu_seqlens_q[b] + qi, h = kvh * 3 + row % 3;
            v = *reinterpret_cast<const uint4*>(p.q + (int64_t(t)*p.local_q_heads+h)*128 + col*8);
        }
        v = bf16x8_to_f16x8(v);
        *reinterpret_cast<uint4*>(&sq[row][col*8]) = v;
    }
    __syncthreads();
    float o[16][4]={};
    float m[2]={-CUDART_INF_F,-CUDART_INF_F}, l[2]={0,0};
    const float scale=0.08838834764831845f*1.4426950408889634f*p.kv_k_inv_scale;
    constexpr float log2e=1.4426950408889634f;
    int blk_first=max(0,p.start_pos[b]+qstart-1023);
    int end=p.start_pos[b]+min(qstart+32,qlen);
    int qi_min_w=qstart+(warp*16)/3;
    for (int base=blk_first;base<end;base+=32) {
        int nk=min(32,end-base);
        int dlo=p.start_pos[b]+qstart-(base+31);
        for (int i=tid;i<32*16;i+=192) {
            int kr=i/16, col=(i%16)*8;
            uint4 k=make_uint4(0,0,0,0), v=k;
            if (kr<nk) {
                k=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kv_address_fp8(p,b,base+kr,kvh,col,false)));
                v=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kv_address_fp8(p,b,base+kr,kvh,col,true)));
            }
            *reinterpret_cast<uint4*>(&sk[kr][col])=k;
            *reinterpret_cast<uint4*>(&sv[kr][col])=v;
        }
        for (int i=tid;i<68*2;i+=192) {
            int dr=i/2, dist=dlo+dr, col=(i%2)*8;
            bool valid=dr<63 && dist>=0 && dist<1024;
            const __nv_bfloat16* src=valid ? p.rel_proj+dist*16+col : p.rel_proj;
            cp_async_ca_16(&srp[dr][col],src,valid ? 16 : 0);
        }
        cp_async_commit(); cp_async_wait0(); __syncthreads();
        float s[4][4] = {};
        #pragma unroll
        for (int d=0; d<128; d+=16) {
            uint32_t a0,a1,a2,a3;
            ldmatrix_x4(a0,a1,a2,a3,&sq[warp*16+(lane%16)][d+(lane/16)*8]);
            #pragma unroll
            for (int half=0; half<4; half+=2) {
                uint32_t b0,b1,b2,b3;
                ldmatrix_x4(b0,b1,b2,b3,&sk[half*8+(lane/16)*8+(lane%8)][d+((lane/8)%2)*8]);
                mma_attn(s[half][0],s[half][1],s[half][2],s[half][3],a0,a1,a2,a3,b0,b1,s[half][0],s[half][1],s[half][2],s[half][3]);
                mma_attn(s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3],a0,a1,a2,a3,b2,b3,s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3]);
            }
        }
        __syncthreads();
        float* wrel=reinterpret_cast<float*>(&sk[0][0])+warp*256;
        bool full_valid=(qstart+32<=qlen) && (base>=p.start_pos[b]+qstart+31-1023) && (base+31<=p.start_pos[b]+qstart);
        #pragma unroll
        for (int half=0;half<4;++half) {
            int c0=(qi_min_w-qstart)+(24-half*8);
            #pragma unroll
            for (int col=0;col<16;col+=8) {
                uint32_t b0=*reinterpret_cast<const uint32_t*>(&srp[c0+col+gid][tg*2]);
                uint32_t b1=*reinterpret_cast<const uint32_t*>(&srp[c0+col+gid][tg*2+8]);
                float x0=0,x1=0,x2=0,x3=0;
                mma_bf16_m16n8k16(x0,x1,x2,x3,ra[0],ra[1],ra[2],ra[3],b0,b1,x0,x1,x2,x3);
                wrel[gid*16+col+tg*2]=x0; wrel[gid*16+col+tg*2+1]=x1;
                wrel[(gid+8)*16+col+tg*2]=x2; wrel[(gid+8)*16+col+tg*2+1]=x3;
            }
            __syncwarp();
            #pragma unroll
            for (int row=0;row<2;++row) {
                int qi=qstart+rows[row]/3, pos=p.start_pos[b]+qi;
                #pragma unroll
                for (int j=0;j<2;++j) {
                    int kk=half*8+tg*2+j, key=base+kk, index=row*2+j;
                    float score=-CUDART_INF_F;
                    if (full_valid || (qi<qlen && kk<nk && key>=max(0,pos-1023) && key<=pos)) {
                        int rel_col=(qi-qi_min_w)+(7-tg*2-j);
                        score=s[half][index]*scale+wrel[(gid+row*8)*16+rel_col]*log2e;
                    }
                    s[half][index]=score;
                }
            }
            __syncwarp();
        }
        float prob[2][8];
        #pragma unroll
        for (int row=0;row<2;++row) {
            int ix=row*2;
            float rm=-CUDART_INF_F;
            for(int j=0;j<8;++j) rm=fmaxf(rm,s[j/2][ix+j%2]);
            rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,1)); rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,2));
            float ps=0;
            if (full_valid && base>blk_first) {
                float nm=fmaxf(m[row],rm);
                float alpha=exp2f(m[row]-nm);
                l[row]*=alpha;
                #pragma unroll
                for (int dt=0;dt<16;++dt) { o[dt][ix]*=alpha; o[dt][ix+1]*=alpha; }
                #pragma unroll
                for (int j=0;j<8;++j) { prob[row][j]=exp2f(s[j/2][ix+j%2]-nm); ps+=prob[row][j]; }
                ps+=__shfl_xor_sync(FULL,ps,1); ps+=__shfl_xor_sync(FULL,ps,2);
                l[row]+=ps; m[row]=nm;
            } else {
                bool has_val = (rm > -1e30f);
                float nm = has_val ? fmaxf(m[row],rm) : m[row];
                if (has_val) {
                    float alpha=l[row]>0 ? exp2f(m[row]-nm) : 0.0f;
                    l[row]*=alpha;
                    #pragma unroll
                    for (int dt=0;dt<16;++dt) { o[dt][ix]*=alpha; o[dt][ix+1]*=alpha; }
                    #pragma unroll
                    for (int j=0;j<8;++j) { prob[row][j]=exp2f(s[j/2][ix+j%2]-nm); ps+=prob[row][j]; }
                } else {
                    #pragma unroll
                    for (int j=0;j<8;++j) prob[row][j]=0;
                }
                ps+=__shfl_xor_sync(FULL,ps,1); ps+=__shfl_xor_sync(FULL,ps,2);
                if (has_val) { l[row]+=ps; m[row]=nm; }
            }
        }
        uint32_t a0=pack_probs_attn(prob[0][0],prob[0][1]);
        uint32_t a1=pack_probs_attn(prob[1][0],prob[1][1]);
        uint32_t a2=pack_probs_attn(prob[0][2],prob[0][3]);
        uint32_t a3=pack_probs_attn(prob[1][2],prob[1][3]);
        uint32_t a4=pack_probs_attn(prob[0][4],prob[0][5]);
        uint32_t a5=pack_probs_attn(prob[1][4],prob[1][5]);
        uint32_t a6=pack_probs_attn(prob[0][6],prob[0][7]);
        uint32_t a7=pack_probs_attn(prob[1][6],prob[1][7]);
        #pragma unroll
        for (int dt=0;dt<16;++dt) {
            uint32_t b0,b1,b2,b3;
            ldmatrix_x4_trans(b0,b1,b2,b3,&sv[lane][dt*8]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a0,a1,a2,a3,b0,b1,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a4,a5,a6,a7,b2,b3,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int row=0;row<2;++row) {
        int qr=rows[row], qi=qstart+qr/3;
        if (qi>=qlen) continue;
        int t=p.cu_seqlens_q[b]+qi, h=kvh*3+qr%3;
        float mn=m[row]>-1e30f ? m[row]*0.6931471805599453f : -CUDART_INF_F;
        #pragma unroll
        for (int dt=0;dt<16;++dt) {
            int d=dt*8+tg*2;
            int64_t idx=(int64_t(t)*p.local_q_heads+h)*128+d;
            float x, y;
            {
                x=l[row]>0 ? o[dt][row*2]/l[row] : 0;
                y=l[row]>0 ? o[dt][row*2+1]/l[row] : 0;
                x*=p.kv_v_inv_scale; y*=p.kv_v_inv_scale;
                if (l[row]>0) {
                    float sink_factor=1.0f/(1.0f+expf(__bfloat162float(p.sink[int64_t(t)*p.local_q_heads+h])-mn-logf(l[row])));
                    x*=sink_factor; y*=sink_factor;
                }
            }
            x*=1.0f/(1.0f+expf(-__bfloat162float(p.gate[idx])));
            y*=1.0f/(1.0f+expf(-__bfloat162float(p.gate[idx+1])));
            *reinterpret_cast<__nv_bfloat162*>(p.out+idx)=__floats2bfloat162_rn(x,y);
        }
    }
}

__global__ void attention_prefill(AttentionParams p, int splits, float* tmp) {
    __shared__ __align__(16) __nv_bfloat16 sq[96][136], sk0[32][136], sv0[32][136];
    __shared__ __align__(16) __nv_bfloat16 sr[96][16], srp[64][16];
    extern __shared__ __align__(16) float rel_dynamic[];
    auto sk1 = reinterpret_cast<__nv_bfloat16 (*)[136]>(rel_dynamic);
    auto sv1 = reinterpret_cast<__nv_bfloat16 (*)[136]>(reinterpret_cast<char*>(rel_dynamic) + 32*136*sizeof(__nv_bfloat16));
    auto rel = reinterpret_cast<float (*)[64]>(rel_dynamic);
    int b = blockIdx.y / p.local_kv_heads, kvh = blockIdx.y % p.local_kv_heads;
    int qstart = blockIdx.x * 32, qlen = p.cu_seqlens_q[b+1] - p.cu_seqlens_q[b];
    if (qstart >= qlen) return;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, gid = lane / 4, tg = lane % 4;
    int split = blockIdx.z;
    int blk_first = p.is_local ? max(0, p.start_pos[b] + qstart - 1023) : 0;
    int blk_last = p.start_pos[b] + min(qstart + 32, qlen) - 1;
    int count = blk_last - blk_first + 1;
    int begin = blk_first + int(int64_t(count) * split / splits);
    int end = blk_first + int(int64_t(count) * (split + 1) / splits);
    if (splits > 1 && p.global_layer_idx >= 0 && blk_first == 0 && count >= splits * 32) {
        int num_pages = (count + 31) / 32;
        begin = int(int64_t(num_pages) * split / splits) * 32;
        end = min(blk_last + 1, int(int64_t(num_pages) * (split + 1) / splits) * 32);
    }
    for (int i = tid; i < 96 * 16; i += 192) {
        int row = i / 16, col = i % 16, qi = qstart + row / 3;
        uint4 v = make_uint4(0,0,0,0);
        if (row < 96 && qi < qlen) {
            int t = p.cu_seqlens_q[b] + qi, h = kvh * 3 + row % 3;
            v = *reinterpret_cast<const uint4*>(p.q + (int64_t(t)*p.local_q_heads+h)*128 + col*8);
        }
        v = bf16x8_to_f16x8(v);
        *reinterpret_cast<uint4*>(&sq[row][col*8]) = v;
    }
    for (int i = tid; i < 96 * 2; i += 192) {
        int row = i / 2, qi = qstart + row / 3;
        uint4 v = make_uint4(0,0,0,0);
        if (row < 96 && qi < qlen) {
            int t = p.cu_seqlens_q[b] + qi, h = kvh*3 + row%3;
            v = *reinterpret_cast<const uint4*>(p.r + (int64_t(t)*p.local_q_heads+h)*16 + (i%2)*8);
        }
        *reinterpret_cast<uint4*>(&sr[row][(i%2)*8]) = v;
    }
    __syncthreads();
    float o[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, l[2] = {0,0};
    int rows[2] = {warp*16+gid, warp*16+gid+8};
    const float scale = 0.08838834764831845f * 1.4426950408889634f * p.kv_k_inv_scale;
    constexpr float log2e = 1.4426950408889634f;
    int far_end=begin;
    int far_limit=p.start_pos[b]+qstart-1024;
    if (!p.is_local && p.global_layer_idx >= 0 && (begin & 31) == 0 && far_limit >= begin+31 && end >= begin+32) {
        int max_far=min(end,far_limit+1);
        far_end=begin+((max_far-begin)&~31);
    }
    auto sk_fp8=reinterpret_cast<uint8_t (*)[32][128]>(sk1);
    auto sv_fp8=reinterpret_cast<uint8_t (*)[32][128]>(sv1);
    if (far_end>begin) {
        issue_global_tile_fp8_async(p,b,kvh,begin,32,sk_fp8[0],sv_fp8[0]);
        cp_async_wait0();
        __syncthreads();
    }
    for (int base=begin; base<far_end; base+=32) {
        int stage=((base-begin)/32)&1;
        auto sk=sk0;
        auto sv=sv0;
        {
            if (base+32<far_end) issue_global_tile_fp8_async(p,b,kvh,base+32,32,sk_fp8[1-stage],sv_fp8[1-stage]);
            unpack_global_tile_fp8(32,sk_fp8[stage],sv_fp8[stage],sk,sv);
            __syncthreads();
        }
        float s[4][4] = {};
        #pragma unroll
        for (int d=0; d<128; d+=16) {
            uint32_t a0,a1,a2,a3;
            ldmatrix_x4(a0,a1,a2,a3,&sq[warp*16+(lane%16)][d+(lane/16)*8]);
            #pragma unroll
            for (int half=0; half<4; half+=2) {
                uint32_t b0,b1,b2,b3;
                ldmatrix_x4(b0,b1,b2,b3,&sk[half*8+(lane/16)*8+(lane%8)][d+((lane/8)%2)*8]);
                mma_attn(s[half][0],s[half][1],s[half][2],s[half][3],a0,a1,a2,a3,b0,b1,s[half][0],s[half][1],s[half][2],s[half][3]);
                mma_attn(s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3],a0,a1,a2,a3,b2,b3,s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3]);
            }
        }
        #pragma unroll
        for (int h=0;h<4;++h) for (int j=0;j<4;++j) s[h][j]*=scale;
        float prob[2][8];
        #pragma unroll
        for (int row=0;row<2;++row) {
            int ix=row*2;
            float rm=-CUDART_INF_F;
            for(int j=0;j<8;++j) rm=fmaxf(rm,s[j/2][ix+j%2]);
            rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,1)); rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,2));
            float ps=0;
            float nm=fmaxf(m[row],rm);
            float alpha=(base > begin) ? exp2f(m[row]-nm) : 0.0f;
            l[row]*=alpha;
            #pragma unroll
            for (int dt=0;dt<16;++dt) { o[dt][ix]*=alpha; o[dt][ix+1]*=alpha; }
            #pragma unroll
            for (int j=0;j<8;++j) { prob[row][j]=exp2f(s[j/2][ix+j%2]-nm); ps+=prob[row][j]; }
            ps+=__shfl_xor_sync(FULL,ps,1); ps+=__shfl_xor_sync(FULL,ps,2);
            l[row]+=ps; m[row]=nm;
        }
        uint32_t a0=pack_probs_attn(prob[0][0],prob[0][1]);
        uint32_t a1=pack_probs_attn(prob[1][0],prob[1][1]);
        uint32_t a2=pack_probs_attn(prob[0][2],prob[0][3]);
        uint32_t a3=pack_probs_attn(prob[1][2],prob[1][3]);
        uint32_t a4=pack_probs_attn(prob[0][4],prob[0][5]);
        uint32_t a5=pack_probs_attn(prob[1][4],prob[1][5]);
        uint32_t a6=pack_probs_attn(prob[0][6],prob[0][7]);
        uint32_t a7=pack_probs_attn(prob[1][6],prob[1][7]);
        #pragma unroll
        for (int dt=0;dt<16;++dt) {
            uint32_t b0,b1,b2,b3;
            ldmatrix_x4_trans(b0,b1,b2,b3,&sv[lane][dt*8]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a0,a1,a2,a3,b0,b1,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a4,a5,a6,a7,b2,b3,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
        }
        if (base+32<far_end) { cp_async_wait0(); __syncthreads(); }
    }
    if (far_end>begin && far_end<end) __syncthreads();
    if (far_end < end) {
    int qis[2], positions[2], firsts[2], lasts[2];
    #pragma unroll
    for (int row=0; row<2; ++row) {
        int qi=qstart+rows[row]/3;
        qis[row]=qi;
        positions[row]=p.start_pos[b]+qi;
        firsts[row]=p.is_local ? max(0,positions[row]-1023) : 0;
        lasts[row]=positions[row];
    }
    for (int base=far_end; base<end; base+=32) {
        auto sk=sk0; auto sv=sv0;
        int nk=min(32,end-base), dlo=p.start_pos[b]+qstart-(base+31);
        for (int i = tid; i < 32*16; i += 192) {
            int kr = i/16, col = i%16;
            uint4 k = make_uint4(0,0,0,0), v = k;
            if (kr < nk) {
                int pos = base+kr;
                {
                    k = fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kv_address_fp8(p,b,pos,kvh,col*8,false)));
                    v = fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kv_address_fp8(p,b,pos,kvh,col*8,true)));
                }
            }
            *reinterpret_cast<uint4*>(&sk[kr][col*8]) = k;
            *reinterpret_cast<uint4*>(&sv[kr][col*8]) = v;
        }
        bool need_rel = dlo < 1024 && dlo+62 >= 0;
        if (need_rel) for (int i = tid; i < 64*2; i += 192) {
            int dr = i/2, dist = dlo+dr;
            uint4 v = make_uint4(0,0,0,0);
            if (dr < 63 && dist >= 0 && dist < 1024) v = *reinterpret_cast<const uint4*>(p.rel_proj+dist*16+(i%2)*8);
            *reinterpret_cast<uint4*>(&srp[dr][(i%2)*8]) = v;
        }
        __syncthreads();
        if (need_rel) {
            relative_mma(sr, srp, &rel[0][0], 64);
            __syncthreads();
        }
        float s[4][4] = {};
        #pragma unroll
        for (int d=0; d<128; d+=16) {
            uint32_t a0,a1,a2,a3;
            ldmatrix_x4(a0,a1,a2,a3,&sq[warp*16+(lane%16)][d+(lane/16)*8]);
            #pragma unroll
            for (int half=0; half<4; half+=2) {
                uint32_t b0,b1,b2,b3;
                ldmatrix_x4(b0,b1,b2,b3,&sk[half*8+(lane/16)*8+(lane%8)][d+((lane/8)%2)*8]);
                mma_attn(s[half][0],s[half][1],s[half][2],s[half][3],a0,a1,a2,a3,b0,b1,s[half][0],s[half][1],s[half][2],s[half][3]);
                mma_attn(s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3],a0,a1,a2,a3,b2,b3,s[half+1][0],s[half+1][1],s[half+1][2],s[half+1][3]);
            }
        }
        #pragma unroll
        for (int row=0; row<2; ++row) {
            int qr=rows[row], qi=qis[row], pos=positions[row];
            int first=firsts[row], last=lasts[row];
            #pragma unroll
            for (int half=0; half<4; ++half) {
                #pragma unroll
                for (int j=0;j<2;++j) {
                    int kk=half*8+tg*2+j, key=base+kk, index=row*2+j;
                    float score=-CUDART_INF_F;
                    if (qr<96 && qi<qlen && kk<nk && key>=first && key<=last) {
                        score=s[half][index]*scale;
                        int dist=pos-key;
                        if (dist>=0 && dist<1024) score += rel[qr][dist-dlo]*log2e;
                    }
                    s[half][index]=score;
                }
            }
        }
        float prob[2][8];
        #pragma unroll
        for (int row=0;row<2;++row) {
            int ix=row*2;
            float rm=-CUDART_INF_F;
            for(int j=0;j<8;++j) rm=fmaxf(rm,s[j/2][ix+j%2]);
            rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,1)); rm=fmaxf(rm,__shfl_xor_sync(FULL,rm,2));
            float ps=0;
            bool has_val = (rm > -1e30f);
            float nm = has_val ? fmaxf(m[row],rm) : m[row];
            if (has_val) {
                float alpha=l[row]>0 ? exp2f(m[row]-nm) : 0.0f;
                l[row]*=alpha;
                #pragma unroll
                for (int dt=0;dt<16;++dt) { o[dt][ix]*=alpha; o[dt][ix+1]*=alpha; }
                #pragma unroll
                for (int j=0;j<8;++j) { prob[row][j]=exp2f(s[j/2][ix+j%2]-nm); ps+=prob[row][j]; }
            } else {
                #pragma unroll
                for (int j=0;j<8;++j) prob[row][j]=0;
            }
            ps+=__shfl_xor_sync(FULL,ps,1); ps+=__shfl_xor_sync(FULL,ps,2);
            if (has_val) { l[row]+=ps; m[row]=nm; }
        }
        uint32_t a0=pack_probs_attn(prob[0][0],prob[0][1]);
        uint32_t a1=pack_probs_attn(prob[1][0],prob[1][1]);
        uint32_t a2=pack_probs_attn(prob[0][2],prob[0][3]);
        uint32_t a3=pack_probs_attn(prob[1][2],prob[1][3]);
        uint32_t a4=pack_probs_attn(prob[0][4],prob[0][5]);
        uint32_t a5=pack_probs_attn(prob[1][4],prob[1][5]);
        uint32_t a6=pack_probs_attn(prob[0][6],prob[0][7]);
        uint32_t a7=pack_probs_attn(prob[1][6],prob[1][7]);
        #pragma unroll
        for (int dt=0;dt<16;++dt) {
            uint32_t b0,b1,b2,b3;
            ldmatrix_x4_trans(b0,b1,b2,b3,&sv[lane][dt*8]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a0,a1,a2,a3,b0,b1,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
            mma_attn(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a4,a5,a6,a7,b2,b3,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);
        }
        __syncthreads();
    }
    }
    #pragma unroll
    for (int row=0;row<2;++row) {
        int qr=rows[row], qi=qstart+qr/3;
        if (qr>=96 || qi>=qlen) continue;
        int t=p.cu_seqlens_q[b]+qi, h=kvh*3+qr%3;
        float mn=m[row]>-1e30f ? m[row]*0.6931471805599453f : -CUDART_INF_F;
        int64_t off=((int64_t(t)*p.local_q_heads+h)*splits+split)*STRIDE;
        if (splits>1 && tg==0) { tmp[off+128]=mn; tmp[off+129]=l[row]; }
        #pragma unroll
        for (int dt=0;dt<16;++dt) {
            int d=dt*8+tg*2;
            float x=o[dt][row*2], y=o[dt][row*2+1];
            if (splits>1) *reinterpret_cast<float2*>(tmp+off+d)=make_float2(x,y);
            else {
                int64_t idx=(int64_t(t)*p.local_q_heads+h)*128+d;
                {
                    x=l[row]>0 ? x/l[row] : 0; y=l[row]>0 ? y/l[row] : 0;
                    x*=p.kv_v_inv_scale; y*=p.kv_v_inv_scale;
                    if (l[row]>0) {
                        float sink_factor=1.0f/(1.0f+expf(__bfloat162float(p.sink[int64_t(t)*p.local_q_heads+h])-mn-logf(l[row])));
                        x*=sink_factor; y*=sink_factor;
                    }
                }
                { x*=1.0f/(1.0f+expf(-__bfloat162float(p.gate[idx]))); y*=1.0f/(1.0f+expf(-__bfloat162float(p.gate[idx+1]))); }
                *reinterpret_cast<__nv_bfloat162*>(p.out+idx)=__floats2bfloat162_rn(x,y);
            }
        }
    }
}

__global__ void attention_merge(AttentionParams p, int splits, const float* tmp, bool seq_adaptive) {
    int b=blockIdx.x, qi=blockIdx.y, h=blockIdx.z, lane=threadIdx.x;
    int qlen=p.cu_seqlens_q[b+1]-p.cu_seqlens_q[b];
    if(qi>=qlen) return;
    int eff_splits = seq_adaptive ? seq_eff_splits(p, b, (qi / BQ) * BQ, qlen, splits) : splits;
    if (eff_splits <= 1) return;
    int t=p.cu_seqlens_q[b]+qi;
    float m=-CUDART_INF_F, l=0; float4 o=make_float4(0,0,0,0);
    for(int s=0;s<eff_splits;s++) {
        int64_t base=((int64_t(t)*p.local_q_heads+h)*splits+s)*STRIDE;
        float sm=tmp[base+128], sl=tmp[base+129]; if(sl==0) continue;
        float nm=fmaxf(m,sm), a=expf(m-nm), z=expf(sm-nm);
        float4 v=*reinterpret_cast<const float4*>(tmp+base+lane*4);
        o.x=o.x*a+v.x*z; o.y=o.y*a+v.y*z; o.z=o.z*a+v.z*z; o.w=o.w*a+v.w*z;
        l=l*a+sl*z; m=nm;
    }
    output(p,t,h,lane,m,l,o);
}
void run(const AttentionParams& p,int splits,float* ws,cudaStream_t stream) {
    constexpr bool draft = false;
    if(p.batch<=0 || p.max_q_len<=0 || splits<=0) return;
    if (draft && p.is_local) splits = min(splits, 4);
    if (!draft && !p.tree_mask && p.max_q_len >= 64) {
        int q_blocks = (p.max_q_len + 31) / 32;
        if (p.is_local) {
            attention_prefill_local<<<dim3(q_blocks,p.batch*p.local_kv_heads),192,0,stream>>>(p);
            return;
        }
        int base_grid = q_blocks * p.batch * p.local_kv_heads;
        int psplits = 1;
        int max_ws_splits = 1;
        if (p.ws_bytes > 0 && p.total_tokens > 0) {
            size_t ws_tok_splits = p.ws_bytes / (sizeof(float) * STRIDE * size_t(p.local_q_heads));
            max_ws_splits = int(ws_tok_splits / size_t(p.total_tokens));
        } else if (p.batch == 1) {
            max_ws_splits = 1024 / p.max_q_len;
        }
        int target_grid = p.sm_count > 0 ? std::clamp(p.sm_count * 2, 96, 384) : 220;
        if (!p.is_local && splits > 1 && base_grid < target_grid && max_ws_splits > 1) {
            int target_splits = (target_grid + base_grid - 1) / base_grid;
            psplits = max(1, min(splits, min(max_ws_splits, target_splits)));
        }
        static std::atomic<uint64_t> configured{0};
        static std::mutex configure_mutex;
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            uint64_t bit = dev >= 0 && dev < 64 ? uint64_t(1) << dev : 0;
            if (!bit || !(configured.load(std::memory_order_acquire) & bit)) {
                std::lock_guard<std::mutex> lock(configure_mutex);
                if (!bit || !(configured.load(std::memory_order_relaxed) & bit)) {
                    if (cudaFuncSetAttribute(attention_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             96*64*sizeof(float)) == cudaSuccess && bit)
                        configured.fetch_or(bit, std::memory_order_release);
                }
            }
        }
        attention_prefill<<<dim3(q_blocks,p.batch*p.local_kv_heads,psplits),192,96*64*sizeof(float),stream>>>(p,psplits,ws);
        if (psplits > 1) attention_merge<<<dim3(p.batch,p.max_q_len,p.local_q_heads),32,0,stream>>>(p,psplits,ws,false);
        return;
    }
    if (p.ws_bytes > 0 && p.total_tokens > 0 && splits > 1) {
        size_t ws_tok_splits = p.ws_bytes / (sizeof(float) * STRIDE * size_t(p.local_q_heads));
        int max_ws_splits = std::max(1, int(ws_tok_splits / size_t(p.total_tokens)));
        splits = std::min(splits, max_ws_splits);
    }
    bool seq_adaptive = false;
    if (p.max_q_len == 1) {
        attention_partial<<<dim3(1,p.batch*p.local_kv_heads,splits),32,0,stream>>>(p,splits,ws);
    } else {
        seq_adaptive = true;
        attention_tensor<<<dim3((p.max_q_len+BQ-1)/BQ,p.batch*p.local_kv_heads,splits),64,0,stream>>>(p,splits,ws);
    }
    if (splits > 1) attention_merge<<<dim3(p.batch,p.max_q_len,p.local_q_heads),32,0,stream>>>(p,splits,ws,seq_adaptive);
}
}
size_t attention_workspace_bytes(int t,int heads,int splits) { return size_t(t)*heads*splits*STRIDE*sizeof(float); }
void launch_inkling_attention(const AttentionParams& p,int splits,float* w,cudaStream_t s) { run(p,splits,w,s); }
}

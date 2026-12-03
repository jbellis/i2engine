#include "kernels_attn.cuh"
#include <cmath>
#include <math_constants.h>
#include <cstdint>

namespace i2m {
namespace {
constexpr int BQ = 8, BK = 16, STRIDE = 132;
constexpr unsigned FULL = 0xffffffffu;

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
__device__ __forceinline__ void output(AttentionParams p, bool draft, int t, int h,
                                       int lane, float m, float l, float4 o) {
    float4 v = make_float4(0, 0, 0, 0);
    int64_t idx = (int64_t(t) * p.local_q_heads + h) * 128 + lane * 4;
    if (l > 0) {
        v = make_float4(o.x / l, o.y / l, o.z / l, o.w / l);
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

__global__ void attention_partial(AttentionParams p, int splits, float* tmp, bool draft) {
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
    float4 q[3], o[3]; float m[3], l[3], r[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = kvh * 3 + g;
        q[g] = valid ? unpack(*reinterpret_cast<const uint2*>(p.q + (int64_t(t)*p.local_q_heads+h)*128 + lane*4)) : make_float4(0,0,0,0);
        r[g] = valid && !draft && lane < 16 ? __bfloat162float(p.r[(int64_t(t)*p.local_q_heads+h)*16+lane]) : 0;
        o[g] = make_float4(0,0,0,0); m[g] = -CUDART_INF_F; l[g] = 0;
    }
    __shared__ __align__(16) __nv_bfloat16 ks[BK * 128], vs[BK * 128];
    for (int base = begin; base < end; base += BK) {
        int nk = min(BK, end - base);
        for (int i = threadIdx.x; i < nk * 16; i += blockDim.x) {
            int k = base + i / 16, ci = p.is_ring ? k % p.kv_stride : k;
            int64_t off = ((int64_t(p.seq_ids[b])*p.kv_stride+ci)*p.local_kv_heads+kvh)*128+(i%16)*8;
            reinterpret_cast<uint4*>(ks)[i] = *reinterpret_cast<const uint4*>(p.k_cache+off);
            reinterpret_cast<uint4*>(vs)[i] = *reinterpret_cast<const uint4*>(p.v_cache+off);
        }
        __syncthreads();
        for (int kk = 0; kk < nk; ++kk) {
            int k = base + kk;
            if (valid && k >= first && k <= last) {
                float4 key = unpack(*reinterpret_cast<const uint2*>(ks+kk*128+lane*4));
                float4 value = unpack(*reinterpret_cast<const uint2*>(vs+kk*128+lane*4));
                float rp = !draft && pos-k < 1024 && lane < 16 ? __bfloat162float(p.rel_proj[(pos-k)*16+lane]) : 0;
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float dot = q[g].x*key.x + q[g].y*key.y + q[g].z*key.z + q[g].w*key.w;
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(FULL, dot, d);
                    float score = dot * 0.08838834764831845f;
                    if (!draft && pos-k < 1024) {
                        float bias = r[g]*rp;
                        #pragma unroll
                        for (int d = 8; d > 0; d >>= 1) bias += __shfl_xor_sync(FULL, bias, d);
                        score += __shfl_sync(FULL, bias, 0);
                    }
                    float nm = fmaxf(m[g], score), a = expf(m[g]-nm), z = expf(score-nm);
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
            if (splits == 1) output(p, draft, t, h, lane, m[g], l[g], o[g]);
            else {
                int64_t off = ((int64_t(t)*p.local_q_heads+h)*splits+split)*STRIDE;
                *reinterpret_cast<float4*>(tmp+off+lane*4) = o[g];
                if (lane == 0) { tmp[off+128] = m[g]; tmp[off+129] = l[g]; }
            }
        }
    }
}
__global__ void attention_merge(AttentionParams p, int splits, const float* tmp, bool draft) {
    int b=blockIdx.x, qi=blockIdx.y, h=blockIdx.z, lane=threadIdx.x;
    int t=p.cu_seqlens_q[b]+qi; if(t>=p.cu_seqlens_q[b+1]) return;
    float m=-CUDART_INF_F, l=0; float4 o=make_float4(0,0,0,0);
    for(int s=0;s<splits;s++) {
        int64_t base=((int64_t(t)*p.local_q_heads+h)*splits+s)*STRIDE;
        float sm=tmp[base+128], sl=tmp[base+129]; if(sl==0) continue;
        float nm=fmaxf(m,sm), a=expf(m-nm), z=expf(sm-nm);
        float4 v=*reinterpret_cast<const float4*>(tmp+base+lane*4);
        o.x=o.x*a+v.x*z; o.y=o.y*a+v.y*z; o.z=o.z*a+v.z*z; o.w=o.w*a+v.w*z;
        l=l*a+sl*z; m=nm;
    }
    output(p,draft,t,h,lane,m,l,o);
}
void run(const AttentionParams& p,int splits,float* ws,cudaStream_t stream,bool draft) {
    if(p.batch<=0 || p.max_q_len<=0 || splits<=0) return;
    int warps = p.max_q_len < BQ ? p.max_q_len : BQ;
    attention_partial<<<dim3((p.max_q_len+BQ-1)/BQ,p.batch*p.local_kv_heads,splits),warps*32,0,stream>>>(p,splits,ws,draft);
    if (splits > 1) attention_merge<<<dim3(p.batch,p.max_q_len,p.local_q_heads),32,0,stream>>>(p,splits,ws,draft);
}
}
size_t attention_workspace_bytes(int t,int heads,int splits) { return size_t(t)*heads*splits*STRIDE*sizeof(float); }
void launch_inkling_attention(const AttentionParams& p,int splits,float* w,cudaStream_t s) { run(p,splits,w,s,false); }
void launch_dspark_block_attention(const AttentionParams& p,int splits,float* w,cudaStream_t s) { run(p,splits,w,s,true); }
}

#include "jssa_kernels.cuh"
#include "fp4_fp8_ptx.cuh"
#include <math_constants.h>
#include <algorithm>
#include <cmath>

namespace i2m {
namespace {
constexpr int BQ = 8, STRIDE = 132;
constexpr unsigned FULL = 0xffffffffu;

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

__device__ __forceinline__ void output(JssaAttentionParams p, bool draft, int t, int h,
                                       int lane, float m, float l, float4 o) {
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

__device__ __forceinline__ void issue_indexed_global_tile_fp8(const JssaAttentionParams& p, int b, int kvh, const int* sel, bool sparse, int base, int n, __nv_bfloat16 (*sk)[136], __nv_bfloat16 (*sv)[136]) {
    int dim=p.local_kv_heads*128;
    for (int i=threadIdx.x;i<n*16;i+=blockDim.x) {
        int kr=i>>4, col=(i&15)*8, pos=sparse ? sel[base+kr] : base+kr;
        int blk=p.block_table[size_t(p.seq_ids[b])*p.max_blocks_per_seq+(pos>>5)];
        {
            const uint8_t* kp=reinterpret_cast<const uint8_t*>(p.global_kv_pool)+((size_t(blk)*18+p.global_layer_idx*2)*32+(pos&31))*dim+kvh*128+col;
            *reinterpret_cast<uint4*>(&sk[kr][col])=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kp));
            *reinterpret_cast<uint4*>(&sv[kr][col])=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kp+size_t(32)*dim));
        }
    }

}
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
__global__ void attention_tensor_indexed(JssaAttentionParams p, const int* selected, int budget, int min_far_len, int max_far_len, int max_budget, int splits, float* tmp) {
    __shared__ __align__(16) __nv_bfloat16 sq[32][136], skbuf[2][16][136], svbuf[2][16][136];
    __shared__ __align__(16) __nv_bfloat16 sr[32][16], srp[24][16];
    __shared__ __align__(16) __nv_bfloat16 srp_tree[8][16];
    __shared__ float rel[32][24], rel_tree[32][8];
    int b = blockIdx.y / p.local_kv_heads, kvh = blockIdx.y % p.local_kv_heads;
    int qstart = blockIdx.x * BQ, qlen = p.cu_seqlens_q[b+1] - p.cu_seqlens_q[b];
    if (qstart >= qlen) return;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, gid = lane / 4, tg = lane % 4;
    int split = blockIdx.z;
    bool draft = false;
    int far_len=max(0,p.start_pos[b]-1024)/32*32;
    bool sparse=budget>0 && far_len>max(budget,min_far_len) && far_len<=max_far_len;
    int K=sparse ? budget : far_len;
    int total_k=K+p.start_pos[b]+qlen-far_len;
    int eff_splits=max(1,min(splits,(total_k+1023)/1024));
    if (split >= eff_splits) return;
    bool tree = !draft && p.tree_mask != nullptr;
    int ntile=(total_k+15)/16;
    int begin=min(total_k,int(int64_t(ntile)*split/eff_splits)*16);
    int end=min(total_k,int(int64_t(ntile)*(split+1)/eff_splits)*16);
    int far_end=min(end,K);
    const int* sel_row=sparse ? selected+(size_t(b)*p.local_kv_heads+kvh)*max_budget : nullptr;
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
    if (far_end>begin) {
        issue_indexed_global_tile_fp8(p,b,kvh,sel_row,sparse,begin,16,skbuf[0],svbuf[0]);

        __syncthreads();
    }
    for (int base=begin; base<far_end; base+=16) {
        int stage=((base-begin)/16)&1;
        auto sk=stage ? skbuf[1] : skbuf[0];
        auto sv=stage ? svbuf[1] : svbuf[0];
        if (base+16<far_end) issue_indexed_global_tile_fp8(p,b,kvh,sel_row,sparse,base+16,16,stage ? skbuf[0] : skbuf[1],stage ? svbuf[0] : svbuf[1]);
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
        if (base+16<far_end) {  __syncthreads(); }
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
    int near_begin=far_len+max(begin,K)-K;
    int near_end=far_len+max(end,K)-K;
    for (int base=near_begin; base<near_end; base+=16) {
        auto sk=skbuf[0]; auto sv=svbuf[0];
        int nk=min(16,near_end-base), dlo=p.start_pos[b]+(tree ? 0 : qstart)-(base+15);
        for (int i = tid; i < 16*16; i += 64) {
            int kr = i/16, col = i%16;
            uint4 k = make_uint4(0,0,0,0), v = k;
            if (kr < nk) {
                int pos = base+kr;
                {
                    int dim = p.local_kv_heads * 128;
                    int blk = p.block_table[size_t(p.seq_ids[b]) * p.max_blocks_per_seq + (pos >> 5)];
                    const uint8_t* kp = reinterpret_cast<const uint8_t*>(p.global_kv_pool) + ((size_t(blk) * 18 + p.global_layer_idx * 2) * 32 + (pos & 31)) * dim + kvh * 128 + col * 8;
                    k = fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kp));
                    v = fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kp + size_t(32) * dim));
                }
            }
            *reinterpret_cast<uint4*>(&sk[kr][col*8]) = k;
            *reinterpret_cast<uint4*>(&sv[kr][col*8]) = v;
        }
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
        float factor=0;
        if (eff_splits==1 && l[row]>0) {
            factor=1.0f/l[row];

        }
        #pragma unroll
        for (int dt=0;dt<16;++dt) {
            int d=dt*8+tg*2;
            float x=o[dt][row*2], y=o[dt][row*2+1];
            if (eff_splits>1) *reinterpret_cast<float2*>(tmp+off+d)=make_float2(x,y);
            else {
                int64_t idx=(int64_t(t)*p.local_q_heads+h)*128+d;
                x*=factor; y*=factor;
                {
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

__global__ void attention_merge_indexed(JssaAttentionParams p, int budget, int min_far_len, int max_far_len, int splits, const float* tmp) {
    int b=blockIdx.x, qi=blockIdx.y, h=blockIdx.z, lane=threadIdx.x;
    int qlen=p.cu_seqlens_q[b+1]-p.cu_seqlens_q[b];
    if(qi>=qlen) return;
    bool draft=false;
    int far_len=max(0,p.start_pos[b]-1024)/32*32;
    bool sparse=budget>0 && far_len>max(budget,min_far_len) && far_len<=max_far_len;
    int K=sparse ? budget : far_len;
    int total_k=K+p.start_pos[b]+qlen-far_len;
    int eff_splits=max(1,min(splits,(total_k+1023)/1024));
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
    output(p,draft,t,h,lane,m,l,o);
}
} // namespace
} // namespace i2m

namespace i2m {
namespace {
__device__ void project_one_head(const uint8_t* kv, int blk, int visit, int tok,
                                 int heads, int h, const float* basis, __nv_fp8_e4m3* pool, float kv_k_inv_scale) {
    int r = threadIdx.x;
    __shared__ float sk[128];
    {
        const uint8_t* k = reinterpret_cast<const uint8_t*>(kv) + ((size_t(blk) * 18 + visit * 2) * 32 + tok) * heads * 128 + h * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sk[r + i * 32] = fp8_e4m3_to_f32(k[r + i * 32]) * kv_k_inv_scale;
    }
    __syncwarp();
    const float* a = basis + ((visit * heads + h) * 32 + r) * 128;
    float x = 0.f;
    #pragma unroll 4
    for (int d = 0; d < 128; ++d) x = fmaf(sk[d], a[d], x);
    __syncwarp();
    pool[((((size_t(blk) * 8 + visit) * heads + h) * 32 + tok) * 32 + r)] =
        __nv_fp8_e4m3(fminf(448.f, fmaxf(-448.f, x)));
}
__global__ void project_packed(const uint8_t* kv,const int32_t* table,int stride,const int32_t* sids,const int32_t* pos,int visit,int heads,const float* basis,__nv_fp8_e4m3* pool, float kv_k_inv_scale) {
    int t=blockIdx.x, h=blockIdx.y, position=pos[t];
    int blk=table[size_t(sids[t])*stride+position/32];
    project_one_head(kv,blk,visit,position%32,heads,h,basis,pool,kv_k_inv_scale);
}
__global__ void project_prefill(const uint8_t* kv,const int32_t* table,int stride,const int32_t* cu,const int32_t* sids,const int32_t* start,int maxq,int visit,int heads,const float* basis,__nv_fp8_e4m3* pool, float kv_k_inv_scale) {
    int b=blockIdx.y, h=blockIdx.z;
    int qlen=cu[b+1]-cu[b];
    for(int t=blockIdx.x;t<qlen && t<maxq;t+=gridDim.x) {
        int pos=start[b]+t, blk=table[size_t(sids[b])*stride+pos/32];
        project_one_head(kv,blk,visit,pos%32,heads,h,basis,pool,kv_k_inv_scale);
    }
}
__global__ void project_accepted(const uint8_t* kv,const int32_t* table,int stride,const int32_t* sids,const int32_t* start,const int32_t* len,int heads,const float* basis,__nv_fp8_e4m3* pool, float kv_k_inv_scale, uint32_t visit_map) {
    int t=blockIdx.x, bh=blockIdx.y, visit=(visit_map>>(4*blockIdx.z))&7;
    int b=bh/heads, h=bh%heads;
    if(t>=len[b]) return;
    int pos=start[b]+t,blk=table[size_t(sids[b])*stride+pos/32];
    project_one_head(kv,blk,visit,pos%32,heads,h,basis,pool,kv_k_inv_scale);
}
__global__ void project_blocks(const uint8_t* kv,const int32_t* blocks,int heads,const float* basis,__nv_fp8_e4m3* pool, float kv_k_inv_scale, uint32_t visit_map) {
    int blk=blocks[blockIdx.x], vh=blockIdx.y, tok=blockIdx.z;
    int visit=(visit_map>>(4*(vh/heads)))&7;
    project_one_head(kv,blk,visit,tok,heads,vh%heads,basis,pool,kv_k_inv_scale);
}
__device__ int far_length(const AttentionParams& p,int b) { return max(0,p.start_pos[b]-1024)/32*32; }
__device__ bool sparse_for(int far,int budget,int minfar,int capacity) { return budget>0 && far>max(budget,minfar) && far<=capacity; }
__device__ uint32_t ordered(float f) {
    if(isnan(f)) f=-CUDART_INF_F;
    uint32_t u=__float_as_uint(f);
    return u&0x80000000u ? ~u : u^0x80000000u;
}
__device__ float unorder(uint32_t u) { return __uint_as_float(u&0x80000000u ? u^0x80000000u : ~u); }
__global__ void project_q(AttentionParams p,JssaWorkspace ws,int budget,int minfar) {
    int b=blockIdx.x,h=blockIdx.y,lane=threadIdx.x,far=far_length(p,b);
    if(!sparse_for(far,budget,minfar,ws.max_far_len)) return;
    int row=b*p.local_kv_heads+h;
    if(!lane) { ws.score_minmax[row*2]=0xffffffffu; ws.score_minmax[row*2+1]=0; }
    __shared__ float mean[128];
    int t0=p.cu_seqlens_q[b], t1=p.cu_seqlens_q[b+1];
    for(int d=lane;d<128;d+=32) {
        float x=0;
        if (t0 < t1) {
            for(int g=0;g<3;++g) x+=__bfloat162float(p.q[(size_t(t0)*p.local_q_heads+h*3+g)*128+d]);
        }
        mean[d]=t0 < t1 ? x/3.0f : 0.0f;
    }
    __syncwarp();
    const float* a=ws.basis+((p.global_layer_idx*p.local_kv_heads+h)*32+lane)*128;
    float x=0; for(int d=0;d<128;++d) x=fmaf(mean[d],a[d],x);
    ws.q_proj[row*32+lane]=x;
}
__global__ void score_pages(AttentionParams p,JssaWorkspace ws,int budget,int minfar) {
    int row=blockIdx.y,b=row/p.local_kv_heads,h=row%p.local_kv_heads;
    int far=far_length(p,b); if(!sparse_for(far,budget,minfar,ws.max_far_len)) return;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    __shared__ __align__(16) __nv_fp8_e4m3 sk[4][32][32];
    __shared__ float sq[32];
    if (threadIdx.x < 32) sq[threadIdx.x] = ws.q_proj[row * 32 + threadIdx.x];
    __syncthreads();
    uint32_t lo=0xffffffffu,hi=0;
    const int32_t* bt = p.block_table + size_t(p.seq_ids[b]) * p.max_blocks_per_seq;
    float* dst_row = ws.scores + size_t(row) * ws.max_far_len;
    for(int pg=blockIdx.x*4+warp;pg<far/32;pg+=gridDim.x*4) {
        int blk=bt[pg];
        const uint4* src = reinterpret_cast<const uint4*>(
            ws.projk_pool + (((size_t(blk)*8+p.global_layer_idx)*p.local_kv_heads+h)*32)*32);
        uint4* dst = reinterpret_cast<uint4*>(&sk[warp][0][0]);
        dst[lane] = src[lane];
        dst[lane + 32] = src[lane + 32];
        __syncwarp();
        const __nv_fp8_e4m3* kr = &sk[warp][lane][0];
        float x=0;
        #pragma unroll
        for(int d=0;d<32;++d) x=fmaf(float(kr[d]),sq[d],x);
        __syncwarp();
        dst_row[pg*32+lane]=x;
        uint32_t u=ordered(x); lo=min(lo,u); hi=max(hi,u);
    }
    for(int d=16;d;d>>=1) { lo=min(lo,__shfl_down_sync(0xffffffffu,lo,d)); hi=max(hi,__shfl_down_sync(0xffffffffu,hi,d)); }
    if(!lane && lo!=0xffffffffu) { atomicMin(ws.score_minmax+row*2,lo); atomicMax(ws.score_minmax+row*2+1,hi); }
}
__device__ void find_bucket(const uint32_t* hist,int bins,int k,int* bucket,int* remaining,uint32_t* totals) {
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,per=(bins+255)/256,high=bins-1-tid*per;
    uint32_t count=0; for(int j=0;j<per;++j) if(high-j>=0) count+=hist[high-j];
    uint32_t scan=count; for(int d=1;d<32;d*=2) { uint32_t v=__shfl_up_sync(0xffffffffu,scan,d); if(lane>=d) scan+=v; }
    if(lane==31) totals[warp]=scan; __syncthreads();
    uint32_t before=scan-count; for(int w=0;w<warp;++w) before+=totals[w];
    for(int j=0;j<per && high-j>=0;++j) { uint32_t c=hist[high-j]; if(before<uint32_t(k) && before+c>=uint32_t(k)) { *bucket=high-j; *remaining=k-int(before); } before+=c; }
    __syncthreads();
}
__device__ int linear_bin(float x,float low,float scale) {
    if(isnan(x)) return 0;
    return min(4095,max(0,int((x-low)*scale)));
}
__global__ void topk(AttentionParams p,JssaWorkspace ws,int K,int minfar) {
    int b=blockIdx.x,h=blockIdx.y,tid=threadIdx.x,far=far_length(p,b);
    if(!sparse_for(far,K,minfar,ws.max_far_len)) return;
    int row=b*p.local_kv_heads+h; const float* in=ws.scores+size_t(row)*ws.max_far_len; int* out=ws.sel_idx+size_t(row)*ws.max_budget;
    __shared__ uint32_t hist[4096], vals[2048], totals[8];
    __shared__ int ids[2048],bucket,rem,emit,count,chosen,use_cands,eq_count;
    __shared__ uint32_t prefix,mask,pos_prefix,pos_mask;
    float low=unorder(ws.score_minmax[row*2]),high=unorder(ws.score_minmax[row*2+1]);
    bool linear=isfinite(low) && isfinite(high) && high>low && isfinite(high-low) && isfinite(4095.f/(high-low));
    if(!tid) {emit=0; count=0; rem=K; prefix=0; mask=0; use_cands=0; eq_count=0;}
    __syncthreads();
    if(linear) {
        float scale=4095.f/(high-low);
        for(int i=tid;i<4096;i+=256) hist[i]=0; __syncthreads();
        for(int i=tid;i<far;i+=256) atomicAdd(hist+linear_bin(in[i],low,scale),1u);
        __syncthreads(); find_bucket(hist,4096,K,&bucket,&rem,totals);
        if(!tid) {chosen=bucket; use_cands=hist[bucket]<=2048;}
        __syncthreads();
        if(use_cands) {
            for(int i=tid;i<far;i+=256) { int bin=linear_bin(in[i],low,scale); if(bin>chosen) out[atomicAdd(&emit,1)]=i; else if(bin==chosen) {int j=atomicAdd(&count,1); ids[j]=i; vals[j]=ordered(in[i]);} }
            __syncthreads();
        } else { if(!tid) rem=K; __syncthreads(); }
    }
    for(int shift=24;shift>=0;shift-=8) {
        for(int i=tid;i<256;i+=256) hist[i]=0; __syncthreads();
        int n=use_cands ? count : far;
        for(int j=tid;j<n;j+=256) { uint32_t u=use_cands?vals[j]:ordered(in[j]); if((u&mask)==prefix) atomicAdd(hist+((u>>shift)&255),1u); }
        __syncthreads(); find_bucket(hist,256,rem,&bucket,&rem,totals);
        if(!tid) { prefix|=uint32_t(bucket)<<shift; mask|=255u<<shift; }
        __syncthreads();
    }
    int n=use_cands ? count : far;
    for(int j=tid;j<n;j+=256) {
        uint32_t u=use_cands?vals[j]:ordered(in[j]);
        if(u>prefix) out[atomicAdd(&emit,1)]=use_cands?ids[j]:j;
        else if(u==prefix) atomicAdd(&eq_count,1);
    }
    __syncthreads();
    int need=K-emit;
    __syncthreads();
    if(need>0) {
        if(eq_count<=need) {
            for(int j=tid;j<n;j+=256) {
                uint32_t u=use_cands?vals[j]:ordered(in[j]);
                if(u==prefix) out[atomicAdd(&emit,1)]=use_cands?ids[j]:j;
            }
        } else {
            if(!tid) { pos_prefix=0; pos_mask=0; rem=need; }
            __syncthreads();
            for(int shift=24;shift>=0;shift-=8) {
                for(int i=tid;i<256;i+=256) hist[i]=0; __syncthreads();
                for(int j=tid;j<n;j+=256) {
                    uint32_t u=use_cands?vals[j]:ordered(in[j]);
                    if(u==prefix) {
                        uint32_t pos=uint32_t(use_cands?ids[j]:j);
                        if((pos&pos_mask)==pos_prefix) atomicAdd(hist+((pos>>shift)&255),1u);
                    }
                }
                __syncthreads(); find_bucket(hist,256,rem,&bucket,&rem,totals);
                if(!tid) { pos_prefix|=uint32_t(bucket)<<shift; pos_mask|=255u<<shift; }
                __syncthreads();
            }
            for(int j=tid;j<n;j+=256) {
                uint32_t u=use_cands?vals[j]:ordered(in[j]);
                if(u==prefix) {
                    uint32_t pos=uint32_t(use_cands?ids[j]:j);
                    if(pos>=pos_prefix) out[atomicAdd(&emit,1)]=int(pos);
                }
            }
        }
    }
}
} // namespace
void launch_jssa_project_packed_tokens(const uint8_t* kv,const int32_t* table,int stride,const int32_t* sids,const int32_t* pos,int T,int visit,int heads,const float* basis,__nv_fp8_e4m3* pool,cudaStream_t stream, float kv_k_inv_scale) {
    if (T>0) {
        project_packed<<<dim3(T,heads),32,0,stream>>>(kv,table,stride,sids,pos,visit,heads,basis,pool,kv_k_inv_scale);
    }
}
void launch_jssa_project_prefill(const uint8_t* kv,const int32_t* table,int stride,const int32_t* cu,const int32_t* sids,const int32_t* start,int B,int maxq,int visit,int heads,const float* basis,__nv_fp8_e4m3* pool,cudaStream_t stream, float kv_k_inv_scale) {
    if (B>0 && maxq>0) {
        project_prefill<<<dim3(std::min(maxq,1024),B,heads),32,0,stream>>>(kv,table,stride,cu,sids,start,maxq,visit,heads,basis,pool,kv_k_inv_scale);
    }
}
static inline int pack_active_visits(uint8_t visit_mask, uint32_t& visit_map) {
    visit_map = 0; int nv = 0;
    for (int v = 0; v < 8; ++v) if (visit_mask & (1u << v)) visit_map |= (uint32_t(v) << (4 * nv++));
    return nv;
}
void launch_jssa_project_accepted(const uint8_t* kv,const int32_t* table,int stride,const int32_t* sids,const int32_t* start,const int32_t* len,int B,int heads,const float* basis,__nv_fp8_e4m3* pool,cudaStream_t stream, float kv_k_inv_scale, uint8_t visit_mask) {
    uint32_t visit_map = 0; int nv = pack_active_visits(visit_mask, visit_map);
    if (B>0 && nv>0) {
        project_accepted<<<dim3(8,B*heads,nv),32,0,stream>>>(kv,table,stride,sids,start,len,heads,basis,pool,kv_k_inv_scale,visit_map);
    }
}
void launch_jssa_project_blocks(const uint8_t* kv,const int32_t* ids,int n,int heads,const float* basis,__nv_fp8_e4m3* pool,cudaStream_t stream, float kv_k_inv_scale, uint8_t visit_mask) {
    uint32_t visit_map = 0; int nv = pack_active_visits(visit_mask, visit_map);
    if (n>0 && nv>0) {
        project_blocks<<<dim3(n,nv*heads,32),32,0,stream>>>(kv,ids,heads,basis,pool,kv_k_inv_scale,visit_map);
    }
}
void launch_jssa_attention(const JssaAttentionParams& p,const JssaWorkspace& ws,int budget,int minfar,int splits,float* attn_ws,cudaStream_t stream) {
    if(p.batch<=0 || p.max_q_len<=0) return;
    budget=budget>0 ? int(std::min((int64_t(budget)+15)/16*16,int64_t(ws.max_budget/16)*16)) : 0;
    splits=std::max(1,splits);
    size_t per=sizeof(float)*132*size_t(p.local_q_heads)*size_t(std::max(1,p.total_tokens));
    splits=std::min(splits,int(std::max(size_t(1),p.ws_bytes/per)));
    if(budget>0) {
        project_q<<<dim3(p.batch,p.local_kv_heads),32,0,stream>>>(p,ws,budget,minfar);
        int grid=std::max(8,256/std::max(1,p.batch*p.local_kv_heads));
        score_pages<<<dim3(grid,p.batch*p.local_kv_heads),128,0,stream>>>(p,ws,budget,minfar);
        topk<<<dim3(p.batch,p.local_kv_heads),256,0,stream>>>(p,ws,budget,minfar);
    }
    attention_tensor_indexed<<<dim3((p.max_q_len+7)/8,p.batch*p.local_kv_heads,splits),64,0,stream>>>(p,ws.sel_idx,budget,minfar,ws.max_far_len,ws.max_budget,splits,attn_ws);
    if(splits>1) {
        attention_merge_indexed<<<dim3(p.batch,p.max_q_len,p.local_q_heads),32,0,stream>>>(p,budget,minfar,ws.max_far_len,splits,attn_ws);
    }
}
}

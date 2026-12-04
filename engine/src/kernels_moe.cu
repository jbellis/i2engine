#include "kernels_moe.cuh"
#include "fp4_fp8_ptx.cuh"
#include <cstdint>
#include <type_traits>
#ifndef MOE_DECODE_BM
#define MOE_DECODE_BM 32
#endif
#ifndef MOE_WARPS
#define MOE_WARPS 8
#endif
static_assert(MOE_DECODE_BM == 16 || MOE_DECODE_BM == 32);
static_assert(MOE_WARPS == 4 || MOE_WARPS == 8);
namespace i2m {
namespace {
constexpr int H=2304, I=1152;
// Each chunk preserves route order; prefix converts chunk counts to absolute bases.
__global__ void chunk_histogram(const int* ids,int p,int rank,int tp,int ne,int* counts) {
    extern __shared__ int hist[];
    for(int e=threadIdx.x;e<ne;e+=blockDim.x) hist[e]=0;
    __syncthreads();
    int i=blockIdx.x*256+threadIdx.x;
    if(i<p) { int id=ids[i]; if(id>=0 && id%tp==rank && id/tp<ne) atomicAdd(hist+id/tp,1); }
    __syncthreads();
    for(int e=threadIdx.x;e<ne;e+=blockDim.x) counts[blockIdx.x*ne+e]=hist[e];
}
__global__ void chunk_prefix(int ne,int chunks,int tile_m,MoeWorkspace w) {
    // One thread per expert scans chunks; one thread then constructs the tile list.
    int e=threadIdx.x;
    for(;e<ne;e+=blockDim.x) { int sum=0; for(int c=0;c<chunks;c++) { int &v=w.chunk_counts[c*ne+e]; int n=v; v=sum; sum+=n; } w.expert_offsets[e]=sum; }
    __syncthreads();
    if(threadIdx.x==0) { int total=0,active=0,tiles=0;
        for(int j=0;j<ne;j++) { int n=w.expert_offsets[j]; w.expert_offsets[j]=total;
            if(n) w.active_experts[active++]=j;
            for(int k=0;k<n;k+=tile_m) { w.tile_expert[tiles]=j; w.tile_base[tiles]=total+k; w.tile_len[tiles++]=min(tile_m,n-k); }
            total+=n;
        }
        w.expert_offsets[ne]=total; *w.num_active=active; *w.num_tiles=tiles;
    }
}
__global__ void chunk_scatter(const int* ids,const float* weights,int p,int rank,int tp,int ne,MoeWorkspace w) {
    extern __shared__ int hist[]; // eight warp histograms
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int j=threadIdx.x;j<8*ne;j+=256) hist[j]=0;
    __syncthreads();
    int i=blockIdx.x*256+threadIdx.x, id=i<p?ids[i]:-1;
    int e=(id>=0 && id%tp==rank && id/tp<ne)?id/tp:-1;
    unsigned same=__match_any_sync(0xffffffffu,e);
    if(e>=0 && lane==__ffs(same)-1) hist[warp*ne+e]=__popc(same);
    __syncthreads();
    if(e>=0) { int prior=0; for(int j=0;j<warp;j++) prior+=hist[j*ne+e];
        int pos=w.expert_offsets[e]+w.chunk_counts[blockIdx.x*ne+e]+prior+__popc(same & ((1u<<lane)-1));
        w.sorted_token_ids[pos]=i/8; w.sorted_expert_ids[pos]=e; w.sorted_weights[pos]=weights[i]; w.sorted_slot_ids[pos]=i;
    }
}

__global__ void route_masks(const int* ids,uint8_t* masks,int t,int rank,int tp,int ne) {
    int token=blockIdx.x*blockDim.x+threadIdx.x;
    if(token<t){unsigned mask=0;for(int k=0;k<8;++k){int id=ids[token*8+k];if(id>=0 && id%tp==rank && id/tp<ne) mask|=1u<<k;}masks[token]=uint8_t(mask);}
}

__global__ void route_pack_fused(const int* ids,const float* weights,int p,int rank,int tp,int ne,int tile_m,MoeWorkspace w) {
    __shared__ int counts[128], offsets[129], cursors[128];
    __shared__ int warp_counts[8][128];
    __shared__ unsigned masks[256];
    int tid=threadIdx.x;
    if(tid<ne) counts[tid]=0;
    if(tid<p/8) masks[tid]=0;
    __syncthreads();
    for(int i=tid;i<p;i+=256) {
        int id=ids[i];
        if(id>=0 && id%tp==rank && id/tp<ne) { atomicAdd(&counts[id/tp],1); atomicOr(&masks[i/8],1u<<(i%8)); }
    }
    __syncthreads();
    if(tid<p/8) w.local_route_mask[tid]=uint8_t(masks[tid]);
    if(tid<32) {
        int total=0, na=0;
        for(int base=0;base<ne;base+=32) {
            int e=base+tid, count=e<ne ? counts[e] : 0;
            int sum=count, n=count!=0;
            for(int d=1;d<32;d*=2) {
                int v=__shfl_up_sync(0xffffffff,sum,d);
                int f=__shfl_up_sync(0xffffffff,n,d);
                if(tid>=d) { sum+=v; n+=f; }
            }
            if(e<ne) {
                offsets[e]=total+sum-count; cursors[e]=offsets[e];
                w.expert_offsets[e]=offsets[e];
                if(count) w.active_experts[na+n-1]=e;
            }
            total+=__shfl_sync(0xffffffff,sum,31);
            na+=__shfl_sync(0xffffffff,n,31);
        }
        if(!tid) { offsets[ne]=total; w.expert_offsets[ne]=offsets[ne]; *w.num_active=na; }
    }
    __syncthreads();
    if(tile_m>0) {
        if(tid==0) {
            int tiles=0;
            for(int e=0;e<ne;++e) for(int k=0;k<counts[e];k+=tile_m) {
                w.tile_expert[tiles]=e; w.tile_base[tiles]=offsets[e]+k;
                w.tile_len[tiles++]=min(tile_m,counts[e]-k);
            }
            *w.num_tiles=tiles;
        }
        int lane=tid%32, warp=tid/32;
        for(int base=0;base<p;base+=256) {
            for(int j=tid;j<8*128;j+=256) reinterpret_cast<int*>(warp_counts)[j]=0;
            __syncthreads();
            int i=base+tid, id=i<p?ids[i]:-1;
            int e=(id>=0 && id%tp==rank && id/tp<ne)?id/tp:-1;
            unsigned same=__match_any_sync(0xffffffffu,e);
            if(e>=0 && lane==__ffs(same)-1) warp_counts[warp][e]=__popc(same);
            __syncthreads();
            if(e>=0) {
                int prior=0; for(int j=0;j<warp;++j) prior+=warp_counts[j][e];
                int o=cursors[e]+prior+__popc(same & ((1u<<lane)-1));
                w.sorted_token_ids[o]=i/8; w.sorted_expert_ids[o]=e; w.sorted_weights[o]=weights[i]; w.sorted_slot_ids[o]=i;
            }
            __syncthreads();
            if(tid<ne) { int n=0; for(int j=0;j<8;++j) n+=warp_counts[j][tid]; cursors[tid]+=n; }
            __syncthreads();
        }
    } else for(int i=tid;i<p;i+=256) {
        int id=ids[i];
        if(id>=0 && id%tp==rank && id/tp<ne) {
            int e=id/tp, o=atomicAdd(&cursors[e],1);
            w.sorted_token_ids[o]=i/8; w.sorted_expert_ids[o]=e; w.sorted_weights[o]=weights[i]; w.sorted_slot_ids[o]=i;
        }
    }
}

template<int NT, int STRIDE, typename T>
__device__ __forceinline__ void load_b_tiles(const T* tile, int lane, int k_off, uint32_t (&b0)[NT], uint32_t (&b1)[NT]) {
    if constexpr(NT == 1) {
        int off=(lane/4)*STRIDE+k_off+(lane%4)*2;
        b0[0]=*reinterpret_cast<const uint32_t*>(tile+off);
        b1[0]=*reinterpret_cast<const uint32_t*>(tile+off+8);
    } else {
        #pragma unroll
        for(int n=0;n<NT;n+=2) {
            int row=n*8+(lane & 7)+((lane >> 4)*8);
            int col=k_off+((lane & 8) ? 8 : 0);
            unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(tile+row*STRIDE+col));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(b0[n]),"=r"(b1[n]),"=r"(b0[n+1]),"=r"(b1[n+1]) : "r"(addr));
        }
    }
}

template<bool FP4, int NT, int K, bool BF=false, int STAGE_K=128>
__device__ __forceinline__ void tile_dot(const uint8_t* weights, const uint8_t* scales,
        float g_scale, int e, int mt, int chunk, int lane,
        const std::conditional_t<BF, __nv_bfloat16, __half>* tile, float (&acc)[NT][4],
        uint4& next_pack, uint2& next_scale4, uint16_t& next_scale8) {
    int gid=lane/4;
    constexpr int CK=FP4 ? 64 : 32;
    #pragma unroll
    for (int c=0;c<STAGE_K/CK;c++) {
        int kc=chunk/CK+c;
        int64_t index=(int64_t(e)*144+mt)*(K/CK)+kc;
        uint4 pack=next_pack;
        uint2 scale4=next_scale4;
        uint16_t scale8=next_scale8;
        if(chunk+c*CK+CK<K) {
            next_pack=reinterpret_cast<const uint4*>(weights)[(index+1)*32+lane];
            if constexpr(FP4) next_scale4=reinterpret_cast<const uint2*>(scales)[(index+1)*8+gid];
            else next_scale8=reinterpret_cast<const uint16_t*>(scales)[(index+1)*8+gid];
        }
        uint32_t words[4]={pack.x,pack.y,pack.z,pack.w};
        float s0[4], s1[4];
        __half2 s0_lo, s0_hi, s1_lo, s1_hi;
        if constexpr(FP4) {
            uint2 sp=scale4;
            if constexpr(BF) {
                fp8x4_e4m3_to_half2x2(sp.x,s0_lo,s0_hi);
                fp8x4_e4m3_to_half2x2(sp.y,s1_lo,s1_hi);
            } else {
                __half2 a,b;
                fp8x4_e4m3_to_half2x2(sp.x,a,b);
                float2 x=__half22float2(a), y=__half22float2(b);
                s0[0]=x.x*g_scale; s0[1]=x.y*g_scale; s0[2]=y.x*g_scale; s0[3]=y.y*g_scale;
                fp8x4_e4m3_to_half2x2(sp.y,a,b);
                x=__half22float2(a); y=__half22float2(b);
                s1[0]=x.x*g_scale; s1[1]=x.y*g_scale; s1[2]=y.x*g_scale; s1[3]=y.y*g_scale;
            }
        } else {
            uint16_t sp=scale8;
            s0[0]=ue8m0_to_f32(sp & 255); s1[0]=ue8m0_to_f32(sp >> 8);
        }
        float d[NT][4]={};
        #pragma unroll
        for(int kg=0;kg<(FP4 ? 4 : 2);kg++) {
            __half2 h0,h1,h2,h3;
            if constexpr(FP4) fp4x8_to_half2x4(words[kg],h0,h1,h2,h3);
            else {
                fp8x4_e4m3_to_half2x2(words[kg*2],h0,h1);
                fp8x4_e4m3_to_half2x2(words[kg*2+1],h2,h3);
            }
            if constexpr(BF && FP4) {
                __half2 sc0=(kg & 1) ? __high2half2(kg < 2 ? s0_lo : s0_hi) : __low2half2(kg < 2 ? s0_lo : s0_hi);
                __half2 sc1=(kg & 1) ? __high2half2(kg < 2 ? s1_lo : s1_hi) : __low2half2(kg < 2 ? s1_lo : s1_hi);
                h0=__hmul2(h0,sc0); h2=__hmul2(h2,sc0); h1=__hmul2(h1,sc1); h3=__hmul2(h3,sc1);
            }
            uint32_t a0=BF ? half2_to_bf16x2_u32(h0) : reinterpret_cast<const uint32_t&>(h0), a1=BF ? half2_to_bf16x2_u32(h1) : reinterpret_cast<const uint32_t&>(h1);
            uint32_t a2=BF ? half2_to_bf16x2_u32(h2) : reinterpret_cast<const uint32_t&>(h2), a3=BF ? half2_to_bf16x2_u32(h3) : reinterpret_cast<const uint32_t&>(h3);
            uint32_t bs0[NT],bs1[NT];
            load_b_tiles<NT,STAGE_K+8>(tile,lane,c*CK+kg*16,bs0,bs1);
            #pragma unroll
            for(int n=0;n<NT;n++) {
                uint32_t b0=bs0[n],b1=bs1[n];
                if constexpr(BF && FP4) {
                    mma_bf16_m16n8k16(acc[n][0],acc[n][1],acc[n][2],acc[n][3],a0,a1,a2,a3,b0,b1,acc[n][0],acc[n][1],acc[n][2],acc[n][3]);
                } else if constexpr(FP4) {
                    float d0,d1,d2,d3;
                    mma_f16_m16n8k16(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,0,0,0,0);
                    acc[n][0]+=d0*s0[kg]; acc[n][1]+=d1*s0[kg];
                    acc[n][2]+=d2*s1[kg]; acc[n][3]+=d3*s1[kg];
                } else {
                    if constexpr(BF) mma_bf16_m16n8k16(d[n][0],d[n][1],d[n][2],d[n][3],a0,a1,a2,a3,b0,b1,d[n][0],d[n][1],d[n][2],d[n][3]);
                    else mma_f16_m16n8k16(d[n][0],d[n][1],d[n][2],d[n][3],a0,a1,a2,a3,b0,b1,d[n][0],d[n][1],d[n][2],d[n][3]);
                }
            }
        }
        if constexpr(!FP4) {
            #pragma unroll
            for(int n=0;n<NT;n++) {
                acc[n][0]+=d[n][0]*s0[0]; acc[n][1]+=d[n][1]*s0[0];
                acc[n][2]+=d[n][2]*s1[0]; acc[n][3]+=d[n][3]*s1[0];
            }
        }
    }
}

template<bool FIRST, int NT, bool BF>
__device__ __forceinline__ void load_tile_async(const std::conditional_t<BF, __nv_bfloat16, __half>* x, MoeWorkspace ws,
        int base, int mb, int chunk, std::conditional_t<BF, __nv_bfloat16, __half>* tile, const int* tid) {
    for(int q=threadIdx.x;q<NT*128;q+=blockDim.x) {
        int t=q/16, k=(q%16)*8;
        const std::conditional_t<BF, __nv_bfloat16, __half>* src;
        // Keep the pointer valid even for zero-filled rows.
        if constexpr(FIRST) src=x+int64_t(t<mb ? tid[t] : 0)*H+chunk+k;
        else src=reinterpret_cast<const std::conditional_t<BF, __nv_bfloat16, __half>*>(ws.activated)+int64_t(base+(t<mb ? t : 0))*I+chunk+k;
        unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(tile+t*136+k));
        int bytes=t<mb ? 16 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool FP4, bool FIRST, int NT, bool DET=false, bool BF=false>
__device__ __forceinline__ void run_tile(const std::conditional_t<BF, __nv_bfloat16, __half>* x, MoeWeights w, MoeWorkspace ws,
        int e, int mt, int base, int mb, std::conditional_t<BF, __nv_bfloat16, __half>* tile, const int* tid, const float* rw, const int* slots=nullptr) {
    constexpr int K=FIRST ? H : I;
    int lane=threadIdx.x%32, gid=lane/4, tg=lane%4;
    float acc[NT][4]={};
    float g_scale=FP4 ? (FIRST ? w.g13[e] : w.g2[e]) : 1.0f;
    constexpr int STAGE=NT*8*136;
    load_tile_async<FIRST,NT,BF>(x,ws,base,mb,0,tile,tid);
    constexpr int CK=FP4 ? 64 : 32;
    const uint8_t* weights=FIRST ? w.w13 : w.w2;
    const uint8_t* scales=FIRST ? w.s13 : w.s2;
    int64_t first=(int64_t(e)*144+mt)*(K/CK);
    uint4 next_pack=reinterpret_cast<const uint4*>(weights)[first*32+lane];
    uint2 next_scale4{}; uint16_t next_scale8=0;
    if constexpr(FP4) next_scale4=reinterpret_cast<const uint2*>(scales)[first*8+gid];
    else next_scale8=reinterpret_cast<const uint16_t*>(scales)[first*8+gid];
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for(int chunk=0;chunk<K;chunk+=128) {
        int stage=(chunk/128)&1;
        if(chunk+128<K) load_tile_async<FIRST,NT,BF>(x,ws,base,mb,chunk+128,tile+(1-stage)*STAGE,tid);
        tile_dot<FP4,NT,K,BF>(FIRST ? w.w13 : w.w2,FIRST ? w.s13 : w.s2,
                          g_scale,e,mt,chunk,lane,tile+stage*STAGE,acc,next_pack,next_scale4,next_scale8);
        if(chunk+128<K) { asm volatile("cp.async.wait_group 0;" ::: "memory"); __syncthreads(); }
    }
    if constexpr(BF && FP4) {
        #pragma unroll
        for(int n=0;n<NT;n++) for(int j=0;j<4;j++) acc[n][j]*=g_scale;
    }
    #pragma unroll
    for(int n=0;n<NT;n++) {
        int t0=n*8+tg*2;
        #pragma unroll
        for(int j=0;j<2;j++) {
            int t=t0+j;
            if(t<mb) {
                if constexpr(FIRST) {
                    float g=acc[n][j], u=acc[n][j+2];
                    float v=(4.0f*tanhf(g*0.25f)/(1.0f+expf(-g)))*(25.0f*tanhf(u*0.04f))*rw[t];
                    if constexpr(BF) reinterpret_cast<__nv_bfloat16*>(ws.activated)[int64_t(base+t)*I+mt*8+gid]=__float2bfloat16_rn(v);
                    else ws.activated[int64_t(base+t)*I+mt*8+gid]=__float2half_rn(fminf(65504.0f,fmaxf(-65504.0f,v)));
                } else {
                    int row=mt*16+gid;
                    if constexpr(DET) {
                        ws.w2_slots[int64_t(slots[t])*H+row]=acc[n][j];
                        ws.w2_slots[int64_t(slots[t])*H+row+8]=acc[n][j+2];
                    } else {
                        atomicAdd(ws.accum+int64_t(tid[t])*H+row,acc[n][j]);
                        atomicAdd(ws.accum+int64_t(tid[t])*H+row+8,acc[n][j+2]);
                    }
                }
            }
        }
    }
}

template<bool FIRST, int NT>
__device__ __forceinline__ void load_tile_async_k64(const __nv_bfloat16* x, MoeWorkspace ws,
        int base, int mb, int chunk, __nv_bfloat16* tile, const int* tid) {
    for(int q=threadIdx.x;q<NT*64;q+=blockDim.x) {
        int t=q/8, k=(q%8)*8;
        const __nv_bfloat16* src;
        // Keep the pointer valid even for zero-filled rows.
        if constexpr(FIRST) src=x+int64_t(t<mb ? tid[t] : 0)*H+chunk+k;
        else src=reinterpret_cast<const __nv_bfloat16*>(ws.activated)+int64_t(base+(t<mb ? t : 0))*I+chunk+k;
        unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(tile+t*72+k));
        int bytes=t<mb ? 16 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool FP4, bool FIRST, int NT, bool DET=false>
__device__ __forceinline__ void run_tile_k64(const __nv_bfloat16* x, MoeWeights w, MoeWorkspace ws,
        int e, int mt, int base, int mb, __nv_bfloat16* tile, const int* tid, const float* rw, const int* slots=nullptr) {
    constexpr int K=FIRST ? H : I;
    int lane=threadIdx.x%32, gid=lane/4, tg=lane%4;
    float acc[NT][4]={};
    float g_scale=FP4 ? (FIRST ? w.g13[e] : w.g2[e]) : 1.0f;
    constexpr int STAGE=NT*8*72;
    load_tile_async_k64<FIRST,NT>(x,ws,base,mb,0,tile,tid);
    constexpr int CK=FP4 ? 64 : 32;
    const uint8_t* weights=FIRST ? w.w13 : w.w2;
    const uint8_t* scales=FIRST ? w.s13 : w.s2;
    int64_t first=(int64_t(e)*144+mt)*(K/CK);
    uint4 next_pack=reinterpret_cast<const uint4*>(weights)[first*32+lane];
    uint2 next_scale4{}; uint16_t next_scale8=0;
    if constexpr(FP4) next_scale4=reinterpret_cast<const uint2*>(scales)[first*8+gid];
    else next_scale8=reinterpret_cast<const uint16_t*>(scales)[first*8+gid];
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for(int chunk=0;chunk<K;chunk+=64) {
        int stage=(chunk/64)&1;
        if(chunk+64<K) load_tile_async_k64<FIRST,NT>(x,ws,base,mb,chunk+64,tile+(1-stage)*STAGE,tid);
        tile_dot<FP4,NT,K,true,64>(weights,scales,g_scale,e,mt,chunk,lane,tile+stage*STAGE,acc,next_pack,next_scale4,next_scale8);
        if(chunk+64<K) { asm volatile("cp.async.wait_group 0;" ::: "memory"); __syncthreads(); }
    }
    if constexpr(FP4) {
        #pragma unroll
        for(int n=0;n<NT;n++) for(int j=0;j<4;j++) acc[n][j]*=g_scale;
    }
    #pragma unroll
    for(int n=0;n<NT;n++) {
        int t0=n*8+tg*2;
        #pragma unroll
        for(int j=0;j<2;j++) {
            int t=t0+j;
            if(t<mb) {
                if constexpr(FIRST) {
                    float g=acc[n][j], u=acc[n][j+2];
                    float v=(4.0f*tanhf(g*0.25f)/(1.0f+expf(-g)))*(25.0f*tanhf(u*0.04f))*rw[t];
                    if constexpr(true) reinterpret_cast<__nv_bfloat16*>(ws.activated)[int64_t(base+t)*I+mt*8+gid]=__float2bfloat16_rn(v);
                    else ws.activated[int64_t(base+t)*I+mt*8+gid]=__float2half_rn(fminf(65504.0f,fmaxf(-65504.0f,v)));
                } else {
                    int row=mt*16+gid;
                    if constexpr(DET) {
                        ws.w2_slots[int64_t(slots[t])*H+row]=acc[n][j];
                        ws.w2_slots[int64_t(slots[t])*H+row+8]=acc[n][j+2];
                    } else {
                        atomicAdd(ws.accum+int64_t(tid[t])*H+row,acc[n][j]);
                        atomicAdd(ws.accum+int64_t(tid[t])*H+row+8,acc[n][j+2]);
                    }
                }
            }
        }
    }
}

template<bool FP4, bool FIRST, bool DET=false, bool BF=false>
__global__ void grouped(const std::conditional_t<BF, __nv_bfloat16, __half>* x,MoeWeights w,MoeWorkspace ws) {
    __shared__ __align__(16) std::conditional_t<BF, __nv_bfloat16, __half> tile[2*MOE_DECODE_BM*136];
    __shared__ int tid[MOE_DECODE_BM], slots[MOE_DECODE_BM];
    __shared__ float rw[MOE_DECODE_BM];
    if(blockIdx.y>=*ws.num_active) return;
    int e=ws.active_experts[blockIdx.y], mt=blockIdx.x*MOE_WARPS+threadIdx.x/32;
    int start=ws.expert_offsets[e], end=ws.expert_offsets[e+1];
    if(start==end) return;
    for(int base=start;base<end;base+=MOE_DECODE_BM) {
        int mb=min(MOE_DECODE_BM,end-base);
        if(threadIdx.x<mb) { tid[threadIdx.x]=ws.sorted_token_ids[base+threadIdx.x]; rw[threadIdx.x]=ws.sorted_weights[base+threadIdx.x]; if constexpr(DET) slots[threadIdx.x]=ws.sorted_slot_ids[base+threadIdx.x]; }
        __syncthreads();
        if constexpr(MOE_DECODE_BM == 32) {
            if(mb>16) { run_tile<FP4,FIRST,4,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots); }
            else if(mb>8) { run_tile<FP4,FIRST,2,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots); }
            else { run_tile<FP4,FIRST,1,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots); }
        } else if(mb>8) run_tile<FP4,FIRST,2,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
        else run_tile<FP4,FIRST,1,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
        __syncthreads();
    }
}
template<bool FP4, bool FIRST, bool DET=false, bool BF=false>
__global__ void grouped_prefill(const std::conditional_t<BF, __nv_bfloat16, __half>* x,MoeWeights w,MoeWorkspace ws) {
    __shared__ __align__(16) std::conditional_t<BF, __nv_bfloat16, __half> tile[2*32*136];
    __shared__ int tid[32], slots[32];
    __shared__ float rw[32];
    if(blockIdx.y>=*ws.num_tiles) return;
    int e=ws.tile_expert[blockIdx.y], base=ws.tile_base[blockIdx.y], mb=ws.tile_len[blockIdx.y];
    int mt=blockIdx.x*MOE_WARPS+threadIdx.x/32;
    if(threadIdx.x<mb) { tid[threadIdx.x]=ws.sorted_token_ids[base+threadIdx.x]; rw[threadIdx.x]=ws.sorted_weights[base+threadIdx.x]; if constexpr(DET) slots[threadIdx.x]=ws.sorted_slot_ids[base+threadIdx.x]; }
    __syncthreads();
    if(mb>16) run_tile<FP4,FIRST,4,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
    else if(mb>8) run_tile<FP4,FIRST,2,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
    else run_tile<FP4,FIRST,1,DET,BF>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
}
template<bool FP4, bool FIRST, bool DET=false>
__global__ void grouped_prefill_bm64_k64(const __nv_bfloat16* x,MoeWeights w,MoeWorkspace ws) {
    __shared__ __align__(16) __nv_bfloat16 tile[2*64*72];
    __shared__ int tid[64], slots[64];
    __shared__ float rw[64];
    if(blockIdx.y>=*ws.num_tiles) return;
    int e=ws.tile_expert[blockIdx.y],base=ws.tile_base[blockIdx.y],mb=ws.tile_len[blockIdx.y];
    int mt=blockIdx.x*MOE_WARPS+threadIdx.x/32;
    if(threadIdx.x<mb) { tid[threadIdx.x]=ws.sorted_token_ids[base+threadIdx.x]; rw[threadIdx.x]=ws.sorted_weights[base+threadIdx.x]; if constexpr(DET) slots[threadIdx.x]=ws.sorted_slot_ids[base+threadIdx.x]; }
    __syncthreads();
    if(mb>32) run_tile_k64<FP4,FIRST,8,DET>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
    else if(mb>16) run_tile_k64<FP4,FIRST,4,DET>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
    else if(mb>8) run_tile_k64<FP4,FIRST,2,DET>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
    else run_tile_k64<FP4,FIRST,1,DET>(x,w,ws,e,mt,base,mb,tile,tid,rw,slots);
}
__global__ void cast_input(const __nv_bfloat16* x, __half* out, int n) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*8;
    if(i<n) {
        uint4 v=*reinterpret_cast<const uint4*>(x+i);
        const __nv_bfloat16* b=reinterpret_cast<const __nv_bfloat16*>(&v);
        __align__(16) __half h[8];
        #pragma unroll
        for(int j=0;j<8;j++) h[j]=__float2half_rn(fminf(65504.f,fmaxf(-65504.f,__bfloat162float(b[j]))));
        *reinterpret_cast<uint4*>(out+i)=*reinterpret_cast<uint4*>(h);
    }
}
__global__ void cast_out(float* a,__nv_bfloat16* out,int64_t n) {
    int64_t i=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)*8;
    if(i+8<=n) {
        float4 x=reinterpret_cast<const float4*>(a+i)[0], y=reinterpret_cast<const float4*>(a+i)[1];
        reinterpret_cast<float4*>(a+i)[0]=make_float4(0,0,0,0);
        reinterpret_cast<float4*>(a+i)[1]=make_float4(0,0,0,0);
        __align__(16) __nv_bfloat162 v[4]={__floats2bfloat162_rn(x.x,x.y),__floats2bfloat162_rn(x.z,x.w),
                                            __floats2bfloat162_rn(y.x,y.y),__floats2bfloat162_rn(y.z,y.w)};
        *reinterpret_cast<int4*>(out+i)=*reinterpret_cast<int4*>(v);
    } else for(int64_t j=i;j<n;j++) { out[j]=__float2bfloat16_rn(a[j]); a[j]=0; }
}

}
void launch_moe(const __nv_bfloat16* x,const int* ids,const float* rw,__nv_bfloat16* out,int t,int rank,int tp,int ne,const MoeWeights& w,const MoeWorkspace& ws,cudaStream_t stream,bool skip_cast_out,bool det_w2,bool moe_bf16) {
    if(t<=0 || ne<=0) return;
    int p=t*8;
    if(p<=2048 && ne<=128) route_pack_fused<<<1,256,0,stream>>>(ids,rw,p,rank,tp,ne,t>128 ? 32 : 0,ws);
    else {
        int chunks=(p+255)/256;
        chunk_histogram<<<chunks,256,ne*sizeof(int),stream>>>(ids,p,rank,tp,ne,ws.chunk_counts);
        chunk_prefix<<<1,1024,0,stream>>>(ne,chunks,(t>=512 && moe_bf16) ? 64 : 32,ws);
        chunk_scatter<<<chunks,256,8*ne*sizeof(int),stream>>>(ids,rw,p,rank,tp,ne,ws);
        if(det_w2) route_masks<<<(t+255)/256,256,0,stream>>>(ids,ws.local_route_mask,t,rank,tp,ne);
    }
    if(!moe_bf16) cast_input<<<(size_t(t)*H/8+255)/256,256,0,stream>>>(x,ws.x_fp16,t*H);
    if(t>=512 && moe_bf16 && w.nvfp4) {
        grouped_prefill_bm64_k64<true,true><<<dim3(144/MOE_WARPS,(p+63)/64+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
        if(det_w2) grouped_prefill_bm64_k64<true,false,true><<<dim3(144/MOE_WARPS,(p+63)/64+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
        else grouped_prefill_bm64_k64<true,false,false><<<dim3(144/MOE_WARPS,(p+63)/64+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
    } else if(t>=512 && moe_bf16) {
        grouped_prefill_bm64_k64<false,true><<<dim3(144/MOE_WARPS,(p+63)/64+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
        if(det_w2) grouped_prefill_bm64_k64<false,false,true><<<dim3(144/MOE_WARPS,(p+63)/64+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
        else grouped_prefill_bm64_k64<false,false,false><<<dim3(144/MOE_WARPS,(p+63)/64+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
    } else if(t>128 && moe_bf16) {
        if(w.nvfp4) {
            grouped_prefill<true,true,false,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
            if(det_w2) grouped_prefill<true,false,true,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
            else grouped_prefill<true,false,false,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
        } else {
            grouped_prefill<false,true,false,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
            if(det_w2) grouped_prefill<false,false,true,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
            else grouped_prefill<false,false,false,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(x,w,ws);
        }
    } else if(t>128 && w.nvfp4) {
        grouped_prefill<true,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        if(det_w2) grouped_prefill<true,false,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        else grouped_prefill<true,false><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    } else if(t>128) {
        grouped_prefill<false,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        if(det_w2) grouped_prefill<false,false,true><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        else grouped_prefill<false,false><<<dim3(144/MOE_WARPS,(p+31)/32+ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    } else if(moe_bf16) {
        const __nv_bfloat16* bx=x;
        if(w.nvfp4) {
            grouped<true,true,false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(bx,w,ws);
            if(det_w2 && ne<=128) grouped<true,false,true,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(bx,w,ws);
            else grouped<true,false,false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(bx,w,ws);
        } else {
            grouped<false,true,false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(bx,w,ws);
            if(det_w2 && ne<=128) grouped<false,false,true,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(bx,w,ws);
            else grouped<false,false,false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(bx,w,ws);
        }
    } else if(w.nvfp4) {
        grouped<true,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        if(det_w2 && ne<=128) grouped<true,false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        else grouped<true,false><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    } else {
        grouped<false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        if(det_w2 && ne<=128) grouped<false,false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        else grouped<false,false><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    }
    if (!skip_cast_out && !det_w2) cast_out<<<((size_t(t)*H+7)/8+255)/256,256,0,stream>>>(ws.accum,out,int64_t(t)*H);
}
}

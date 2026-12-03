#include "kernels_moe.cuh"
#include "fp4_fp8_ptx.cuh"
#include <cstdint>
#ifndef MOE_DECODE_BM
#define MOE_DECODE_BM 32
#endif
#ifndef MOE_WARPS
#define MOE_WARPS 4
#endif
static_assert(MOE_DECODE_BM == 16 || MOE_DECODE_BM == 32);
static_assert(MOE_WARPS == 4 || MOE_WARPS == 8);
namespace i2m {
namespace {
constexpr int H=2304, I=1152;
// Count and pack in expert-major order without host synchronization.
__global__ void count_routes(const int* ids,int p,int rank,int tp,int ne,int* counts) {
    int e=blockIdx.x, lane=threadIdx.x; if(e>=ne) return;
    int count=0; for(int i=lane;i<p;i+=128) count+=ids[i]==e*tp+rank;
    __shared__ int part[128]; part[lane]=count; __syncthreads();
    for(int n=64;n;n>>=1) { if(lane<n) part[lane]+=part[lane+n]; __syncthreads(); }
    if(!lane) counts[e]=part[0];
}
__global__ void prefix_routes(int ne,int* offsets,int* active,int* nactive) {
    // One warp scans four 32-expert segments; all reads precede writes.
    int lane=threadIdx.x, total=0, na=0;
    for(int base=0;base<ne;base+=32) {
        int e=base+lane, count=e<ne ? offsets[e] : 0;
        int sum=count, flag=count!=0, n=flag;
        for(int d=1;d<32;d*=2) {
            int v=__shfl_up_sync(0xffffffff,sum,d);
            int f=__shfl_up_sync(0xffffffff,n,d);
            if(lane>=d) { sum+=v; n+=f; }
        }
        if(e<ne) { offsets[e]=total+sum-count; if(flag) active[na+n-1]=e; }
        total+=__shfl_sync(0xffffffff,sum,31);
        na+=__shfl_sync(0xffffffff,n,31);
    }
    if(!lane) { offsets[ne]=total; *nactive=na; }
}
__global__ void pack_routes(const int* ids,const float* weights,int p,int rank,int tp,int ne,MoeWorkspace w) {
    int e=blockIdx.x, lane=threadIdx.x; if(e>=ne) return;
    __shared__ int scan[128], base;
    if(!lane) base=w.expert_offsets[e]; __syncthreads();
    for(int chunk=0;chunk<p;chunk+=128) {
        int i=chunk+lane, hit=i<p && ids[i]==e*tp+rank;
        scan[lane]=hit; __syncthreads();
        for(int d=1;d<128;d*=2) {
            int prev=lane>=d ? scan[lane-d] : 0; __syncthreads();
            scan[lane]+=prev; __syncthreads();
        }
        if(hit) { int o=base+scan[lane]-1; w.sorted_token_ids[o]=i/8; w.sorted_expert_ids[o]=e; w.sorted_weights[o]=weights[i]; }
        __syncthreads(); if(!lane) base+=scan[127]; __syncthreads();
    }
}

__global__ void route_pack_fused(const int* ids,const float* weights,int p,int rank,int tp,int ne,MoeWorkspace w) {
    __shared__ int counts[128], offsets[129], cursors[128];
    int tid=threadIdx.x;
    if(tid<ne) counts[tid]=0;
    __syncthreads();
    for(int i=tid;i<p;i+=256) {
        int id=ids[i];
        if(id>=0 && id%tp==rank && id/tp<ne) atomicAdd(&counts[id/tp],1);
    }
    __syncthreads();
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
    for(int i=tid;i<p;i+=256) {
        int id=ids[i];
        if(id>=0 && id%tp==rank && id/tp<ne) {
            int e=id/tp, o=atomicAdd(&cursors[e],1);
            w.sorted_token_ids[o]=i/8; w.sorted_expert_ids[o]=e; w.sorted_weights[o]=weights[i];
        }
    }
}

template<bool FP4, int NT, int K>
__device__ __forceinline__ void tile_dot(const uint8_t* weights, const uint8_t* scales,
        float g_scale, int e, int mt, int chunk, int lane,
        const __half* tile, float (&acc)[NT][4]) {
    int gid=lane/4, tg=lane%4;
    constexpr int CK=FP4 ? 64 : 32;
    int64_t first=(int64_t(e)*144+mt)*(K/CK)+chunk/CK;
    uint4 next_pack=reinterpret_cast<const uint4*>(weights)[first*32+lane];
    uint2 next_scale4{};
    uint16_t next_scale8=0;
    if constexpr(FP4) next_scale4=reinterpret_cast<const uint2*>(scales)[first*8+gid];
    else next_scale8=reinterpret_cast<const uint16_t*>(scales)[first*8+gid];
    #pragma unroll
    for (int c=0;c<128/CK;c++) {
        int kc=chunk/CK+c;
        int64_t index=(int64_t(e)*144+mt)*(K/CK)+kc;
        uint4 pack=next_pack;
        uint2 scale4=next_scale4;
        uint16_t scale8=next_scale8;
        if(c+1<128/CK) {
            next_pack=reinterpret_cast<const uint4*>(weights)[(index+1)*32+lane];
            if constexpr(FP4) next_scale4=reinterpret_cast<const uint2*>(scales)[(index+1)*8+gid];
            else next_scale8=reinterpret_cast<const uint16_t*>(scales)[(index+1)*8+gid];
        }
        uint32_t words[4]={pack.x,pack.y,pack.z,pack.w};
        float s0[4], s1[4];
        if constexpr(FP4) {
            uint2 sp=scale4;
            __half2 a,b;
            fp8x4_e4m3_to_half2x2(sp.x,a,b);
            float2 x=__half22float2(a), y=__half22float2(b);
            float g=g_scale;
            s0[0]=x.x*g; s0[1]=x.y*g; s0[2]=y.x*g; s0[3]=y.y*g;
            fp8x4_e4m3_to_half2x2(sp.y,a,b);
            x=__half22float2(a); y=__half22float2(b);
            s1[0]=x.x*g; s1[1]=x.y*g; s1[2]=y.x*g; s1[3]=y.y*g;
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
            uint32_t a0=reinterpret_cast<const uint32_t&>(h0), a1=reinterpret_cast<const uint32_t&>(h1);
            uint32_t a2=reinterpret_cast<const uint32_t&>(h2), a3=reinterpret_cast<const uint32_t&>(h3);
            #pragma unroll
            for(int n=0;n<NT;n++) {
                int off=(gid+n*8)*136+c*CK+kg*16+tg*2;
                uint32_t b0=*reinterpret_cast<const uint32_t*>(tile+off);
                uint32_t b1=*reinterpret_cast<const uint32_t*>(tile+off+8);
                if constexpr(FP4) {
                    float d0,d1,d2,d3;
                    mma_f16_m16n8k16(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,0,0,0,0);
                    acc[n][0]+=d0*s0[kg]; acc[n][1]+=d1*s0[kg];
                    acc[n][2]+=d2*s1[kg]; acc[n][3]+=d3*s1[kg];
                } else {
                    mma_f16_m16n8k16(d[n][0],d[n][1],d[n][2],d[n][3],a0,a1,a2,a3,b0,b1,d[n][0],d[n][1],d[n][2],d[n][3]);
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

template<bool FIRST, int NT>
__device__ __forceinline__ void load_tile_async(const __half* x, MoeWorkspace ws,
        int base, int mb, int chunk, __half* tile, const int* tid) {
    for(int q=threadIdx.x;q<NT*128;q+=blockDim.x) {
        int t=q/16, k=(q%16)*8;
        const __half* src;
        // Keep the pointer valid even for zero-filled rows.
        if constexpr(FIRST) src=x+int64_t(t<mb ? tid[t] : 0)*H+chunk+k;
        else src=ws.activated+int64_t(base+(t<mb ? t : 0))*I+chunk+k;
        unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(tile+t*136+k));
        int bytes=t<mb ? 16 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool FP4, bool FIRST, int NT>
__device__ __forceinline__ void run_tile(const __half* x, MoeWeights w, MoeWorkspace ws,
        int e, int mt, int base, int mb, __half* tile, const int* tid, const float* rw) {
    constexpr int K=FIRST ? H : I;
    int lane=threadIdx.x%32, gid=lane/4, tg=lane%4;
    float acc[NT][4]={};
    float g_scale=FP4 ? (FIRST ? w.g13[e] : w.g2[e]) : 1.0f;
    constexpr int STAGE=NT*8*136;
    load_tile_async<FIRST,NT>(x,ws,base,mb,0,tile,tid);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for(int chunk=0;chunk<K;chunk+=128) {
        int stage=(chunk/128)&1;
        if(chunk+128<K) load_tile_async<FIRST,NT>(x,ws,base,mb,chunk+128,tile+(1-stage)*STAGE,tid);
        tile_dot<FP4,NT,K>(FIRST ? w.w13 : w.w2,FIRST ? w.s13 : w.s2,
                          g_scale,e,mt,chunk,lane,tile+stage*STAGE,acc);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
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
                    ws.activated[int64_t(base+t)*I+mt*8+gid]=__float2half_rn(fminf(65504.0f,fmaxf(-65504.0f,v)));
                } else {
                    int row=mt*16+gid;
                    atomicAdd(ws.accum+int64_t(tid[t])*H+row,acc[n][j]);
                    atomicAdd(ws.accum+int64_t(tid[t])*H+row+8,acc[n][j+2]);
                }
            }
        }
    }
}

template<bool FP4, bool FIRST>
__global__ void grouped(const __half* x,MoeWeights w,MoeWorkspace ws) {
    __shared__ __align__(16) __half tile[2*MOE_DECODE_BM*136];
    __shared__ int tid[MOE_DECODE_BM];
    __shared__ float rw[MOE_DECODE_BM];
    if(blockIdx.y>=*ws.num_active) return;
    int e=ws.active_experts[blockIdx.y], mt=blockIdx.x*MOE_WARPS+threadIdx.x/32;
    int start=ws.expert_offsets[e], end=ws.expert_offsets[e+1];
    if(start==end) return;
    for(int base=start;base<end;base+=MOE_DECODE_BM) {
        int mb=min(MOE_DECODE_BM,end-base);
        if(threadIdx.x<mb) { tid[threadIdx.x]=ws.sorted_token_ids[base+threadIdx.x]; rw[threadIdx.x]=ws.sorted_weights[base+threadIdx.x]; }
        __syncthreads();
        if constexpr(MOE_DECODE_BM == 32) {
            if(mb>16) { run_tile<FP4,FIRST,4>(x,w,ws,e,mt,base,mb,tile,tid,rw); }
            else if(mb>8) { run_tile<FP4,FIRST,2>(x,w,ws,e,mt,base,mb,tile,tid,rw); }
            else { run_tile<FP4,FIRST,1>(x,w,ws,e,mt,base,mb,tile,tid,rw); }
        } else if(mb>8) run_tile<FP4,FIRST,2>(x,w,ws,e,mt,base,mb,tile,tid,rw);
        else run_tile<FP4,FIRST,1>(x,w,ws,e,mt,base,mb,tile,tid,rw);
        __syncthreads();
    }
}
template<bool FP4, bool FIRST>
__global__ void grouped_prefill(const __half* x,MoeWeights w,MoeWorkspace ws) {
    __shared__ __align__(16) __half tile[2*64*136];
    __shared__ int tid[64];
    __shared__ float rw[64];
    if(blockIdx.y>=*ws.num_active) return;
    int e=ws.active_experts[blockIdx.y], mt=blockIdx.x*MOE_WARPS+threadIdx.x/32;
    int start=ws.expert_offsets[e], end=ws.expert_offsets[e+1];
    if(start==end) return;
    for(int base=start;base<end;base+=64) {
        int mb=min(64,end-base);
        if(threadIdx.x<mb) { tid[threadIdx.x]=ws.sorted_token_ids[base+threadIdx.x]; rw[threadIdx.x]=ws.sorted_weights[base+threadIdx.x]; }
        __syncthreads();
        if(mb>32) run_tile<FP4,FIRST,8>(x,w,ws,e,mt,base,mb,tile,tid,rw);
        else if(mb>16) run_tile<FP4,FIRST,4>(x,w,ws,e,mt,base,mb,tile,tid,rw);
        else if(mb>8) run_tile<FP4,FIRST,2>(x,w,ws,e,mt,base,mb,tile,tid,rw);
        else run_tile<FP4,FIRST,1>(x,w,ws,e,mt,base,mb,tile,tid,rw);
        __syncthreads();
    }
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
    int64_t i=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)*4;
    if(i<n) {
        float4 v=*reinterpret_cast<const float4*>(a+i);
        *reinterpret_cast<float4*>(a+i)=make_float4(0.f,0.f,0.f,0.f);
        __nv_bfloat162 lo=__floats2bfloat162_rn(v.x,v.y), hi=__floats2bfloat162_rn(v.z,v.w);
        reinterpret_cast<__nv_bfloat162*>(out+i)[0]=lo;
        reinterpret_cast<__nv_bfloat162*>(out+i)[1]=hi;
    }
}

}
void launch_moe(const __nv_bfloat16* x,const int* ids,const float* rw,__nv_bfloat16* out,int t,int rank,int tp,int ne,const MoeWeights& w,const MoeWorkspace& ws,cudaStream_t stream,bool skip_cast_out) {
    if(t<=0 || ne<=0) return;
    int p=t*8;
    if(p<=1024 && ne<=128) route_pack_fused<<<1,256,0,stream>>>(ids,rw,p,rank,tp,ne,ws);
    else {
        count_routes<<<ne,128,0,stream>>>(ids,p,rank,tp,ne,ws.expert_offsets);
        prefix_routes<<<1,32,0,stream>>>(ne,ws.expert_offsets,ws.active_experts,ws.num_active);
        pack_routes<<<ne,128,0,stream>>>(ids,rw,p,rank,tp,ne,ws);
    }
    cast_input<<<(size_t(t)*H/8+255)/256,256,0,stream>>>(x,ws.x_fp16,t*H);
    if(t>128 && w.nvfp4) {
        grouped_prefill<true,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        grouped_prefill<true,false><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    } else if(t>128) {
        grouped_prefill<false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        grouped_prefill<false,false><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    } else if(w.nvfp4) {
        grouped<true,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        grouped<true,false><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    } else {
        grouped<false,true><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
        grouped<false,false><<<dim3(144/MOE_WARPS,ne),32*MOE_WARPS,0,stream>>>(ws.x_fp16,w,ws);
    }
    if (!skip_cast_out) cast_out<<<(size_t(t)*H/4+255)/256,256,0,stream>>>(ws.accum,out,int64_t(t)*H);
}
}

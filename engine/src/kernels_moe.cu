#include "kernels_moe.cuh"
#include "fp4_fp8_ptx.cuh"
#include <cstdint>
namespace i2m {
namespace {
constexpr int H=2304, I=1152;
// Count and pack in expert-major order without host synchronization.
__global__ void count_routes(const int* ids,int p,int start,int ne,int* counts) {
    int e=blockIdx.x, lane=threadIdx.x; if(e>=ne) return;
    int count=0; for(int i=lane;i<p;i+=128) count+=ids[i]==start+e;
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
__global__ void pack_routes(const int* ids,const float* weights,int p,int start,int ne,MoeWorkspace w) {
    int e=blockIdx.x, lane=threadIdx.x; if(e>=ne) return;
    __shared__ int scan[128], base;
    if(!lane) base=w.expert_offsets[e]; __syncthreads();
    for(int chunk=0;chunk<p;chunk+=128) {
        int i=chunk+lane, hit=i<p && ids[i]==start+e;
        scan[lane]=hit; __syncthreads();
        for(int d=1;d<128;d*=2) {
            int prev=lane>=d ? scan[lane-d] : 0; __syncthreads();
            scan[lane]+=prev; __syncthreads();
        }
        if(hit) { int o=base+scan[lane]-1; w.sorted_token_ids[o]=i/8; w.sorted_expert_ids[o]=e; w.sorted_weights[o]=weights[i]; }
        __syncthreads(); if(!lane) base+=scan[127]; __syncthreads();
    }
}

// A lane owns 16 consecutive weights and their shared scale. The dot products
// remain FP32; only the exact FP4/FP8 decoding passes through half precision.
template<bool FP4, int K>
__device__ __forceinline__ void group_dot(const uint8_t* weights, const uint8_t* scales,
        const float* global, int e, int row, int k, const __nv_bfloat16* tile,
        int stride, int mb, float* acc) {
    int64_t r=int64_t(e)*H+row;
    float vals[16];
    if constexpr(FP4) {
        uint2 v=*reinterpret_cast<const uint2*>(weights+r*(K/2)+k/2);
        __half2 h[8];
        fp4x8_to_half2x4(v.x,h[0],h[1],h[2],h[3]);
        fp4x8_to_half2x4(v.y,h[4],h[5],h[6],h[7]);
        #pragma unroll
        for(int j=0;j<8;j++) { float2 f=__half22float2(h[j]); vals[2*j]=f.x; vals[2*j+1]=f.y; }
    } else {
        uint4 v=*reinterpret_cast<const uint4*>(weights+r*K+k);
        uint32_t words[4]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for(int j=0;j<4;j++) {
            __half2 a,b; fp8x4_e4m3_to_half2x2(words[j],a,b);
            float2 x=__half22float2(a), y=__half22float2(b);
            vals[4*j]=x.x; vals[4*j+1]=x.y; vals[4*j+2]=y.x; vals[4*j+3]=y.y;
        }
    }
    float scale;
    if constexpr(FP4) scale=fp8_e4m3_to_f32(scales[r*(K/16)+k/16])*global[e];
    else scale=ue8m0_to_f32(scales[r*(K/32)+k/32]);
    #pragma unroll
    for(int t=0;t<8;t++) if(t<mb) {
        float dot=0;
        #pragma unroll
        for(int j=0;j<16;j++) dot+=__bfloat162float(tile[t*stride+j])*vals[j];
        acc[t]+=dot*scale;
    }
}

// Each block owns eight output rows, each warp one row. Each tile shares
// the same expert's weights across up to eight routed tokens.
template<bool FP4, bool FIRST>
__global__ void grouped(const __nv_bfloat16* x,MoeWeights w,MoeWorkspace ws) {
    constexpr int K=FIRST ? H : I;
    constexpr int STAGE=FIRST ? 512 : I;
    __shared__ __align__(16) __nv_bfloat16 tile[8*STAGE];
    int e=blockIdx.y, row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    int start=ws.expert_offsets[e], end=ws.expert_offsets[e+1];
    if(start==end) return;
    for(int base=start;base<end;base+=8) {
        int mb=min(8,end-base);
        float a[8]={}, b[8]={};
        for(int chunk=0;chunk<K;chunk+=STAGE) {
            int width=min(STAGE,K-chunk);
            // 16-byte vector copies, all source rows and chunks are aligned.
            int vectors=mb*(width/8);
            for(int q=threadIdx.x;q<vectors;q+=blockDim.x) {
                int t=q/(width/8), k=(q%(width/8))*8;
                const __nv_bfloat16* src;
                if constexpr(FIRST) src=x+int64_t(ws.sorted_token_ids[base+t])*H+chunk+k;
                else src=ws.activated+int64_t(base+t)*I+chunk+k;
                *reinterpret_cast<uint4*>(tile+t*STAGE+k)=*reinterpret_cast<const uint4*>(src);
            }
            __syncthreads();
            for(int k=lane*16;k<width;k+=512) {
                if constexpr(FIRST) {
                    group_dot<FP4,K>(w.w13,w.s13,w.g13,e,2*row,chunk+k,tile+k,STAGE,mb,a);
                    group_dot<FP4,K>(w.w13,w.s13,w.g13,e,2*row+1,chunk+k,tile+k,STAGE,mb,b);
                } else group_dot<FP4,K>(w.w2,w.s2,w.g2,e,row,chunk+k,tile+k,STAGE,mb,a);
            }
            __syncthreads();
        }
        for(int t=0;t<mb;t++) {
            for(int d=16;d;d>>=1) { a[t]+=__shfl_xor_sync(0xffffffff,a[t],d); if constexpr(FIRST) b[t]+=__shfl_xor_sync(0xffffffff,b[t],d); }
            if(!lane) {
                if constexpr(FIRST) {
                    float g=a[t], u=b[t];
                    float v=(4.0f*tanhf(g*0.25f)/(1.0f+expf(-g)))*(25.0f*tanhf(u*0.04f))*ws.sorted_weights[base+t];
                    ws.activated[int64_t(base+t)*I+row]=__float2bfloat16(v);
                } else atomicAdd(ws.accum+int64_t(ws.sorted_token_ids[base+t])*H+row,a[t]);
            }
        }
        __syncthreads();
    }
}
__global__ void cast_out(const float* a,__nv_bfloat16* out,int64_t n) {
    int64_t i=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)*4;
    if(i<n) {
        float4 v=*reinterpret_cast<const float4*>(a+i);
        __nv_bfloat162 lo=__floats2bfloat162_rn(v.x,v.y), hi=__floats2bfloat162_rn(v.z,v.w);
        reinterpret_cast<__nv_bfloat162*>(out+i)[0]=lo;
        reinterpret_cast<__nv_bfloat162*>(out+i)[1]=hi;
    }
}

}
void launch_moe(const __nv_bfloat16* x,const int* ids,const float* rw,__nv_bfloat16* out,int t,int start,int ne,const MoeWeights& w,const MoeWorkspace& ws,cudaStream_t stream) {
    if(t<=0 || ne<=0) return;
    int p=t*8;
    count_routes<<<ne,128,0,stream>>>(ids,p,start,ne,ws.expert_offsets);
    prefix_routes<<<1,32,0,stream>>>(ne,ws.expert_offsets,ws.active_experts,ws.num_active);
    pack_routes<<<ne,128,0,stream>>>(ids,rw,p,start,ne,ws);
    cudaMemsetAsync(ws.accum,0,size_t(t)*H*sizeof(float),stream);
    if(w.nvfp4) {
        grouped<true,true><<<dim3(I/8,ne),256,0,stream>>>(x,w,ws);
        grouped<true,false><<<dim3(H/8,ne),256,0,stream>>>(x,w,ws);
    } else {
        grouped<false,true><<<dim3(I/8,ne),256,0,stream>>>(x,w,ws);
        grouped<false,false><<<dim3(H/8,ne),256,0,stream>>>(x,w,ws);
    }
    cast_out<<<(size_t(t)*H/4+255)/256,256,0,stream>>>(ws.accum,out,int64_t(t)*H);
}
}

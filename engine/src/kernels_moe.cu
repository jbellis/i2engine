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
    if(threadIdx.x) return;
    int total=0,na=0;
    for(int e=0;e<ne;e++) { int count=offsets[e]; offsets[e]=total; total+=count; if(count) active[na++]=e; }
    offsets[ne]=total; *nactive=na;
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
__device__ float weight_at(const uint8_t* w,const uint8_t* scales,const float* global,bool fp4,int e,int row,int k,int K) {
    int64_t r=int64_t(e)*H+row;
    if(fp4) {
        uint8_t byte=w[r*(K/2)+k/2];
        unsigned code=(byte >> ((k&1)*4)) & 15;
        constexpr float mag[8]={0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
        float v=mag[code&7] * ((code&8) ? -1.0f : 1.0f);
        return v*fp8_e4m3_to_f32(scales[r*(K/16)+k/16])*global[e];
    }
    float v=fp8_e4m3_to_f32(w[r*K+k]);
    return v*ue8m0_to_f32(scales[r*(K/32)+k/32]);
}
__global__ void w13_kernel(const __nv_bfloat16* x,MoeWeights w,MoeWorkspace ws,int ne,int capacity) {
    int pair=blockIdx.x, row=blockIdx.y, lane=threadIdx.x;
    if(pair>=capacity || pair>=ws.expert_offsets[ne]) return;
    int e=ws.sorted_expert_ids[pair], t=ws.sorted_token_ids[pair];
    float a=0,b=0;
    for(int k=lane;k<H;k+=128) {
        float v=__bfloat162float(x[int64_t(t)*H+k]);
        a+=v*weight_at(w.w13,w.s13,w.g13,w.nvfp4,e,2*row,k,H);
        b+=v*weight_at(w.w13,w.s13,w.g13,w.nvfp4,e,2*row+1,k,H);
    }
    __shared__ float sa[128],sb[128]; sa[lane]=a; sb[lane]=b; __syncthreads();
    for(int n=64;n;n>>=1) { if(lane<n) {sa[lane]+=sa[lane+n]; sb[lane]+=sb[lane+n];} __syncthreads(); }
    if(!lane) {
        float g=sa[0],u=sb[0];
        float v=(4.0f*tanhf(g*0.25f)/(1.0f+expf(-g)))*(25.0f*tanhf(u*0.04f))*ws.sorted_weights[pair];
        ws.activated[int64_t(pair)*I+row]=__float2bfloat16(v);
    }
}
__global__ void w2_kernel(MoeWeights w,MoeWorkspace ws,int ne,int capacity) {
    int pair=blockIdx.x, row=blockIdx.y, lane=threadIdx.x;
    if(pair>=capacity || pair>=ws.expert_offsets[ne]) return;
    int e=ws.sorted_expert_ids[pair], t=ws.sorted_token_ids[pair]; float a=0;
    for(int k=lane;k<I;k+=128) a+=__bfloat162float(ws.activated[int64_t(pair)*I+k])*weight_at(w.w2,w.s2,w.g2,w.nvfp4,e,row,k,I);
    __shared__ float sa[128]; sa[lane]=a; __syncthreads();
    for(int n=64;n;n>>=1) { if(lane<n) sa[lane]+=sa[lane+n]; __syncthreads(); }
    if(!lane) atomicAdd(ws.accum+int64_t(t)*H+row,sa[0]);
}
__global__ void cast_out(const float* a,__nv_bfloat16* out,int64_t n) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) out[i]=__float2bfloat16(a[i]);
}
}
void launch_moe(const __nv_bfloat16* x,const int* ids,const float* rw,__nv_bfloat16* out,int t,int start,int ne,const MoeWeights& w,const MoeWorkspace& ws,cudaStream_t stream) {
    if(t<=0 || ne<=0) return;
    int p=t*8;
    count_routes<<<ne,128,0,stream>>>(ids,p,start,ne,ws.expert_offsets);
    prefix_routes<<<1,1,0,stream>>>(ne,ws.expert_offsets,ws.active_experts,ws.num_active);
    pack_routes<<<ne,128,0,stream>>>(ids,rw,p,start,ne,ws);
    cudaMemsetAsync(ws.accum,0,size_t(t)*H*sizeof(float),stream);
    w13_kernel<<<dim3(p,I),128,0,stream>>>(x,w,ws,ne,p);
    w2_kernel<<<dim3(p,H),128,0,stream>>>(w,ws,ne,p);
    cast_out<<<(size_t(t)*H+255)/256,256,0,stream>>>(ws.accum,out,int64_t(t)*H);
}
}

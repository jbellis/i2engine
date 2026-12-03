#include "kernels_attn.cuh"
#include <cmath>
#include <math_constants.h>
#include <cstdint>

namespace i2m {
namespace {
__global__ void attention_partial(AttentionParams p, int splits, float* tmp, bool draft) {
    int b=blockIdx.x, qi=blockIdx.y, hs=blockIdx.z;
    int h=hs/splits, split=hs%splits;
    int t=p.cu_seqlens_q[b]+qi;
    if (t>=p.cu_seqlens_q[b+1]) return;
    int lane=threadIdx.x, pos=p.start_pos[b]+qi;
    int first=p.is_local ? max(0, (draft ? p.start_pos[b] : pos)- (draft ? 1024 : 1023)) : 0;
    int last=draft ? p.start_pos[b]+7 : pos;
    int count=last-first+1;
    int begin=first+int((int64_t(count)*split)/splits);
    int end=first+int((int64_t(count)*(split+1))/splits);
    int64_t qoff=(int64_t(t)*p.local_q_heads+h)*128;
    float q=__bfloat162float(p.q[qoff+lane]);
    float m=-CUDART_INF_F, l=0, o=0;
    __shared__ float dots[128];
    for(int k=begin;k<end;k++) {
        int ci=p.is_ring ? k%p.kv_stride : k;
        int64_t off=((int64_t(p.seq_ids[b])*p.kv_stride+ci)*p.local_kv_heads+h/3)*128+lane;
        dots[lane]=q*__bfloat162float(p.k_cache[off]);
        __syncthreads();
        for(int n=64;n;n>>=1) { if(lane<n) dots[lane]+=dots[lane+n]; __syncthreads(); }
        float score=dots[0]*0.08838834764831845f;
        if(!draft && pos-k<1024) {
            float bias=0;
            for(int j=0;j<16;j++) bias+=__bfloat162float(p.r[(int64_t(t)*p.local_q_heads+h)*16+j])*__bfloat162float(p.rel_proj[j*1024+pos-k]);
            score+=bias;
        }
        float nm=fmaxf(m,score), a=expf(m-nm), z=expf(score-nm);
        o=o*a+z*__bfloat162float(p.v_cache[off]); l=l*a+z; m=nm;
        __syncthreads();
    }
    int64_t base=((int64_t(t)*p.local_q_heads+h)*splits+split)*130;
    tmp[base+lane]=o;
    if(lane==0) { tmp[base+128]=m; tmp[base+129]=l; }
}
__global__ void attention_merge(AttentionParams p,int splits,const float* tmp,bool draft) {
    int b=blockIdx.x, qi=blockIdx.y, h=blockIdx.z, lane=threadIdx.x;
    int t=p.cu_seqlens_q[b]+qi; if(t>=p.cu_seqlens_q[b+1]) return;
    float m=-CUDART_INF_F, l=0, o=0;
    for(int s=0;s<splits;s++) {
        int64_t base=((int64_t(t)*p.local_q_heads+h)*splits+s)*130;
        float sm=tmp[base+128], sl=tmp[base+129]; if(sl==0) continue;
        float nm=fmaxf(m,sm), a=expf(m-nm), z=expf(sm-nm);
        o=o*a+tmp[base+lane]*z; l=l*a+sl*z; m=nm;
    }
    float val=l>0 ? o/l : 0;
    int64_t idx=(int64_t(t)*p.local_q_heads+h)*128+lane;
    if(!draft && l>0) {
        float lse=m+logf(l), sink=__bfloat162float(p.sink[int64_t(t)*p.local_q_heads+h]);
        val*=1.0f/(1.0f+expf(sink-lse));
        val*=1.0f/(1.0f+expf(-__bfloat162float(p.gate[idx])));
    }
    p.out[idx]=__float2bfloat16(val);
}
void run(const AttentionParams& p,int splits,float* ws,cudaStream_t stream,bool draft) {
    if(p.batch<=0 || p.max_q_len<=0 || splits<=0) return;
    attention_partial<<<dim3(p.batch,p.max_q_len,p.local_q_heads*splits),128,0,stream>>>(p,splits,ws,draft);
    attention_merge<<<dim3(p.batch,p.max_q_len,p.local_q_heads),128,0,stream>>>(p,splits,ws,draft);
}
}
size_t attention_workspace_bytes(int t,int heads,int splits) { return size_t(t)*heads*splits*130*sizeof(float); }
void launch_inkling_attention(const AttentionParams& p,int splits,float* w,cudaStream_t s) { run(p,splits,w,s,false); }
void launch_dspark_block_attention(const AttentionParams& p,int splits,float* w,cudaStream_t s) { run(p,splits,w,s,true); }
}

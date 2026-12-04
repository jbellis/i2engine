#include "model.hpp"
#include "target_kv_layout.hpp"
#include "fp4_fp8_ptx.cuh"
#include "sampling_math.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace i2m {

namespace {

int dfly2_env_tree_size() {
    static const int value=[] { const char* text=std::getenv("I2M_DFLY2_TREE_SIZE"); if(!text) return 0; char* end=nullptr; long n=std::strtol(text,&end,10); return end==text || *end || n<=0 ? 0 : int(std::min(n,16L)); }();
    return value;
}

// Keep the original short-context boundaries for existing graph profiles.
int attention_kv_bucket(int tokens) {
    if (tokens < 1024) return 0;
    if (tokens < 1536) return 1;
    if (tokens <= 4608) return 2;
    if (tokens <= 16384) return 3;
    return 4;
}

int global_decode_splits(int B, int kv_bucket, int local_kv_heads, int sm_count) {
    const int sm = sm_count > 0 ? sm_count : 96;
    const int max_s = kv_bucket >= 4 ? 64 : (kv_bucket == 3 ? 32 : (kv_bucket == 2 ? 16 : 8));
    const int min_b4 = std::clamp(10 + sm / 8, 12, 32);
    const int min_s = std::clamp(B <= 2 ? (kv_bucket >= 4 ? min_b4 : (kv_bucket == 3 ? min_b4 / 2 : (kv_bucket == 2 ? std::max(4, min_b4 / 4) : 2))) : (kv_bucket >= 4 ? 4 : (kv_bucket == 3 ? 2 : 1)), 1, max_s);
    const int target_ctas = kv_bucket >= 4 ? std::clamp(sm * 5, 256, 864) : (kv_bucket >= 2 ? std::clamp(sm * 4, 192, 680) : std::clamp(sm * 2, 128, 384));
    const int base_ctas = std::max(1, B * local_kv_heads);
    return std::clamp((target_ctas + base_ctas - 1) / base_ctas, min_s, max_s);
}
int local_decode_splits(int B, int local_kv_heads, int sm_count) {
    const int sm = sm_count > 0 ? sm_count : 96;
    const int target_ctas = std::clamp((sm * 3) / 2, 64, 256);
    const int base_ctas = std::max(1, B * local_kv_heads);
    if (base_ctas * 4 >= sm * 3) return 1;
    return std::clamp((target_ctas + base_ctas - 1) / base_ctas, 1, 8);
}

int attention_kv_bucket_end(int bucket) {
    constexpr int ends[] = {1024, 1536, 4609, 16385, 131073};
    return ends[bucket];
}

// Copy selected rows `indices[0..N-1]` from src [T, H] to dst [N, H]
__global__ void gather_rows_bf16_kernel(
    const bf16* __restrict__ src,
    const int32_t* __restrict__ indices,
    bf16* __restrict__ dst,
    int N,
    int H) {
    int n = blockIdx.x;
    if (n >= N) return;
    int src_row = indices[n];
    const int4* sp = reinterpret_cast<const int4*>(src + static_cast<size_t>(src_row) * H);
    int4* dp = reinterpret_cast<int4*>(dst + static_cast<size_t>(n) * H);
    int vec = H / 8;
    for (int i = threadIdx.x; i < vec; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

// Store 1 of 4 target aux features: dst[t, slot, h] = src[t, h]
__global__ void prep_serving_target_meta_kernel(int32_t* m, int32_t* kv, int stride, int ca, int ba, int B, int K, const int32_t* sids, const int32_t* starts, const int32_t* tokens, const int32_t* depth) {
    int t=threadIdx.x;
    for (int j=t; j<B*K; j+=blockDim.x) { int b=j/K; m[j]=tokens[j]; m[stride+j]=sids[b]; m[2*stride+j]=starts[b]+depth[j]; kv[j]=starts[b]+j%K; m[3*stride+ca+2*ba+j]=j; }
    for (int b=t; b<B; b+=blockDim.x) { m[3*stride+b]=b*K; m[3*stride+ca+b]=sids[b]; m[3*stride+ca+ba+b]=starts[b]; }
    if (t==0) m[3*stride+B]=B*K;
}


// Prefill-safe causal width-4 sconv: reads intra-batch lag directly from x[t - l],
// reads cross-batch lag (if any) from hist[seq, (pos - l) % stride], and writes
// the tail 4 positions of each sequence into hist! Zero ring wrap collision at ANY length!
__global__ void sconv_prefill_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    const bf16* __restrict__ dyn, // nullptr for static
    bf16* __restrict__ hist,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ req_seq_ids,
    const int32_t* __restrict__ start_pos,
    bf16* __restrict__ out,
    int B,
    int C,
    int heads,
    int hist_stride,
    bool verify,
    const bf16* __restrict__ addend,
    const bf16* __restrict__ residual) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int q_start = cu_seqlens_q[b];
    const int q_end = cu_seqlens_q[b + 1];
    const int q_len = q_end - q_start;
    const int seq = req_seq_ids[b];
    const int pos0 = start_pos[b];
    const int c_per_head = C / heads;
    const float scale = dyn ? (1.0f / 3.0f) : 0.4472135955f;

    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < C; c += gridDim.y * blockDim.x) {
        const int h = c / c_per_head;
        float sw0, sw1, sw2, sw3;
        if (!dyn) {
            // Static weights are oldest-to-newest: tap l (lag l) uses w[c*4 + (3-l)]
            sw0 = __bfloat162float(w[c * 4 + 3]);
            sw1 = __bfloat162float(w[c * 4 + 2]);
            sw2 = __bfloat162float(w[c * 4 + 1]);
            sw3 = __bfloat162float(w[c * 4 + 0]);
        } else {
            sw0 = __bfloat162float(w[0 * C + c]);
            sw1 = __bfloat162float(w[1 * C + c]);
            sw2 = __bfloat162float(w[2 * C + c]);
            sw3 = __bfloat162float(w[3 * C + c]);
        }

        // Load up to 3 prior history values before pos0
        float h1 = (pos0 - 1 >= 0) ? __bfloat162float(hist[(static_cast<size_t>(seq) * hist_stride + (pos0 - 1) % Inkling2Worker::kSconvRing) * C + c]) : 0.0f;
        float h2 = (pos0 - 2 >= 0) ? __bfloat162float(hist[(static_cast<size_t>(seq) * hist_stride + (pos0 - 2) % Inkling2Worker::kSconvRing) * C + c]) : 0.0f;
        float h3 = (pos0 - 3 >= 0) ? __bfloat162float(hist[(static_cast<size_t>(seq) * hist_stride + (pos0 - 3) % Inkling2Worker::kSconvRing) * C + c]) : 0.0f;

        for (int qi = 0; qi < q_len; ++qi) {
            const int t = q_start + qi;
            const int pos = pos0 + qi;
            const size_t idx = static_cast<size_t>(t) * C + c;
            const bf16 xb = x[idx];
            const float x0 = __bfloat162float(xb);

            float w0 = sw0, w1 = sw1, w2 = sw2, w3 = sw3;
            if (dyn) {
                const size_t doff = static_cast<size_t>(t) * heads * 4 + h * 4;
                w0 += __bfloat162float(dyn[doff + 0]);
                w1 += __bfloat162float(dyn[doff + 1]);
                w2 += __bfloat162float(dyn[doff + 2]);
                w3 += __bfloat162float(dyn[doff + 3]);
            }

            float v;
            if (verify) {
                v = 0.f;
                v += w0 * x0;
                if (pos >= 1) v += w1 * h1;
                if (pos >= 2) v += w2 * h2;
                if (pos >= 3) v += w3 * h3;
                v = (v + x0) * scale;
            } else {
                v = (w0 * x0 + w1 * h1 + w2 * h2 + w3 * h3 + x0) * scale;
            }
            if (addend) v += __bfloat162float(addend[idx]);
            if (residual) v += __bfloat162float(residual[idx]);
            out[idx] = __float2bfloat16_rn(v);

            // Persist the last 4 positions of this sequence into hist for subsequent decode/verify steps
            if (verify || qi >= q_len - 4) {
                hist[(static_cast<size_t>(seq) * hist_stride + (pos % Inkling2Worker::kSconvRing)) * C + c] = xb;
            }
            h3 = h2;
            h2 = h1;
            h1 = x0;
        }
    }
}

__device__ __forceinline__ uint8_t* kv_store_address_fp8(uint8_t* cache, uint8_t* pool, const int32_t* table, int blocks, int layer, int seq, int pos, int heads, int head, int col, bool value, int global_kv_planes) {
    if (layer >= 0) {
        int blk=table[size_t(seq)*blocks+pos/32];
        return reinterpret_cast<uint8_t*>(pool)+((size_t(blk)*global_kv_planes+layer*2+int(value))*32+pos%32)*heads*128+head*128+col;
    }
    return reinterpret_cast<uint8_t*>(cache)+((size_t(seq)*Inkling2Worker::kLocalKvStride+pos%Inkling2Worker::kLocalKvStride)*heads+head)*128+col;
}

__global__ void commit_local_kv_ring_kernel(const uint8_t* k, const uint8_t* v, uint8_t* kc, uint8_t* vc, const int32_t* cu, const int32_t* ids, const int32_t* starts, int dim) {
    int b=blockIdx.x, len=cu[b+1]-cu[b], begin=cu[b];
    int qi0=max(0,len-Inkling2Worker::kLocalKvStride);
    int count=min(len,Inkling2Worker::kLocalKvStride);
    int r0=(starts[b]+qi0)%Inkling2Worker::kLocalKvStride;
    int width=dim%16 == 0 ? dim/16 : dim;
    for (size_t i=size_t(blockIdx.y)*blockDim.x+threadIdx.x; i<size_t(count)*width; i+=size_t(gridDim.y)*blockDim.x) {
        int token=int(i/width), c=int(i%width), slot=r0+token;
        if (slot>=Inkling2Worker::kLocalKvStride) slot-=Inkling2Worker::kLocalKvStride;
        size_t dst=(size_t(ids[b])*Inkling2Worker::kLocalKvStride+slot)*dim;
        size_t src=size_t(begin+qi0+token)*dim;
        {
            auto *kd=reinterpret_cast<uint8_t*>(kc), *vd=reinterpret_cast<uint8_t*>(vc);
            auto *ks=reinterpret_cast<const uint8_t*>(k), *vs=reinterpret_cast<const uint8_t*>(v);
            if (dim%16 == 0) { reinterpret_cast<uint4*>(kd+dst)[c]=reinterpret_cast<const uint4*>(ks+src)[c]; reinterpret_cast<uint4*>(vd+dst)[c]=reinterpret_cast<const uint4*>(vs+src)[c]; }
            else { kd[dst+c]=ks[src+c]; vd[dst+c]=vs[src+c]; }
        }
    }
}


// Decode/tree path: convolve and normalize one head before storing it.
__global__ void sconv_kv_store_fused_kernel(const bf16* k,const bf16* v,const bf16* kw,const bf16* vw,bf16* kh,bf16* vh,const int32_t* cu,const int32_t* ids,const int32_t* starts,const int32_t* positions,const int16_t* lag,uint8_t* kc,uint8_t* vc,int heads,int hs,int xs,bool dyn,bool verify,uint8_t* pool,const int32_t* table,int blocks,int layer,int global_kv_planes) {
 int b=blockIdx.x,h2=blockIdx.y,isv=h2>=heads,head=h2%heads,j=threadIdx.x,C=heads*128,c=head*128+j,begin=cu[b],len=cu[b+1]-begin,seq=ids[b],pos0=starts[b];
 const bf16* x=isv?v:k;const bf16* w=isv?vw:kw;bf16* hist=isv?vh:kh;uint8_t* cache=isv?vc:kc;float sw[4],h[3]={};
 for(int l=0;l<4;l++)sw[l]=__bfloat162float(w[dyn?l*C+c:c*4+3-l]);
 for(int l=1;l<=3;l++)if(pos0>=l)h[l-1]=__bfloat162float(hist[(size_t(seq)*hs+(pos0-l)%Inkling2Worker::kSconvRing)*C+c]);
 __shared__ float sm[4];
 for(int qi=0;qi<len;qi++) {int t=begin+qi,pos=pos0+qi;bf16 xb=x[size_t(t)*xs+c];float x0=__bfloat162float(xb),ww[4],hh[3];
  for(int l=0;l<4;l++)ww[l]=sw[l]+(dyn?__bfloat162float(x[size_t(t)*xs+C+head*4+l]):0.f);
  for(int l=0;l<3;l++){int li=lag?lag[t*3+l]:-1;hh[l]=lag?(li>=0?__bfloat162float(x[size_t(begin+li)*xs+c]):h[-1-li]):h[l];}
  float z;if(verify){z=0.f;z+=ww[0]*x0;for(int l=0;l<3;l++)if(lag?(lag[t*3+l]>=0||pos0+lag[t*3+l]>=0):pos>=l+1)z+=ww[l+1]*hh[l];z=(z+x0)*(dyn?1.f/3.f:0.4472135955f);}else z=(ww[0]*x0+ww[1]*hh[0]+ww[2]*hh[1]+ww[3]*hh[2]+x0)*(dyn?1.f/3.f:0.4472135955f);
  float val=__bfloat162float(__float2bfloat16_rn(z));hist[(size_t(seq)*hs+(lag?Inkling2Worker::kSconvRing+qi:pos%Inkling2Worker::kSconvRing))*C+c]=xb;if(!lag){h[2]=h[1];h[1]=h[0];h[0]=x0;}
  float ss=val*val;for(int d=16;d;d>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d);if((j&31)==0)sm[j/32]=ss;__syncthreads();ss=(j&31)<4?sm[j&31]:0.f;for(int d=16;d;d>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d);__syncthreads();
  int kp=positions?positions[t]:pos; float out_val=val*(isv?rsqrtf(ss/128.f+1e-6f):fminf(1.f,22.627416997969522f/(sqrtf(ss)+1e-6f)));
  *kv_store_address_fp8(cache,pool,table,blocks,layer,seq,kp,heads,head,j,isv,global_kv_planes)=quantize_f32_to_fp8_e4m3(out_val*(isv?kTargetKvVScale:kTargetKvKScale));
 }
}

// Prefill tiles read initial history before a separate tail-history launch.
__global__ void sconv_kv_prefill(const bf16* k,const bf16* v,const bf16* kw,const bf16* vw,
    const bf16* kh,const bf16* vh,const int32_t* cu,const int32_t* ids,const int32_t* starts,
    uint8_t* kc,uint8_t* vc,int heads,int hs,int xs,bool dyn,uint8_t* pool,const int32_t* table,int blocks,int layer,int global_kv_planes) {
    int b=blockIdx.x, h2=blockIdx.y, isv=h2>=heads, head=h2%heads, j=threadIdx.x;
    int C=heads*128,c=head*128+j,begin=cu[b],len=cu[b+1]-begin,seq=ids[b],pos0=starts[b],q0=blockIdx.z*32;
    if(q0>=len) return;
    const bf16 *x=isv?v:k,*w=isv?vw:kw,*hist=isv?vh:kh; uint8_t* cache=isv?vc:kc;
    float sw[4],h[3]={};
    for(int l=0;l<4;l++) sw[l]=__bfloat162float(w[dyn?l*C+c:c*4+3-l]);
    for(int l=1;l<=3;l++) if(pos0+q0>=l) h[l-1]=__bfloat162float(q0>=l?x[size_t(begin+q0-l)*xs+c]:hist[(size_t(seq)*hs+(pos0+q0-l)%Inkling2Worker::kSconvRing)*C+c]);
    __shared__ float sm[4];
    for(int qi=q0;qi<len && qi<q0+32;qi++) {
        int t=begin+qi,pos=pos0+qi; float x0=__bfloat162float(x[size_t(t)*xs+c]),ww[4];
        for(int l=0;l<4;l++) ww[l]=sw[l]+(dyn?__bfloat162float(x[size_t(t)*xs+C+head*4+l]):0.f);
        float z=(ww[0]*x0+ww[1]*h[0]+ww[2]*h[1]+ww[3]*h[2]+x0)*(dyn?1.f/3.f:0.4472135955f);
        float val=__bfloat162float(__float2bfloat16_rn(z)); h[2]=h[1];h[1]=h[0];h[0]=x0;
        float ss=val*val;for(int d=16;d;d>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d);
        if((j&31)==0)sm[j/32]=ss;__syncthreads();ss=(j&31)<4?sm[j&31]:0.f;
        for(int d=16;d;d>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d);__syncthreads();
        float out_val=val*(isv?rsqrtf(ss/128.f+1e-6f):fminf(1.f,22.627416997969522f/(sqrtf(ss)+1e-6f)));
        {
            uint8_t* dst=layer<0 ? reinterpret_cast<uint8_t*>(cache)+size_t(t)*C+c : kv_store_address_fp8(cache,pool,table,blocks,layer,seq,pos,heads,head,j,isv,global_kv_planes);
            *dst=quantize_f32_to_fp8_e4m3(out_val*(isv?kTargetKvVScale:kTargetKvKScale));
        }
    }
}
__global__ void sconv_kv_prefill_history(const bf16* x,bf16* hist,const int32_t* cu,const int32_t* ids,const int32_t* starts,int C,int stride,int xs) {
    int b=blockIdx.x,c=blockIdx.y*blockDim.x+threadIdx.x; if(c>=C)return;
    int begin=cu[b],len=cu[b+1]-begin,seq=ids[b],pos=starts[b];
    for(int qi=max(0,len-4);qi<len;qi++) hist[(size_t(seq)*stride+(pos+qi)%Inkling2Worker::kSconvRing)*C+c]=x[size_t(begin+qi)*xs+c];
}

// One thread owns two channels and the whole sequence, keeping causal state in registers.
__global__ void sconv_vec_kernel(const bf16* x,const bf16* w,const bf16* dyn,bf16* hist,
    const int32_t* cu,const int32_t* ids,const int32_t* starts,bf16* out,
    int C,int heads,int stride,bool verify,const bf16* add,const bf16* res,const int16_t* tree_lag) {
    int b=blockIdx.x,c=(blockIdx.y*blockDim.x+threadIdx.x)*2;
    if(c>=C)return;
    int begin=cu[b],len=cu[b+1]-begin,seq=ids[b],pos0=starts[b];
    float sw[4][2],h[3][2]={};
    if(dyn){for(int l=0;l<4;l++){__nv_bfloat162 z=*reinterpret_cast<const __nv_bfloat162*>(w+l*C+c);const bf16* p=reinterpret_cast<const bf16*>(&z);for(int r=0;r<2;r++)sw[l][r]=__bfloat162float(p[r]);}}
    else{for(int r=0;r<2;r++){int2 z=*reinterpret_cast<const int2*>(w+(c+r)*4);const bf16* p=reinterpret_cast<const bf16*>(&z);for(int l=0;l<4;l++)sw[l][r]=__bfloat162float(p[3-l]);}}
    for(int l=1;l<=3;l++)if(pos0>=l){__nv_bfloat162 z=*reinterpret_cast<const __nv_bfloat162*>(hist+(size_t(seq)*stride+(pos0-l)%Inkling2Worker::kSconvRing)*C+c);const bf16* p=reinterpret_cast<const bf16*>(&z);for(int r=0;r<2;r++)h[l-1][r]=__bfloat162float(p[r]);}
    for(int qi=0;qi<len;qi++){
        int t=begin+qi,pos=pos0+qi;size_t off=size_t(t)*C+c;
        __nv_bfloat162 xp=*reinterpret_cast<const __nv_bfloat162*>(x+off),ap{},rp{},op;
        if(add)ap=*reinterpret_cast<const __nv_bfloat162*>(add+off);if(res)rp=*reinterpret_cast<const __nv_bfloat162*>(res+off);
        const bf16* xv=reinterpret_cast<const bf16*>(&xp);const bf16* av=reinterpret_cast<const bf16*>(&ap);const bf16* rv=reinterpret_cast<const bf16*>(&rp);bf16* ov=reinterpret_cast<bf16*>(&op);
        for(int r=0;r<2;r++){
            float x0=__bfloat162float(xv[r]),ww[4], hh[3];
            for(int l=0;l<3;++l) {int lag=tree_lag?tree_lag[t*3+l]:-1; hh[l]=tree_lag?(lag>=0?__bfloat162float(x[size_t(begin+lag)*C+c+r]):(lag==-1?h[0][r]:lag==-2?h[1][r]:h[2][r])):h[l][r];}
            int head=(c+r)/(C/heads);
            for(int l=0;l<4;l++)ww[l]=sw[l][r]+(dyn?__bfloat162float(dyn[size_t(t)*heads*4+head*4+l]):0.f);
            float v;
            if(verify){v=0.f;v+=ww[0]*x0;if(tree_lag ? (tree_lag[t*3]>=0 || pos0+tree_lag[t*3]>=0) : pos>=1)v+=ww[1]*hh[0];if(tree_lag ? (tree_lag[t*3+1]>=0 || pos0+tree_lag[t*3+1]>=0) : pos>=2)v+=ww[2]*hh[1];if(tree_lag ? (tree_lag[t*3+2]>=0 || pos0+tree_lag[t*3+2]>=0) : pos>=3)v+=ww[3]*hh[2];v=(v+x0)*(dyn?1.f/3.f:0.4472135955f);}
            else v=(ww[0]*x0+ww[1]*hh[0]+ww[2]*hh[1]+ww[3]*hh[2]+x0)*(dyn?1.f/3.f:0.4472135955f);
            if(add)v+=__bfloat162float(av[r]);if(res)v+=__bfloat162float(rv[r]);ov[r]=__float2bfloat16_rn(v);
            if(!tree_lag){h[2][r]=h[1][r];h[1][r]=h[0][r];h[0][r]=x0;}
        }
        *reinterpret_cast<__nv_bfloat162*>(out+off)=op;
        if(tree_lag||verify||qi>=len-4)*reinterpret_cast<__nv_bfloat162*>(hist+(size_t(seq)*stride+(tree_lag?Inkling2Worker::kSconvRing+qi:pos%Inkling2Worker::kSconvRing))*C+c)=xp;
    }
}

template<bool HAS_ADD, bool HAS_RES>
__global__ void sconv_static_tree_vec4_kernel(const bf16* x,const bf16* w,bf16* hist,
    const int32_t* cu,const int32_t* ids,const int32_t* starts,bf16* out,
    int C,int stride,const bf16* add,const bf16* res,const int16_t* tree_lag) {
    int b=blockIdx.x,c=(blockIdx.y*blockDim.x+threadIdx.x)*4;
    if(c>=C)return;
    int begin=cu[b],len=cu[b+1]-begin,seq=ids[b],pos0=starts[b];
    float sw[4][4],h[3][4]={};
    #pragma unroll
    for(int r=0;r<4;r++) { uint2 z=*reinterpret_cast<const uint2*>(w+(c+r)*4);const bf16* p=reinterpret_cast<const bf16*>(&z);
        #pragma unroll
        for(int l=0;l<4;l++) sw[l][r]=__bfloat162float(p[3-l]); }
    #pragma unroll
    for(int l=1;l<=3;l++) if(pos0>=l) {uint2 z=*reinterpret_cast<const uint2*>(hist+(size_t(seq)*stride+(pos0-l)%Inkling2Worker::kSconvRing)*C+c);const bf16* p=reinterpret_cast<const bf16*>(&z);
        #pragma unroll
        for(int r=0;r<4;r++)h[l-1][r]=__bfloat162float(p[r]);}
    for(int qi=0;qi<len;qi++) {
        int t=begin+qi;size_t off=size_t(t)*C+c;
        uint2 xp=*reinterpret_cast<const uint2*>(x+off),ap{},rp{},op;
        if constexpr(HAS_ADD) ap=*reinterpret_cast<const uint2*>(add+off);
        if constexpr(HAS_RES) rp=*reinterpret_cast<const uint2*>(res+off);
        const bf16* xv=reinterpret_cast<const bf16*>(&xp);const bf16* av=reinterpret_cast<const bf16*>(&ap);const bf16* rv=reinterpret_cast<const bf16*>(&rp);bf16* ov=reinterpret_cast<bf16*>(&op);
        int lag[3];uint2 prev[3];
        #pragma unroll
        for(int l=0;l<3;l++) {lag[l]=tree_lag[t*3+l]; if(lag[l]>=0) prev[l]=*reinterpret_cast<const uint2*>(x+size_t(begin+lag[l])*C+c);}
        #pragma unroll
        for(int r=0;r<4;r++) {
            float x0=__bfloat162float(xv[r]),v=0.f; v+=sw[0][r]*x0;
            #pragma unroll
            for(int l=0;l<3;l++) if(lag[l]>=0 || pos0+lag[l]>=0) {
                float hh=lag[l]>=0 ? __bfloat162float(reinterpret_cast<const bf16*>(&prev[l])[r]) : (lag[l]==-1?h[0][r]:lag[l]==-2?h[1][r]:h[2][r]);
                v+=sw[l+1][r]*hh;
            }
            v=(v+x0)*0.4472135955f; if constexpr(HAS_ADD) v+=__bfloat162float(av[r]); if constexpr(HAS_RES) v+=__bfloat162float(rv[r]);ov[r]=__float2bfloat16_rn(v);
        }
        *reinterpret_cast<uint2*>(out+off)=op;
        *reinterpret_cast<uint2*>(hist+(size_t(seq)*stride+Inkling2Worker::kSconvRing+qi)*C+c)=xp;
    }
}

__global__ void sconv_prefill_tiled_kernel(const bf16* x,const bf16* w,const bf16* dyn,bf16* hist,
    const int32_t* cu,const int32_t* ids,const int32_t* starts,bf16* out,
    int C,int heads,int stride,bool verify,const bf16* add,const bf16* res,const int16_t* tree_lag) {
    int b=blockIdx.x,c=(blockIdx.y*blockDim.x+threadIdx.x)*2;
    if(c>=C)return;
    int begin=cu[b],len=cu[b+1]-begin,seq=ids[b],pos0=starts[b];
    int qi_start=blockIdx.z*64; if(qi_start>=len)return;
    float sw[4][2],h[3][2]={};
    if(dyn){for(int l=0;l<4;l++){__nv_bfloat162 z=*reinterpret_cast<const __nv_bfloat162*>(w+l*C+c);const bf16* p=reinterpret_cast<const bf16*>(&z);for(int r=0;r<2;r++)sw[l][r]=__bfloat162float(p[r]);}}
    else{for(int r=0;r<2;r++){int2 z=*reinterpret_cast<const int2*>(w+(c+r)*4);const bf16* p=reinterpret_cast<const bf16*>(&z);for(int l=0;l<4;l++)sw[l][r]=__bfloat162float(p[3-l]);}}
    for(int l=1;l<=3;l++) if(pos0+qi_start>=l){
        const bf16* src = qi_start>=l ? x+size_t(begin+qi_start-l)*C+c : hist+(size_t(seq)*stride+(pos0+qi_start-l)%Inkling2Worker::kSconvRing)*C+c;
        __nv_bfloat162 z=*reinterpret_cast<const __nv_bfloat162*>(src);const bf16* p=reinterpret_cast<const bf16*>(&z);for(int r=0;r<2;r++)h[l-1][r]=__bfloat162float(p[r]);
    }
    for(int qi=qi_start;qi<len && qi<qi_start+64;qi++){
        int t=begin+qi,pos=pos0+qi;size_t off=size_t(t)*C+c;
        __nv_bfloat162 xp=*reinterpret_cast<const __nv_bfloat162*>(x+off),ap{},rp{},op;
        if(add)ap=*reinterpret_cast<const __nv_bfloat162*>(add+off);if(res)rp=*reinterpret_cast<const __nv_bfloat162*>(res+off);
        const bf16* xv=reinterpret_cast<const bf16*>(&xp);const bf16* av=reinterpret_cast<const bf16*>(&ap);const bf16* rv=reinterpret_cast<const bf16*>(&rp);bf16* ov=reinterpret_cast<bf16*>(&op);
        for(int r=0;r<2;r++){
            float x0=__bfloat162float(xv[r]),ww[4], hh[3];
            for(int l=0;l<3;++l) {int lag=tree_lag?tree_lag[t*3+l]:-1; hh[l]=tree_lag?(lag>=0?__bfloat162float(x[size_t(begin+lag)*C+c+r]):(lag==-1?h[0][r]:lag==-2?h[1][r]:h[2][r])):h[l][r];}
            int head=(c+r)/(C/heads);
            for(int l=0;l<4;l++)ww[l]=sw[l][r]+(dyn?__bfloat162float(dyn[size_t(t)*heads*4+head*4+l]):0.f);
            float v;
            if(verify){v=0.f;v+=ww[0]*x0;if(tree_lag ? (tree_lag[t*3]>=0 || pos0+tree_lag[t*3]>=0) : pos>=1)v+=ww[1]*hh[0];if(tree_lag ? (tree_lag[t*3+1]>=0 || pos0+tree_lag[t*3+1]>=0) : pos>=2)v+=ww[2]*hh[1];if(tree_lag ? (tree_lag[t*3+2]>=0 || pos0+tree_lag[t*3+2]>=0) : pos>=3)v+=ww[3]*hh[2];v=(v+x0)*(dyn?1.f/3.f:0.4472135955f);}
            else v=(ww[0]*x0+ww[1]*hh[0]+ww[2]*hh[1]+ww[3]*hh[2]+x0)*(dyn?1.f/3.f:0.4472135955f);
            if(add)v+=__bfloat162float(av[r]);if(res)v+=__bfloat162float(rv[r]);ov[r]=__float2bfloat16_rn(v);
            if(!tree_lag){h[2][r]=h[1][r];h[1][r]=h[0][r];h[0][r]=x0;}
        }
        *reinterpret_cast<__nv_bfloat162*>(out+off)=op;

    }
}

// Separate launch ensures all tiles have finished reading the initial history.
__global__ void sconv_prefill_history(const bf16* x,bf16* hist,const int32_t* cu,const int32_t* ids,const int32_t* starts,int C,int stride) {
    int b=blockIdx.x,c=blockIdx.y*blockDim.x+threadIdx.x;
    if(c>=C)return;
    int begin=cu[b],len=cu[b+1]-begin,seq=ids[b],pos=starts[b];
    for(int qi=max(0,len-4);qi<len;++qi) hist[(size_t(seq)*stride+(pos+qi)%Inkling2Worker::kSconvRing)*C+c]=x[size_t(begin+qi)*C+c];
}

void run_sconv_static_auto(
    const bf16* x, const bf16* w, bf16* hist,
    const int32_t* d_seq_ids, const int32_t* d_positions,
    const int32_t* d_cu_seqlens_q, const int32_t* d_req_seq_ids, const int32_t* d_start_pos,
    bf16* out, int B, int T, int max_q_len, int C, int hist_stride,
    const bf16* addend, const bf16* residual, const int16_t* tree_lag, bool vec4, cudaStream_t stream) {
    (void)d_seq_ids; (void)d_positions; (void)T;
    if (B > 0) {
        if (vec4 && tree_lag && C % 4 == 0 && max_q_len <= 16) {
            dim3 grid(B,(C/4+63)/64);
            if(addend && residual) sconv_static_tree_vec4_kernel<true,true><<<grid,64,0,stream>>>(x,w,hist,d_cu_seqlens_q,d_req_seq_ids,d_start_pos,out,C,hist_stride,addend,residual,tree_lag);
            else if(addend) sconv_static_tree_vec4_kernel<true,false><<<grid,64,0,stream>>>(x,w,hist,d_cu_seqlens_q,d_req_seq_ids,d_start_pos,out,C,hist_stride,addend,residual,tree_lag);
            else if(residual) sconv_static_tree_vec4_kernel<false,true><<<grid,64,0,stream>>>(x,w,hist,d_cu_seqlens_q,d_req_seq_ids,d_start_pos,out,C,hist_stride,addend,residual,tree_lag);
            else sconv_static_tree_vec4_kernel<false,false><<<grid,64,0,stream>>>(x,w,hist,d_cu_seqlens_q,d_req_seq_ids,d_start_pos,out,C,hist_stride,addend,residual,tree_lag);
        } else if (C % 2 == 0) {
            int threads = C >= 1024 ? 64 : 32;
            dim3 grid(B, (C / 2 + threads - 1) / threads);
            if (max_q_len > 32 && !tree_lag) {
                grid.z = (max_q_len + 63) / 64;
                sconv_prefill_tiled_kernel<<<grid, threads, 0, stream>>>(x, w, nullptr, hist, d_cu_seqlens_q, d_req_seq_ids, d_start_pos, out, C, 1, hist_stride, max_q_len <= 8 || tree_lag, addend, residual, tree_lag);
                sconv_prefill_history<<<dim3(B,(C+255)/256),256,0,stream>>>(x,hist,d_cu_seqlens_q,d_req_seq_ids,d_start_pos,C,hist_stride);
            } else sconv_vec_kernel<<<grid, threads, 0, stream>>>(x, w, nullptr, hist, d_cu_seqlens_q, d_req_seq_ids, d_start_pos, out, C, 1, hist_stride, max_q_len <= 8 || tree_lag, addend, residual, tree_lag);
        } else {
            dim3 grid(B, (C + 255) / 256);
            sconv_prefill_kernel<<<grid, 256, 0, stream>>>(x, w, nullptr, hist, d_cu_seqlens_q, d_req_seq_ids, d_start_pos, out, B, C, 1, hist_stride, max_q_len <= 8, addend, residual);
        }
    }
}



// Helper to copy device rows into a contiguous stacked tensor
bf16* stack_bf16_tensors(const std::vector<const bf16*>& srcs, size_t elems_each, cudaStream_t stream, std::vector<void*>& owned) {
    bf16* dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, srcs.size() * elems_each * sizeof(bf16)));
    owned.push_back(dst);
    for (size_t i = 0; i < srcs.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dst + i * elems_each, srcs[i], elems_each * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    return dst;
}

} // namespace

void Inkling2Worker::setup_layer_ptrs() {
    const int H = cfg.hidden_size;
    embed_w = weights.at("model.llm.embed.weight").as<bf16>();
    embed_norm_w = weights.at("model.llm.embed_norm.weight").as<bf16>();
    final_norm_w = weights.at("model.llm.norm.weight").as<bf16>();
    lm_head_w = weights.at("model.llm.unembed.weight").as<bf16>();

    for (int j = 0; j < 23; ++j) {
        attn_queries[j] = weights.at("model.llm.attn_res.attn_queries." + std::to_string(j)).as<float>();
    }
    for (int i = 0; i < 24; ++i) {
        mlp_queries[i] = weights.at("model.llm.attn_res.mlp_queries." + std::to_string(i)).as<float>();
    }
    output_query = weights.at("model.llm.attn_res.output_query").as<float>();
    message_queries = weights.at("message_queries").as<float>();

    for (int i = 0; i < 24; ++i) {
        auto& L = layers[i];
        std::string base = "model.llm.layers." + std::to_string(i);
        std::string a = base + ".attn.";
        L.is_local = cfg.is_local_layer[i];
        L.is_nvfp4 = cfg.is_nvfp4_layer[i];
        L.is_core = (i >= cfg.core_start && i < cfg.core_end);

        L.q_side_weight = weights.at(a + "q_side_weight").as<bf16>();
        L.wk_dv = weights.at(a + "wk_dv.weight").as<bf16>();
        L.wv_dv = weights.at(a + "wv_dv.weight").as<bf16>();
        L.wo_ud = weights.at(a + "wo_ud.weight").as<bf16>();

        L.q_scale = weights.at(a + "q_l2_clip.scale").as<bf16>();
        L.r_scale = weights.at(a + "rel_l2_clip.scale").as<bf16>();
        L.rel_proj = weights.at(a + "rel_logits_proj.proj").as<bf16>();

        if (L.is_local) {
            const int qside = (2 * local_q_heads * cfg.head_dim + local_q_heads * cfg.d_rel + local_q_heads + 15) & ~15;
            const int kv = local_kv_heads * cfg.head_dim;
            bf16* stacked = nullptr;
            CUDA_CHECK(cudaMalloc(&stacked, size_t(qside + 2 * kv) * H * sizeof(bf16)));
            owned_allocs.push_back(stacked);
            CUDA_CHECK(cudaMemcpyAsync(stacked, L.q_side_weight, size_t(qside) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(stacked + size_t(qside) * H, L.wk_dv, size_t(kv) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(stacked + size_t(qside + kv) * H, L.wv_dv, size_t(kv) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
            L.qkv_side_weight = stacked;
            L.k_sconv_w = weights.at(a + "k_sconv.weight").as<bf16>();
            L.v_sconv_w = weights.at(a + "v_sconv.weight").as<bf16>();
            L.attn_norm = weights.at(base + ".attn_norm.weight").as<bf16>();
        } else {
            L.k_sconv_w = weights.at(a + "k_sconv.static_w").as<bf16>();
            L.v_sconv_w = weights.at(a + "v_sconv.static_w").as<bf16>();
            L.k_sconv_proj = weights.at(a + "k_sconv.weight_proj").as<bf16>();
            L.v_sconv_proj = weights.at(a + "v_sconv.weight_proj").as<bf16>();
            const int kv = local_kv_heads * cfg.head_dim, extra = local_kv_heads * 4;
            bf16* sk = nullptr; bf16* sv = nullptr;
            CUDA_CHECK(cudaMalloc(&sk, size_t(kv+extra)*H*sizeof(bf16))); owned_allocs.push_back(sk);
            CUDA_CHECK(cudaMalloc(&sv, size_t(kv+extra)*H*sizeof(bf16))); owned_allocs.push_back(sv);
            CUDA_CHECK(cudaMemcpyAsync(sk,L.wk_dv,size_t(kv)*H*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));
            CUDA_CHECK(cudaMemcpyAsync(sk+size_t(kv)*H,L.k_sconv_proj,size_t(extra)*H*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));
            CUDA_CHECK(cudaMemcpyAsync(sv,L.wv_dv,size_t(kv)*H*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));
            CUDA_CHECK(cudaMemcpyAsync(sv+size_t(kv)*H,L.v_sconv_proj,size_t(extra)*H*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));
            L.wk_dyn_weight=sk; L.wv_dyn_weight=sv;
            // Stack q_input_norm, k_input_norm, v_input_norm into [3, H]
            L.attn_norm = stack_bf16_tensors(
                {weights.at(base + ".q_input_norm.weight").as<bf16>(),
                 weights.at(base + ".k_input_norm.weight").as<bf16>(),
                 weights.at(base + ".v_input_norm.weight").as<bf16>()},
                H, stream, owned_allocs);
        }

        L.attn_sconv_w = weights.at(base + ".attn_sconv.weight").as<bf16>();
        L.mlp_sconv_w = weights.at(base + ".mlp_sconv.weight").as<bf16>();
        L.mlp_norm = weights.at(base + ".mlp_norm.weight").as<bf16>();

        L.gate_w = weights.at(base + ".mlp.gate.weight").as<bf16>();
        L.gate_bias = weights.at(base + ".mlp.gate.bias").as<float>();

        std::string exp = base + ".mlp.experts.";
        L.moe.w13 = weights.at(exp + "w13_weight").as<uint8_t>();
        L.moe.s13 = weights.at(exp + "w13_weight_scale").as<uint8_t>();
        L.moe.w2 = weights.at(exp + "w2_weight").as<uint8_t>();
        L.moe.s2 = weights.at(exp + "w2_weight_scale").as<uint8_t>();
        L.moe.nvfp4 = L.is_nvfp4;
        if (L.is_nvfp4) {
            L.moe.g13 = weights.at(exp + "w13_global_scale").as<float>();
            L.moe.g2 = weights.at(exp + "w2_global_scale").as<float>();
        }

        if (L.is_core) {
            const char* snames[4] = {"attn", "k", "v", "mlp"};
            for (int s = 0; s < 4; ++s) {
                std::string cp = base + ".controllers." + snames[s] + ".";
                L.ctrl_down[s] = weights.at(cp + "down_weight").as<bf16>();
                // Stack [gain_weight; forget_weight] -> [2*H, 64] so 1 GEMM produces [gain, forget]!
                L.ctrl_up[s] = stack_bf16_tensors(
                    {weights.at(cp + "gain_weight").as<bf16>(),
                     weights.at(cp + "forget_weight").as<bf16>()},
                    static_cast<size_t>(H) * cfg.gate_rank, stream, owned_allocs);
            }
            L.ctrl_down_attn3 = stack_bf16_tensors({L.ctrl_down[0], L.ctrl_down[1], L.ctrl_down[2]}, size_t(2) * H * cfg.gate_rank, stream, owned_allocs);
            L.ctrl_up_attn3 = stack_bf16_tensors({L.ctrl_up[0], L.ctrl_up[1], L.ctrl_up[2]}, size_t(2) * H * cfg.gate_rank, stream, owned_allocs);
        }
    }


}

void Inkling2Worker::init(const std::string& model_dir, int dev, int tp_sz, int tp_rk,
                          DualGpuComm* comm_ptr, int max_b, int max_seq, int max_tok, int num_kv_blocks) {
    device = dev;
    tp_size = tp_sz;
    tp_rank = tp_rk;
    comm = comm_ptr;
    max_batch = max_b;
    max_seq_len = max_seq;
    max_tokens = max_tok;
    max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;

    cfg = ModelConfig::load(model_dir);
    local_q_heads = cfg.num_attention_heads / tp_size;
    local_kv_heads = cfg.num_key_value_heads / tp_size;
    local_experts = cfg.n_routed_experts / tp_size;
    expert_start = tp_rank * local_experts;

    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    if (sm_count <= 0) sm_count = 96;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cublas.init(device, stream);

    weights = load_weights(model_dir, device, tp_size, tp_rank, stream);
    CUDA_CHECK(cudaSetDevice(device));
    setup_layer_ptrs();

    const int H = cfg.hidden_size;
    const int q_dim = local_q_heads * cfg.head_dim;
    const int r_dim = local_q_heads * cfg.d_rel;
    const int kv_dim = local_kv_heads * cfg.head_dim;

    int nvis=0, ng=0, nl=0;
    auto map_visit = [&](int layer) {
        if (nvis >= kMaxVisits) throw std::runtime_error("too many KV visits");
        bool local = layers[layer].is_local;
        visit_global_idx[nvis] = local ? -1 : ng++;
        visit_local_idx[nvis] = local ? nl++ : -1;
        ++nvis;
    };
    for(int i=0;i<cfg.core_start;++i) map_visit(i);
    for(int p=0;p<cfg.num_passes;++p) for(int i=cfg.core_start;i<cfg.core_end;++i) map_visit(i);
    for(int i=cfg.core_end;i<cfg.num_hidden_layers;++i) map_visit(i);
    if(nvis!=kMaxVisits || ng!=8 || nl!=40 || visit_global_idx[47]!=7) throw std::runtime_error("unexpected KV visit topology");
    if (num_kv_blocks >= 0) {
        allocate_kv_pool(num_kv_blocks ? num_kv_blocks : max_batch*max_blocks_per_seq);
        if (!num_kv_blocks) {
            std::vector<int32_t> identity(size_t(max_batch)*max_blocks_per_seq);
            std::iota(identity.begin(),identity.end(),0);
            CUDA_CHECK(cudaMemcpyAsync(d_block_table,identity.data(),identity.size()*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    d_seq_max_pos=dev_alloc<int32_t>(max_batch);

    // Allocate 48-visit KV caches and compact sconv histories
    const size_t kv_elems = static_cast<size_t>(max_batch) * kLocalKvStride * local_kv_heads * cfg.head_dim;
    const size_t sconv_kv_elems = static_cast<size_t>(max_batch) * kSconvStride * kv_dim;
    const size_t sconv_h_elems = static_cast<size_t>(max_batch) * kSconvStride * H;
    for (int v = 0; v < kMaxVisits; ++v) {
        if (visit_local_idx[v] >= 0) {
            k_cache[v] = dev_alloc<uint8_t>(kv_elems);
            v_cache[v] = dev_alloc<uint8_t>(kv_elems);
        }
        k_sconv_hist[v] = dev_alloc<bf16>(sconv_kv_elems);
        v_sconv_hist[v] = dev_alloc<bf16>(sconv_kv_elems);
        attn_sconv_hist[v] = dev_alloc<bf16>(sconv_h_elems);
        mlp_sconv_hist[v] = dev_alloc<bf16>(sconv_h_elems);
    }


    // Activation scratch buffers
    buf_stack = dev_alloc<bf16>(static_cast<size_t>(5) * max_tokens * H);
    buf_prelude_partial = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * H);
    buf_bank = dev_alloc<bf16>(static_cast<size_t>(2) * max_tokens * H);
    buf_prelude_dests = dev_alloc<float>(static_cast<size_t>(max_tokens) * H);
    buf_inputs_bf16 = dev_alloc<bf16>(static_cast<size_t>(3) * max_tokens * H);
    buf_inputs_f32 = dev_alloc<float>(static_cast<size_t>(3) * max_tokens * H);
    buf_next_bf16 = dev_alloc<bf16>(static_cast<size_t>(3) * max_tokens * H);
    buf_next_f32 = dev_alloc<float>(static_cast<size_t>(3) * max_tokens * H);
    buf_bank_norms = dev_alloc<float>(static_cast<size_t>(max_tokens)*2);
    buf_bank_weights = dev_alloc<float>(static_cast<size_t>(cfg.core_end-cfg.core_start)*4*max_tokens*2);
    buf_messages_f32 = dev_alloc<float>(static_cast<size_t>(4) * max_tokens * H);
    buf_ctrl_pair = dev_alloc<bf16>(static_cast<size_t>(3) * max_tokens * 2 * H);
    buf_ctrl_hidden = dev_alloc<bf16>(static_cast<size_t>(3) * max_tokens * cfg.gate_rank);
    buf_ctrl_gf = dev_alloc<float>(static_cast<size_t>(3) * max_tokens * 2 * H);

    buf_qside = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * (((2 * q_dim + r_dim + local_q_heads + 15) & ~15) + 2 * kv_dim));
    buf_q = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * q_dim);
    buf_r = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * r_dim);
    buf_gate = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * q_dim);
    buf_sink = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * local_q_heads);
    buf_k_raw = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * (kv_dim + local_kv_heads * 4));
    buf_v_raw = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * (kv_dim + local_kv_heads * 4));
    buf_k_conv = dev_alloc<uint8_t>(static_cast<size_t>(max_tokens) * kv_dim);
    buf_v_conv = dev_alloc<uint8_t>(static_cast<size_t>(max_tokens) * kv_dim);
    buf_dyn_k = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * local_kv_heads * 4);
    buf_dyn_v = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * local_kv_heads * 4);
    buf_attn_out_heads = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * q_dim);
    buf_attn_proj = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * H);
    buf_attn_out = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * H);
    buf_mlp_in_bf16 = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * H);
    buf_mlp_in_f32 = dev_alloc<float>(static_cast<size_t>(max_tokens) * H);
    buf_router_logits = dev_alloc<float>(static_cast<size_t>(max_tokens) * cfg.n_routed_experts);
    buf_topk_ids = dev_alloc<int32_t>(static_cast<size_t>(max_tokens) * cfg.num_experts_per_tok);
    buf_topk_weights = dev_alloc<float>(static_cast<size_t>(max_tokens) * cfg.num_experts_per_tok);
    buf_moe_out = dev_alloc<bf16>(static_cast<size_t>(max_tokens) * H);

    const int max_logits = max_batch * kMaxTreeSize;
    buf_final_hidden = dev_alloc<bf16>(static_cast<size_t>(max_logits) * H);
    buf_logits = dev_alloc<bf16>(static_cast<size_t>(max_logits) * weights.local_vocab);
    buf_max_val = dev_alloc<float>(max_logits);
    buf_max_id = dev_alloc<int32_t>(max_logits);
    buf_global_id = dev_alloc<int32_t>(max_logits);

    const int max_local_q_heads = std::max(local_q_heads, local_q_heads);
    const int min_local_kv_heads = std::min(local_kv_heads, local_kv_heads);
    int max_decode_tok_splits = max_batch * kMaxTreeSize * 8;
    for (int b = 1; b <= max_batch; ++b)
        max_decode_tok_splits = std::max(max_decode_tok_splits, b * kMaxTreeSize * global_decode_splits(b, 4, min_local_kv_heads, sm_count));
    attn_ws_bytes = std::max(attention_workspace_bytes(max_tokens, max_local_q_heads, 1),
                             attention_workspace_bytes(max_decode_tok_splits, max_local_q_heads, 1));
    buf_attn_ws = dev_alloc<float>(attn_ws_bytes / sizeof(float));

    // MoE workspace
    const size_t P = static_cast<size_t>(max_tokens) * 8;
    moe_ws.expert_offsets = dev_alloc<int>(local_experts + 1);
    moe_ws.sorted_token_ids = dev_alloc<int>(P);
    moe_ws.sorted_slot_ids = dev_alloc<int>(P);
    moe_ws.local_route_mask = dev_alloc<uint8_t>(max_tokens);
    moe_ws.w2_slots = dev_alloc<float>(size_t(128)*8*H);
    moe_ws.sorted_expert_ids = dev_alloc<int>(P);
    moe_ws.sorted_weights = dev_alloc<float>(P);
    moe_ws.active_experts = dev_alloc<int>(local_experts);
    moe_ws.num_active = dev_alloc<int>(1);
    moe_ws.chunk_counts = dev_alloc<int>(((P + 255) / 256) * local_experts);
    const size_t max_tiles = (P + 31) / 32 + local_experts;
    moe_ws.tile_expert = dev_alloc<int>(max_tiles);
    moe_ws.tile_base = dev_alloc<int>(max_tiles);
    moe_ws.tile_len = dev_alloc<int>(max_tiles);
    moe_ws.num_tiles = dev_alloc<int>(1);
    moe_ws.x_fp16 = dev_alloc<__half>(static_cast<size_t>(max_tokens) * H);
    moe_ws.activated = dev_alloc<__half>(P * cfg.intermediate_size);
    moe_ws.accum = dev_alloc<float>(static_cast<size_t>(max_tokens) * H);
    CUDA_CHECK(cudaMemsetAsync(moe_ws.accum, 0, static_cast<size_t>(max_tokens) * H * sizeof(float), stream));

    // Draft scratch buffers


    const size_t sampling_rows = static_cast<size_t>(max_batch) * kMaxTreeSize;
    CUDA_CHECK(cudaMallocHost(&h_sampling_rows, sampling_rows * 8 * sizeof(SamplingRow)));
    CUDA_CHECK(cudaMallocHost(&h_sampling_values, sampling_rows * 24 * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_sampling_ids, sampling_rows * 8 * sizeof(int32_t)));
    d_sampling_split_vals = dev_alloc<float>(sampling_rows * 16);
    d_sampling_split_ids = dev_alloc<int32_t>(sampling_rows * 8);
    d_sampling_rows = dev_alloc<SamplingRow>(sampling_rows * 8);
    d_sampling_values = dev_alloc<float>(sampling_rows * 24);
    d_sampling_ids = dev_alloc<int32_t>(sampling_rows * 8);
    d_sampling_global = dev_alloc<int32_t>(sampling_rows * 8);

    if (spec_mode == SpecMode::DFly2) {
        dfly2_gamma = std::max(1, std::min(7, dfly2_gamma));
        if (spec_mode == SpecMode::DFly2) {
            buf_prev_hidden_normed = dev_alloc<bf16>(size_t(max_batch) * H);
            buf_dfly2_previous = dev_alloc<bf16>(size_t(max_batch) * H);

        }
        d_dfly2_anchors = dev_alloc<int32_t>(max_batch);
        d_dfly2_slots = dev_alloc<int32_t>(max_batch);
        d_dfly2_lengths = dev_alloc<int32_t>(max_batch);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (spec_mode == SpecMode::DFly2) {
            dfly2_.init(draft_model_dir, device, tp_size, tp_rank, max_batch, stream, comm ? comm->devices[1 - tp_rank] : -1);
            dfly2_.init_fp8_lm_head(lm_head_w, weights.local_vocab, stream);
        }
    }

    // Metadata device arrays
    d_token_ids = dev_alloc<int32_t>(max_tokens);
    d_seq_ids = dev_alloc<int32_t>(max_tokens);
    d_positions = dev_alloc<int32_t>(max_tokens);
    d_cu_seqlens_q = dev_alloc<int32_t>(max_batch + 1);
    d_req_seq_ids = dev_alloc<int32_t>(max_batch);
    d_start_pos = dev_alloc<int32_t>(max_batch);
    d_logit_indices = dev_alloc<int32_t>(std::max(max_logits, max_tokens));
    d_prev_tokens = dev_alloc<int32_t>(max_batch);
    d_draft_out = dev_alloc<int32_t>(max_batch * 8);
    const int fast_count = 4 * (max_batch * kMaxTreeSize) + ((max_batch + 4) & ~3) + 2 * ((max_batch + 3) & ~3);
    d_fast_meta = dev_alloc<int32_t>(fast_count);
    CUDA_CHECK(cudaMallocHost(&h_fast_meta, fast_count * sizeof(int32_t)));

    CUDA_CHECK(cudaMallocHost(&h_meta, (4 * max_tokens + 4 * max_batch + 192) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_out_ids, 4 * max_logits * sizeof(int32_t)));

    d_serve_temps=dev_alloc<float>(max_batch); d_serve_seeds=dev_alloc<uint64_t>(max_batch);
    CUDA_CHECK(cudaMallocHost(&h_serve_temps,max_batch*sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_serve_seeds,max_batch*sizeof(uint64_t)));
    d_tree_children=dev_alloc<int32_t>(size_t(max_batch)*kMaxTreeSize*8);
    d_tree_num_children=dev_alloc<int32_t>(size_t(max_batch)*kMaxTreeSize);
    d_final_sampling_rows=dev_alloc<SamplingRow>(max_batch);
    d_fast_stoch_out=dev_alloc<int32_t>(size_t(max_batch)*11+1);
    CUDA_CHECK(cudaMallocHost(&h_fast_stoch_out,(size_t(max_batch)*11+1)*sizeof(int32_t)));
    d_serve_in = dev_alloc<int32_t>(4 * max_batch);
    CUDA_CHECK(cudaMallocHost(&h_serve_in, 4 * max_batch * sizeof(int32_t)));

    const int nt = max_batch * kMaxTreeSize;
    d_tree_tokens=dev_alloc<int32_t>(nt); d_tree_parent=dev_alloc<int32_t>(nt); d_tree_depth=dev_alloc<int32_t>(nt);
    d_tree_mask=dev_alloc<uint32_t>(nt); d_tree_lag=dev_alloc<int16_t>(nt*3);
    d_accept_path=dev_alloc<int32_t>(max_batch*8); d_accept_len=dev_alloc<int32_t>(max_batch); d_accept_sids=dev_alloc<int32_t>(max_batch); d_accept_pos0=dev_alloc<int32_t>(max_batch);
    d_kv_positions=dev_alloc<int32_t>(nt);
    d_tree_cu=dev_alloc<int32_t>(max_batch+1);
    d_state_cur_tok=dev_alloc<int32_t>(max_batch); d_state_out_len=dev_alloc<int32_t>(2*max_batch);
    d_state_cur_pos=d_state_out_len+max_batch; d_state_last_aux=dev_alloc<int32_t>(max_batch);
    d_state_out_tokens=dev_alloc<int32_t>(size_t(max_batch)*max_seq_len);
    d_state_max_tokens=dev_alloc<int32_t>(1); d_state_active_sids=dev_alloc<int32_t>(max_batch);
    d_state_accept_total=dev_alloc<int64_t>(2);
    CUDA_CHECK(cudaMallocHost(&h_state_sync, 2*max_batch*sizeof(int32_t)));
    d_visit_caches=dev_alloc<bf16*>(kMaxVisits*6);
    bf16* table[kMaxVisits*6];
    for(int v=0;v<kMaxVisits;++v) {table[v*6]=reinterpret_cast<bf16*>(k_cache[v]); table[v*6+1]=reinterpret_cast<bf16*>(v_cache[v]); table[v*6+2]=k_sconv_hist[v]; table[v*6+3]=v_sconv_hist[v]; table[v*6+4]=attn_sconv_hist[v]; table[v*6+5]=mlp_sconv_hist[v];}
    CUDA_CHECK(cudaMemcpyAsync(d_visit_caches,table,sizeof(table),cudaMemcpyHostToDevice,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    reset_caches();
}

void Inkling2Worker::destroy() {
    if(h_serve_temps){CUDA_CHECK(cudaFreeHost(h_serve_temps));h_serve_temps=nullptr;}
    if(h_serve_seeds){CUDA_CHECK(cudaFreeHost(h_serve_seeds));h_serve_seeds=nullptr;}
    if(h_fast_stoch_out){CUDA_CHECK(cudaFreeHost(h_fast_stoch_out));h_fast_stoch_out=nullptr;}
    if(h_sampling_rows){CUDA_CHECK(cudaFreeHost(h_sampling_rows));h_sampling_rows=nullptr;}
    if(h_sampling_values){CUDA_CHECK(cudaFreeHost(h_sampling_values));h_sampling_values=nullptr;}
    if(h_sampling_ids){CUDA_CHECK(cudaFreeHost(h_sampling_ids));h_sampling_ids=nullptr;}
    CUDA_CHECK(cudaSetDevice(device));
    dfly2_.clear();
    for (auto& entry : serving_step_graphs) if (entry.exec) CUDA_CHECK(cudaGraphExecDestroy(entry.exec));
    serving_step_graphs.clear();
    if (h_serve_in) { CUDA_CHECK(cudaFreeHost(h_serve_in)); h_serve_in = nullptr; }
    d_serve_in = nullptr;
    for (auto& entry : target_graphs) if (entry.exec) CUDA_CHECK(cudaGraphExecDestroy(entry.exec));
    for (auto& entry : full_step_graphs) if (entry.exec) CUDA_CHECK(cudaGraphExecDestroy(entry.exec));
    full_step_graphs.clear();
    if (h_state_sync) { CUDA_CHECK(cudaFreeHost(h_state_sync)); h_state_sync = nullptr; }
    target_graphs.clear();
    if (h_fast_meta) { CUDA_CHECK(cudaFreeHost(h_fast_meta)); h_fast_meta = nullptr; }
    for (void* p : owned_allocs) cudaFree(p);
    owned_allocs.clear();
    buf_prev_hidden_normed = nullptr;
    for (int v=0;v<kMaxVisits;++v) k_cache[v]=v_cache[v]=nullptr;
    global_kv_pool=nullptr; d_block_table=nullptr; num_gpu_blocks=0; d_seq_max_pos=nullptr;
    if (h_meta) { cudaFreeHost(h_meta); h_meta = nullptr; }
    if (h_out_ids) { cudaFreeHost(h_out_ids); h_out_ids = nullptr; }
    cublas.destroy(device);
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
}

void Inkling2Worker::reset_caches() {
    CUDA_CHECK(cudaSetDevice(device));
    const int H = cfg.hidden_size;
    CUDA_CHECK(cudaMemsetAsync(moe_ws.accum, 0, static_cast<size_t>(max_tokens) * H * sizeof(float), stream));
    const int kv_dim = local_kv_heads * cfg.head_dim;
    const size_t sconv_kv_bytes = static_cast<size_t>(max_batch) * kSconvStride * kv_dim * sizeof(bf16);
    const size_t sconv_h_bytes = static_cast<size_t>(max_batch) * kSconvStride * H * sizeof(bf16);
    const size_t local_bytes = size_t(max_batch) * kLocalKvStride * kv_dim;
    for (int v = 0; v < kMaxVisits; ++v) {
        if (k_cache[v]) {
            CUDA_CHECK(cudaMemsetAsync(k_cache[v], 0, local_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(v_cache[v], 0, local_bytes, stream));
        }
        CUDA_CHECK(cudaMemsetAsync(k_sconv_hist[v], 0, sconv_kv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(v_sconv_hist[v], 0, sconv_kv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(attn_sconv_hist[v], 0, sconv_h_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(mlp_sconv_hist[v], 0, sconv_h_bytes, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Inkling2Worker::reset_slot_state(int slot) {
    if (slot < 0 || slot >= max_batch) throw std::out_of_range("invalid slot");
    CUDA_CHECK(cudaSetDevice(device));
    const size_t kv_elems = size_t(kSconvStride) * local_kv_heads * cfg.head_dim;
    const size_t h_elems = size_t(kSconvStride) * cfg.hidden_size;
    for (int v = 0; v < kMaxVisits; ++v) {
        CUDA_CHECK(cudaMemsetAsync(k_sconv_hist[v] + size_t(slot) * kv_elems, 0, kv_elems * sizeof(bf16), stream));
        CUDA_CHECK(cudaMemsetAsync(v_sconv_hist[v] + size_t(slot) * kv_elems, 0, kv_elems * sizeof(bf16), stream));
        CUDA_CHECK(cudaMemsetAsync(attn_sconv_hist[v] + size_t(slot) * h_elems, 0, h_elems * sizeof(bf16), stream));
        CUDA_CHECK(cudaMemsetAsync(mlp_sconv_hist[v] + size_t(slot) * h_elems, 0, h_elems * sizeof(bf16), stream));
    }


    if (spec_mode == SpecMode::DFly2)
        CUDA_CHECK(cudaMemsetAsync(buf_prev_hidden_normed + size_t(slot) * cfg.hidden_size, 0, size_t(cfg.hidden_size) * sizeof(bf16), stream));
}

namespace {
template<class F> void for_each_tail(Inkling2Worker& w, int slot, F fn) {
    const size_t dim=size_t(w.local_kv_heads)*w.cfg.head_dim, H=w.cfg.hidden_size;
    const size_t ring=size_t(w.kLocalKvStride)*dim;
    for(int v=0;v<w.kMaxVisits;++v) if(w.visit_local_idx[v]>=0) {
        fn(w.k_cache[v]+size_t(slot)*ring,ring);
        fn(w.v_cache[v]+size_t(slot)*ring,ring);
    }
    for(int v=0;v<w.kMaxVisits;++v) {
        fn(w.k_sconv_hist[v]+size_t(slot)*w.kSconvStride*dim,size_t(w.kSconvRing)*dim*sizeof(bf16));
        fn(w.v_sconv_hist[v]+size_t(slot)*w.kSconvStride*dim,size_t(w.kSconvRing)*dim*sizeof(bf16));
        fn(w.attn_sconv_hist[v]+size_t(slot)*w.kSconvStride*H,size_t(w.kSconvRing)*H*sizeof(bf16));
        fn(w.mlp_sconv_hist[v]+size_t(slot)*w.kSconvStride*H,size_t(w.kSconvRing)*H*sizeof(bf16));
    }
    if (w.spec_mode == SpecMode::DFly2) fn(w.buf_prev_hidden_normed+size_t(slot)*H,H*sizeof(bf16));
}
}
size_t Inkling2Worker::tail_snapshot_bytes() const {
    size_t dim=size_t(local_kv_heads)*cfg.head_dim,H=cfg.hidden_size;
    return target_tail_bytes(dim,H,spec_mode == SpecMode::DFly2);
}
void Inkling2Worker::snapshot_slot_tail_d2h(int slot, void* dst_host) {
    if(slot<0 || slot>=max_batch || !dst_host) throw std::out_of_range("invalid tail snapshot");
    CUDA_CHECK(cudaSetDevice(device)); char* dst=static_cast<char*>(dst_host);
    for_each_tail(*this,slot,[&](auto* src,size_t n){ CUDA_CHECK(cudaMemcpyAsync(dst,src,n,cudaMemcpyDeviceToHost,stream)); dst+=n; });
}
void Inkling2Worker::restore_slot_tail_h2d(int slot, const void* src_host) {
    if(slot<0 || slot>=max_batch || !src_host) throw std::out_of_range("invalid tail restore");
    CUDA_CHECK(cudaSetDevice(device)); const char* src=static_cast<const char*>(src_host);
    for_each_tail(*this,slot,[&](auto* dst,size_t n){ CUDA_CHECK(cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,stream)); src+=n; });
}
void Inkling2Worker::copy_slot_tail_d2d(int dst_slot, int src_slot) {
    if(dst_slot<0 || dst_slot>=max_batch || src_slot<0 || src_slot>=max_batch) throw std::out_of_range("invalid tail copy");
    if(dst_slot==src_slot) return;
    CUDA_CHECK(cudaSetDevice(device));
    std::vector<void*> sources;
    for_each_tail(*this,src_slot,[&](auto* src,size_t){ sources.push_back(src); });
    size_t i=0;
    for_each_tail(*this,dst_slot,[&](auto* dst,size_t n){ CUDA_CHECK(cudaMemcpyAsync(dst,sources[i++],n,cudaMemcpyDeviceToDevice,stream)); });
}

size_t Inkling2Worker::kv_block_bytes() const {
    return target_kv_block_bytes(size_t(local_kv_heads) * cfg.head_dim);
}

size_t Inkling2Worker::estimate_free_kv_blocks(float gpu_mem_util, size_t extra_reserve_bytes) const {
    if (!(gpu_mem_util > 0.0f && gpu_mem_util <= 1.0f))
        throw std::invalid_argument("gpu_mem_util must be in (0, 1]");
    CUDA_CHECK(cudaSetDevice(device));
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const size_t used_bytes = total_bytes - free_bytes;
    const size_t budget = static_cast<size_t>(double(total_bytes) * gpu_mem_util);
    if (budget <= used_bytes || budget - used_bytes <= extra_reserve_bytes) return 0;
    return (budget - used_bytes - extra_reserve_bytes) / kv_block_bytes();
}

void Inkling2Worker::allocate_kv_pool(int num_blocks) {
    if (num_blocks <= 0 || global_kv_pool || d_block_table || max_blocks_per_seq <= 0)
        throw std::invalid_argument("invalid or repeated KV pool allocation");
    CUDA_CHECK(cudaSetDevice(device));
    global_kv_pool = dev_alloc<uint8_t>(size_t(num_blocks) * kv_block_bytes());
    d_block_table = dev_alloc<int32_t>(size_t(max_batch) * max_blocks_per_seq);
    CUDA_CHECK(cudaMemsetAsync(d_block_table, 0, size_t(max_batch) * max_blocks_per_seq * sizeof(int32_t), stream));
    num_gpu_blocks = num_blocks;
}

void Inkling2Worker::set_slot_block_table(int slot, const int32_t* host_blocks, int num_blocks) {
    if (!d_block_table || slot < 0 || slot >= max_batch || num_blocks < 0 || num_blocks > max_blocks_per_seq || (num_blocks && !host_blocks))
        throw std::out_of_range("invalid block table update");
    CUDA_CHECK(cudaSetDevice(device));
    if (num_blocks) CUDA_CHECK(cudaMemcpyAsync(d_block_table + size_t(slot) * max_blocks_per_seq, host_blocks, size_t(num_blocks) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

void Inkling2Worker::copy_kv_block_d2h(int block_id, void* dst_host) {
    if (!global_kv_pool || block_id < 0 || block_id >= num_gpu_blocks || !dst_host) throw std::out_of_range("invalid KV block copy");
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaMemcpyAsync(dst_host, reinterpret_cast<char*>(global_kv_pool) + size_t(block_id) * kv_block_bytes(), kv_block_bytes(), cudaMemcpyDeviceToHost, stream));
}

void Inkling2Worker::copy_kv_block_h2d(int block_id, const void* src_host) {
    if (!global_kv_pool || block_id < 0 || block_id >= num_gpu_blocks || !src_host) throw std::out_of_range("invalid KV block copy");
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(global_kv_pool) + size_t(block_id) * kv_block_bytes(), src_host, kv_block_bytes(), cudaMemcpyHostToDevice, stream));
}

void Inkling2Worker::copy_kv_block_d2d(int dst_block_id, int src_block_id) {
    copy_kv_block_partial_d2d(dst_block_id, src_block_id, kKvBlockSize);
}

void Inkling2Worker::copy_kv_block_partial_d2d(int dst_block_id, int src_block_id, int num_tokens) {
    if (!global_kv_pool || dst_block_id < 0 || dst_block_id >= num_gpu_blocks || src_block_id < 0 || src_block_id >= num_gpu_blocks || num_tokens < 0 || num_tokens > kKvBlockSize)
        throw std::out_of_range("invalid partial KV block copy");
    if (!num_tokens || dst_block_id == src_block_id) return;
    CUDA_CHECK(cudaSetDevice(device));
    const size_t plane_bytes = kv_block_bytes() / global_kv_planes();
    char* dst = reinterpret_cast<char*>(global_kv_pool) + size_t(dst_block_id) * kv_block_bytes();
    const char* src = reinterpret_cast<const char*>(global_kv_pool) + size_t(src_block_id) * kv_block_bytes();
    if (num_tokens == kKvBlockSize) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, kv_block_bytes(), cudaMemcpyDeviceToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(dst, plane_bytes, src, plane_bytes, plane_bytes * num_tokens / kKvBlockSize, global_kv_planes(), cudaMemcpyDeviceToDevice, stream));
    }
}

void Inkling2Worker::run_controller_blend(
    int layer_idx,
    const int* stream_ids,
    int num_streams,
    const float* dest_f32,
    int dest_S,
    const float* msg_f32,
    const bf16* norm_gammas,
    int gamma_S,
    bf16* out_bf16,
    int T, const float* bank_weights) {
    const int H = cfg.hidden_size;
    const int R = cfg.gate_rank;
    const auto& L = layers[layer_idx];

    if(bank_weights) launch_pair_bank(dest_f32,buf_bank,bank_weights,buf_ctrl_pair,num_streams,dest_S,T,H,cfg.rms_norm_eps,stream);
    else launch_loop_pair_rmsnorm(dest_f32, msg_f32, buf_ctrl_pair, num_streams, dest_S, T, H, cfg.rms_norm_eps, stream);
    if (num_streams == 3 && stream_ids[0] == 0 && stream_ids[1] == 1 && stream_ids[2] == 2) {
        const float alpha = 1.f, beta = 0.f;
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            R, T, 2 * H, &alpha, L.ctrl_down_attn3, CUDA_R_16BF, 2 * H, static_cast<long long>(R) * 2 * H,
            buf_ctrl_pair, CUDA_R_16BF, 2 * H, static_cast<long long>(T) * 2 * H, &beta,
            buf_ctrl_hidden, CUDA_R_16BF, R, static_cast<long long>(T) * R, 3, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            2 * H, T, R, &alpha, L.ctrl_up_attn3, CUDA_R_16BF, R, static_cast<long long>(2) * H * R,
            buf_ctrl_hidden, CUDA_R_16BF, R, static_cast<long long>(T) * R, &beta,
            buf_ctrl_gf, CUDA_R_32F, 2 * H, static_cast<long long>(T) * 2 * H, 3, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else for (int s = 0; s < num_streams; ++s) {
        int sid = stream_ids[s];
        const bf16* pair_s = buf_ctrl_pair + static_cast<size_t>(s) * T * (2 * H);
        bf16* hid_s = buf_ctrl_hidden + static_cast<size_t>(s) * T * R;
        float* gf_s = buf_ctrl_gf + static_cast<size_t>(s) * T * (2 * H);
        cublas.gemm_bf16_nt(T, R, 2 * H, pair_s, 2 * H, L.ctrl_down[sid], 2 * H, hid_s, R);
        cublas.gemm_bf16_nt_f32out(T, 2 * H, R, hid_s, R, L.ctrl_up[sid], R, gf_s, 2 * H);
    }
    if(bank_weights) launch_blend_bank(dest_f32,buf_bank,bank_weights,buf_ctrl_gf,norm_gammas,out_bf16,num_streams,dest_S,gamma_S,T,H,cfg.rms_norm_eps,stream);
    else launch_loop_blend_rmsnorm(dest_f32, msg_f32, buf_ctrl_gf, norm_gammas, out_bf16,
                              num_streams, dest_S, gamma_S, T, H, cfg.rms_norm_eps, stream);
}

void Inkling2Worker::enqueue_forward_target_body(int B, int T, int max_q_len, int num_logits, int kv_bucket, bool capture_aux, bool tree_mode, int32_t* d_token_ids_ptr, int32_t* d_seq_ids_ptr, int32_t* d_positions_ptr, int32_t* d_cu_seqlens_q_ptr, int32_t* d_req_seq_ids_ptr, int32_t* d_start_pos_ptr, int32_t* d_logit_indices_ptr, bool copy_d2h, bool compute_argmax) {
    const int H = cfg.hidden_size;
    const int q_dim = local_q_heads * cfg.head_dim;
    const int r_dim = local_q_heads * cfg.d_rel;
    const int kv_dim = local_kv_heads * cfg.head_dim;
    const int qside_dim = (2 * q_dim + r_dim + local_q_heads + 15) & ~15;
    // 1. Embedding + embed_norm -> stack[0]
    launch_embed_rmsnorm(d_token_ids_ptr, embed_w, embed_norm_w, buf_stack, T, H, cfg.rms_norm_eps, stream);

    // Build exact 48-visit schedule
    struct Visit { int layer; int pass; };
    Visit visits[kMaxVisits];
    int nv = 0;
    for (int i = 0; i < cfg.core_start; ++i) visits[nv++] = {i, 0};
    for (int p = 0; p < cfg.num_passes; ++p) {
        for (int i = cfg.core_start; i < cfg.core_end; ++i) visits[nv++] = {i, p};
    }
    for (int i = cfg.core_end; i < cfg.num_hidden_layers; ++i) visits[nv++] = {i, 0};

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool has_prelude_dests = false;
    bool has_inputs = false;

    const size_t block_stride = static_cast<size_t>(T) * H;
    auto stack_ptr = [&](int idx) -> bf16* { return buf_stack + static_cast<size_t>(idx) * block_stride; };


    auto prof_stamp = [&]() -> double {
        if (!prof.enabled) return 0.0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return now_ms();
    };
    if (prof.enabled && (max_q_len <= 8 || tree_mode)) prof.calls += 1;
    const bool do_prof = (prof.enabled && (max_q_len <= 8 || tree_mode));

    for (int visit = 0; visit < nv; ++visit) {
        const int i = visits[visit].layer;
        const int pass_idx = visits[visit].pass;
        const bool looped = (pass_idx > 0);
        const auto& L = layers[i];

        double pt0 = do_prof ? prof_stamp() : 0.0;

        if (i == cfg.core_start && !looped) {
            prelude_blocks = num_blocks;
            CUDA_CHECK(cudaMemcpyAsync(buf_prelude_partial, stack_ptr(num_blocks),
                                       block_stride * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
        } else if (i == cfg.core_start && looped) {
            // bank = stack[prelude_blocks + 1 : num_blocks + 1] (always 2 blocks for core 6..17!)
            CUDA_CHECK(cudaMemcpyAsync(buf_bank, stack_ptr(prelude_blocks + 1),
                                       2 * block_stride * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
            if(precomp_bank && H==2304) launch_bank_weights(buf_bank,message_queries,buf_bank_norms,buf_bank_weights,T,cfg.core_end-cfg.core_start,stream);
            num_blocks = prelude_blocks;
            CUDA_CHECK(cudaMemcpyAsync(stack_ptr(num_blocks), buf_prelude_partial,
                                       block_stride * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
            if (!has_prelude_dests) {
                launch_attn_res_mix(buf_stack, num_blocks, buf_prelude_partial, nullptr,
                                    attn_queries[i - 1], nullptr,
                                    nullptr, buf_prelude_dests,
                                    0.0f, true, 1, T, H, stream);
                has_prelude_dests = true;
            }
            CUDA_CHECK(cudaMemcpyAsync(buf_inputs_f32, buf_prelude_dests,
                                       block_stride * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            has_inputs = true;
        }


        bf16* partial = stack_ptr(num_blocks);
        const bf16* x_q = nullptr;
        const bf16* x_k = nullptr;
        const bf16* x_v = nullptr;

        if (looped) {
            // 1. Read 4 message streams (attn, k, v, mlp) from bank[0..1]
            const float* mq = message_queries + static_cast<size_t>(i - cfg.core_start) * 4 * H;
            if(!precomp_bank || H!=2304) launch_attn_res_bank_mix4(buf_bank, mq, buf_messages_f32, T, H, stream);
            // 2. Blend streams 0, 1, 2 into attn_inputs (always 3 separate BF16 tensors even for local layers!)
            const int s_attn[3] = {0, 1, 2};
            const int dest_S = L.is_local ? 1 : 3;
            const int gamma_S = L.is_local ? 1 : 3;
            run_controller_blend(i, s_attn, 3, buf_inputs_f32, dest_S, buf_messages_f32,
                                 L.attn_norm, gamma_S, buf_inputs_bf16, T,
                                 precomp_bank && H==2304 ? buf_bank_weights + size_t(i-cfg.core_start)*4*T*2 : nullptr);
            x_q = buf_inputs_bf16;
            x_k = buf_inputs_bf16 + block_stride;
            x_v = buf_inputs_bf16 + 2 * block_stride;
        } else if (!has_inputs) {
            // Visit 0: layer 0 is local
            launch_rmsnorm(partial, L.attn_norm, buf_inputs_bf16, T, H, cfg.rms_norm_eps, stream);
            x_q = x_k = x_v = buf_inputs_bf16;
        } else {
            x_q = buf_inputs_bf16;
            if (L.is_local) {
                x_k = x_v = buf_inputs_bf16;
            } else {
                x_k = buf_inputs_bf16 + block_stride;
                x_v = buf_inputs_bf16 + 2 * block_stride;
            }
        }
        double pt1 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.loop_ctrl_ms += (pt1 - pt0);

        // --- ATTENTION ---
        // Fused Q/R/gate/sink projection: [T, H] @ [qside_dim, H]^T -> [T, qside_dim]
        const bool fused_qkv = L.is_local && x_q == x_k && x_k == x_v;
        const int projected_dim = qside_dim + (fused_qkv ? 2 * kv_dim : 0);
        cublas.gemm_bf16_nt(T, projected_dim, H, x_q, H,
                            fused_qkv ? L.qkv_side_weight : L.q_side_weight, H, buf_qside, projected_dim);
        launch_q_r_clip_tau(buf_qside, L.q_scale, L.r_scale, d_positions_ptr,
                            buf_q, buf_r, buf_gate, buf_sink,
                            T, local_q_heads, !L.is_local, stream,
                            fused_qkv ? buf_k_raw : nullptr, fused_qkv ? buf_v_raw : nullptr,
                            fused_qkv ? local_kv_heads : 0);
        const bool fused_kv = max_q_len <= 16 || tree_mode;
        if (!L.is_local) {
            int width=kv_dim+local_kv_heads*4;
            cublas.gemm_bf16_nt(T,width,H,x_k,H,L.wk_dyn_weight,H,buf_k_raw,width);
            cublas.gemm_bf16_nt(T,width,H,x_v,H,L.wv_dyn_weight,H,buf_v_raw,width);
        } else if (!fused_qkv) {
            cublas.gemm_bf16_nt(T, kv_dim, H, x_k, H, L.wk_dv, H, buf_k_raw, kv_dim);
            cublas.gemm_bf16_nt(T, kv_dim, H, x_v, H, L.wv_dv, H, buf_v_raw, kv_dim);
        }
        double pt2 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.attn_proj_ms += (pt2 - pt1);

        if (fused_kv) {
            sconv_kv_store_fused_kernel<<<dim3(B,local_kv_heads*2),128,0,stream>>>(buf_k_raw,buf_v_raw,L.k_sconv_w,L.v_sconv_w,k_sconv_hist[visit],v_sconv_hist[visit],d_cu_seqlens_q_ptr,d_req_seq_ids_ptr,d_start_pos_ptr,tree_mode?d_kv_positions:nullptr,tree_mode?d_tree_lag:nullptr,k_cache[visit],v_cache[visit],local_kv_heads,kSconvStride,kv_dim+(L.is_local?0:local_kv_heads*4),!L.is_local,max_q_len<=8||tree_mode,global_kv_pool,d_block_table,max_blocks_per_seq,visit_global_idx[visit],global_kv_planes());
        } else {
            int xs=kv_dim+(L.is_local?0:local_kv_heads*4);
            sconv_kv_prefill<<<dim3(B,local_kv_heads*2,(max_q_len+31)/32),128,0,stream>>>(buf_k_raw,buf_v_raw,L.k_sconv_w,L.v_sconv_w,k_sconv_hist[visit],v_sconv_hist[visit],d_cu_seqlens_q_ptr,d_req_seq_ids_ptr,d_start_pos_ptr,L.is_local?buf_k_conv:nullptr,L.is_local?buf_v_conv:nullptr,local_kv_heads,kSconvStride,xs,!L.is_local,global_kv_pool,d_block_table,max_blocks_per_seq,visit_global_idx[visit],global_kv_planes());
            sconv_kv_prefill_history<<<dim3(B,(kv_dim+255)/256),256,0,stream>>>(buf_k_raw,k_sconv_hist[visit],d_cu_seqlens_q_ptr,d_req_seq_ids_ptr,d_start_pos_ptr,kv_dim,kSconvStride,xs);
            sconv_kv_prefill_history<<<dim3(B,(kv_dim+255)/256),256,0,stream>>>(buf_v_raw,v_sconv_hist[visit],d_cu_seqlens_q_ptr,d_req_seq_ids_ptr,d_start_pos_ptr,kv_dim,kSconvStride,xs);
        }
        double pt3 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.sconv_ms += (pt3 - pt2);

        // Relative-bias GQA attention + sink + sigmoid gate
        AttentionParams ap{};
        ap.global_kv_planes = global_kv_planes();
        ap.kv_k_inv_scale = kTargetKvKInvScale;
        ap.kv_v_inv_scale = kTargetKvVInvScale;
        ap.sm_count = sm_count;
        ap.tree_mask = tree_mode ? d_tree_mask : nullptr;
        ap.tree_depth = tree_mode ? d_tree_depth : nullptr;
        ap.q = buf_q;
        ap.r = buf_r;
        ap.rel_proj = L.rel_proj;
        ap.gate = buf_gate;
        ap.sink = buf_sink;
        ap.k_cache = k_cache[visit];
        ap.v_cache = v_cache[visit];
        ap.out = buf_attn_out_heads;
        ap.cu_seqlens_q = d_cu_seqlens_q_ptr;
        ap.seq_ids = d_req_seq_ids_ptr;
        ap.start_pos = d_start_pos_ptr;
        ap.batch = B;
        ap.total_tokens = T; ap.ws_bytes = attn_ws_bytes;
        ap.max_q_len = max_q_len;
        ap.local_q_heads = local_q_heads;
        ap.local_kv_heads = local_kv_heads;
        ap.kv_stride = kLocalKvStride;
        ap.is_local = L.is_local;
        ap.is_ring = L.is_local;
        ap.global_kv_pool = global_kv_pool; ap.block_table = d_block_table;
        ap.max_blocks_per_seq = max_blocks_per_seq; ap.global_layer_idx = visit_global_idx[visit];
        if (L.is_local && !fused_kv) { ap.k_cur=buf_k_conv; ap.v_cur=buf_v_conv; }
        const int attn_splits = max_q_len > 16 && !tree_mode ?
            (!L.is_local && kv_bucket >= 2 ? (kv_bucket >= 4 ? 32 : (kv_bucket == 3 ? 16 : 8)) : 1) :
            kv_bucket == 0 ? (tree_mode ? (short_splits ? short_splits : (B <= 3 ? 8 : (B >= 7 ? 3 : 4))) : (max_q_len <= 8 ? 8 : 1)) :
            !L.is_local ? global_decode_splits(B, kv_bucket, local_kv_heads, sm_count) : local_decode_splits(B, local_kv_heads, sm_count);
        launch_inkling_attention(ap, attn_splits, buf_attn_ws, stream);
        if (L.is_local && !fused_kv) { commit_local_kv_ring_kernel<<<dim3(B,std::max(16,(std::max(sm_count,64)+std::max(1,B)-1)/std::max(1,B))),256,0,stream>>>(buf_k_conv,buf_v_conv,k_cache[visit],v_cache[visit],d_cu_seqlens_q_ptr,d_req_seq_ids_ptr,d_start_pos_ptr,kv_dim); }
        double pt4 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.attn_core_ms += (pt4 - pt3);

        // Output projection wo_ud: [T, q_dim] @ [H, q_dim]^T -> [T, H]
        cublas.gemm_bf16_nt(T, H, q_dim, buf_attn_out_heads, q_dim, L.wo_ud, q_dim, buf_attn_proj, H);
        double pt5 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.attn_proj_ms += (pt5 - pt4);

        const bool fused_wo = fuse_wo_sconv && tp_size==2 && comm->ar_blocks==32 && tree_mode && H==2304 && T<=128 && max_q_len<=16 && (B==1 || B==2 || B==4 || B==8);
        if (fused_wo) {
            launch_allreduce_wo_sconv_2gpu(*comm,tp_rank,buf_attn_proj,L.attn_sconv_w,attn_sconv_hist[visit],d_cu_seqlens_q_ptr,d_req_seq_ids_ptr,d_start_pos_ptr,d_tree_lag,buf_attn_out,B,kSconvStride,stream);
        } else if (tp_size > 1) {
            launch_allreduce_bf16_2gpu(*comm, tp_rank, buf_attn_proj, buf_attn_proj, T * H, stream);
        }
        double pt6 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.allreduce_ms += (pt6 - pt5);

        // Attention hidden-stream sconv -> buf_attn_out
        if (!fused_wo) run_sconv_static_auto(buf_attn_proj, L.attn_sconv_w, attn_sconv_hist[visit],
                              d_seq_ids_ptr, d_positions_ptr, d_cu_seqlens_q_ptr, d_req_seq_ids_ptr, d_start_pos_ptr,
                              buf_attn_out, B, T, max_q_len, H, kSconvStride, nullptr, nullptr, tree_mode ? d_tree_lag : nullptr, sconv_vec4, stream);
        double pt7 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.sconv_ms += (pt7 - pt6);

        // --- MLP ATTNRES MIX ---
        const bool first = (i % cfg.n_layers_per_attn_res_block == 0);
        const int mlp_num_completed = num_blocks + (first ? 1 : 0);
        const bf16* mlp_partial = first ? nullptr : partial;

        if (looped) {
            launch_attn_res_mix(buf_stack, mlp_num_completed, mlp_partial, buf_attn_out,
                                mlp_queries[i], nullptr,
                                nullptr, buf_mlp_in_f32,
                                0.0f, true, 1, T, H, stream);
            const int s_mlp[1] = {3};
            run_controller_blend(i, s_mlp, 1, buf_mlp_in_f32, 1,
                                 buf_messages_f32 + 3 * block_stride,
                                 L.mlp_norm, 1, buf_mlp_in_bf16, T,
                                 precomp_bank && H==2304 ? buf_bank_weights + (size_t(i-cfg.core_start)*4+3)*T*2 : nullptr);
        } else {
            launch_attn_res_mix(buf_stack, mlp_num_completed, mlp_partial, buf_attn_out,
                                mlp_queries[i], L.mlp_norm,
                                buf_mlp_in_bf16, nullptr,
                                cfg.rms_norm_eps, true, 1, T, H, stream);
        }
        double pt8 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.attn_res_ms += (pt8 - pt7);

        // --- MoE ---
        cublas.gemm_bf16_nt_f32out(T, cfg.n_routed_experts, H, buf_mlp_in_bf16, H, L.gate_w, H,
                                   buf_router_logits, cfg.n_routed_experts);
        launch_router_topk(buf_router_logits, L.gate_bias, buf_topk_ids, buf_topk_weights,
                           T, cfg.route_scale, stream);
        const bool use_det_w2 = det_w2 && local_experts <= 128 && T <= 128;
        launch_moe(buf_mlp_in_bf16, buf_topk_ids, buf_topk_weights, buf_moe_out,
                   T, tp_rank, tp_size, local_experts, L.moe, moe_ws, stream, tp_size > 1 || use_det_w2, use_det_w2, moe_bf16);
        double pt9 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.moe_ms += (pt9 - pt8);

        if (use_det_w2) {
            if (tp_size > 1) launch_allreduce_w2_slots_to_bf16_2gpu(*comm,tp_rank,moe_ws.w2_slots,moe_ws.local_route_mask,buf_moe_out,T*H,stream);
            else launch_reduce_w2_slots_to_bf16(moe_ws.w2_slots,moe_ws.local_route_mask,buf_moe_out,T*H,stream);
        } else if (tp_size > 1) {
            launch_allreduce_f32_zero_to_bf16_2gpu(*comm, tp_rank, moe_ws.accum, buf_moe_out, T * H, stream);
        }
        double pt10 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.allreduce_ms += (pt10 - pt9);

        // --- MLP SCONV + RESIDUAL UPDATE -> stack[num_blocks] ---
        const bf16* residual = first ? nullptr : partial;
        if (first) {
            num_blocks += 1;
        }
        bf16* new_partial = stack_ptr(num_blocks);
        run_sconv_static_auto(buf_moe_out, L.mlp_sconv_w, mlp_sconv_hist[visit],
                              d_seq_ids_ptr, d_positions_ptr, d_cu_seqlens_q_ptr, d_req_seq_ids_ptr, d_start_pos_ptr,
                              new_partial, B, T, max_q_len, H, kSconvStride, buf_attn_out, residual, tree_mode ? d_tree_lag : nullptr, sconv_vec4, stream);
        double pt11 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.sconv_ms += (pt11 - pt10);

        // --- NEXT VISIT ATTNRES MIX ---
        if (visit + 1 == nv) {
            // Final output query + final RMSNorm -> buf_inputs_bf16[0]
            launch_attn_res_mix(buf_stack, num_blocks, new_partial, nullptr,
                                output_query, final_norm_w,
                                buf_inputs_bf16, nullptr,
                                cfg.rms_norm_eps, true, 1, T, H, stream);
            has_inputs = true;
        } else {
            const int next_i = visits[visit + 1].layer;
            const int next_pass = visits[visit + 1].pass;
            const bool next_is_restart = (next_i == cfg.core_start && next_pass > 0);
            if (!next_is_restart) {
                const auto& NL = layers[next_i];
                const int nq = NL.is_local ? 1 : 3;
                const float* nq_ptr = attn_queries[next_i - 1];
                if (next_pass > 0) {
                    launch_attn_res_mix(buf_stack, num_blocks, new_partial, nullptr,
                                        nq_ptr, nullptr,
                                        nullptr, buf_inputs_f32,
                                        0.0f, true, nq, T, H, stream);
                } else {
                    launch_attn_res_mix(buf_stack, num_blocks, new_partial, nullptr,
                                        nq_ptr, NL.attn_norm,
                                        buf_inputs_bf16, nullptr,
                                        cfg.rms_norm_eps, true, nq, T, H, stream);
                }
                has_inputs = true;
            }
        }
        double pt12 = do_prof ? prof_stamp() : 0.0;
        if (do_prof) prof.attn_res_ms += (pt12 - pt11);
    }

    // Final hidden states live in buf_inputs_bf16[0..T-1, H]

    // LM head + softcap + argmax on requested logit_indices
    if (num_logits > 0) {
        double ptl0 = do_prof ? prof_stamp() : 0.0;
        const bf16* lm_input = buf_final_hidden;
        if (tree_mode && num_logits == T && !copy_d2h) lm_input = buf_inputs_bf16;
        else gather_rows_bf16_kernel<<<num_logits, 256, 0, stream>>>(buf_inputs_bf16, d_logit_indices_ptr, buf_final_hidden, num_logits, H);
        cublas.gemm_bf16_nt(num_logits, weights.local_vocab, H, lm_input, H, lm_head_w, H, buf_logits, weights.local_vocab);
        if (compute_argmax) {
        launch_logit_softcap_argmax(buf_logits, buf_max_val, buf_max_id, nullptr,
                                    num_logits, weights.local_vocab, weights.vocab_offset,
                                    cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream);
        int32_t* result_dev = buf_max_id;
        if (tp_size > 1) {
            launch_argmax_reduce_2gpu(*comm, tp_rank, buf_max_val, buf_max_id, buf_global_id, num_logits, stream);
            result_dev = buf_global_id;
        }
        if (copy_d2h) CUDA_CHECK(cudaMemcpyAsync(h_out_ids, result_dev, num_logits * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
        if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); prof.lm_head_ms += (now_ms() - ptl0); }
    }
}

void Inkling2Worker::forward_target(
    const std::vector<int32_t>& token_ids,
    const std::vector<int32_t>& seq_ids,
    const std::vector<int32_t>& positions,
    const std::vector<int32_t>& cu_seqlens_q,
    const std::vector<int32_t>& req_seq_ids,
    const std::vector<int32_t>& start_pos,
    int max_q_len,
    const std::vector<int32_t>& logit_indices,
    std::vector<int32_t>& out_ids_host,
    bool capture_aux, bool tree_mode, bool sync) {

    CUDA_CHECK(cudaSetDevice(device));
    if (tree_mode) max_q_len = max_q_len <= 8 ? 8 : 16;
    const int T = static_cast<int>(token_ids.size());
    const int B = static_cast<int>(req_seq_ids.size());
    const int num_logits = static_cast<int>(logit_indices.size());

    if (T > max_tokens) {
        throw std::runtime_error("forward_target: T=" + std::to_string(T) + " > max_tokens=" + std::to_string(max_tokens));
    }
    if (B > max_batch || num_logits > max_batch * kMaxTreeSize ||
        seq_ids.size() != token_ids.size() || positions.size() != token_ids.size() ||
        cu_seqlens_q.size() != req_seq_ids.size() + 1 || start_pos.size() != req_seq_ids.size())
        throw std::invalid_argument("forward_target: invalid metadata sizes");

    const bool fast_meta = T <= max_batch * kMaxTreeSize && B <= max_batch;
    const int stride = max_batch * kMaxTreeSize;
    const int batch_aligned = (max_batch + 3) & ~3;
    const int cu_aligned = (max_batch + 4) & ~3;
    const int fast_count = 4 * stride + cu_aligned + 2 * batch_aligned;
    int offsets[] = {0, stride, 2 * stride, 3 * stride, 3 * stride + cu_aligned, 3 * stride + cu_aligned + batch_aligned, 3 * stride + cu_aligned + 2 * batch_aligned};
    int32_t* d_token_ids_ptr = fast_meta ? d_fast_meta + offsets[0] : d_token_ids;
    int32_t* d_seq_ids_ptr = fast_meta ? d_fast_meta + offsets[1] : d_seq_ids;
    int32_t* d_positions_ptr = fast_meta ? d_fast_meta + offsets[2] : d_positions;
    int32_t* d_cu_seqlens_q_ptr = fast_meta ? d_fast_meta + offsets[3] : d_cu_seqlens_q;
    int32_t* d_req_seq_ids_ptr = fast_meta ? d_fast_meta + offsets[4] : d_req_seq_ids;
    int32_t* d_start_pos_ptr = fast_meta ? d_fast_meta + offsets[5] : d_start_pos;
    int32_t* d_logit_indices_ptr = fast_meta ? d_fast_meta + offsets[6] : d_logit_indices;
    if (fast_meta) {
        std::copy(token_ids.begin(), token_ids.end(), h_fast_meta + offsets[0]);
        std::copy(seq_ids.begin(), seq_ids.end(), h_fast_meta + offsets[1]);
        std::copy(positions.begin(), positions.end(), h_fast_meta + offsets[2]);
        std::copy(cu_seqlens_q.begin(), cu_seqlens_q.end(), h_fast_meta + offsets[3]);
        std::copy(req_seq_ids.begin(), req_seq_ids.end(), h_fast_meta + offsets[4]);
        std::copy(start_pos.begin(), start_pos.end(), h_fast_meta + offsets[5]);
        std::copy(logit_indices.begin(), logit_indices.end(), h_fast_meta + offsets[6]);
        CUDA_CHECK(cudaMemcpyAsync(d_fast_meta, h_fast_meta, fast_count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t* staging = h_meta;
        std::copy(token_ids.begin(), token_ids.end(), staging);
        if (!token_ids.empty()) CUDA_CHECK(cudaMemcpyAsync(d_token_ids_ptr, staging, token_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        staging += token_ids.size();
        std::copy(seq_ids.begin(), seq_ids.end(), staging);
        if (!seq_ids.empty()) CUDA_CHECK(cudaMemcpyAsync(d_seq_ids_ptr, staging, seq_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        staging += seq_ids.size();
        std::copy(positions.begin(), positions.end(), staging);
        if (!positions.empty()) CUDA_CHECK(cudaMemcpyAsync(d_positions_ptr, staging, positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        staging += positions.size();
        std::copy(cu_seqlens_q.begin(), cu_seqlens_q.end(), staging);
        if (!cu_seqlens_q.empty()) CUDA_CHECK(cudaMemcpyAsync(d_cu_seqlens_q_ptr, staging, cu_seqlens_q.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        staging += cu_seqlens_q.size();
        std::copy(req_seq_ids.begin(), req_seq_ids.end(), staging);
        if (!req_seq_ids.empty()) CUDA_CHECK(cudaMemcpyAsync(d_req_seq_ids_ptr, staging, req_seq_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        staging += req_seq_ids.size();
        std::copy(start_pos.begin(), start_pos.end(), staging);
        if (!start_pos.empty()) CUDA_CHECK(cudaMemcpyAsync(d_start_pos_ptr, staging, start_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        staging += start_pos.size();
        std::copy(logit_indices.begin(), logit_indices.end(), staging);
        if (!logit_indices.empty()) CUDA_CHECK(cudaMemcpyAsync(d_logit_indices_ptr, staging, logit_indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        staging += logit_indices.size();
    }
    if (tree_mode) {
        if (!fast_meta) CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int b=0;b<B;++b) for (int q=0;q<cu_seqlens_q[b+1]-cu_seqlens_q[b];++q) h_meta[cu_seqlens_q[b]+q] = start_pos[b]+q;
        CUDA_CHECK(cudaMemcpyAsync(d_kv_positions, h_meta, T*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    int max_visible_kv = 0;
    for (int b = 0; b < B; ++b) max_visible_kv = std::max(max_visible_kv, start_pos[b] + cu_seqlens_q[b+1] - cu_seqlens_q[b]);
    const int kv_bucket = attention_kv_bucket(max_visible_kv);
    auto enqueue = [&]() { enqueue_forward_target_body(B, T, max_q_len, num_logits, kv_bucket, capture_aux, tree_mode, d_token_ids_ptr, d_seq_ids_ptr, d_positions_ptr, d_cu_seqlens_q_ptr, d_req_seq_ids_ptr, d_start_pos_ptr, d_logit_indices_ptr, true); };
    const bool graph_ok = !prof.enabled && (max_q_len <= 8 || (tree_mode && max_q_len <= 16)) && fast_meta && num_logits > 0;
    if (graph_ok) {
        TargetGraphKey key{B, T, max_q_len, num_logits, kv_bucket, capture_aux, tree_mode};
        auto it = std::find_if(target_graphs.begin(), target_graphs.end(), [&](const TargetGraphEntry& e) { return key.B == e.key.B && key.T == e.key.T && key.max_q_len == e.key.max_q_len && key.num_logits == e.key.num_logits && key.kv_bucket == e.key.kv_bucket && key.capture_aux == e.key.capture_aux && key.tree_mode == e.key.tree_mode; });
        if (it == target_graphs.end()) {
            target_graphs.push_back({key});
            it = target_graphs.end() - 1;
        }
        if (it->hits == 0) { enqueue(); it->hits = 1; }
        else {
            if (it->hits == 1) {
                cudaGraph_t graph = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                enqueue();
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&it->exec, graph, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
                it->hits = 2;
            }
            CUDA_CHECK(cudaGraphLaunch(it->exec, stream));
        }
    } else enqueue();
    if (sync || num_logits > 0) CUDA_CHECK(cudaStreamSynchronize(stream));
    if (num_logits > 0) out_ids_host.assign(h_out_ids, h_out_ids + num_logits);

}

namespace {

class DualThreadRunner {
    std::atomic<uint64_t> job_gen{0}, done_gen{0};
    std::atomic<bool> stop{false};
    std::function<void()> job;
    std::exception_ptr error;
    std::thread thread;
    static void pause() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
public:
    explicit DualThreadRunner(int device) : thread([this, device] {
        std::exception_ptr init_error;
        try { CUDA_CHECK(cudaSetDevice(device)); } catch (...) { init_error = std::current_exception(); }
        uint64_t seen = 0;
        while (!stop.load(std::memory_order_acquire)) {
            auto gen = job_gen.load(std::memory_order_acquire);
            if (gen == seen) { pause(); continue; }
            try { if (init_error) std::rethrow_exception(init_error); job(); }
            catch (...) { error = std::current_exception(); }
            seen = gen;
            done_gen.store(gen, std::memory_order_release);
        }
    }) {}
    ~DualThreadRunner() { stop.store(true, std::memory_order_release); thread.join(); }
    template<class F, class G> void run(F&& background, G&& foreground) {
        job = std::forward<F>(background);
        error = nullptr;
        const auto gen = job_gen.load(std::memory_order_relaxed) + 1;
        job_gen.store(gen, std::memory_order_release);
        std::exception_ptr main_error;
        try { foreground(); } catch (...) { main_error = std::current_exception(); }
        while (done_gen.load(std::memory_order_acquire) != gen) pause();
        if (main_error) std::rethrow_exception(main_error);
        if (error) std::rethrow_exception(error);
    }
};

__global__ void compact_tree_caches_kernel(bf16** caches, const int32_t* path, const int32_t* lens, const int32_t* sids, const int32_t* pos0, int max_seq, int kv_dim, int H) {
    int visit=blockIdx.x, i=blockIdx.y, seq=sids[i], pos=pos0[i];
    for(int j=0;j<lens[i];++j) {
        int pj=path[i*8+j];
        if(pj!=j && caches[visit*6]) for(int which=0;which<2;++which) {
            size_t dst_off=(size_t(seq)*max_seq+(pos+j)%max_seq)*kv_dim;
            size_t src_off=(size_t(seq)*max_seq+(pos+pj)%max_seq)*kv_dim;
            {
                auto* cache=reinterpret_cast<uint8_t*>(caches[visit*6+which]);
                auto* dst=reinterpret_cast<int2*>(cache+dst_off);
                auto* src=reinterpret_cast<const int2*>(cache+src_off);
                for(int x=threadIdx.x;x<kv_dim/8;x+=blockDim.x) dst[x]=src[x];
            }
        }
        for(int which=2;which<6;++which) {
            int C=which<4?kv_dim:H;
            int4* dst=reinterpret_cast<int4*>(caches[visit*6+which]+(size_t(seq)*Inkling2Worker::kSconvStride+(pos+j)%Inkling2Worker::kSconvRing)*C);
            const int4* src=reinterpret_cast<const int4*>(caches[visit*6+which]+(size_t(seq)*Inkling2Worker::kSconvStride+Inkling2Worker::kSconvRing+pj)*C);
            for(int x=threadIdx.x;x<C/8;x+=blockDim.x) dst[x]=src[x];
        }
        __syncthreads();
    }
}

__global__ void compact_paged_kv(uint8_t* pool,const int32_t* table,int blocks,const int32_t* path,const int32_t* lens,const int32_t* sids,const int32_t* pos0,int dim,int num_global_layers) {
    int layer=blockIdx.x, i=blockIdx.y, seq=sids[i], pos=pos0[i];
    for(int j=0;j<lens[i];++j) {
        int pj=path[i*8+j];
        if(pj!=j) for(int v=0;v<2;++v) {
            int dp=pos+j,sp=pos+pj;
            int db=table[size_t(seq)*blocks+dp/32],sb=table[size_t(seq)*blocks+sp/32];
            uint8_t* dst=pool+((size_t(db)*(num_global_layers*2)+layer*2+v)*32+dp%32)*dim;
            const uint8_t* src=pool+((size_t(sb)*(num_global_layers*2)+layer*2+v)*32+sp%32)*dim;
            for(int x=threadIdx.x;x<dim/8;x+=blockDim.x) reinterpret_cast<int2*>(dst)[x]=reinterpret_cast<const int2*>(src)[x];
        }
        __syncthreads();
    }
}

// Shared generation loop driving either 1 worker (TP=1) or 2 workers in lockstep (TP=2).
// Copy one head shard from the TP=1 slot to a TP=2 sequence slot. The
// destination may be peer memory; the source stream owns all writes.
__global__ void dp_copy_kv(const uint8_t* src, uint8_t* dst, const uint8_t* sp, uint8_t* dp, const int32_t* st, const int32_t* dt, int sb, int db, int layer, int value, int start, int count, int sw, int dw, int shard, int dst_seq, int global_kv_planes) {
    size_t n=size_t(count)*(dw/8);
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x) {
        int pos=start+int(i/(dw/8)), c=int(i%(dw/8))*8;
        using Elem = uint8_t;
        const Elem* a; Elem* b;
        if(layer>=0) {
            int sblk=st[pos/32],dblk=dt[size_t(dst_seq)*db+pos/32];
            a=reinterpret_cast<const Elem*>(sp)+((size_t(sblk)*global_kv_planes+layer*2+value)*32+pos%32)*sw+shard*dw+c;
            b=reinterpret_cast<Elem*>(dp)+((size_t(dblk)*global_kv_planes+layer*2+value)*32+pos%32)*dw+c;
        } else {
            a=reinterpret_cast<const Elem*>(src)+size_t(pos%Inkling2Worker::kLocalKvStride)*sw+shard*dw+c;
            b=reinterpret_cast<Elem*>(dst)+(size_t(dst_seq)*Inkling2Worker::kLocalKvStride+pos%Inkling2Worker::kLocalKvStride)*dw+c;
        }
        *reinterpret_cast<int2*>(b)=*reinterpret_cast<const int2*>(a);
    }
    (void)sb;
}
__global__ void dp_copy_heads(const bf16* src, bf16* dst, int start, int count,
                              int src_width, int dst_width, int head_offset,
                              int dst_seq, int stride) {
    size_t n = size_t(count) * (dst_width / 8);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x) {
        int p = start + int(i / (dst_width / 8));
        int c = int(i % (dst_width / 8)) * 8;
        *reinterpret_cast<int4*>(dst + (size_t(dst_seq) * stride + p) * dst_width + c) = *reinterpret_cast<const int4*>(src + size_t(p) * src_width + head_offset + c);
    }
}

__global__ void prep_target_meta_kernel(int32_t* m, int32_t* kv, int stride, int ca, int ba, int A, int K, const int32_t* active, const int32_t* tokens, const int32_t* depth, const int32_t* pos) {
    int t=threadIdx.x;
    for (int j=t;j<A*K;j+=blockDim.x) { int sid=active[j/K]; m[j]=tokens[j]; m[stride+j]=sid; m[2*stride+j]=pos[sid]+depth[j]; kv[j]=pos[sid]+j%K; m[3*stride+ca+2*ba+j]=j; }
    for (int b=t;b<A;b+=blockDim.x) { int sid=active[b]; m[3*stride+b]=b*K; m[3*stride+ca+b]=sid; m[3*stride+ca+ba+b]=pos[sid]; }
    if (t==0) m[3*stride+A]=A*K;
}
__global__ void dfly2_gather_previous(int A, const int32_t* slots, const bf16* previous, bf16* packed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<A*2304) packed[i]=previous[size_t(slots[i/2304])*2304+i%2304];
}
__global__ void prep_dfly2_state_kernel(int A,const int32_t* active,const int32_t* cur_tok,const int32_t* cur_pos,
                                        int32_t* anchors,int32_t* slots,int32_t* lengths) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<A) {int sid=active[i];anchors[i]=cur_tok[sid];slots[i]=sid;lengths[i]=cur_pos[sid];}
}
__global__ void dfly2_commit_hidden(int A,int K,const int32_t* slots,const int32_t* lengths,
                                    const bf16* hidden,bf16* previous,const int32_t* path) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<A*2304) {
        int b=i/2304;
        int term=path ? path[b*8+lengths[b]-1] : lengths[b]-1;
        previous[size_t(slots[b])*2304+i%2304]=hidden[(size_t(b)*K+term)*2304+i%2304];
    }
}
__global__ void dfly2_commit_hidden_node(int A,int K,const int32_t* slots,const int32_t* nodes,
                                         const bf16* hidden,bf16* previous) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<A*2304) { int b=i/2304; previous[size_t(slots[b])*2304+i%2304]=hidden[(size_t(b)*K+nodes[b])*2304+i%2304]; }
}
__global__ void verify_and_update_kernel(int A,int K,int out_stride,const int32_t* limit_ptr,const int32_t* active,const int32_t* pred,const int32_t* tokens,const int32_t* parent,int32_t* path,int32_t* lens,int32_t* sids,int32_t* pos0s,int32_t* seq,int32_t* positions,int32_t* idx,int32_t* curtok,int32_t* curpos,int32_t* aux,int32_t* outlen,int32_t* out,int64_t* totals) {
    int i=threadIdx.x, count=0;
    if (i<A) {
        int sid=active[i], limit=*limit_ptr;
        int base=i*K,node=0,len=outlen[sid],pos0=curpos[sid]; count=1; path[i*8]=0;
        while(count<8) { int target=pred[base+node],next=-1; for(int q=node+1;q<K;++q) if(parent[base+q]==node && tokens[base+q]==target) { next=q; break; } if(next<0) break; node=next; path[i*8+count++]=node; if(len<limit) out[size_t(sid)*out_stride+len++]=tokens[base+node]; }
        int bonus=pred[base+node]; if(len<limit) out[size_t(sid)*out_stride+len++]=bonus;
        lens[i]=count; sids[i]=sid; pos0s[i]=pos0;
        for(int j=0;j<K;++j) { int t=base+j; seq[t]=j<count?sid:-1; positions[t]=j<count?pos0+j:0; idx[t]=j<count?base+path[i*8+j]:0; }
        outlen[sid]=len; aux[sid]=base+node; curpos[sid]=pos0+count; curtok[sid]=bonus;
    }
    for(int d=16;d>0;d/=2) count+=__shfl_down_sync(0xffffffff,count,d);
    if(i==0) { totals[0]+=A; totals[1]+=count; }
}

GenMetrics run_coordinated_generation(
    const std::vector<Inkling2Worker*>& workers,
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    int tree_size, int tail_tree_size, float tree_tau,
    Inkling2Worker* dp0 = nullptr, Inkling2Worker* dp1 = nullptr) {

    const int B = static_cast<int>(prompts.size());
    const int n_workers = static_cast<int>(workers.size());

    std::unique_ptr<DualThreadRunner> runner;
    if (n_workers == 2) runner = std::make_unique<DualThreadRunner>(workers[1]->device);

    auto run_all = [&](auto fn) {
        if (n_workers == 1) {
            fn(0, workers[0]);
        } else {
            runner->run([&]() { fn(1, workers[1]); }, [&]() { fn(0, workers[0]); });
        }
    };

    run_all([&](int, Inkling2Worker* w) { w->reset_caches(); });

    GenMetrics gm;
    gm.outputs.resize(B);

    // 1. Prefill (chunked if total prompt tokens exceed max_tokens)
    std::vector<int32_t> prompt_lens(B);
    int total_prompt = 0;
    for (int b = 0; b < B; ++b) {
        prompt_lens[b] = static_cast<int32_t>(prompts[b].token_ids.size());
        total_prompt += prompt_lens[b];
    }
    gm.total_prompt_tokens = total_prompt;

    const double t_start = now_ms();

    // Prefill each sequence (or batch all sequences together if sum <= max_tokens)
    std::vector<int32_t> cur_tok(B);
    std::vector<int32_t> cur_pos(B);
    std::vector<int32_t> last_aux_idx(B, 0);

    const int max_tok_cap = workers[0]->max_tokens;
    if (dp0 && dp1 && n_workers == 2 && B >= 2 && total_prompt > max_tok_cap) {
        Inkling2Worker* dp[2] = {dp0, dp1};
        const bool dp_timing = std::getenv("I2M_DP_PREFILL_TIMING") != nullptr;
        double dp_compute_ms[2] = {}, dp_copy_ms[2] = {};
        run_all([&](int r, Inkling2Worker*) {
            auto* src = dp[r];
            CUDA_CHECK(cudaSetDevice(src->device));
            const int begin = r == 0 ? 0 : B / 2;
            const int end = r == 0 ? B / 2 : B;
            for (int b = begin; b < end; ++b) {
                src->reset_caches();
                double compute_start = dp_timing ? now_ms() : 0.0;
                const int L = prompt_lens[b];
                if (L <= 0 || L > src->max_tokens || L > src->max_seq_len)
                    throw std::runtime_error("DP prefill prompt exceeds worker capacity");
                std::vector<int32_t> sids(L, 0), poss(L), out;
                std::iota(poss.begin(), poss.end(), 0);
                src->forward_target(prompts[b].token_ids, sids, poss, {0, L}, {0}, {0}, L, {L-1}, out, false);
                double copy_start = 0.0;
                if (dp_timing) {
                    CUDA_CHECK(cudaStreamSynchronize(src->stream));
                    copy_start = now_ms();
                    dp_compute_ms[r] += copy_start - compute_start;
                }
                cur_tok[b] = out[0]; cur_pos[b] = L; last_aux_idx[b] = b;
                int visit = 0;
                auto copy_visit = [&](int layer) {
                    int start = src->layers[layer].is_local ? std::max(0, L - 1024) : 0;
                    for (int d = 0; d < 2; ++d) {
                        auto* dst = workers[d];
                        int width = dst->local_kv_heads * dst->cfg.head_dim;
                        for (int kv = 0; kv < 2; ++kv) {
                            const uint8_t* in = kv ? src->v_cache[visit] : src->k_cache[visit];
                            uint8_t* outp = kv ? dst->v_cache[visit] : dst->k_cache[visit];
                            dp_copy_kv<<<128,256,0,src->stream>>>(in,outp,src->global_kv_pool,dst->global_kv_pool,src->d_block_table,dst->d_block_table,src->max_blocks_per_seq,dst->max_blocks_per_seq,src->visit_global_idx[visit],kv,start,L-start,2*width,width,d,b,src->global_kv_planes());
                        }
                        for (int h = 0; h < 4; ++h) {
                            const bf16* in = h == 0 ? src->k_sconv_hist[visit] : h == 1 ? src->v_sconv_hist[visit] : h == 2 ? src->attn_sconv_hist[visit] : src->mlp_sconv_hist[visit];
                            bf16* outp = h == 0 ? dst->k_sconv_hist[visit] : h == 1 ? dst->v_sconv_hist[visit] : h == 2 ? dst->attn_sconv_hist[visit] : dst->mlp_sconv_hist[visit];
                            int dw = h < 2 ? width : src->cfg.hidden_size;
                            int sw = h < 2 ? 2*width : dw;
                            for (int p = std::max(0, L-4); p < L; ++p)
                                dp_copy_heads<<<1,256,0,src->stream>>>(in, outp, p % Inkling2Worker::kSconvRing, 1, sw, dw, h < 2 ? d*width : 0, b, Inkling2Worker::kSconvStride);
                        }
                    }
                    ++visit;
                };
                for (int i = 0; i < src->cfg.core_start; ++i) copy_visit(i);
                for (int p = 0; p < src->cfg.num_passes; ++p)
                    for (int i = src->cfg.core_start; i < src->cfg.core_end; ++i) copy_visit(i);
                for (int i = src->cfg.core_end; i < src->cfg.num_hidden_layers; ++i) copy_visit(i);
                if (workers[0]->spec_mode == SpecMode::DFly2) for (int d = 0; d < 2; ++d) {
                    auto* dst = workers[d];
                    CUDA_CHECK(cudaMemcpyAsync(dst->buf_prev_hidden_normed + size_t(b) * src->cfg.hidden_size, src->buf_inputs_bf16 + size_t(L - 1) * src->cfg.hidden_size, size_t(src->cfg.hidden_size) * sizeof(bf16), cudaMemcpyDefault, src->stream));
                }

                CUDA_CHECK(cudaGetLastError());
                // The next prompt reuses slot zero, so all local and peer writes
                // must finish before that slot can be overwritten.
                CUDA_CHECK(cudaStreamSynchronize(src->stream));
                if (dp_timing) dp_copy_ms[r] += now_ms() - copy_start;
            }
        });
        if (dp_timing) std::fprintf(stderr, "DP prefill per-rank compute_ms=%.3f,%.3f copy_ms=%.3f,%.3f\n",
                                    dp_compute_ms[0], dp_compute_ms[1], dp_copy_ms[0], dp_copy_ms[1]);
    } else if (total_prompt <= max_tok_cap) {
        std::vector<int32_t> tids, sids, poss, cu_q(B + 1), req_sids(B), spos(B, 0), logit_idx(B);
        tids.reserve(total_prompt);
        sids.reserve(total_prompt);
        poss.reserve(total_prompt);
        int max_ql = 0;
        for (int b = 0; b < B; ++b) {
            cu_q[b] = static_cast<int32_t>(tids.size());
            req_sids[b] = b;
            int L = prompt_lens[b];
            max_ql = std::max(max_ql, L);
            for (int p = 0; p < L; ++p) {
                tids.push_back(prompts[b].token_ids[p]);
                sids.push_back(b);
                poss.push_back(p);
            }
            logit_idx[b] = static_cast<int32_t>(tids.size()) - 1;
            last_aux_idx[b] = logit_idx[b];
            cur_pos[b] = L;
        }
        cu_q[B] = static_cast<int32_t>(tids.size());

        std::vector<std::vector<int32_t>> out_ids(n_workers);
        run_all([&](int r, Inkling2Worker* w) {
            w->forward_target(tids, sids, poss, cu_q, req_sids, spos, max_ql, logit_idx, out_ids[r], false);

            if (w->spec_mode == SpecMode::DFly2) for (int b = 0; b < B; ++b)
                CUDA_CHECK(cudaMemcpyAsync(w->buf_prev_hidden_normed + size_t(b) * w->cfg.hidden_size,
                    w->buf_inputs_bf16 + size_t(logit_idx[b]) * w->cfg.hidden_size,
                    size_t(w->cfg.hidden_size) * sizeof(bf16), cudaMemcpyDeviceToDevice, w->stream));

        });
        cur_tok = out_ids[0];
    } else {
        // Prefill one sequence at a time (e.g. 8 x 4096 = 32k tokens) so scratch buffers stay compact!
        std::vector<std::vector<bf16>> saved_last_aux; // not needed if we keep last_aux on device!
        for (int b = 0; b < B; ++b) {
            int L = prompt_lens[b];
            std::vector<int32_t> tids = prompts[b].token_ids;
            std::vector<int32_t> sids(L, b);
            std::vector<int32_t> poss(L);
            std::iota(poss.begin(), poss.end(), 0);
            std::vector<int32_t> cu_q = {0, L};
            std::vector<int32_t> req_sids = {b};
            std::vector<int32_t> spos = {0};
            std::vector<int32_t> logit_idx = {L - 1};
            std::vector<std::vector<int32_t>> out_ids(n_workers);
            run_all([&](int r, Inkling2Worker* w) {
                w->forward_target(tids, sids, poss, cu_q, req_sids, spos, L, logit_idx, out_ids[r], false);

                if (w->spec_mode == SpecMode::DFly2)
                    CUDA_CHECK(cudaMemcpyAsync(w->buf_prev_hidden_normed + size_t(b) * w->cfg.hidden_size,
                        w->buf_inputs_bf16 + size_t(L - 1) * w->cfg.hidden_size,
                        size_t(w->cfg.hidden_size) * sizeof(bf16), cudaMemcpyDeviceToDevice, w->stream));

            });
            cur_tok[b] = out_ids[0][0];
            cur_pos[b] = L;
        }

    }

    for (int b = 0; b < B; ++b) {
        gm.outputs[b].push_back(cur_tok[b]);
    }
    const double t_after_prefill = now_ms();
    gm.prefill_ms = t_after_prefill - t_start;

    // 2. Decode loop (exact max_new_tokens per sequence, ignore_eos = true)
    std::vector<int32_t> req_sids(B);
    std::iota(req_sids.begin(), req_sids.end(), 0);
    int64_t total_accepted_steps = 0;
    int64_t total_accepted_tokens = 0;

    if (workers[0]->spec_mode == SpecMode::DFly2 && (tree_size != 1 || dfly2_env_tree_size() > 0)) {
        const auto resolve_dfly2_k = [&](int A, int room) {
            const int env_k = dfly2_env_tree_size();
            const int gamma_cap = workers[0]->dfly2_gamma < 7 ? workers[0]->dfly2_gamma + 1 : 16;
            const int target_k = std::min(gamma_cap, env_k > 0 ? env_k :
                (A <= 2 ? (tail_tree_size > 0 ? tail_tree_size : (tree_size > 0 ? tree_size : 16))
                        : (tree_size > 0 ? tree_size : 7)));
            return std::max(2, std::min({target_k, 16, room, workers[0]->max_tokens / A}));
        };
        const auto resolve_dfly2_tau = [&](int A) {
            return tree_tau > 0.0f ? tree_tau : (A == 1 ? 1.5f : 1.25f);
        };
        std::vector<int32_t> active(B);
        std::iota(active.begin(), active.end(), 0);
        const char* dfly2_gpu_env=std::getenv("I2M_DFLY2_GPU_LOOP");
        const bool dfly2_beam_gpu=workers[0]->spec_mode==SpecMode::DFly2 &&
            workers[0]->gpu_loop && (!dfly2_gpu_env || std::strcmp(dfly2_gpu_env,"0")!=0) && !workers[0]->prof.enabled &&
            B>=1 && B<=workers[0]->max_batch && B<=32 && max_new_tokens<=workers[0]->max_seq_len && max_new_tokens>1;
        if(dfly2_beam_gpu) {
            std::vector<int32_t> lengths(B,1),positions=cur_pos,initial(size_t(B)*max_new_tokens,0);
            for(int b=0;b<B;++b) initial[size_t(b)*max_new_tokens]=cur_tok[b];
            run_all([&](int,Inkling2Worker* w) {
                CUDA_CHECK(cudaSetDevice(w->device));
                CUDA_CHECK(cudaMemcpyAsync(w->d_state_cur_tok,cur_tok.data(),B*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_state_cur_pos,cur_pos.data(),B*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_state_last_aux,last_aux_idx.data(),B*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_state_out_len,lengths.data(),B*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(w->d_state_out_tokens,w->max_seq_len*sizeof(int32_t),initial.data(),max_new_tokens*sizeof(int32_t),sizeof(int32_t),B,cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_state_max_tokens,&max_new_tokens,sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_state_active_sids,active.data(),B*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemsetAsync(w->d_state_accept_total,0,2*sizeof(int64_t),w->stream));
                CUDA_CHECK(cudaStreamSynchronize(w->stream));
            });
            bool active_dirty=false;
            while(!active.empty()) {
                const int A=static_cast<int>(active.size());
                int min_rem=max_new_tokens,max_pos=0;
                for(int sid:active) {min_rem=std::min(min_rem,max_new_tokens-lengths[sid]);max_pos=std::max(max_pos,positions[sid]);}
                const int room=workers[0]->max_seq_len-max_pos;
                if(room<2 || workers[0]->max_tokens/A<2) break;
                const int K=resolve_dfly2_k(A, room);
                const float step_tau=resolve_dfly2_tau(A);
                const int bucket=attention_kv_bucket(max_pos+K),edge=attention_kv_bucket_end(bucket);
                const int max_step=std::min(8,K);
                int chunk=std::max(1,std::min({workers[0]->gpu_chunk,std::max(1,min_rem/max_step),
                    1+std::max(0,edge-1-K-max_pos)/max_step,1+std::max(0,room-K)/max_step}));
                auto& entries=workers[0]->full_step_graphs;
                auto found=std::find_if(entries.begin(),entries.end(),[&](const Inkling2Worker::FullStepGraphEntry& e) {
                    auto k=e.key;return k.B==A && k.tree_size==K && k.kv_bucket==bucket && k.tau==step_tau;
                });
                if(found==entries.end() || found->hits<2) chunk=1;
                run_all([&](int,Inkling2Worker* w) {
                    CUDA_CHECK(cudaSetDevice(w->device));
                    if(active_dirty) CUDA_CHECK(cudaMemcpyAsync(w->d_state_active_sids,active.data(),A*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                    Inkling2Worker::FullStepGraphKey key{A,K,bucket,step_tau};
                    auto it=std::find_if(w->full_step_graphs.begin(),w->full_step_graphs.end(),[&](const Inkling2Worker::FullStepGraphEntry& e) {
                        auto k=e.key;return k.B==key.B && k.tree_size==key.tree_size && k.kv_bucket==key.kv_bucket && k.tau==key.tau;
                    });
                    if(it==w->full_step_graphs.end()) {w->full_step_graphs.push_back({key});it=w->full_step_graphs.end()-1;}
                    auto enqueue=[&]() {
                        int stride=w->max_batch*Inkling2Worker::kMaxTreeSize,ca=(w->max_batch+4)&~3,ba=(w->max_batch+3)&~3;
                        int32_t* m=w->d_fast_meta;
                        prep_dfly2_state_kernel<<<(A+63)/64,64,0,w->stream>>>(A,w->d_state_active_sids,w->d_state_cur_tok,w->d_state_cur_pos,w->d_dfly2_anchors,w->d_dfly2_slots,w->d_dfly2_lengths);
                        dfly2_gather_previous<<<(A*2304+255)/256,256,0,w->stream>>>(A,w->d_dfly2_slots,w->buf_prev_hidden_normed,w->buf_dfly2_previous);
                        DFly2TargetKvView view;
                        view.l20_local_k=w->k_cache[44];view.l20_local_v=w->v_cache[44];view.l22_local_k=w->k_cache[46];view.l22_local_v=w->v_cache[46];
                        view.global_kv_planes=w->global_kv_planes();view.global_kv_pool=w->global_kv_pool;view.block_table=w->d_block_table;
                        view.l23_global_layer_idx=w->visit_global_idx[47];view.max_blocks_per_seq=w->max_blocks_per_seq;
                        view.embed_w=w->embed_w;view.embed_norm_w=w->embed_norm_w;view.lm_head_w=w->lm_head_w;
                        view.local_vocab=w->weights.local_vocab;view.vocab_offset=w->weights.vocab_offset;view.unpadded_vocab=w->cfg.unpadded_vocab_size;
                        w->dfly2_.draft_tree(A,K,w->d_dfly2_anchors,w->buf_dfly2_previous,w->d_dfly2_slots,w->d_dfly2_lengths,view,w->d_tree_tokens,w->d_tree_parent,w->d_tree_depth,w->cublas,w->stream,w->comm,step_tau,false);
                        launch_build_tree_meta(w->d_tree_parent,w->d_tree_mask,w->d_tree_lag,A,K,w->stream);
                        prep_target_meta_kernel<<<1,128,0,w->stream>>>(m,w->d_kv_positions,stride,ca,ba,A,K,w->d_dfly2_slots,w->d_tree_tokens,w->d_tree_depth,w->d_state_cur_pos);
                        w->enqueue_forward_target_body(A,A*K,K<=8?8:16,A*K,bucket,false,true,m,m+stride,m+2*stride,m+3*stride,m+3*stride+ca,m+3*stride+ca+ba,m+3*stride+ca+2*ba,false,true);
                        verify_and_update_kernel<<<1,32,0,w->stream>>>(A,K,w->max_seq_len,w->d_state_max_tokens,w->d_state_active_sids,w->tp_size>1?w->buf_global_id:w->buf_max_id,w->d_tree_tokens,w->d_tree_parent,w->d_accept_path,w->d_accept_len,w->d_accept_sids,w->d_accept_pos0,w->d_seq_ids,w->d_positions,w->d_logit_indices,w->d_state_cur_tok,w->d_state_cur_pos,w->d_state_last_aux,w->d_state_out_len,w->d_state_out_tokens,w->d_state_accept_total);
                        compact_tree_caches_kernel<<<dim3(Inkling2Worker::kMaxVisits,A),256,0,w->stream>>>(w->d_visit_caches,w->d_accept_path,w->d_accept_len,w->d_accept_sids,w->d_accept_pos0,w->kLocalKvStride,w->local_kv_heads*w->cfg.head_dim,w->cfg.hidden_size);
                        compact_paged_kv<<<dim3(w->global_kv_layers(),A),256,0,w->stream>>>(w->global_kv_pool,w->d_block_table,w->max_blocks_per_seq,w->d_accept_path,w->d_accept_len,w->d_accept_sids,w->d_accept_pos0,w->local_kv_heads*w->cfg.head_dim,w->global_kv_layers());
                        dfly2_commit_hidden<<<(A*2304+255)/256,256,0,w->stream>>>(A,K,w->d_accept_sids,w->d_accept_len,w->buf_inputs_bf16,w->buf_prev_hidden_normed,w->d_accept_path);
                    };
                    if(it->hits==0) {enqueue();it->hits=1;}
                    else {if(it->hits==1) {cudaGraph_t graph=nullptr;CUDA_CHECK(cudaStreamBeginCapture(w->stream,cudaStreamCaptureModeThreadLocal));enqueue();CUDA_CHECK(cudaStreamEndCapture(w->stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&it->exec,graph,0));CUDA_CHECK(cudaGraphDestroy(graph));it->hits=2;}for(int i=0;i<chunk;++i)CUDA_CHECK(cudaGraphLaunch(it->exec,w->stream));}
                    CUDA_CHECK(cudaMemcpy2DAsync(w->h_state_sync,B*sizeof(int32_t),w->d_state_out_len,w->max_batch*sizeof(int32_t),B*sizeof(int32_t),2,cudaMemcpyDeviceToHost,w->stream));
                    CUDA_CHECK(cudaStreamSynchronize(w->stream));
                });
                gm.decode_steps+=chunk;
                std::copy_n(workers[0]->h_state_sync,B,lengths.begin());std::copy_n(workers[0]->h_state_sync+B,B,positions.begin());
                active.erase(std::remove_if(active.begin(),active.end(),[&](int sid){return lengths[sid]>=max_new_tokens;}),active.end());
                active_dirty=static_cast<int>(active.size())!=A;
            }
            Inkling2Worker* w=workers[0];CUDA_CHECK(cudaSetDevice(w->device));
            CUDA_CHECK(cudaMemcpy2D(initial.data(),max_new_tokens*sizeof(int32_t),w->d_state_out_tokens,w->max_seq_len*sizeof(int32_t),max_new_tokens*sizeof(int32_t),B,cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_tok.data(),w->d_state_cur_tok,B*sizeof(int32_t),cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_pos.data(),w->d_state_cur_pos,B*sizeof(int32_t),cudaMemcpyDeviceToHost));
            int64_t totals[2];CUDA_CHECK(cudaMemcpy(totals,w->d_state_accept_total,sizeof(totals),cudaMemcpyDeviceToHost));
            total_accepted_steps=totals[0];total_accepted_tokens=totals[1];
            for(int b=0;b<B;++b)gm.outputs[b].assign(initial.begin()+size_t(b)*max_new_tokens,initial.begin()+size_t(b)*max_new_tokens+lengths[b]);
        }
        while (!active.empty()) {
            active.erase(std::remove_if(active.begin(),active.end(),[&](int b) {
                return int(gm.outputs[b].size()) >= max_new_tokens;
            }),active.end());
            if (active.empty()) break;
            const int A=int(active.size());
            std::vector<int32_t> anchors(A), positions(A), cu(A+1), indices(A);
            int room=workers[0]->max_seq_len;
            for(int i=0;i<A;++i) {
                anchors[i]=cur_tok[active[i]]; positions[i]=cur_pos[active[i]];
                room=std::min(room,workers[0]->max_seq_len-positions[i]);
                cu[i]=i; indices[i]=i;
            }
            cu[A]=A;
            if(room<=0) throw std::runtime_error("DFly2 decode exceeds maximum context");
            if(room==1) {
                std::vector<std::vector<int32_t>> out(n_workers);
                run_all([&](int r,Inkling2Worker* w) {
                    w->forward_target(anchors,active,positions,cu,active,positions,1,indices,out[r],false);

                    if (w->spec_mode == SpecMode::DFly2) for(int i=0;i<A;++i)
                        CUDA_CHECK(cudaMemcpyAsync(w->buf_prev_hidden_normed+size_t(active[i])*w->cfg.hidden_size,
                            w->buf_inputs_bf16+size_t(i)*w->cfg.hidden_size,size_t(w->cfg.hidden_size)*sizeof(bf16),
                            cudaMemcpyDeviceToDevice,w->stream));
                });
                for(int i=0;i<A;++i) {
                    int b=active[i]; cur_tok[b]=out[0][i]; ++cur_pos[b]; gm.outputs[b].push_back(cur_tok[b]);
                }
                ++gm.decode_steps; total_accepted_steps+=A; total_accepted_tokens+=A;
                continue;
            }
            if(workers[0]->max_tokens/A<2) throw std::runtime_error("DFly2 tree exceeds token capacity");
            const int K=resolve_dfly2_k(A, room);
            std::vector<std::vector<int32_t>> accepted(n_workers,std::vector<int32_t>(A));
            std::vector<std::vector<int32_t>> emitted(n_workers,std::vector<int32_t>(size_t(A)*K));
            run_all([&](int, Inkling2Worker* w) {
                CUDA_CHECK(cudaSetDevice(w->device));
                CUDA_CHECK(cudaMemcpyAsync(w->d_dfly2_slots,active.data(),A*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_dfly2_anchors,anchors.data(),A*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_dfly2_lengths,positions.data(),A*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_state_cur_pos,cur_pos.data(),B*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                cudaEvent_t start=nullptr, stop=nullptr;
                if(w->prof.enabled) { CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop)); CUDA_CHECK(cudaEventRecord(start,w->stream)); }
                if (w->spec_mode == SpecMode::DFly2) {
                    dfly2_gather_previous<<<(A*2304+255)/256,256,0,w->stream>>>(A,w->d_dfly2_slots,w->buf_prev_hidden_normed,w->buf_dfly2_previous);
                    DFly2TargetKvView view;
                    view.l20_local_k=w->k_cache[44]; view.l20_local_v=w->v_cache[44];
                    view.l22_local_k=w->k_cache[46]; view.l22_local_v=w->v_cache[46];
                    view.global_kv_planes=w->global_kv_planes(); view.global_kv_pool=w->global_kv_pool; view.block_table=w->d_block_table;
                    view.l23_global_layer_idx=w->visit_global_idx[47]; view.max_blocks_per_seq=w->max_blocks_per_seq;
                    view.embed_w=w->embed_w; view.embed_norm_w=w->embed_norm_w; view.lm_head_w=w->lm_head_w;
                    view.local_vocab=w->weights.local_vocab; view.vocab_offset=w->weights.vocab_offset; view.unpadded_vocab=w->cfg.unpadded_vocab_size;
                    w->dfly2_.draft_tree(A,K,w->d_dfly2_anchors,w->buf_dfly2_previous,w->d_dfly2_slots,w->d_dfly2_lengths,view,w->d_tree_tokens,w->d_tree_parent,w->d_tree_depth,w->cublas,w->stream,w->comm,resolve_dfly2_tau(A));
                }
                if(w->prof.enabled) { CUDA_CHECK(cudaEventRecord(stop,w->stream)); CUDA_CHECK(cudaEventSynchronize(stop)); float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop)); if(w->spec_mode == SpecMode::DFly2) w->prof.dfly2_draft_ms+=ms; CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop)); }
                launch_build_tree_meta(w->d_tree_parent,w->d_tree_mask,w->d_tree_lag,A,K,w->stream);
                const int stride=w->max_batch*Inkling2Worker::kMaxTreeSize, ca=(w->max_batch+4)&~3, ba=(w->max_batch+3)&~3;
                int32_t* m=w->d_fast_meta;
                prep_target_meta_kernel<<<1,128,0,w->stream>>>(m,w->d_kv_positions,stride,ca,ba,A,K,w->d_dfly2_slots,w->d_tree_tokens,w->d_tree_depth,w->d_state_cur_pos);
                int max_pos=*std::max_element(positions.begin(),positions.end());
                w->enqueue_forward_target_body(A,A*K,K<=8?8:16,A*K,attention_kv_bucket(max_pos+K),false,true,m,m+stride,m+2*stride,m+3*stride,m+3*stride+ca,m+3*stride+ca+ba,m+3*stride+ca+2*ba,true,true);
                {
                    CUDA_CHECK(cudaMemcpyAsync(w->h_out_ids+A*K,w->d_tree_tokens,size_t(A)*K*sizeof(int32_t),cudaMemcpyDeviceToHost,w->stream));
                    CUDA_CHECK(cudaMemcpyAsync(w->h_out_ids+2*A*K,w->d_tree_parent,size_t(A)*K*sizeof(int32_t),cudaMemcpyDeviceToHost,w->stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(w->stream));
            });
            std::vector<int32_t> path(A*8), lens(A), ctx_sids,ctx_pos,ctx_idx;
            for(int i=0;i<A;++i) {
                {
                    const int32_t* preds=workers[0]->h_out_ids;
                    const int32_t* toks=preds+A*K; const int32_t* parents=toks+A*K;
                    int node=0,count=1; path[i*8]=0;
                    while(count<8) {
                        int next=-1,target=preds[i*K+node];
                        for(int q=node+1;q<K;++q) if(parents[i*K+q]==node && toks[i*K+q]==target) {next=q;break;}
                        if(next<0) break;
                        node=next; path[i*8+count++]=node; emitted[0][i*K+count-2]=toks[i*K+node];
                    }
                    emitted[0][i*K+count-1]=preds[i*K+node]; lens[i]=accepted[0][i]=count;
                }
                for(int j=0;j<lens[i];++j) {ctx_sids.push_back(active[i]);ctx_pos.push_back(positions[i]+j);ctx_idx.push_back(i*K+j);}
            }
            run_all([&](int, Inkling2Worker* w) {
                CUDA_CHECK(cudaSetDevice(w->device));
                CUDA_CHECK(cudaMemcpyAsync(w->d_accept_path,path.data(),path.size()*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_accept_len,lens.data(),A*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_accept_sids,active.data(),A*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                CUDA_CHECK(cudaMemcpyAsync(w->d_accept_pos0,positions.data(),A*sizeof(int32_t),cudaMemcpyHostToDevice,w->stream));
                compact_tree_caches_kernel<<<dim3(Inkling2Worker::kMaxVisits,A),256,0,w->stream>>>(w->d_visit_caches,w->d_accept_path,w->d_accept_len,w->d_accept_sids,w->d_accept_pos0,w->kLocalKvStride,w->local_kv_heads*w->cfg.head_dim,w->cfg.hidden_size);
                compact_paged_kv<<<dim3(w->global_kv_layers(),A),256,0,w->stream>>>(w->global_kv_pool,w->d_block_table,w->max_blocks_per_seq,w->d_accept_path,w->d_accept_len,w->d_accept_sids,w->d_accept_pos0,w->local_kv_heads*w->cfg.head_dim,w->global_kv_layers());
                if (w->spec_mode == SpecMode::DFly2) dfly2_commit_hidden<<<(A*2304+255)/256,256,0,w->stream>>>(A,K,w->d_dfly2_slots,w->d_accept_len,w->buf_inputs_bf16,w->buf_prev_hidden_normed,w->d_accept_path);

                CUDA_CHECK(cudaStreamSynchronize(w->stream));
            });
            for(int i=0;i<A;++i) {
                int b=active[i], count=accepted[0][i];
                if(count<1 || count>K) throw std::runtime_error("invalid DFly2 acceptance length");
                for(int j=0;j<count && int(gm.outputs[b].size())<max_new_tokens;++j) gm.outputs[b].push_back(emitted[0][i*K+j]);
                cur_pos[b]+=count; cur_tok[b]=emitted[0][i*K+count-1];
                ++total_accepted_steps; total_accepted_tokens+=count;
            }
            ++gm.decode_steps;
        }
        gm.acceptance_samples=total_accepted_steps;
        gm.mean_accept_len=total_accepted_steps?double(total_accepted_tokens)/total_accepted_steps:1.0;
    } else {
        std::vector<int32_t> cu_q(B + 1);
        std::iota(cu_q.begin(), cu_q.end(), 0);
        std::vector<int32_t> logit_idx(B);
        std::iota(logit_idx.begin(), logit_idx.end(), 0);
        for (int step = 1; step < max_new_tokens; ++step) {
            std::vector<std::vector<int32_t>> out_ids(n_workers);
            run_all([&](int r, Inkling2Worker* w) {
                w->forward_target(cur_tok, req_sids, cur_pos, cu_q, req_sids, cur_pos, 1, logit_idx, out_ids[r], false);
                if (w->spec_mode == SpecMode::DFly2)
                    CUDA_CHECK(cudaMemcpyAsync(w->buf_prev_hidden_normed, w->buf_inputs_bf16,
                        size_t(B) * w->cfg.hidden_size * sizeof(bf16), cudaMemcpyDeviceToDevice, w->stream));
            });
            cur_tok = out_ids[0];
            for (int b = 0; b < B; ++b) {
                cur_pos[b] += 1;
                gm.outputs[b].push_back(cur_tok[b]);
            }
            gm.decode_steps += 1;
        }
        gm.mean_accept_len = 1.0;
    }

    run_all([&](int, Inkling2Worker* w) { CUDA_CHECK(cudaSetDevice(w->device)); CUDA_CHECK(cudaStreamSynchronize(w->stream)); });
    const double t_end = now_ms();
    gm.decode_ms = t_end - t_after_prefill;
    gm.total_ms = t_end - t_start;
    gm.total_gen_tokens = B * max_new_tokens;
    return gm;
}

} // namespace

namespace {
struct ServingSampler {
    Inkling2Worker& w;
    std::vector<SamplingRow> rows;
    std::vector<float> top_p;
    explicit ServingSampler(Inkling2Worker& worker, std::vector<SamplingRow> r, std::vector<float> p)
      : w(worker), rows(std::move(r)), top_p(std::move(p)) {}
    void upload(const std::vector<SamplingRow>& r) {
        std::copy(r.begin(),r.end(),w.h_sampling_rows);
        CUDA_CHECK(cudaMemcpyAsync(w.d_sampling_rows,w.h_sampling_rows,r.size()*sizeof(SamplingRow),cudaMemcpyHostToDevice,w.stream));
    }
    std::vector<float> read_sum(int n) {
        std::vector<float> a(n),peer(n);
        CUDA_CHECK(cudaMemcpyAsync(w.h_sampling_values,w.d_sampling_values,n*sizeof(float),cudaMemcpyDeviceToHost,w.stream));
        CUDA_CHECK(cudaStreamSynchronize(w.stream));
        std::copy_n(w.h_sampling_values,n,a.data());
        if(w.tp_size==2) {w.comm->exchange_f32_host(w.tp_rank,a.data(),peer.data(),n); for(int i=0;i<n;++i)a[i]+=peer[i];}
        return a;
    }
    void prepare(const std::vector<uint8_t>& need_lse) {
        const int n=rows.size(); if(!n)return;
        const int V=w.weights.local_vocab, off=w.weights.vocab_offset, unpad=w.cfg.unpadded_vocab_size;
        const float cap=w.cfg.final_logit_softcapping;
        std::vector<SamplingRow> compact; std::vector<int> indices;
        for(int i=0;i<n;++i){rows[i].lse=0;rows[i].tau=-INFINITY;rows[i].cut=unpad-1;rows[i].mass=1;if(top_p[i]<1 || need_lse[i]){compact.push_back(rows[i]);indices.push_back(i);}}
        int count=compact.size();
        if(count){
            upload(compact); launch_sampling_lse(w.buf_logits,w.d_sampling_rows,w.d_sampling_values,count,V,off,unpad,cap,w.d_sampling_split_vals,w.stream);
            std::vector<float> a(2*count),peer(2*count);
            CUDA_CHECK(cudaMemcpyAsync(w.h_sampling_values,w.d_sampling_values,a.size()*sizeof(float),cudaMemcpyDeviceToHost,w.stream));
            CUDA_CHECK(cudaStreamSynchronize(w.stream));std::copy_n(w.h_sampling_values,2*count,a.data());
            if(w.tp_size==2)w.comm->exchange_f32_host(w.tp_rank,a.data(),peer.data(),2*count);
            for(int j=0;j<count;++j){float m=a[2*j],sum=a[2*j+1];
                if(w.tp_size==2){float pm=peer[2*j],ps=peer[2*j+1],g=std::max(m,pm);sum=(sum?sum*std::exp(m-g):0)+(ps?ps*std::exp(pm-g):0);m=g;}
                if(!std::isfinite(m)||!(sum>0))throw std::runtime_error("sampling: target distribution has no finite logits");
                rows[indices[j]].lse=m+std::log(sum);
            }
        }
        bool any=false;for(float p:top_p)if(p<1)any=true;if(!any)return;
        std::vector<uint32_t> lo(n,float_to_ordered_u32(-INFINITY)),hi(n,float_to_ordered_u32(INFINITY));
        for(int it=0;it<32;++it){
            for(int i=0;i<n;++i)if(top_p[i]<1){uint32_t mid=uint32_t((uint64_t(lo[i])+hi[i]+1)/2);rows[i].tau=ordered_u32_to_float(mid);}
            upload(rows);launch_sampling_probe(w.buf_logits,w.d_sampling_rows,w.d_sampling_values,n,V,off,unpad,cap,w.stream);auto mass=read_sum(3*n);
            for(int i=0;i<n;++i)if(top_p[i]<1&&lo[i]<hi[i]){uint32_t mid=uint32_t((uint64_t(lo[i])+hi[i]+1)/2);if(mass[3*i]+mass[3*i+1]>=top_p[i])lo[i]=mid;else hi[i]=mid-1;}
        }
        std::vector<int> il(n,0),ih(n,unpad-1);
        for(int i=0;i<n;++i)if(top_p[i]<1)rows[i].tau=ordered_u32_to_float(lo[i]);
        for(int it=0;it<18;++it){
            for(int i=0;i<n;++i)if(top_p[i]<1)rows[i].cut=il[i]+(ih[i]-il[i])/2;
            upload(rows);launch_sampling_probe(w.buf_logits,w.d_sampling_rows,w.d_sampling_values,n,V,off,unpad,cap,w.stream);auto mass=read_sum(3*n);
            for(int i=0;i<n;++i)if(top_p[i]<1&&il[i]<ih[i]){int mid=il[i]+(ih[i]-il[i])/2;if(mass[3*i]+mass[3*i+2]>=top_p[i])ih[i]=mid;else il[i]=mid+1;}
        }
        for(int i=0;i<n;++i)if(top_p[i]<1)rows[i].cut=il[i];
        upload(rows);launch_sampling_probe(w.buf_logits,w.d_sampling_rows,w.d_sampling_values,n,V,off,unpad,cap,w.stream);auto mass=read_sum(3*n);
        for(int i=0;i<n;++i)if(top_p[i]<1){rows[i].mass=mass[3*i]+mass[3*i+2];if(!(rows[i].mass>0))throw std::runtime_error("sampling: empty nucleus");}
    }
    std::vector<float> gather(const std::vector<SamplingRow>& r,const std::vector<int32_t>& ids) {
        int n=ids.size();if(!n)return {};upload(r);
        std::copy(ids.begin(),ids.end(),w.h_sampling_ids);
        CUDA_CHECK(cudaMemcpyAsync(w.d_sampling_ids,w.h_sampling_ids,n*sizeof(int32_t),cudaMemcpyHostToDevice,w.stream));
        launch_sampling_gather(w.buf_logits,w.d_sampling_rows,w.d_sampling_ids,w.d_sampling_values,n,w.weights.local_vocab,w.weights.vocab_offset,w.cfg.unpadded_vocab_size,w.cfg.final_logit_softcapping,w.stream);
        return read_sum(n);
    }
    std::vector<int32_t> sample(const std::vector<SamplingRow>& r) {
        int n=r.size();if(!n)return {};upload(r);
        launch_sampling_gumbel(w.buf_logits,w.d_sampling_rows,w.d_sampling_values,w.d_sampling_ids,n,w.weights.local_vocab,w.weights.vocab_offset,w.cfg.unpadded_vocab_size,w.cfg.final_logit_softcapping,w.d_sampling_split_vals,w.d_sampling_split_ids,w.stream);
        int32_t* result=w.d_sampling_ids;
        if(w.tp_size==2){launch_argmax_reduce_2gpu(*w.comm,w.tp_rank,w.d_sampling_values,w.d_sampling_ids,w.d_sampling_global,n,w.stream);result=w.d_sampling_global;}
        std::vector<int32_t> out(n);CUDA_CHECK(cudaMemcpyAsync(w.h_sampling_ids,result,n*sizeof(int32_t),cudaMemcpyDeviceToHost,w.stream));CUDA_CHECK(cudaStreamSynchronize(w.stream));std::copy_n(w.h_sampling_ids,n,out.data());return out;
    }
};
SamplingRow make_sampling_row(int row,const SamplingParams& p,uint64_t pos) {
    SamplingRow r{};r.row=row;r.temp=p.temperature;r.seed=p.seed;r.pos=pos;return r;
}
}

void Inkling2Worker::serving_prefill_chunk(const std::vector<PrefillItem>& items,
                                          std::vector<int32_t>& first_tokens_out) {
    first_tokens_out.assign(items.size(), -1);
    if (items.empty()) return;
    CUDA_CHECK(cudaSetDevice(device));
    std::vector<int32_t> tokens, sids, positions, cu{0}, req, starts, logits, logit_items;
    int max_q = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        if (item.slot < 0 || item.slot >= max_batch || item.start_pos < 0 ||
            item.num_tokens <= 0 || !item.tokens || (item.sampling.temperature > 0 && !(item.sampling.top_p > 0 && item.sampling.top_p <= 1)))
            throw std::invalid_argument("serving prefill: invalid item or sampling");
        req.push_back(item.slot); starts.push_back(item.start_pos);
        max_q = std::max(max_q, item.num_tokens);
        for (int j = 0; j < item.num_tokens; ++j) {
            tokens.push_back(item.tokens[j]); sids.push_back(item.slot);
            positions.push_back(item.start_pos + j);
        }
        cu.push_back(static_cast<int32_t>(tokens.size()));
        if (item.compute_logit) { logits.push_back(cu.back() - 1); logit_items.push_back(i); }
    }
    if (tokens.size() > static_cast<size_t>(max_tokens) || items.size() > static_cast<size_t>(max_batch))
        throw std::invalid_argument("serving prefill: batch exceeds capacity");
    std::vector<int32_t> out;
    const bool fast_meta = static_cast<int>(tokens.size()) <= max_batch * kMaxTreeSize && static_cast<int>(items.size()) <= max_batch;
    const bool need_sync = !logits.empty() || fast_meta;
    forward_target(tokens, sids, positions, cu, req, starts, max_q, logits, out, false, false, need_sync);
    std::vector<SamplingRow> sample_rows; std::vector<float> sample_top; std::vector<int> sample_indices;
    for(size_t j=0;j<logits.size();++j) { const auto& item=items[logit_items[j]];
        if(item.sampling.temperature>0) {sample_rows.push_back(make_sampling_row(j,item.sampling,item.start_pos+item.num_tokens-1));sample_top.push_back(item.sampling.top_p);sample_indices.push_back(j);}
    }
    if(!sample_rows.empty()) {ServingSampler sampler(*this,std::move(sample_rows),std::move(sample_top));sampler.prepare(std::vector<uint8_t>(sampler.rows.size(),0));auto selected=sampler.sample(sampler.rows);for(size_t j=0;j<selected.size();++j){if(selected[j]<0)throw std::runtime_error("sampling: empty residual");out[sample_indices[j]]=selected[j];}}
    for (size_t j = 0; j < logits.size(); ++j) {
        const int i = logit_items[j];
            if (spec_mode == SpecMode::DFly2) CUDA_CHECK(cudaMemcpyAsync(buf_prev_hidden_normed + size_t(items[i].slot) * cfg.hidden_size, buf_inputs_bf16 + size_t(logits[j]) * cfg.hidden_size, size_t(cfg.hidden_size) * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
        first_tokens_out[i] = out[j];
    }
    if (need_sync) CUDA_CHECK(cudaStreamSynchronize(stream));
}

__global__ void prep_stoch_tree(int B,int K,int M,int unpad,const int32_t* toks,const int32_t* parents,const int32_t* depths,const int32_t* starts,const float* temps,const uint64_t* seeds,int32_t* children,int32_t* counts,SamplingRow* rows,int32_t* out) {
    int b=blockIdx.x; if(threadIdx.x) return;
    if(!b) out[11*M]=0;
    for(int node=0;node<K;++node){int row=b*K+node,nc=0;for(int j=node+1;j<K;++j){if(parents[b*K+j]!=node)continue;bool dup=false;for(int c=0;c<nc;++c)if(toks[b*K+children[row*8+c]]==toks[b*K+j])dup=true;if(!dup)children[row*8+nc++]=j;}counts[row]=nc;
        SamplingRow r{};r.row=row;r.temp=temps[b];r.seed=seeds[b];r.pos=uint64_t(starts[b]+depths[row]);r.tau=-INFINITY;r.cut=unpad-1;r.mass=1.f;rows[row]=r;}
}
__global__ void walk_stoch_tree(int K,int M,int V,int off,int unpad,float cap,const bf16* logits,const int32_t* toks,const int32_t* depths,const int32_t* starts,const int32_t* children,const int32_t* counts,const SamplingRow* rows,const float* values,int32_t* path,int32_t* lens,int32_t* nodes,SamplingRow* final_rows,int32_t* out){
    int b=blockIdx.x;if(threadIdx.x)return;
    for(int n=0;n<K;++n){int row=b*K+n;if(counts[row]&&(!isfinite(values[2*row])||!(values[2*row+1]>0.f)))atomicExch(out+11*M,1);}
    int node=0,count=1;path[b*8]=0;
    while(count<8){int row=b*K+node,nc=counts[row];if(!nc)break;float m=values[2*row],sum=values[2*row+1];if(!isfinite(m)||!(sum>0.f))break;float lse=m+logf(sum);double u=rng_u01(rows[row].seed,uint64_t(starts[b]+depths[row]),0),cum=0;int next=-1;
        for(int c=0;c<nc;++c){int child=children[row*8+c],v=toks[b*K+child]-off;float z=-INFINITY;if(v>=0&&v<V&&off+v<unpad){float raw=__bfloat162float(logits[size_t(row)*V+v]);float ic=cap>0?1.f/cap:0.f,it=1.f/rows[row].temp;z=(cap>0?cap*tanhf(raw*ic):raw)*it;if(!isfinite(z))z=-INFINITY;}float p=isfinite(z)?expf(z-lse):0.f;cum+=p;if(u<cum){next=child;break;}}
        if(next<0)break;node=next;path[b*8+count++]=node;out[M+b*8+count-2]=toks[b*K+node];}
    int row=b*K+node,nc=counts[row],best=-1;float bestp=-1.f;SamplingRow r=rows[row];r.num_excluded=0;
    float lse=nc?values[2*row]+logf(values[2*row+1]):0.f;
    for(int c=0;c<nc;++c){int child=children[row*8+c],cid=toks[b*K+child],v=cid-off;r.excluded[r.num_excluded++]=cid;float z=-INFINITY;if(v>=0&&v<V&&off+v<unpad){float raw=__bfloat162float(logits[size_t(row)*V+v]);float ic=cap>0?1.f/cap:0.f,it=1.f/r.temp;z=(cap>0?cap*tanhf(raw*ic):raw)*it;if(!isfinite(z))z=-INFINITY;}float p=isfinite(z)?expf(z-lse):0.f;if(p>bestp){bestp=p;best=cid;}}
    final_rows[b]=r;lens[b]=count;nodes[b]=node;out[b]=count;out[10*M+b]=best;
}
__global__ void pack_stoch_ids(int B,int M,const int32_t* ids,int32_t* out){int b=blockIdx.x*blockDim.x+threadIdx.x;if(b<B)out[9*M+b]=ids[b];}

void Inkling2Worker::serving_decode_step(const std::vector<DecodeSlot>& active, int tree_size,
                                        float tree_tau, std::vector<std::vector<int32_t>>& accepted_tokens_out,
                                        int64_t* accept_len_sum) {
    const int B = static_cast<int>(active.size());
    accepted_tokens_out.assign(B, {});
    if (!B) return;
    if (B > max_batch || tree_size < 1 || tree_size > 8 || B * tree_size > max_tokens)
        throw std::invalid_argument("serving decode: batch or tree exceeds capacity");
    CUDA_CHECK(cudaSetDevice(device));
    const char* fast_env=std::getenv("I2M_GPU_STOCHASTIC_VERIFY");
    bool fast_stochastic=tp_size==1 && tree_size>1 && spec_mode==SpecMode::DFly2 && !(fast_env && std::strcmp(fast_env,"0")==0);
    for(const auto& slot:active) if(!(slot.sampling.temperature>0.f && slot.sampling.top_p>=1.f)) fast_stochastic=false;
    std::vector<int32_t> anchors, sids, starts;
    for (const auto& slot : active) {
        if (slot.slot < 0 || slot.slot >= max_batch || slot.cur_pos < 0 || (slot.sampling.temperature > 0 && !(slot.sampling.top_p > 0 && slot.sampling.top_p <= 1)))
            throw std::invalid_argument("serving decode: invalid slot or sampling");
        if(fast_stochastic){int b=&slot-active.data();h_serve_in[b]=slot.cur_token;h_serve_in[max_batch+b]=slot.slot;h_serve_in[2*max_batch+b]=slot.cur_pos;h_serve_temps[b]=slot.sampling.temperature;h_serve_seeds[b]=slot.sampling.seed;}
        else {anchors.push_back(slot.cur_token); sids.push_back(slot.slot); starts.push_back(slot.cur_pos);}
    }
    bool any_greedy = false;
    for (const auto& slot : active) if (slot.sampling.temperature <= 0.0f) { any_greedy = true; break; }
    std::vector<int32_t> toks, parents, depths, preds;
    if (tree_size > 1) {
        if(!fast_stochastic) {
        std::copy(anchors.begin(), anchors.end(), h_serve_in);
        std::copy(sids.begin(), sids.end(), h_serve_in + max_batch);
        std::copy(starts.begin(), starts.end(), h_serve_in + 2*max_batch);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_serve_in,h_serve_in,size_t(3)*max_batch*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
        if(fast_stochastic){CUDA_CHECK(cudaMemcpyAsync(d_serve_temps,h_serve_temps,B*sizeof(float),cudaMemcpyHostToDevice,stream));CUDA_CHECK(cudaMemcpyAsync(d_serve_seeds,h_serve_seeds,B*sizeof(uint64_t),cudaMemcpyHostToDevice,stream));}
        int max_kv=8; for (const auto& slot : active) max_kv=std::max(max_kv,slot.cur_pos+8);
        int kv_bucket=attention_kv_bucket(max_kv);
        auto enqueue_step = [&]() {
            const int stride=max_batch*kMaxTreeSize, ca=(max_batch+4)&~3, ba=(max_batch+3)&~3;
            int32_t* m=d_fast_meta;
            if(spec_mode == SpecMode::DFly2) {
                dfly2_gather_previous<<<(B*2304+255)/256,256,0,stream>>>(B,d_serve_in+max_batch,buf_prev_hidden_normed,buf_dfly2_previous);
                DFly2TargetKvView view;
                view.l20_local_k=k_cache[44]; view.l20_local_v=v_cache[44];
                view.l22_local_k=k_cache[46]; view.l22_local_v=v_cache[46];
                view.global_kv_planes=global_kv_planes(); view.global_kv_pool=global_kv_pool; view.block_table=d_block_table;
                view.l23_global_layer_idx=visit_global_idx[47]; view.max_blocks_per_seq=max_blocks_per_seq;
                view.embed_w=embed_w; view.embed_norm_w=embed_norm_w; view.lm_head_w=lm_head_w;
                view.local_vocab=weights.local_vocab; view.vocab_offset=weights.vocab_offset; view.unpadded_vocab=cfg.unpadded_vocab_size;
                dfly2_.draft_tree(B,tree_size,d_serve_in,buf_dfly2_previous,d_serve_in+max_batch,d_serve_in+2*max_batch,view,d_tree_tokens,d_tree_parent,d_tree_depth,cublas,stream,comm,tree_tau,false);
                launch_build_tree_meta(d_tree_parent,d_tree_mask,d_tree_lag,B,tree_size,stream);
                const int n=B*tree_size;
                if(!fast_stochastic) {
                CUDA_CHECK(cudaMemcpyAsync(h_out_ids,d_tree_tokens,size_t(n)*sizeof(int32_t),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaMemcpyAsync(h_out_ids+n,d_tree_parent,size_t(n)*sizeof(int32_t),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaMemcpyAsync(h_out_ids+2*n,d_tree_depth,size_t(n)*sizeof(int32_t),cudaMemcpyDeviceToHost,stream));
                }
            }
            prep_serving_target_meta_kernel<<<1,128,0,stream>>>(m,d_kv_positions,stride,ca,ba,B,tree_size,d_serve_in+max_batch,d_serve_in+2*max_batch,d_tree_tokens,d_tree_depth);
            const int target_max_q=tree_size<=8?8:16;
            enqueue_forward_target_body(B,B*tree_size,target_max_q,B*tree_size,kv_bucket,spec_mode != SpecMode::DFly2,true,m,m+stride,m+2*stride,m+3*stride,m+3*stride+ca,m+3*stride+ca+ba,m+3*stride+ca+2*ba,false,any_greedy);
            if(fast_stochastic){
                int V=weights.local_vocab,off=weights.vocab_offset,unpad=cfg.unpadded_vocab_size;float cap=cfg.final_logit_softcapping;
                prep_stoch_tree<<<B,32,0,stream>>>(B,tree_size,max_batch,unpad,d_tree_tokens,d_tree_parent,d_tree_depth,d_serve_in+2*max_batch,d_serve_temps,d_serve_seeds,d_tree_children,d_tree_num_children,d_sampling_rows,d_fast_stoch_out);
                launch_sampling_lse(buf_logits,d_sampling_rows,d_sampling_values,B*tree_size,V,off,unpad,cap,d_sampling_split_vals,stream,d_tree_num_children);
                walk_stoch_tree<<<B,32,0,stream>>>(tree_size,max_batch,V,off,unpad,cap,buf_logits,d_tree_tokens,d_tree_depth,d_serve_in+2*max_batch,d_tree_children,d_tree_num_children,d_sampling_rows,d_sampling_values,d_accept_path,d_accept_len,d_serve_in+3*max_batch,d_final_sampling_rows,d_fast_stoch_out);
                launch_sampling_gumbel(buf_logits,d_final_sampling_rows,d_sampling_values,d_sampling_ids,B,V,off,unpad,cap,d_sampling_split_vals,d_sampling_split_ids,stream);
                dfly2_commit_hidden_node<<<(B*2304+255)/256,256,0,stream>>>(B,tree_size,d_serve_in+max_batch,d_serve_in+3*max_batch,buf_inputs_bf16,buf_prev_hidden_normed);
                compact_tree_caches_kernel<<<dim3(kMaxVisits,B),256,0,stream>>>(d_visit_caches,d_accept_path,d_accept_len,d_serve_in+max_batch,d_serve_in+2*max_batch,kLocalKvStride,local_kv_heads*cfg.head_dim,cfg.hidden_size);
                compact_paged_kv<<<dim3(global_kv_layers(),B),256,0,stream>>>(global_kv_pool,d_block_table,max_blocks_per_seq,d_accept_path,d_accept_len,d_serve_in+max_batch,d_serve_in+2*max_batch,local_kv_heads*cfg.head_dim,global_kv_layers());
                pack_stoch_ids<<<(B+127)/128,128,0,stream>>>(B,max_batch,d_sampling_ids,d_fast_stoch_out);
                CUDA_CHECK(cudaMemcpyAsync(h_fast_stoch_out,d_fast_stoch_out,(size_t(max_batch)*11+1)*sizeof(int32_t),cudaMemcpyDeviceToHost,stream));
            }
            int32_t* pred_dev=tp_size>1?buf_global_id:buf_max_id;
            if (any_greedy) CUDA_CHECK(cudaMemcpyAsync(h_out_ids+3*B*tree_size,pred_dev,size_t(B)*tree_size*sizeof(int32_t),cudaMemcpyDeviceToHost,stream));
        };
        if (!prof.enabled) {
            ServingStepGraphKey key{B,tree_size,kv_bucket,tree_tau,any_greedy,fast_stochastic};
            auto it=std::find_if(serving_step_graphs.begin(),serving_step_graphs.end(),[&](const ServingStepGraphEntry& e) { return key.B==e.key.B && key.tree_size==e.key.tree_size && key.kv_bucket==e.key.kv_bucket && key.tau==e.key.tau && key.compute_argmax==e.key.compute_argmax && key.fast_stochastic==e.key.fast_stochastic; });
            if (it==serving_step_graphs.end()) { serving_step_graphs.push_back({key}); it=serving_step_graphs.end()-1; }
            if (it->hits==0) { enqueue_step(); it->hits=1; }
            else {
                if (it->hits==1) {
                    cudaGraph_t graph=nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                    enqueue_step();
                    CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
                    CUDA_CHECK(cudaGraphInstantiate(&it->exec,graph,0));
                    CUDA_CHECK(cudaGraphDestroy(graph)); it->hits=2;
                }
                CUDA_CHECK(cudaGraphLaunch(it->exec,stream));
            }
        } else enqueue_step();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if(fast_stochastic){if(h_fast_stoch_out[11*max_batch])throw std::runtime_error("sampling: target distribution has no finite logits");for(int b=0;b<B;++b){int count=h_fast_stoch_out[b];for(int j=0;j<count-1;++j)accepted_tokens_out[b].push_back(h_fast_stoch_out[max_batch+b*8+j]);int tok=h_fast_stoch_out[9*max_batch+b];if(tok<0)tok=h_fast_stoch_out[10*max_batch+b];if(tok<0)throw std::runtime_error("sampling: empty residual");accepted_tokens_out[b].push_back(tok);if(accept_len_sum)*accept_len_sum+=count;}return;}
        int n=B*tree_size;
        toks.assign(h_out_ids,h_out_ids+n); parents.assign(h_out_ids+n,h_out_ids+2*n);
        depths.assign(h_out_ids+2*n,h_out_ids+3*n); if (any_greedy) preds.assign(h_out_ids+3*n,h_out_ids+4*n);
    } else {
        toks=anchors; depths.assign(B,0);
        std::vector<int32_t> cu(B+1), logits(B);
        for (int i=0;i<B;++i) { cu[i]=i; logits[i]=i; } cu[B]=B;
        forward_target(toks,sids,starts,cu,sids,starts,1,logits,preds,false,false);
    }
    std::vector<int32_t> path(B*8, 0), lens(B);
    std::vector<std::vector<int>> children(B*tree_size);
    if(tree_size>1) for(int i=0;i<B;++i) for(int node=0;node<tree_size;++node) for(int j=node+1;j<tree_size;++j) {
        if(parents[i*tree_size+j]!=node)continue; bool duplicate=false;
        for(int k:children[i*tree_size+node])if(toks[i*tree_size+k]==toks[i*tree_size+j])duplicate=true;
        if(!duplicate)children[i*tree_size+node].push_back(j);
    }
    std::vector<SamplingRow> sample_rows; std::vector<float> sample_top; std::vector<int> row_map(B*tree_size,-1);
    for(int i=0;i<B;++i) if(active[i].sampling.temperature>0) for(int j=0;j<tree_size;++j) {
        int row=i*tree_size+j;row_map[row]=sample_rows.size();sample_rows.push_back(make_sampling_row(row,active[i].sampling,starts[i]+depths[row]));sample_top.push_back(active[i].sampling.top_p);
    }
    std::vector<uint8_t> need_lse(sample_rows.size());for(int row=0;row<B*tree_size;++row)if(row_map[row]>=0)need_lse[row_map[row]]=!children[row].empty();
    std::unique_ptr<ServingSampler> sampler;
    std::vector<float> child_prob(B*tree_size*8,0);
    if(!sample_rows.empty()) {
        bool all_top_p_one = std::all_of(sample_top.begin(), sample_top.end(), [](float p) { return p >= 1.0f; });
        sampler=std::make_unique<ServingSampler>(*this,std::move(sample_rows),std::move(sample_top));
        std::vector<SamplingRow> compact, gather_rows;
        std::vector<int32_t> gather_ids;
        std::vector<int> indices, gather_index, gather_row_idx;
        if (all_top_p_one) {
            for (size_t i=0;i<sampler->rows.size();++i) {
                auto& r=sampler->rows[i]; r.lse=0; r.tau=-INFINITY; r.cut=cfg.unpadded_vocab_size-1; r.mass=1;
                if (need_lse[i]) { compact.push_back(r); indices.push_back(i); }
            }
        } else sampler->prepare(need_lse);
        for(int row=0;row<B*tree_size;++row) if(row_map[row]>=0) for(int child:children[row]) {
            gather_rows.push_back(sampler->rows[row_map[row]]); gather_ids.push_back(toks[(row/tree_size)*tree_size+child]);
            gather_index.push_back(row*8+child); gather_row_idx.push_back(row_map[row]);
        }
        size_t count=compact.size(), ng=gather_rows.size();
        bool fits = count+ng <= size_t(max_batch)*kMaxTreeSize*8 &&
                    2*count+ng <= size_t(max_batch)*kMaxTreeSize*24 &&
                    gather_ids.size() <= size_t(max_batch)*kMaxTreeSize*8;
        if (all_top_p_one && fits) {
            std::copy(compact.begin(),compact.end(),h_sampling_rows);
            std::copy(gather_rows.begin(),gather_rows.end(),h_sampling_rows+count);
            if (count+ng) CUDA_CHECK(cudaMemcpyAsync(d_sampling_rows,h_sampling_rows,(count+ng)*sizeof(SamplingRow),cudaMemcpyHostToDevice,stream));
            if (ng) {
                std::copy(gather_ids.begin(),gather_ids.end(),h_sampling_ids);
                CUDA_CHECK(cudaMemcpyAsync(d_sampling_ids,h_sampling_ids,ng*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
            }
            int V=weights.local_vocab, off=weights.vocab_offset, unpad=cfg.unpadded_vocab_size;
            float cap=cfg.final_logit_softcapping;
            if (count) launch_sampling_lse(buf_logits,d_sampling_rows,d_sampling_values,count,V,off,unpad,cap,d_sampling_split_vals,stream);
            if (ng) launch_sampling_gather_z(buf_logits,d_sampling_rows+count,d_sampling_ids,d_sampling_values+2*count,ng,V,off,unpad,cap,stream);
            size_t total=2*count+ng;
            if (total) {
                std::vector<float> a(total),peer(total);
                CUDA_CHECK(cudaMemcpyAsync(h_sampling_values,d_sampling_values,total*sizeof(float),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream)); std::copy_n(h_sampling_values,total,a.data());
                if (tp_size==2) comm->exchange_f32_host(tp_rank,a.data(),peer.data(),total);
                for (size_t j=0;j<count;++j) {
                    float m=a[2*j],sum=a[2*j+1];
                    if(tp_size==2){float pm=peer[2*j],ps=peer[2*j+1],g=std::max(m,pm);sum=(sum?sum*std::exp(m-g):0)+(ps?ps*std::exp(pm-g):0);m=g;}
                    if(!std::isfinite(m)||!(sum>0)) throw std::runtime_error("sampling: target distribution has no finite logits");
                    sampler->rows[indices[j]].lse=m+std::log(sum);
                }
                for(size_t k=0;k<ng;++k) { float z=tp_size==2 ? std::max(a[2*count+k],peer[2*count+k]) : a[2*count+k];
                    child_prob[gather_index[k]]=std::isfinite(z) ? std::exp(z-sampler->rows[gather_row_idx[k]].lse) : 0.0f; }
            }
        } else {
            if (all_top_p_one) {
                sampler->prepare(need_lse);
                for (size_t k=0;k<ng;++k) gather_rows[k]=sampler->rows[gather_row_idx[k]];
            }
            auto probs=sampler->gather(gather_rows,gather_ids);for(size_t j=0;j<probs.size();++j)child_prob[gather_index[j]]=probs[j];
        }
    }
    std::vector<SamplingRow> final_rows;std::vector<int> final_slots, fallback;
    std::vector<int> final_nodes(B);
    for (int i=0; i<B; ++i) {
        int node=0, count=1;
        while (tree_size > 1 && count < 8) {
            int next=-1;int row=i*tree_size+node;
            if(row_map[row]<0) {
                for(int child:children[row])if(toks[i*tree_size+child]==preds[row]){next=child;break;}
            } else {
                double u=rng_u01(active[i].sampling.seed,starts[i]+depths[row],0),cum=0;
                for(int child:children[row]){cum+=child_prob[row*8+child];if(u<cum){next=child;break;}}
            }
            if(next<0)break;node=next;path[i*8+count++]=node;accepted_tokens_out[i].push_back(toks[i*tree_size+node]);
        }
        int row=i*tree_size+node;
        if(row_map[row]<0)accepted_tokens_out[i].push_back(preds[row]);
        else {
            SamplingRow r=sampler->rows[row_map[row]];int best=-1;float bestp=-1;
            for(int child:children[row]){r.excluded[r.num_excluded++]=toks[i*tree_size+child];float p=child_prob[row*8+child];if(p>bestp){bestp=p;best=toks[i*tree_size+child];}}
            final_rows.push_back(r);final_slots.push_back(i);fallback.push_back(best);
        }
        final_nodes[i]=node;lens[i]=count;if(accept_len_sum)*accept_len_sum+=count;
    }
    std::copy(final_nodes.begin(),final_nodes.end(),h_serve_in+3*max_batch);
    CUDA_CHECK(cudaMemcpyAsync(d_serve_in+3*max_batch,h_serve_in+3*max_batch,B*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
    size_t off=0;
    auto upload = [&](const std::vector<int32_t>& v, int32_t* dst) {
        std::copy(v.begin(),v.end(),h_meta+off);
        if (!v.empty()) CUDA_CHECK(cudaMemcpyAsync(dst,h_meta+off,v.size()*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
        off+=v.size();
    };
    upload(path,d_accept_path); upload(lens,d_accept_len); upload(sids,d_accept_sids); upload(starts,d_accept_pos0);
    if (spec_mode == SpecMode::DFly2 && tree_size>1) dfly2_commit_hidden_node<<<(B*2304+255)/256,256,0,stream>>>(B,tree_size,d_accept_sids,d_serve_in+3*max_batch,buf_inputs_bf16,buf_prev_hidden_normed);
    if (tree_size > 1) {
        compact_tree_caches_kernel<<<dim3(kMaxVisits,B),256,0,stream>>>(d_visit_caches,d_accept_path,d_accept_len,d_accept_sids,d_accept_pos0,kLocalKvStride,local_kv_heads*cfg.head_dim,cfg.hidden_size);
        compact_paged_kv<<<dim3(global_kv_layers(),B),256,0,stream>>>(global_kv_pool,d_block_table,max_blocks_per_seq,d_accept_path,d_accept_len,d_accept_sids,d_accept_pos0,local_kv_heads*cfg.head_dim,global_kv_layers());
    }
    if (tree_size == 1 && spec_mode == SpecMode::DFly2) for (int i=0;i<B;++i)
        CUDA_CHECK(cudaMemcpyAsync(buf_prev_hidden_normed+size_t(sids[i])*cfg.hidden_size,buf_inputs_bf16+size_t(i)*cfg.hidden_size,size_t(cfg.hidden_size)*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));
    if (sampler && !final_rows.empty()) {auto selected=sampler->sample(final_rows);for(size_t j=0;j<selected.size();++j){int tok=selected[j]>=0?selected[j]:fallback[j];if(tok<0)throw std::runtime_error("sampling: empty residual");accepted_tokens_out[final_slots[j]].push_back(tok);}}
    else CUDA_CHECK(cudaStreamSynchronize(stream));
}

GenMetrics Inkling2Worker::generate_batch(
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    int tree_size, int tail_tree_size, float tree_tau) {
    return run_coordinated_generation({this}, prompts, max_new_tokens, tree_size, tail_tree_size, tree_tau);
}

GenMetrics generate_batch_tp2(
    Inkling2Worker& w0,
    Inkling2Worker& w1,
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    int tree_size, int tail_tree_size, float tree_tau, Inkling2Worker* dp0, Inkling2Worker* dp1) {
    return run_coordinated_generation({&w0, &w1}, prompts, max_new_tokens, tree_size, tail_tree_size, tree_tau, dp0, dp1);
}

GenMetrics generate_batch_het4(
    Inkling2Worker& w0, Inkling2Worker& w1, Inkling2Worker& w2, Inkling2Worker& w3,
    const std::vector<BenchPrompt>& prompts, int split, int max_new_tokens,
    int tree_size, int pair2_tree_size, int tail_tree_size, float tree_tau) {
    std::vector<BenchPrompt> fast(prompts.begin(), prompts.begin() + split);
    std::vector<BenchPrompt> slow(prompts.begin() + split, prompts.end());
    GenMetrics a, b;
    const double start = now_ms();
    std::thread th([&]() { b = generate_batch_tp2(w2, w3, slow, max_new_tokens, pair2_tree_size, tail_tree_size, tree_tau); });
    a = generate_batch_tp2(w0, w1, fast, max_new_tokens, tree_size, tail_tree_size, tree_tau);
    th.join();
    GenMetrics out;
    out.total_ms = now_ms() - start;
    out.prefill_ms = std::max(a.prefill_ms, b.prefill_ms);
    out.decode_ms = out.total_ms - out.prefill_ms;
    out.total_prompt_tokens = a.total_prompt_tokens + b.total_prompt_tokens;
    out.total_gen_tokens = a.total_gen_tokens + b.total_gen_tokens;
    out.decode_steps = std::max(a.decode_steps, b.decode_steps);
    out.acceptance_samples = a.acceptance_samples + b.acceptance_samples;
    out.mean_accept_len = out.acceptance_samples ? (a.mean_accept_len * a.acceptance_samples + b.mean_accept_len * b.acceptance_samples) / out.acceptance_samples : 1.0;
    out.outputs = std::move(a.outputs);
    out.outputs.insert(out.outputs.end(), b.outputs.begin(), b.outputs.end());
    std::fprintf(stderr, "het4 detail: pair1(B=%d) total=%.1fms (ttft=%.1f, dec=%.1f, acc=%.2f, steps=%d) | pair2(B=%d) total=%.1fms (ttft=%.1f, dec=%.1f, acc=%.2f, steps=%d)\n",
        split, a.total_ms, a.prefill_ms, a.decode_ms, a.mean_accept_len, a.decode_steps,
        int(slow.size()), b.total_ms, b.prefill_ms, b.decode_ms, b.mean_accept_len, b.decode_steps);
    return out;
}

GenMetrics generate_batch_dp2(
    Inkling2Worker& w0,
    Inkling2Worker& w1,
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    int tree_size, int tail_tree_size, float tree_tau) {
    const size_t half = prompts.size() / 2;
    std::vector<BenchPrompt> p0(prompts.begin(), prompts.begin() + half);
    std::vector<BenchPrompt> p1(prompts.begin() + half, prompts.end());

    GenMetrics m0, m1;
    const double t0 = now_ms();
    std::thread th1([&]() { m1 = w1.generate_batch(p1, max_new_tokens, tree_size, tail_tree_size, tree_tau); });
    m0 = w0.generate_batch(p0, max_new_tokens, tree_size, tail_tree_size, tree_tau);
    th1.join();
    const double t1 = now_ms();

    GenMetrics out;
    out.total_ms = t1 - t0;
    out.prefill_ms = std::max(m0.prefill_ms, m1.prefill_ms);
    out.decode_ms = std::max(m0.decode_ms, m1.decode_ms);
    out.total_prompt_tokens = m0.total_prompt_tokens + m1.total_prompt_tokens;
    out.total_gen_tokens = m0.total_gen_tokens + m1.total_gen_tokens;
    out.decode_steps = std::max(m0.decode_steps, m1.decode_steps);
    out.mean_accept_len = 0.5 * (m0.mean_accept_len + m1.mean_accept_len);
    out.outputs = std::move(m0.outputs);
    out.outputs.insert(out.outputs.end(), m1.outputs.begin(), m1.outputs.end());
    return out;
}

} // namespace i2m

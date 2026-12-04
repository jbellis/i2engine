#include "comm.cuh"

namespace i2m {

namespace {

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__global__ void p2p_barrier_kernel(uint32_t* seq, uint32_t* peer_flag,
                                   const uint32_t* local_flag) {
    uint32_t next = ++*seq;
    __threadfence_system();
    st_release_sys_u32(peer_flag, next);
    while (ld_acquire_sys_u32(local_flag) < next) __nanosleep(64);
}

// Per-block push-then-pull 2-GPU AllReduce for BF16 tensors.
// Each block handles a contiguous slice of int4 (8 BF16 elements per int4):
//   1. Push local slice to peer_recv[slot] via coalesced 128-bit posted writes.
//   2. __threadfence_system() + st.release.sys to peer_flags[slot][bid] = seq.
//   3. Spin on local_flags[slot][bid] >= seq (local VRAM read — zero PCIe traffic).
//   4. Read local_in and local_recv[slot], add in FP32, store to out.
__global__ void allreduce_bf16_2gpu_kernel(
    const __nv_bfloat16* __restrict__ local_in,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ peer_recv0,
    __nv_bfloat16* __restrict__ peer_recv1,
    const __nv_bfloat16* __restrict__ local_recv0,
    const __nv_bfloat16* __restrict__ local_recv1,
    uint32_t* __restrict__ peer_flags0,
    uint32_t* __restrict__ peer_flags1,
    const uint32_t* __restrict__ local_flags0,
    const uint32_t* __restrict__ local_flags1,
    uint32_t* __restrict__ seq_counter,
    int num_vec8, bool use_sleep) {

    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t next = seq_counter[blockIdx.x] + 1;
        seq_counter[blockIdx.x] = next;
        s_seq = next;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;

    __nv_bfloat16* peer_recv = slot ? peer_recv1 : peer_recv0;
    const __nv_bfloat16* local_recv = slot ? local_recv1 : local_recv0;
    uint32_t* peer_flags = slot ? peer_flags1 : peer_flags0;
    const uint32_t* local_flags = slot ? local_flags1 : local_flags0;

    const int total_chunks = gridDim.x;
    const int chunk_start = (int64_t(num_vec8) * blockIdx.x) / total_chunks;
    const int chunk_end = (int64_t(num_vec8) * (blockIdx.x + 1)) / total_chunks;

    const int4* in_v = reinterpret_cast<const int4*>(local_in);
    int4* peer_v = reinterpret_cast<int4*>(peer_recv);

    // 1. Push local slice to peer via coalesced 128-bit posted writes
    for (int i = chunk_start + threadIdx.x; i < chunk_end; i += blockDim.x) {
        peer_v[i] = in_v[i];
    }
    __threadfence_system();
    __syncthreads();

    // 2. Signal peer's block flag (all threads fenced above)
    if (threadIdx.x == 0) {
        st_release_sys_u32(peer_flags + blockIdx.x, seq);
        // 3. Wait for peer's push into our local_recv[slot]
        while (ld_acquire_sys_u32(local_flags + blockIdx.x) < seq) {
            if (use_sleep) __nanosleep(64);
        }
    }
    __syncthreads();

    // 4. Local read + add + store
    const int4* recv_v = reinterpret_cast<const int4*>(local_recv);
    int4* out_v = reinterpret_cast<int4*>(out);

    for (int i = chunk_start + threadIdx.x; i < chunk_end; i += blockDim.x) {
        int4 a4 = in_v[i];
        int4 b4 = recv_v[i];
        __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a4);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&b4);
        int4 o4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(a2[j]);
            float2 fb = __bfloat1622float2(b2[j]);
            o2[j] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
        }
        out_v[i] = o4;
    }
}

template<int Cache>
__global__ void allreduce_f32_zero_kernel(float* accum, __nv_bfloat16* out,
    __nv_bfloat16* peer0, __nv_bfloat16* peer1, const __nv_bfloat16* recv0, const __nv_bfloat16* recv1,
    uint32_t* pf0, uint32_t* pf1, const uint32_t* lf0, const uint32_t* lf1, uint32_t* counter, int n, bool use_sleep) {
    __shared__ uint32_t seq;
    if (!threadIdx.x) seq = ++counter[blockIdx.x];
    __syncthreads();
    auto* peer = reinterpret_cast<int4*>((seq & 1) ? peer1 : peer0);
    const auto* recv = reinterpret_cast<const int4*>((seq & 1) ? recv1 : recv0);
    auto* pf = (seq & 1) ? pf1 : pf0;
    const auto* lf = (seq & 1) ? lf1 : lf0;
    auto* output = reinterpret_cast<int4*>(out);
    int start = int64_t(n) * blockIdx.x / gridDim.x, end = int64_t(n) * (blockIdx.x + 1) / gridDim.x;
    int4 saved[Cache ? Cache : 1];
    const int iterations = Cache ? Cache : (end - start + blockDim.x - 1) / blockDim.x;
    #pragma unroll 5
    for (int j = 0; j < iterations; ++j) {
        int i = start + threadIdx.x + j * blockDim.x;
        if (i >= end) continue;
        float4 a = reinterpret_cast<float4*>(accum)[2*i], b = reinterpret_cast<float4*>(accum)[2*i+1];
        reinterpret_cast<float4*>(accum)[2*i] = make_float4(0,0,0,0);
        reinterpret_cast<float4*>(accum)[2*i+1] = make_float4(0,0,0,0);
        int4 packed; auto* v = reinterpret_cast<__nv_bfloat162*>(&packed);
        v[0] = __floats2bfloat162_rn(a.x,a.y); v[1] = __floats2bfloat162_rn(a.z,a.w);
        v[2] = __floats2bfloat162_rn(b.x,b.y); v[3] = __floats2bfloat162_rn(b.z,b.w);
        peer[i] = packed;
        if (Cache) saved[j] = packed; else output[i] = packed;
    }
    __threadfence_system(); __syncthreads();
    if (!threadIdx.x) { st_release_sys_u32(pf+blockIdx.x,seq); while(ld_acquire_sys_u32(lf+blockIdx.x)<seq) { if (use_sleep) __nanosleep(64); } }
    __syncthreads();
    #pragma unroll 5
    for (int j = 0; j < iterations; ++j) {
        int i = start + threadIdx.x + j * blockDim.x;
        if (i >= end) continue;
        int4 a = Cache ? saved[j] : output[i], b = recv[i], z;
        auto* av = reinterpret_cast<__nv_bfloat162*>(&a); auto* bv = reinterpret_cast<__nv_bfloat162*>(&b); auto* zv = reinterpret_cast<__nv_bfloat162*>(&z);
        #pragma unroll
        for (int k=0;k<4;++k) { float2 x=__bfloat1622float2(av[k]), y=__bfloat1622float2(bv[k]); zv[k]=__float22bfloat162_rn(make_float2(x.x+y.x,x.y+y.y)); }
        output[i]=z;
    }
}

__device__ __forceinline__ int4 reduce_slot_vector(const float* slots,const uint8_t* masks,int i) {
    constexpr int H=2304, V=H/8;
    int tok=i/V, v=i%V; unsigned mask=masks[tok];
    float sums[8]={};
    #pragma unroll
    for(int k=0;k<8;++k) if(mask & (1u<<k)) {
        const float* src=slots+(int64_t(tok)*8+k)*H+v*8;
        float4 a=reinterpret_cast<const float4*>(src)[0], b=reinterpret_cast<const float4*>(src)[1];
        sums[0]+=a.x;sums[1]+=a.y;sums[2]+=a.z;sums[3]+=a.w;
        sums[4]+=b.x;sums[5]+=b.y;sums[6]+=b.z;sums[7]+=b.w;
    }
    int4 out; auto* z=reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for(int k=0;k<4;++k) z[k]=__floats2bfloat162_rn(sums[2*k],sums[2*k+1]);
    return out;
}
__global__ void reduce_w2_slots_kernel(const float* slots,const uint8_t* masks,__nv_bfloat16* out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) reinterpret_cast<int4*>(out)[i]=reduce_slot_vector(slots,masks,i);
}
template<int Cache>
__global__ void allreduce_w2_slots_kernel(const float* slots,const uint8_t* masks,__nv_bfloat16* out,
    __nv_bfloat16* peer0,__nv_bfloat16* peer1,const __nv_bfloat16* recv0,const __nv_bfloat16* recv1,
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n,bool use_sleep) {
    __shared__ uint32_t seq;
    if(!threadIdx.x) seq=++counter[blockIdx.x];
    __syncthreads();
    auto* peer=reinterpret_cast<int4*>((seq&1)?peer1:peer0);
    const auto* recv=reinterpret_cast<const int4*>((seq&1)?recv1:recv0);
    auto* pf=(seq&1)?pf1:pf0; const auto* lf=(seq&1)?lf1:lf0;
    int start=int64_t(n)*blockIdx.x/gridDim.x, end=int64_t(n)*(blockIdx.x+1)/gridDim.x;
    int4 saved[Cache ? Cache : 1]; int iterations=Cache ? Cache : (end-start+blockDim.x-1)/blockDim.x;
    #pragma unroll 5
    for(int j=0;j<iterations;++j) {int i=start+threadIdx.x+j*blockDim.x; if(i<end){int4 z=reduce_slot_vector(slots,masks,i);peer[i]=z;if constexpr(Cache) saved[j]=z;else reinterpret_cast<int4*>(out)[i]=z;}}
    __threadfence_system();__syncthreads();
    if(!threadIdx.x) {st_release_sys_u32(pf+blockIdx.x,seq);while(ld_acquire_sys_u32(lf+blockIdx.x)<seq){if(use_sleep)__nanosleep(64);}}
    __syncthreads();
    #pragma unroll 5
    for(int j=0;j<iterations;++j) {int i=start+threadIdx.x+j*blockDim.x;if(i<end) {
        int4 a=Cache ? saved[j] : reinterpret_cast<int4*>(out)[i],b=recv[i],z; auto* av=reinterpret_cast<__nv_bfloat162*>(&a);auto* bv=reinterpret_cast<__nv_bfloat162*>(&b);auto* zv=reinterpret_cast<__nv_bfloat162*>(&z);
        #pragma unroll
        for(int k=0;k<4;++k){float2 x=__bfloat1622float2(av[k]),y=__bfloat1622float2(bv[k]);zv[k]=__float22bfloat162_rn(make_float2(x.x+y.x,x.y+y.y));}
        reinterpret_cast<int4*>(out)[i]=z;
    }}
}

// One CTA owns a sequence and a disjoint channel slice. All 32 sequence
// counters advance on both ranks exactly as for the other tensor collectives.
__global__ void allreduce_wo_sconv_kernel(const __nv_bfloat16* in,const __nv_bfloat16* w,__nv_bfloat16* hist,
    const int32_t* cu,const int32_t* ids,const int32_t* starts,const int16_t* lag,__nv_bfloat16* out,int B,int stride,
    __nv_bfloat16* peer0,__nv_bfloat16* peer1,const __nv_bfloat16* recv0,const __nv_bfloat16* recv1,
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,bool use_sleep) {
    constexpr int H=2304,V=288,RING=12,MAX_V=72;
    __shared__ uint32_t seq; __shared__ int4 values[16*MAX_V];
    int b=blockIdx.x/(32/B), chunk=blockIdx.x%(32/B), chunks=32/B;
    int lo=V*chunk/chunks, hi=V*(chunk+1)/chunks, width=hi-lo;
    int begin=cu[b], len=cu[b+1]-begin, sid=ids[b], pos=starts[b];
    if(!threadIdx.x)seq=++counter[blockIdx.x];__syncthreads();
    auto* peer=reinterpret_cast<int4*>((seq&1)?peer1:peer0);const auto* recv=reinterpret_cast<const int4*>((seq&1)?recv1:recv0);
    auto* pf=(seq&1)?pf1:pf0;const auto* lf=(seq&1)?lf1:lf0;const auto* src=reinterpret_cast<const int4*>(in);
    for(int q=0;q<len;++q)for(int v=threadIdx.x;v<width;v+=blockDim.x){int i=(begin+q)*V+lo+v;peer[i]=src[i];}
    __threadfence_system();__syncthreads();
    if(!threadIdx.x){st_release_sys_u32(pf+blockIdx.x,seq);while(ld_acquire_sys_u32(lf+blockIdx.x)<seq){if(use_sleep)__nanosleep(64);}}__syncthreads();
    for(int q=0;q<len;++q)for(int v=threadIdx.x;v<width;v+=blockDim.x){
        int i=(begin+q)*V+lo+v;int4 a=src[i],b0=recv[i],z;auto* av=reinterpret_cast<__nv_bfloat162*>(&a);auto* bv=reinterpret_cast<__nv_bfloat162*>(&b0);auto* zv=reinterpret_cast<__nv_bfloat162*>(&z);
        #pragma unroll
        for(int k=0;k<4;++k){float2 x=__bfloat1622float2(av[k]),y=__bfloat1622float2(bv[k]);zv[k]=__float22bfloat162_rn(make_float2(x.x+y.x,x.y+y.y));}
        values[q*MAX_V+v]=z;reinterpret_cast<int4*>(hist+(size_t(sid)*stride+RING+q)*H)[lo+v]=z;
    }
    __syncthreads();
    for(int q=0;q<len;++q)for(int v=threadIdx.x;v<width;v+=blockDim.x){
        int t=begin+q,c=(lo+v)*8;int4 pack=values[q*MAX_V+v],op;auto* xp=reinterpret_cast<__nv_bfloat16*>(&pack);auto* dst=reinterpret_cast<__nv_bfloat16*>(&op);
        for(int r=0;r<8;++r){float x=__bfloat162float(xp[r]);float val=0.f;float ww=__bfloat162float(w[(c+r)*4+3])+0.f;val+=ww*x;
            #pragma unroll
            for(int l=0;l<3;++l){int z=lag[t*3+l];if(z>=0 || pos+z>=0){float h;if(z>=0){int4 p=values[z*MAX_V+v];h=__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&p)[r]);}else h=__bfloat162float(hist[(size_t(sid)*stride+(pos+z)%RING)*H+c+r]);float weight=__bfloat162float(w[(c+r)*4+2-l])+0.f;val+=weight*h;}}
            dst[r]=__float2bfloat16_rn((val+x)*0.4472135955f);
        }
        reinterpret_cast<int4*>(out)[t*V+lo+v]=op;
    }
}

__global__ void argmax_reduce_2gpu_kernel(
    const float* __restrict__ local_val,
    const int32_t* __restrict__ local_id,
    int32_t* __restrict__ global_id,
    uint64_t* __restrict__ peer_sca0,
    uint64_t* __restrict__ peer_sca1,
    const uint64_t* __restrict__ local_sca0,
    const uint64_t* __restrict__ local_sca1,
    uint32_t* __restrict__ peer_flags0,
    uint32_t* __restrict__ peer_flags1,
    const uint32_t* __restrict__ local_flags0,
    const uint32_t* __restrict__ local_flags1,
    uint32_t* __restrict__ seq_counter,
    int num_tokens, bool use_sleep) {

    constexpr int kFlagSlot = DualGpuComm::kMaxChunks - 1;
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t next = seq_counter[kFlagSlot] + 1;
        seq_counter[kFlagSlot] = next;
        s_seq = next;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;

    uint64_t* peer_sca = slot ? peer_sca1 : peer_sca0;
    const uint64_t* local_sca = slot ? local_sca1 : local_sca0;
    uint32_t* peer_flags = slot ? peer_flags1 : peer_flags0;
    const uint32_t* local_flags = slot ? local_flags1 : local_flags0;

    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        uint32_t vbits = __float_as_uint(local_val[t]);
        uint32_t idu = static_cast<uint32_t>(local_id[t]);
        peer_sca[t] = (static_cast<uint64_t>(vbits) << 32) | static_cast<uint64_t>(idu);
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        st_release_sys_u32(peer_flags + kFlagSlot, seq);
        while (ld_acquire_sys_u32(local_flags + kFlagSlot) < seq) { if (use_sleep) __nanosleep(64); }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        float lv = local_val[t];
        int32_t li = local_id[t];
        uint64_t packed = local_sca[t];
        float pv = __uint_as_float(static_cast<uint32_t>(packed >> 32));
        int32_t pi = static_cast<int32_t>(packed & 0xffffffffu);
        if (pv > lv || (pv == lv && pi < li)) {
            global_id[t] = pi;
        } else {
            global_id[t] = li;
        }
    }
}


__device__ uint64_t tree_pack(float x, uint32_t y) { return (uint64_t(__float_as_uint(x))<<32)|y; }
__global__ void top4_lse_reduce_kernel(const float* val, const int32_t* ids, const float* lmax, const float* lsum,
    float* out, int32_t* outid, uint64_t* peer0, uint64_t* peer1, const uint64_t* local0, const uint64_t* local1,
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n, bool use_sleep) {
    constexpr int flag=DualGpuComm::kMaxChunks-1; __shared__ uint32_t seq;
    if(threadIdx.x==0) {seq=++counter[flag];} __syncthreads();
    uint64_t* peer=(seq&1)?peer1:peer0; const uint64_t* local=(seq&1)?local1:local0;
    uint32_t* pf=(seq&1)?pf1:pf0; const uint32_t* lf=(seq&1)?lf1:lf0;
    for(int r=threadIdx.x;r<n;r+=blockDim.x) { for(int k=0;k<4;++k) peer[r*5+k]=tree_pack(val[r*4+k],uint32_t(ids[r*4+k])); peer[r*5+4]=tree_pack(lmax[r],__float_as_uint(lsum[r])); }
    __threadfence_system(); __syncthreads(); if(threadIdx.x==0) {st_release_sys_u32(pf+flag,seq); while(ld_acquire_sys_u32(lf+flag)<seq) { if (use_sleep) __nanosleep(64); }} __syncthreads();
    for(int r=threadIdx.x;r<n;r+=blockDim.x) {
        uint64_t t=local[r*5+4]; float pm=__uint_as_float(uint32_t(t>>32)), ps=__uint_as_float(uint32_t(t));
        float gm=fmaxf(lmax[r],pm); float z=lsum[r]*expf(lmax[r]-gm)+ps*expf(pm-gm); float glse=gm+logf(z);
        float vs[4]; int is[4]; for(int k=0;k<4;++k) {vs[k]=val[r*4+k]; is[k]=ids[r*4+k];}
        for(int k=0;k<4;++k) {t=local[r*5+k];float v=__uint_as_float(uint32_t(t>>32));int id=int(uint32_t(t));
            for(int j=0;j<4;++j) if(v>vs[j] || (v==vs[j] && id<is[j])) {for(int x=3;x>j;--x){vs[x]=vs[x-1];is[x]=is[x-1];}vs[j]=v;is[j]=id;break;}}
        for(int k=0;k<4;++k){out[r*4+k]=vs[k]-glse;outid[r*4+k]=is[k];}
    }
}


__global__ void top8_reduce_kernel(const float* vals,const int32_t* ids,float* out,int32_t* outid,
    uint64_t* peer0,uint64_t* peer1,const uint64_t* local0,const uint64_t* local1,
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n, bool use_sleep) {
    constexpr int flag=DualGpuComm::kMaxChunks-1;__shared__ uint32_t seq;
    if(!threadIdx.x)seq=++counter[flag];__syncthreads();
    auto* peer=(seq&1)?peer1:peer0;const auto* local=(seq&1)?local1:local0;auto* pf=(seq&1)?pf1:pf0;const auto* lf=(seq&1)?lf1:lf0;
    for(int r=threadIdx.x;r<n;r+=blockDim.x)for(int k=0;k<8;++k)peer[r*8+k]=tree_pack(vals[r*8+k],uint32_t(ids[r*8+k]));
    __threadfence_system();__syncthreads();if(!threadIdx.x){st_release_sys_u32(pf+flag,seq);while(ld_acquire_sys_u32(lf+flag)<seq){ if (use_sleep) __nanosleep(64); }}__syncthreads();
    for(int r=threadIdx.x;r<n;r+=blockDim.x){float v[8];int id[8];for(int k=0;k<8;++k){v[k]=vals[r*8+k];id[k]=ids[r*8+k];}
        for(int k=0;k<8;++k){uint64_t z=local[r*8+k];float x=__uint_as_float(uint32_t(z>>32));int tok=int(uint32_t(z));
            #pragma unroll
            for(int j=0;j<8;++j)if(x>v[j] || (x==v[j] && tok<id[j])){float oldv=v[j];int oldid=id[j];v[j]=x;id[j]=tok;x=oldv;tok=oldid;}}
        for(int k=0;k<8;++k){out[r*8+k]=v[k];outid[r*8+k]=id[k];}}
}

__global__ void top64_reduce_kernel(const float* vals,const int32_t* ids,float* out,int32_t* outid,
    uint64_t* peer0,uint64_t* peer1,const uint64_t* local0,const uint64_t* local1,
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n,bool use_sleep) {
    constexpr int flag=DualGpuComm::kMaxChunks-1; __shared__ uint32_t seq;
    if (!threadIdx.x) seq=++counter[flag]; __syncthreads();
    auto* peer=(seq&1)?peer1:peer0; const auto* local=(seq&1)?local1:local0;
    auto* pf=(seq&1)?pf1:pf0; const auto* lf=(seq&1)?lf1:lf0;
    for(int i=threadIdx.x;i<n*64;i+=blockDim.x) peer[i]=tree_pack(vals[i],uint32_t(ids[i]));
    __threadfence_system(); __syncthreads();
    if(!threadIdx.x){st_release_sys_u32(pf+flag,seq);while(ld_acquire_sys_u32(lf+flag)<seq){if(use_sleep)__nanosleep(64);}} __syncthreads();
    for(int r=threadIdx.x;r<n;r+=blockDim.x) {
        int a=0,b=0;
        for(int k=0;k<64;++k){
            float av=a<64?vals[r*64+a]:-INFINITY; int ai=a<64?ids[r*64+a]:-1;
            uint64_t z=b<64?local[r*64+b]:0; float bv=b<64?__uint_as_float(uint32_t(z>>32)):-INFINITY; int bi=b<64?int(uint32_t(z)):-1;
            bool take=a<64 && (b>=64 || (ai>=0 && (bi<0 || av>bv || (av==bv && ai<bi))));
            out[r*64+k]=take?av:bv; outid[r*64+k]=take?ai:bi; if(take)++a;else ++b;
        }
    }
    // Both peers must finish reading before either reuses a scalar slot.
    __syncthreads();
    if(!threadIdx.x){
        __threadfence_system();
        st_release_sys_u32(pf+flag,seq+1);
        while(ld_acquire_sys_u32(lf+flag)<seq+1){if(use_sleep)__nanosleep(64);}
        counter[flag]=seq+1;
    }
}

} // namespace

void launch_p2p_barrier_2gpu(DualGpuComm& comm, int rank, cudaStream_t stream) {
    p2p_barrier_kernel<<<1, 1, 0, stream>>>(comm.barrier_seq[rank], comm.barrier_flags[1-rank], comm.barrier_flags[rank]);
    CUDA_CHECK(cudaGetLastError());
}

void launch_allreduce_bf16_2gpu(
    const DualGpuComm& comm,
    int rank,
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out,
    int num_elems,
    cudaStream_t stream) {
    const int kFixedBlocks = comm.ar_blocks;
    constexpr int kThreads = 256;
    const int peer = 1 - rank;
    const int num_vec8 = num_elems / 8;
    allreduce_bf16_2gpu_kernel<<<kFixedBlocks, kThreads, 0, stream>>>(
        local_in, out,
        comm.recv_buf[peer][0], comm.recv_buf[peer][1],
        comm.recv_buf[rank][0], comm.recv_buf[rank][1],
        comm.recv_flags[peer][0], comm.recv_flags[peer][1],
        comm.recv_flags[rank][0], comm.recv_flags[rank][1],
        comm.dev_seq_counter[rank],
        num_vec8, !comm.p2p_enabled);
}

void launch_allreduce_f32_zero_to_bf16_2gpu(const DualGpuComm& c, int rank, float* a, __nv_bfloat16* out, int n, cudaStream_t stream) {
    const int blocks=c.ar_blocks, threads=256; int p=1-rank, v=n/8;
    #define FUSED_ARGS a,out,c.recv_buf[p][0],c.recv_buf[p][1],c.recv_buf[rank][0],c.recv_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],v,!c.p2p_enabled
    if ((v+blocks-1)/blocks <= 3*threads) allreduce_f32_zero_kernel<3><<<blocks,threads,0,stream>>>(FUSED_ARGS);
    else if ((v+blocks-1)/blocks <= 5*threads) allreduce_f32_zero_kernel<5><<<blocks,threads,0,stream>>>(FUSED_ARGS);
    else allreduce_f32_zero_kernel<0><<<blocks,threads,0,stream>>>(FUSED_ARGS);
    #undef FUSED_ARGS
}

void launch_reduce_w2_slots_to_bf16(const float* slots,const uint8_t* masks,__nv_bfloat16* out,int n,cudaStream_t stream) {
    int v=n/8; if(v) reduce_w2_slots_kernel<<<(v+255)/256,256,0,stream>>>(slots,masks,out,v);
}
void launch_allreduce_w2_slots_to_bf16_2gpu(const DualGpuComm& c,int rank,const float* slots,const uint8_t* masks,__nv_bfloat16* out,int n,cudaStream_t stream) {
    int p=1-rank, blocks=c.ar_blocks;
    #define W2_ARGS slots,masks,out,c.recv_buf[p][0],c.recv_buf[p][1],c.recv_buf[rank][0],c.recv_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],n/8,!c.p2p_enabled
    if ((n/8+blocks-1)/blocks<=3*256) allreduce_w2_slots_kernel<3><<<blocks,256,0,stream>>>(W2_ARGS);
    else if ((n/8+blocks-1)/blocks<=5*256) allreduce_w2_slots_kernel<5><<<blocks,256,0,stream>>>(W2_ARGS);
    else allreduce_w2_slots_kernel<0><<<blocks,256,0,stream>>>(W2_ARGS);
    #undef W2_ARGS
}

void launch_allreduce_wo_sconv_2gpu(const DualGpuComm& c,int rank,const __nv_bfloat16* in,const __nv_bfloat16* w,__nv_bfloat16* hist,const int32_t* cu,const int32_t* ids,const int32_t* starts,const int16_t* lag,__nv_bfloat16* out,int B,int stride,cudaStream_t stream){
    int p=1-rank;allreduce_wo_sconv_kernel<<<32,256,0,stream>>>(in,w,hist,cu,ids,starts,lag,out,B,stride,c.recv_buf[p][0],c.recv_buf[p][1],c.recv_buf[rank][0],c.recv_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],!c.p2p_enabled);
}

void launch_argmax_reduce_2gpu(
    const DualGpuComm& comm,
    int rank,
    const float* local_max_val,
    const int32_t* local_max_id,
    int32_t* global_max_id,
    int num_tokens,
    cudaStream_t stream) {
    const int peer = 1 - rank;
    argmax_reduce_2gpu_kernel<<<1, 128, 0, stream>>>(
        local_max_val, local_max_id, global_max_id,
        comm.scalar_buf[peer][0], comm.scalar_buf[peer][1],
        comm.scalar_buf[rank][0], comm.scalar_buf[rank][1],
        comm.recv_flags[peer][0], comm.recv_flags[peer][1],
        comm.recv_flags[rank][0], comm.recv_flags[rank][1],
        comm.dev_seq_counter[rank],
        num_tokens, !comm.p2p_enabled);
}

void launch_top4_lse_reduce_2gpu(const DualGpuComm& c,int rank,const float* v,const int32_t* id,const float* m,const float* sum,float* out,int32_t* outid,int n,cudaStream_t stream) {
    int peer=1-rank; top4_lse_reduce_kernel<<<1,128,0,stream>>>(v,id,m,sum,out,outid,c.scalar_buf[peer][0],c.scalar_buf[peer][1],c.scalar_buf[rank][0],c.scalar_buf[rank][1],c.recv_flags[peer][0],c.recv_flags[peer][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],n,!c.p2p_enabled);
}

void launch_top64_reduce_2gpu(const DualGpuComm& c,int rank,const float* v,const int32_t* id,float* out,int32_t* outid,int n,cudaStream_t stream) {
    int p=1-rank;
    for(int base=0;base<n;base+=64){int count=(n-base<64)?n-base:64;
        top64_reduce_kernel<<<1,128,0,stream>>>(v+base*64,id+base*64,out+base*64,outid+base*64,c.scalar_buf[p][0],c.scalar_buf[p][1],c.scalar_buf[rank][0],c.scalar_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],count,!c.p2p_enabled);
    }
}

void launch_top8_reduce_2gpu(const DualGpuComm& c,int rank,const float* v,const int32_t* id,float* out,int32_t* outid,int n,cudaStream_t stream) {
    int p=1-rank;top8_reduce_kernel<<<1,128,0,stream>>>(v,id,out,outid,c.scalar_buf[p][0],c.scalar_buf[p][1],c.scalar_buf[rank][0],c.scalar_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],n,!c.p2p_enabled);
}

} // namespace i2m

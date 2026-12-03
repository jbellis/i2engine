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
    int num_vec8) {

    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        // Every block reads the same seq counter; block 0 increments at the end?
        // Careful: block 0 might finish before another block reads seq_counter!
        // Instead, read *seq_counter + 1 here, and let a tiny post-sync or dedicated
        // atomicAdd? No: each block can just know seq = (*seq_counter) + 1 if we
        // advance seq_counter safely, OR better: use seq_counter[blockIdx.x] per block?
        // Wait: num_blocks may vary across calls! Simplest & 100% race-free:
        // keep a 1-element bump in a separate tiny step OR wait until ALL blocks finish?
        // Actually even simpler: blockIdx.x == 0 advances seq_counter AFTER waiting?
        // No, other blocks could still be starting!
        // Solution: store per-chunk sequence counter in local_flags[0/1] itself, OR
        // pass seq via a 1-thread bump kernel, OR read *seq_counter in ALL blocks?
        // Wait: if we have a single global seq_counter, we can only increment it once
        // ALL blocks have read it. Instead, we keep per-block counters? No, simpler:
        // Wait: if we always launch a fixed grid (e.g. <= 32 blocks), or even better:
        // each block increments its OWN counter `block_seq[blockIdx.x]`? Still depends on grid size!
        // Wait: why not just use a 1-warp cooperative counter OR increment `*seq_counter`
        // BEFORE launching? No, CUDA Graph captures host arguments!
        // In CUDA Graph, if we have a 1-thread bump or use `local_flags[slot][bid]` itself:
        // Wait: `local_flags[slot][bid]` IS ALREADY per-block, monotonically increasing,
        // and initialized to 0! What if grid size changes between calls?
        // If we ALWAYS launch a fixed number of blocks `kFixedBlocks = 16` (or 32), then
        // EVERY block `bid` participates in EVERY call, so `seq_counter[bid]` is ALWAYS
        // incremented by exactly 1 on every call on both GPUs!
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
    const int chunk_start = (num_vec8 * blockIdx.x) / total_chunks;
    const int chunk_end = (num_vec8 * (blockIdx.x + 1)) / total_chunks;

    const int4* in_v = reinterpret_cast<const int4*>(local_in);
    int4* peer_v = reinterpret_cast<int4*>(peer_recv);

    // 1. Push local slice to peer via coalesced 128-bit posted writes
    for (int i = chunk_start + threadIdx.x; i < chunk_end; i += blockDim.x) {
        peer_v[i] = in_v[i];
    }
    __syncthreads();

    // 2. Fence system-wide and signal peer's block flag
    if (threadIdx.x == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_flags + blockIdx.x, seq);
        // 3. Wait for peer's push into our local_recv[slot]
        while (ld_acquire_sys_u32(local_flags + blockIdx.x) < seq) {
            // spin locally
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

template<bool Cache>
__global__ void allreduce_f32_zero_kernel(float* accum, __nv_bfloat16* out,
    __nv_bfloat16* peer0, __nv_bfloat16* peer1, const __nv_bfloat16* recv0, const __nv_bfloat16* recv1,
    uint32_t* pf0, uint32_t* pf1, const uint32_t* lf0, const uint32_t* lf1, uint32_t* counter, int n) {
    __shared__ uint32_t seq;
    if (!threadIdx.x) seq = ++counter[blockIdx.x];
    __syncthreads();
    auto* peer = reinterpret_cast<int4*>((seq & 1) ? peer1 : peer0);
    const auto* recv = reinterpret_cast<const int4*>((seq & 1) ? recv1 : recv0);
    auto* pf = (seq & 1) ? pf1 : pf0;
    const auto* lf = (seq & 1) ? lf1 : lf0;
    auto* output = reinterpret_cast<int4*>(out);
    int start = n * blockIdx.x / gridDim.x, end = n * (blockIdx.x + 1) / gridDim.x;
    int4 saved[4]; int j = 0;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x, ++j) {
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
    if (!threadIdx.x) { st_release_sys_u32(pf+blockIdx.x,seq); while(ld_acquire_sys_u32(lf+blockIdx.x)<seq) {} }
    __syncthreads(); j = 0;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x, ++j) {
        int4 a = Cache ? saved[j] : output[i], b = recv[i], z;
        auto* av = reinterpret_cast<__nv_bfloat162*>(&a); auto* bv = reinterpret_cast<__nv_bfloat162*>(&b); auto* zv = reinterpret_cast<__nv_bfloat162*>(&z);
        #pragma unroll
        for (int k=0;k<4;++k) { float2 x=__bfloat1622float2(av[k]), y=__bfloat1622float2(bv[k]); zv[k]=__float22bfloat162_rn(make_float2(x.x+y.x,x.y+y.y)); }
        output[i]=z;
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
    int num_tokens) {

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
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_flags + kFlagSlot, seq);
        while (ld_acquire_sys_u32(local_flags + kFlagSlot) < seq) {}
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
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n) {
    constexpr int flag=DualGpuComm::kMaxChunks-1; __shared__ uint32_t seq;
    if(threadIdx.x==0) {seq=++counter[flag];} __syncthreads();
    uint64_t* peer=(seq&1)?peer1:peer0; const uint64_t* local=(seq&1)?local1:local0;
    uint32_t* pf=(seq&1)?pf1:pf0; const uint32_t* lf=(seq&1)?lf1:lf0;
    for(int r=threadIdx.x;r<n;r+=blockDim.x) { for(int k=0;k<4;++k) peer[r*5+k]=tree_pack(val[r*4+k],uint32_t(ids[r*4+k])); peer[r*5+4]=tree_pack(lmax[r],__float_as_uint(lsum[r])); }
    __threadfence_system(); __syncthreads(); if(threadIdx.x==0) {st_release_sys_u32(pf+flag,seq); while(ld_acquire_sys_u32(lf+flag)<seq) {}} __syncthreads();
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
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n) {
    constexpr int flag=DualGpuComm::kMaxChunks-1;__shared__ uint32_t seq;
    if(!threadIdx.x)seq=++counter[flag];__syncthreads();
    auto* peer=(seq&1)?peer1:peer0;const auto* local=(seq&1)?local1:local0;auto* pf=(seq&1)?pf1:pf0;const auto* lf=(seq&1)?lf1:lf0;
    for(int r=threadIdx.x;r<n;r+=blockDim.x)for(int k=0;k<8;++k)peer[r*8+k]=tree_pack(vals[r*8+k],uint32_t(ids[r*8+k]));
    __threadfence_system();__syncthreads();if(!threadIdx.x){st_release_sys_u32(pf+flag,seq);while(ld_acquire_sys_u32(lf+flag)<seq){}}__syncthreads();
    for(int r=threadIdx.x;r<n;r+=blockDim.x){float v[8];int id[8];for(int k=0;k<8;++k){v[k]=vals[r*8+k];id[k]=ids[r*8+k];}
        for(int k=0;k<8;++k){uint64_t z=local[r*8+k];float x=__uint_as_float(uint32_t(z>>32));int tok=int(uint32_t(z));
            for(int j=0;j<8;++j)if(x>v[j] || (x==v[j] && tok<id[j])){for(int t=7;t>j;--t){v[t]=v[t-1];id[t]=id[t-1];}v[j]=x;id[j]=tok;break;}}
        for(int k=0;k<8;++k){out[r*8+k]=v[k];outid[r*8+k]=id[k];}}
}

} // namespace

void launch_allreduce_bf16_2gpu(
    const DualGpuComm& comm,
    int rank,
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out,
    int num_elems,
    cudaStream_t stream) {
    constexpr int kFixedBlocks = 16;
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
        num_vec8);
}

void launch_allreduce_f32_zero_to_bf16_2gpu(const DualGpuComm& c, int rank, float* a, __nv_bfloat16* out, int n, cudaStream_t stream) {
    constexpr int blocks=16, threads=256; int p=1-rank, v=n/8;
    #define FUSED_ARGS a,out,c.recv_buf[p][0],c.recv_buf[p][1],c.recv_buf[rank][0],c.recv_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],v
    if ((v+blocks-1)/blocks <= 4*threads) allreduce_f32_zero_kernel<true><<<blocks,threads,0,stream>>>(FUSED_ARGS);
    else allreduce_f32_zero_kernel<false><<<blocks,threads,0,stream>>>(FUSED_ARGS);
    #undef FUSED_ARGS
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
        num_tokens);
}

void launch_top4_lse_reduce_2gpu(const DualGpuComm& c,int rank,const float* v,const int32_t* id,const float* m,const float* sum,float* out,int32_t* outid,int n,cudaStream_t stream) {
    int peer=1-rank; top4_lse_reduce_kernel<<<1,128,0,stream>>>(v,id,m,sum,out,outid,c.scalar_buf[peer][0],c.scalar_buf[peer][1],c.scalar_buf[rank][0],c.scalar_buf[rank][1],c.recv_flags[peer][0],c.recv_flags[peer][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],n);
}

void launch_top8_reduce_2gpu(const DualGpuComm& c,int rank,const float* v,const int32_t* id,float* out,int32_t* outid,int n,cudaStream_t stream) {
    int p=1-rank;top8_reduce_kernel<<<1,128,0,stream>>>(v,id,out,outid,c.scalar_buf[p][0],c.scalar_buf[p][1],c.scalar_buf[rank][0],c.scalar_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],n);
}

} // namespace i2m

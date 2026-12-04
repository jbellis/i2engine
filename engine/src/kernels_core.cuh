#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace i2m {
using bf16 = __nv_bfloat16;
void launch_embed_rmsnorm(const int32_t*, const bf16*, const bf16*, bf16*, int,int,float,cudaStream_t);
void launch_rmsnorm(const bf16*,const bf16*,bf16*,int,int,float,cudaStream_t);
// stack contains num_completed contiguous [T,H] sources. A final source is
// included iff partial or addend is non-null; it is their FP32 sum.
void launch_attn_res_mix(const bf16* stack,int num_completed,const bf16* partial,const bf16* addend,const float* queries,const bf16* norm_gammas,bf16* out_bf16,float* out_f32,float eps,bool normalize_values,int num_queries,int T,int H,cudaStream_t);
void launch_attn_res_bank_mix4(const bf16*,const float*,float*,int T,int H,cudaStream_t);
void launch_bank_weights(const bf16*,const float*,float*,float*,int,int,cudaStream_t);
void launch_pair_bank(const float*,const bf16*,const float*,bf16*,int,int,int,int,float,cudaStream_t);
void launch_blend_bank(const float*,const bf16*,const float*,const float*,const bf16*,bf16*,int,int,int,int,int,float,cudaStream_t);
// dest_S is 1 (broadcast) or S; gamma_S is 1 or S.
void launch_loop_pair_rmsnorm(const float*,const float*,bf16*,int S,int dest_S,int T,int H,float,cudaStream_t);
void launch_loop_blend_rmsnorm(const float*,const float*,const float*,const bf16*,bf16*,int S,int dest_S,int gamma_S,int T,int H,float,cudaStream_t);
// hist is [B,hist_stride,C]. Positions in a batch must be unique per
// sequence and the ring must retain all positions needed until this call ends.
void launch_sconv_static(const bf16*,const bf16*,bf16*,const int32_t*,const int32_t*,bf16*,int T,int C,int hist_stride,const bf16* addend,const bf16* residual,cudaStream_t);
void launch_sconv_dynamic(const bf16*,const bf16*,const bf16*,bf16*,const int32_t*,const int32_t*,bf16*,int T,int C,int heads,int hist_stride,cudaStream_t);
// qside row layout [Q,R,gate,sink,padding,K,V]; output gate and sink are optional.
void launch_q_r_clip_tau(const bf16* qside,const bf16* q_scale,const bf16* r_scale,const int32_t* pos,bf16* q,bf16* r,bf16* gate,bf16* sink,int T,int heads,bool global,cudaStream_t,bf16* k_out=nullptr,bf16* v_out=nullptr,int kv_heads=0);
void launch_k_clip_v_norm_store_kv(const bf16*,const bf16*,const int32_t*,const int32_t*,bf16*,bf16*,int T,int heads,int cache_stride,int window_cap,cudaStream_t);
void launch_router_topk(const float*,const float*,int32_t*,float*,int T,float route_scale,cudaStream_t);
void launch_logit_softcap_argmax(const bf16*,float*,int32_t*,float*,int T,int local_vocab,int vocab_offset,int unpadded_vocab_size,float softcap,cudaStream_t);
}

namespace i2m {
struct SamplingRow {
    int row;
    float temp, lse, tau, mass;
    int cut;
    uint64_t seed, pos;
    int excluded[8];
    int num_excluded;
};
void launch_sampling_lse(const bf16*, const SamplingRow*, float*, int, int, int, int, float, float*, cudaStream_t, const int32_t* = nullptr);
void launch_sampling_probe(const bf16*, const SamplingRow*, float*, int, int, int, int, float, cudaStream_t);
void launch_sampling_gather_z(const bf16*, const SamplingRow*, const int*, float*, int, int, int, int, float, cudaStream_t);
void launch_sampling_gather(const bf16*, const SamplingRow*, const int*, float*, int, int, int, int, float, cudaStream_t);
void launch_sampling_gumbel(const bf16*, const SamplingRow*, float*, int32_t*, int, int, int, int, float, float*, int32_t*, cudaStream_t);
}

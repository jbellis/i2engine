#include "dfly2.hpp"
#include "cublas_helpers.cuh"
#include "comm.cuh"
#include "tree_kernels.cuh"
#include "kernels_core.cuh"
#include "safetensors.hpp"
#include "fp4_fp8_ptx.cuh"
#include <cuda_fp8.h>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <cmath>

namespace i2m {
namespace {
__global__ void fp8_pack_rows(const __nv_bfloat16* src,uint8_t* dst,float* scales,float* scales448,int N,int K) {
    int n=blockIdx.x,t=threadIdx.x; __shared__ float a[256]; float v=0.f;
    if(n<N) for(int k=t;k<K;k+=256) v=fmaxf(v,fabsf(__bfloat162float(src[size_t(n)*K+k])));
    a[t]=v; __syncthreads();
    for(int s=128;s;s>>=1){if(t<s)a[t]=fmaxf(a[t],a[t+s]);__syncthreads();}
    float scale=n<N?fmaxf(a[0]/448.f,1e-12f):0.f;
    if(!t){scales[n]=scale;scales448[n]=scale*448.f;}
    for(int k=t;k<K;k+=256) dst[size_t(n)*K+k]=n<N?__nv_fp8_e4m3(fmaxf(-448.f,fminf(448.f,__bfloat162float(src[size_t(n)*K+k])/scale))).__x:0;
}
template<int BM> __global__ void fp8_gemv(const __nv_bfloat16* A,const uint8_t* W,const float* scales,__nv_bfloat16* C,int M,int N,int K) {
    int lane=threadIdx.x%32,n=blockIdx.x*4+threadIdx.x/32,m0=blockIdx.y*BM;
    if(n>=N) return;
    float acc[BM]={};
    for(int k=lane*16;k<K;k+=512) {
        uint4 w=__ldg(reinterpret_cast<const uint4*>(W+size_t(n)*K+k));
        __half2 h[8];
        fp8x4_e4m3_to_half2x2(w.x,h[0],h[1]);fp8x4_e4m3_to_half2x2(w.y,h[2],h[3]);
        fp8x4_e4m3_to_half2x2(w.z,h[4],h[5]);fp8x4_e4m3_to_half2x2(w.w,h[6],h[7]);
        float2 wf[8];
        #pragma unroll
        for(int j=0;j<8;++j) wf[j]=__half22float2(h[j]);
        #pragma unroll
        for(int m=0;m<BM;++m) {
            int mr=min(m0+m,M-1);
            const int4* xp=reinterpret_cast<const int4*>(A+size_t(mr)*K+k);
            int4 x0=__ldg(xp),x1=__ldg(xp+1);
            unsigned words[8]={unsigned(x0.x),unsigned(x0.y),unsigned(x0.z),unsigned(x0.w),unsigned(x1.x),unsigned(x1.y),unsigned(x1.z),unsigned(x1.w)};
            #pragma unroll
            for(int j=0;j<8;++j) {
                __nv_bfloat162 pair=*reinterpret_cast<__nv_bfloat162*>(&words[j]);
                float2 xf=__bfloat1622float2(pair);
                acc[m]=fmaf(wf[j].x,xf.x,acc[m]);acc[m]=fmaf(wf[j].y,xf.y,acc[m]);
            }
        }
    }
    #pragma unroll
    for(int m=0;m<BM;++m){for(int d=16;d;d>>=1)acc[m]+=__shfl_down_sync(0xffffffff,acc[m],d);if(!lane && m0+m<M) C[size_t(m0+m)*N+n]=__float2bfloat16(acc[m]*scales[n]);}
}
__global__ void fp8_amax(const __nv_bfloat16* x,int n,unsigned* out) {
    float a=0.f;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n/8;i+=gridDim.x*blockDim.x) {
        int4 v=__ldg(reinterpret_cast<const int4*>(x)+i);
        unsigned words[4]={unsigned(v.x),unsigned(v.y),unsigned(v.z),unsigned(v.w)};
        #pragma unroll
        for(int j=0;j<4;++j){float2 f=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&words[j]));a=fmaxf(a,fmaxf(fabsf(f.x),fabsf(f.y)));}
    }
    for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_down_sync(0xffffffff,a,d));
    __shared__ float warp_max[8]; int lane=threadIdx.x%32,warp=threadIdx.x/32;
    if(!lane)warp_max[warp]=a;__syncthreads();
    if(!warp){a=lane<8?warp_max[lane]:0.f;for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_down_sync(0xffffffff,a,d));if(!lane)atomicMax(out,__float_as_uint(a));}
}
__global__ void fp8_quant_act(const __nv_bfloat16* x,uint8_t* out,int M,int Mp,int K,const unsigned* amax,float* scale) {
    float s=fmaxf(__uint_as_float(*amax)/448.f,1e-12f);if(!blockIdx.x&&!threadIdx.x)*scale=s;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<Mp*K/8;i+=gridDim.x*blockDim.x) {
        uint2 packed=make_uint2(0,0);
        if(i<M*K/8){int4 v=__ldg(reinterpret_cast<const int4*>(x)+i);unsigned words[4]={unsigned(v.x),unsigned(v.y),unsigned(v.z),unsigned(v.w)};unsigned bytes[2]={0,0};
            #pragma unroll
            for(int j=0;j<4;++j){float2 f=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&words[j]));unsigned lo=__nv_fp8_e4m3(fmaxf(-448.f,fminf(448.f,f.x/s))).__x;unsigned hi=__nv_fp8_e4m3(fmaxf(-448.f,fminf(448.f,f.y/s))).__x;bytes[j/2]|=(lo|(hi<<8))<<((j%2)*16);}
            packed=make_uint2(bytes[0],bytes[1]);}
        reinterpret_cast<uint2*>(out)[i]=packed;
    }
}
__global__ void fp8_unpack(const __nv_bfloat16* in,__nv_bfloat16* out,const float* scales,int N,int Np) {
    int n=(blockIdx.x*blockDim.x+threadIdx.x)*4,m=blockIdx.y;if(n>=N)return;
    uint2 v=*reinterpret_cast<const uint2*>(in+size_t(m)*Np+n);float4 s=*reinterpret_cast<const float4*>(scales+n);
    __nv_bfloat162 p0=*reinterpret_cast<__nv_bfloat162*>(&v.x),p1=*reinterpret_cast<__nv_bfloat162*>(&v.y);
    float2 f0=__bfloat1622float2(p0),f1=__bfloat1622float2(p1);
    p0=__floats2bfloat162_rn(f0.x*s.x,f0.y*s.y);p1=__floats2bfloat162_rn(f1.x*s.z,f1.y*s.w);
    uint2 r=make_uint2(*reinterpret_cast<unsigned*>(&p0),*reinterpret_cast<unsigned*>(&p1));
    *reinterpret_cast<uint2*>(out+size_t(m)*N+n)=r;
}
}
void DFly2DraftEngine::pack_fp8(Fp8Matrix& w,const __nv_bfloat16* src,int N,int K,cudaStream_t stream) {
    w.N=N;w.N_pad=(N+15)&~15;w.K=K;
    CUDA_CHECK(cudaMalloc(&w.data,size_t(w.N_pad)*K));CUDA_CHECK(cudaMalloc(&w.row_scales,size_t(w.N_pad)*sizeof(float)));CUDA_CHECK(cudaMalloc(&w.row_scales_448,size_t(w.N_pad)*sizeof(float)));
    fp8_pack_rows<<<w.N_pad,256,0,stream>>>(src,w.data,w.row_scales,w.row_scales_448,N,K);CUDA_CHECK(cudaGetLastError());
}
void DFly2DraftEngine::linear_fp8(int M,const __nv_bfloat16* A,const Fp8Matrix& W,__nv_bfloat16* C,CublasCtx& c,cudaStream_t stream,bool defer_row_scale,bool skip_amax) {
    if(M<=8){int bm=M==1?1:M==2?2:M<=4?4:8;dim3 grid((W.N+3)/4,(M+bm-1)/bm);
      if(bm==1)fp8_gemv<1><<<grid,128,0,stream>>>(A,W.data,W.row_scales,C,M,W.N,W.K);
      else if(bm==2)fp8_gemv<2><<<grid,128,0,stream>>>(A,W.data,W.row_scales,C,M,W.N,W.K);
      else if(bm==4)fp8_gemv<4><<<grid,128,0,stream>>>(A,W.data,W.row_scales,C,M,W.N,W.K);
      else fp8_gemv<8><<<grid,128,0,stream>>>(A,W.data,W.row_scales,C,M,W.N,W.K);
    } else {int mp=(M+15)&~15;
      if(!skip_amax){CUDA_CHECK(cudaMemsetAsync(d_fp8_act_amax_,0,sizeof(unsigned),stream));
      fp8_amax<<<std::min(64,(M*W.K/8+255)/256),256,0,stream>>>(A,M*W.K,d_fp8_act_amax_);}
      fp8_quant_act<<<std::min(256,(mp*W.K/8+255)/256),256,0,stream>>>(A,fp8_act_buf_,M,mp,W.K,d_fp8_act_amax_,d_fp8_act_scale_);
      struct TuneGuard { CublasCtx& c; bool saved; ~TuneGuard(){c.enable_autotune=saved;} } guard{c,c.enable_autotune};
      if(fp8_autotune_) c.enable_autotune=true;
      if(defer_row_scale && W.N!=W.N_pad) throw std::invalid_argument("padded FP8 direct output");
      bf16* output=defer_row_scale?C:fp8_out_buf_;
      if(!c.gemm_fp8_nt(mp,W.N_pad,W.K,fp8_act_buf_,W.K,W.data,W.K,output,W.N_pad,d_fp8_act_scale_,d_fp8_inv448_,fp8_autotune_))throw std::runtime_error("DFly2 FP8 matmul unavailable");
      if(!defer_row_scale) fp8_unpack<<<dim3((W.N/4+255)/256,M),256,0,stream>>>(fp8_out_buf_,C,W.row_scales_448,W.N,W.N_pad);
    } CUDA_CHECK(cudaGetLastError());
}
void dfly2_test_fp8_linear(const __nv_bfloat16* W,const __nv_bfloat16* A,__nv_bfloat16* C,int M,int N,int K,cudaStream_t stream) {
    int device;CUDA_CHECK(cudaGetDevice(&device)); CublasCtx c;c.init(device,stream);
    DFly2DraftEngine engine;engine.device_=device;
    engine.pack_fp8(engine.fp8_eh_proj_,W,N,K,stream);
    int mp=(M+15)&~15,np=(N+15)&~15;
    CUDA_CHECK(cudaMalloc(&engine.fp8_act_buf_,size_t(mp)*K));CUDA_CHECK(cudaMalloc(&engine.fp8_out_buf_,size_t(mp)*np*sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&engine.d_fp8_inv448_,sizeof(float)));CUDA_CHECK(cudaMalloc(&engine.d_fp8_act_scale_,sizeof(float)));CUDA_CHECK(cudaMalloc(&engine.d_fp8_act_amax_,sizeof(unsigned)));
    float inv=1.f/448.f;CUDA_CHECK(cudaMemcpyAsync(engine.d_fp8_inv448_,&inv,sizeof(inv),cudaMemcpyHostToDevice,stream));
    engine.linear_fp8(M,A,engine.fp8_eh_proj_,C,c,stream);CUDA_CHECK(cudaStreamSynchronize(stream));c.destroy(device);
}
namespace {
struct Spec { const char* name; std::vector<int64_t> shape; int axis; };
const std::vector<Spec>& specs() {
    static const std::vector<Spec> result = {
        {"hidden_correction.attention.block_gate.weight", {24, 4608}, 0},
        {"hidden_correction.attention.block_gate_bias", {24, 16}, 0},
        {"hidden_correction.attention.block_rel_bias", {24, 16}, 0},
        {"hidden_correction.attention.block_sink", {24}, 0},
        {"hidden_correction.attention.k_blk_proj.weight", {1024, 4608}, 0},
        {"hidden_correction.attention.o_proj.weight", {2304, 3072}, 1},
        {"hidden_correction.attention.q_in.weight", {3072, 4608}, 0},
        {"hidden_correction.attention.q_scale", {24, 128}, 0},
        {"hidden_correction.attention.r_in.weight", {384, 4608}, 0},
        {"hidden_correction.attention.r_scale", {24, 16}, 0},
        {"hidden_correction.attention.rel_logits_proj", {16, 1024}, -1},
        {"hidden_correction.attention.v_blk_proj.weight", {1024, 4608}, 0},
        {"hidden_correction.down_proj.weight", {2304, 2304}, 1},
        {"hidden_correction.embed_norm.weight", {2304}, -1},
        {"hidden_correction.gate_proj.weight", {2304, 4608}, 0},
        {"hidden_correction.hidden_norm.weight", {2304}, -1},
        {"hidden_correction.up_proj.weight", {2304, 4608}, 0},
        {"layers.0.input_layernorm.weight", {2304}, -1},
        {"layers.0.mlp.down_proj.weight", {2304, 8192}, 1},
        {"layers.0.mlp.gate_proj.weight", {8192, 2304}, 0},
        {"layers.0.mlp.up_proj.weight", {8192, 2304}, 0},
        {"layers.0.post_attention_layernorm.weight", {2304}, -1},
        {"layers.0.self_attn.attn_sink_proj.weight", {24, 2304}, 0},
        {"layers.0.self_attn.gate_attn.weight", {3072, 2304}, 0},
        {"layers.0.self_attn.intra_rel_bias", {24, 31}, 0},
        {"layers.0.self_attn.q_scale", {24, 128}, 0},
        {"layers.0.self_attn.r_scale", {24, 16}, 0},
        {"layers.0.self_attn.rel_logits_proj", {16, 1024}, -1},
        {"layers.0.self_attn.wk_dv.weight", {1024, 2304}, 0},
        {"layers.0.self_attn.wo_ud.weight", {2304, 3072}, 1},
        {"layers.0.self_attn.wq_du.weight", {3072, 2304}, 0},
        {"layers.0.self_attn.wr_du.weight", {384, 2304}, 0},
        {"layers.0.self_attn.wv_dv.weight", {1024, 2304}, 0},
        {"layers.1.input_layernorm.weight", {2304}, -1},
        {"layers.1.mlp.down_proj.weight", {2304, 8192}, 1},
        {"layers.1.mlp.gate_proj.weight", {8192, 2304}, 0},
        {"layers.1.mlp.up_proj.weight", {8192, 2304}, 0},
        {"layers.1.post_attention_layernorm.weight", {2304}, -1},
        {"layers.1.self_attn.attn_sink_proj.weight", {24, 2304}, 0},
        {"layers.1.self_attn.gate_attn.weight", {3072, 2304}, 0},
        {"layers.1.self_attn.intra_rel_bias", {24, 31}, 0},
        {"layers.1.self_attn.q_scale", {24, 128}, 0},
        {"layers.1.self_attn.r_scale", {24, 16}, 0},
        {"layers.1.self_attn.rel_logits_proj", {16, 1024}, -1},
        {"layers.1.self_attn.wk_dv.weight", {1024, 2304}, 0},
        {"layers.1.self_attn.wo_ud.weight", {2304, 3072}, 1},
        {"layers.1.self_attn.wq_du.weight", {3072, 2304}, 0},
        {"layers.1.self_attn.wr_du.weight", {384, 2304}, 0},
        {"layers.1.self_attn.wv_dv.weight", {1024, 2304}, 0},
        {"layers.2.input_layernorm.weight", {2304}, -1},
        {"layers.2.mlp.down_proj.weight", {2304, 8192}, 1},
        {"layers.2.mlp.gate_proj.weight", {8192, 2304}, 0},
        {"layers.2.mlp.up_proj.weight", {8192, 2304}, 0},
        {"layers.2.post_attention_layernorm.weight", {2304}, -1},
        {"layers.2.self_attn.attn_sink_proj.weight", {24, 2304}, 0},
        {"layers.2.self_attn.gate_attn.weight", {3072, 2304}, 0},
        {"layers.2.self_attn.intra_rel_bias", {24, 31}, 0},
        {"layers.2.self_attn.q_scale", {24, 128}, 0},
        {"layers.2.self_attn.r_scale", {24, 16}, 0},
        {"layers.2.self_attn.rel_logits_proj", {16, 1024}, -1},
        {"layers.2.self_attn.wk_dv.weight", {1024, 2304}, 0},
        {"layers.2.self_attn.wo_ud.weight", {2304, 3072}, 1},
        {"layers.2.self_attn.wq_du.weight", {3072, 2304}, 0},
        {"layers.2.self_attn.wr_du.weight", {384, 2304}, 0},
        {"layers.2.self_attn.wv_dv.weight", {1024, 2304}, 0},
        {"mask_embedding", {2304}, -1},
        {"mtp_fusion.eh_proj.weight", {2304, 4608}, -1},
        {"mtp_fusion.enorm.weight", {2304}, -1},
        {"mtp_fusion.gate", {2304}, -1},
        {"mtp_fusion.hnorm.weight", {2304}, -1},
        {"norm.weight", {2304}, -1},
    };
    return result;
}
}
DFly2Weights::~DFly2Weights() { clear(); }
void DFly2Weights::clear() {
    if (device_ >= 0) {
        CUDA_CHECK(cudaSetDevice(device_));
        for (auto& entry : tensors_) if (entry.second.data) CUDA_CHECK(cudaFree(entry.second.data));
    }
    tensors_.clear();
    device_ = -1;
}
void DFly2Weights::erase(const std::string& name) {
    auto it=tensors_.find(name);
    if(it==tensors_.end()) throw std::out_of_range("missing DFly2 weight: "+name);
    if(it->second.data) CUDA_CHECK(cudaFree(it->second.data));
    tensors_.erase(it);
}
void DFly2Weights::load(const std::string& directory, int device, int tp_size,
                        int tp_rank, cudaStream_t stream) {
    if ((tp_size != 1 && tp_size != 2) || tp_rank < 0 || tp_rank >= tp_size)
        throw std::invalid_argument("invalid DFly2 tensor parallel rank");
    clear();
    SafeTensorsFile file;
    file.open(directory + "/model.safetensors");
    // Validate the entire inventory before allocating anything.
    for (const auto& spec : specs()) {
        const auto& t = file.get(spec.name);
        size_t count = 1;
        for (int64_t d : spec.shape) count *= static_cast<size_t>(d);
        if (t.dtype != "BF16" || t.shape != spec.shape || t.nbytes != count * 2)
            throw std::runtime_error(std::string("invalid DFly2 tensor ") + spec.name);
    }
    device_ = device;
    CUDA_CHECK(cudaSetDevice(device));
    for (const auto& spec : specs()) {
        const auto& source = file.get(spec.name);
        auto& dst = tensors_[spec.name];
        dst.shape = spec.shape;
        if (spec.axis >= 0) dst.shape[spec.axis] /= tp_size;
        size_t count = 1;
        for (int64_t d : dst.shape) count *= static_cast<size_t>(d);
        CUDA_CHECK(cudaMalloc(&dst.data, count * sizeof(__nv_bfloat16)));
        if (spec.axis == 1 && tp_size == 2) {
            const size_t width = static_cast<size_t>(dst.shape[1]) * 2;
            CUDA_CHECK(cudaMemcpy2DAsync(dst.data, width, source.ptr + tp_rank * width,
                                        static_cast<size_t>(spec.shape[1]) * 2, width,
                                        static_cast<size_t>(dst.shape[0]), cudaMemcpyHostToDevice, stream));
        } else {
            size_t offset = spec.axis == 0 ? tp_rank * count * 2 : 0;
            CUDA_CHECK(cudaMemcpyAsync(dst.data, source.ptr + offset, count * 2,
                                       cudaMemcpyHostToDevice, stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
}

#include "sampling_math.hpp"
#include <cmath>

namespace i2m {
namespace {
__device__ float logit_at(const float* a, const float* b, int row, int id,
                          int local_vocab, bool raw) {
    float x = id < local_vocab ? a[size_t(row) * local_vocab + id]
                              : b[size_t(row) * local_vocab + id - local_vocab];
    return raw ? 30.f * tanhf(x / 30.f) : x;
}
__device__ float draft_prob(const int32_t* ids, const float* probs, int row, int v) {
    for (int j = 0; j < 64; ++j) if (ids[row * 64 + j] == v) return probs[row * 64 + j];
    return 0.f;
}
// Serial implementation is intentionally a correctness baseline. All target
// rows are normalized in FP64; ties at the nucleus boundary prefer smaller IDs.
__global__ void verify_kernel(int gamma, int local_vocab, int vocab,
                              const float* logits, const float* peer, bool raw,
                              const int32_t* ids, const int32_t* topids, const float* topq,
                              const float* temp, const float* top_p, const uint64_t* seeds,
                              const uint64_t* steps, int32_t* lengths, int32_t* emitted) {
    const int b = blockIdx.x;
    if (threadIdx.x) return;
    int accepted = 0;
    for (int k = 0; k <= gamma; ++k) {
        int row = b * (gamma + 1) + k;
        float mx = -INFINITY;
        int best = 0;
        for (int v = 0; v < vocab; ++v) {
            float x = logit_at(logits, peer, row, v, local_vocab, raw);
            if (x > mx) { mx = x; best = v; }
        }
        if (temp[b] <= 0) {
            if (k < gamma && best == ids[b * gamma + k]) {
                emitted[b * (gamma + 1) + accepted++] = best;
                continue;
            }
            emitted[b * (gamma + 1) + accepted] = best;
            lengths[b] = accepted + 1;
            return;
        }
        double denom = 0;
        for (int v = 0; v < vocab; ++v)
            denom += exp(double(logit_at(logits, peer, row, v, local_vocab, raw) - mx) / temp[b]);
        float cutoff = -INFINITY;
        int tie_id = vocab - 1;
        if (top_p[b] < 1.f) {
            uint32_t lo = float_to_ordered_u32(-INFINITY), hi = float_to_ordered_u32(mx);
            for (int n = 0; n < 32 && lo < hi; ++n) {
                uint32_t mid = uint32_t((uint64_t(lo) + hi + 1) / 2);
                float threshold = ordered_u32_to_float(mid);
                double mass = 0;
                for (int v = 0; v < vocab; ++v) {
                    float x = logit_at(logits, peer, row, v, local_vocab, raw);
                    if (x >= threshold) mass += exp(double(x - mx) / temp[b]);
                }
                if (mass >= double(top_p[b]) * denom) lo = mid; else hi = mid - 1;
            }
            cutoff = ordered_u32_to_float(lo);
            double mass = 0;
            for (int v = 0; v < vocab; ++v) {
                float x = logit_at(logits, peer, row, v, local_vocab, raw);
                if (x > cutoff) mass += exp(double(x - mx) / temp[b]);
            }
            for (int v = 0; v < vocab; ++v) {
                float x = logit_at(logits, peer, row, v, local_vocab, raw);
                if (x == cutoff) {
                    mass += exp(double(x - mx) / temp[b]);
                    if (mass >= double(top_p[b]) * denom) { tie_id = v; break; }
                }
            }
        }
        double nucleus = 0;
        for (int v = 0; v < vocab; ++v) {
            float x = logit_at(logits, peer, row, v, local_vocab, raw);
            if (x > cutoff || (x == cutoff && v <= tie_id)) nucleus += exp(double(x - mx) / temp[b]);
        }
        if (k < gamma) {
            int d = ids[b * gamma + k];
            float x = logit_at(logits, peer, row, d, local_vocab, raw);
            double p = (x > cutoff || (x == cutoff && d <= tie_id)) ? exp(double(x - mx) / temp[b]) / nucleus : 0;
            float q = draft_prob(topids, topq, b * gamma + k, d);
            if (q > 0 && rng_u01(seeds[b], steps[b], 32 + k) < p / q) {
                emitted[b * (gamma + 1) + accepted++] = d;
                continue;
            }
        }
        double total = 0;
        for (int v = 0; v < vocab; ++v) {
            float x = logit_at(logits, peer, row, v, local_vocab, raw);
            double p = (x > cutoff || (x == cutoff && v <= tie_id)) ? exp(double(x - mx) / temp[b]) / nucleus : 0;
            double q = k < gamma ? draft_prob(topids, topq, b * gamma + k, v) : 0;
            total += fmax(0.0, p - q);
        }
        double threshold = rng_u01(seeds[b], steps[b], 16 + k) * total;
        double cumulative = 0;
        int selected = best;
        for (int v = 0; v < vocab; ++v) {
            float x = logit_at(logits, peer, row, v, local_vocab, raw);
            double p = (x > cutoff || (x == cutoff && v <= tie_id)) ? exp(double(x - mx) / temp[b]) / nucleus : 0;
            double q = k < gamma ? draft_prob(topids, topq, b * gamma + k, v) : 0;
            double mass = fmax(0.0, p - q);
            cumulative += mass;
            if (mass > 0) selected = v;
            if (mass > 0 && cumulative > threshold) break;
        }
        emitted[b * (gamma + 1) + accepted] = selected;
        lengths[b] = accepted + 1;
        return;
    }
}
}
void dfly2_verify_linear_block(int batch, int gamma, int local_vocab, int unpadded_vocab,
                               const float* logits, const float* peer_logits, bool raw_logits,
                               const int32_t* draft_ids, const int32_t* top64_ids, const float* top64_probs,
                               const float* temperatures, const float* top_ps, const uint64_t* seeds,
                               const uint64_t* steps, int32_t* accept_lens, int32_t* emitted_tokens,
                               cudaStream_t stream) {
    if (batch <= 0 || gamma < 1 || gamma > 7 || local_vocab <= 0 || unpadded_vocab <= 0 ||
        unpadded_vocab > local_vocab * (peer_logits ? 2 : 1))
        throw std::invalid_argument("invalid DFly2 verifier dimensions");
    verify_kernel<<<batch, 1, 0, stream>>>(gamma, local_vocab, unpadded_vocab, logits, peer_logits, raw_logits,
        draft_ids, top64_ids, top64_probs, temperatures, top_ps, seeds, steps, accept_lens, emitted_tokens);
    CUDA_CHECK(cudaGetLastError());
}
void dfly2_verify_linear_block_tp2(int batch, int gamma, int local_vocab, int unpadded_vocab,
                                   const float* logits, const float* peer_logits, bool raw_logits,
                                   const int32_t* draft_ids, const int32_t* top64_ids, const float* top64_probs,
                                   const float* temperatures, const float* top_ps, const uint64_t* seeds,
                                   const uint64_t* steps, int32_t* accept_lens, int32_t* emitted_tokens,
                                   DualGpuComm& comm, int rank, cudaStream_t stream) {
    if (!peer_logits || !comm.p2p_enabled || (rank != 0 && rank != 1) ||
        batch <= 0 || gamma < 1 || gamma > 7 || local_vocab <= 0 ||
        unpadded_vocab <= 0 || unpadded_vocab > local_vocab * 2)
        throw std::invalid_argument("DFly2 TP2 verification requires peer access and two valid ranks");
    launch_p2p_barrier_2gpu(comm, rank, stream);
    dfly2_verify_linear_block(batch, gamma, local_vocab, unpadded_vocab,
                              rank == 0 ? logits : peer_logits, rank == 0 ? peer_logits : logits, raw_logits,
                              draft_ids, top64_ids, top64_probs, temperatures, top_ps, seeds, steps,
                              accept_lens, emitted_tokens, stream);
    launch_p2p_barrier_2gpu(comm, rank, stream);
}
}

#include "cublas_helpers.cuh"
#include "kernels_core.cuh"
#include "comm.cuh"
#include "kernels_core.cuh"
namespace i2m {
namespace {
constexpr int kMaxSplits = 32;
__device__ __forceinline__ void dfly_ld4(uint32_t& a,uint32_t& b,uint32_t& c,uint32_t& d,const void* p) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "r"(addr));
}
__device__ __forceinline__ void dfly_ld4_trans(uint32_t& a,uint32_t& b,uint32_t& c,uint32_t& d,const void* p) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "r"(addr));
}
__device__ __forceinline__ void dfly_cp16(void* dst,const void* src) {
    unsigned a=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a),"l"(src) : "memory");
}
__device__ __forceinline__ const uint8_t* dfly_kv_addr(DFly2TargetKvView v,int sid,int j,int kh,int nk,int layer,bool value) {
    if(layer==1) {
        int blk=v.block_table[size_t(sid)*v.max_blocks_per_seq+(j>>5)];
        return v.global_kv_pool+((size_t(blk)*v.global_kv_planes+v.l23_global_layer_idx*2+int(value))*32+(j&31))*nk*128+kh*128;
    }
    const uint8_t* p=layer==0?(value?v.l20_local_v:v.l20_local_k):(value?v.l22_local_v:v.l22_local_k);
    return p+((size_t(sid)*v.local_kv_stride+j%v.local_kv_stride)*nk+kh)*128;
}
template<bool Global> __global__ void dfly_stage_b_attn_mma(const bf16* q,const bf16* rel,DFly2TargetKvView view,
    const int32_t* slots,const int32_t* lengths,int heads,int kvheads,int layer,int splits,float* part,float2* ml) {
    __shared__ __align__(16) bf16 sq[32][136],sk[16][136],sv[16][136];
    __shared__ __align__(16) uint8_t k8[2][16][128],v8[2][16][128];
    int tid=threadIdx.x,warp=tid/32,lane=tid%32,gid=lane/4,tg=lane%4;
    int split=blockIdx.x,b=blockIdx.y/kvheads,kh=blockIdx.y%kvheads,len=lengths[b],sid=slots[b];
    int start=Global?0:max(0,len-1023),total=max(0,len-start);
    int eff=Global?max(1,min(splits,(total+1023)/1024)):splits;
    int j0=start+int(int64_t(total)*split/eff),j1=start+int(int64_t(total)*(split+1)/eff);
    if(Global && eff>1 && total>=eff*32) { int pages=(total+31)/32; j0=int(int64_t(pages)*split/eff)*32; j1=min(total,int(int64_t(pages)*(split+1)/eff)*32); }
    if(split>=eff || j0>=j1) { if(tid<24) {int item=(b*8+tid/3)*heads+kh*3+tid%3; ml[size_t(item)*kMaxSplits+split]=make_float2(-INFINITY,0); } return; }
    for(int i=tid;i<32*16;i+=64) {int row=i/16,col=i%16; uint4 x=make_uint4(0,0,0,0); if(row<24) {int item=(b*8+row/3)*heads+kh*3+row%3; x=*reinterpret_cast<const uint4*>(q+size_t(item)*128+col*8);} *reinterpret_cast<uint4*>(&sq[row][col*8])=bf16x8_to_f16x8(x);}
    __syncthreads();
    float o[16][4]={},m[2]={-INFINITY,-INFINITY},l[2]={}; int rows[2]={warp*16+gid,warp*16+gid+8};
    constexpr float scale=0.08838834764831845f*1.4426950408889634f*kTargetKvKInvScale, log2e=1.4426950408889634f;
    int far=j0; if(Global && !(j0&15) && len-1024>=j0+16 && j1>=j0+16) far=j0+((min(j1,len-1024)-j0)&~15);
    auto issue=[&](int base,int stage) { for(int i=tid;i<128;i+=64) {int row=i/8,col=(i%8)*16; dfly_cp16(&k8[stage][row][col],dfly_kv_addr(view,sid,base+row,kh,kvheads,layer,false)+col); dfly_cp16(&v8[stage][row][col],dfly_kv_addr(view,sid,base+row,kh,kvheads,layer,true)+col); } asm volatile("cp.async.commit_group;" ::: "memory"); };
    if(far>j0) { issue(j0,0); asm volatile("cp.async.wait_group 0;" ::: "memory"); __syncthreads(); }
    for(int base=j0;base<j1;base+=16) {
        bool fast=base<far; int n=min(16,j1-base),stage=((base-j0)/16)&1;
        if(fast && base+16<far) issue(base+16,1-stage);
        for(int i=tid;i<256;i+=64) {int row=i/16,col=(i%16)*8; uint4 k=make_uint4(0,0,0,0),v=k; if(row<n) {const uint8_t* kp=fast?&k8[stage][row][col]:dfly_kv_addr(view,sid,base+row,kh,kvheads,layer,false)+col; const uint8_t* vp=fast?&v8[stage][row][col]:dfly_kv_addr(view,sid,base+row,kh,kvheads,layer,true)+col; k=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(kp)); v=fp8x8_e4m3_to_f16x8(*reinterpret_cast<const uint2*>(vp));} *reinterpret_cast<uint4*>(&sk[row][col])=k; *reinterpret_cast<uint4*>(&sv[row][col])=v; }
        __syncthreads();
        float s[2][4]={};
        for(int d=0;d<128;d+=16) {uint32_t a0,a1,a2,a3,b0,b1,b2,b3; dfly_ld4(a0,a1,a2,a3,&sq[warp*16+lane%16][d+(lane/16)*8]); dfly_ld4(b0,b1,b2,b3,&sk[(lane/16)*8+lane%8][d+((lane/8)%2)*8]); mma_f16_m16n8k16(s[0][0],s[0][1],s[0][2],s[0][3],a0,a1,a2,a3,b0,b1,s[0][0],s[0][1],s[0][2],s[0][3]); mma_f16_m16n8k16(s[1][0],s[1][1],s[1][2],s[1][3],a0,a1,a2,a3,b2,b3,s[1][0],s[1][1],s[1][2],s[1][3]); }
        for(int r=0;r<2;++r) for(int h=0;h<2;++h) for(int e=0;e<2;++e) {int row=rows[r],k=h*8+tg*2+e,dist=len+row/3-(base+k); float x=-INFINITY; if(row<24 && k<n && (Global || dist<1024)) {x=s[h][r*2+e]*scale; if(!fast && dist>=0 && dist<1024) {int item=(b*8+row/3)*heads+kh*3+row%3; x+=__bfloat162float(rel[size_t(item)*1024+dist])*log2e;}} s[h][r*2+e]=x; }
        float p[2][4];
        for(int r=0;r<2;++r) {int ix=r*2; float rm=fmaxf(fmaxf(s[0][ix],s[0][ix+1]),fmaxf(s[1][ix],s[1][ix+1])); rm=fmaxf(rm,__shfl_xor_sync(0xffffffff,rm,1)); rm=fmaxf(rm,__shfl_xor_sync(0xffffffff,rm,2)); float ps=0; if(rm!=-INFINITY) {float nm=fmaxf(m[r],rm),alpha=l[r]>0?exp2f(m[r]-nm):0; l[r]*=alpha; for(int dt=0;dt<16;++dt) {o[dt][ix]*=alpha;o[dt][ix+1]*=alpha;} for(int j=0;j<4;++j) {p[r][j]=exp2f(s[j/2][ix+j%2]-nm);ps+=p[r][j];} m[r]=nm; } else for(int j=0;j<4;++j) p[r][j]=0; ps+=__shfl_xor_sync(0xffffffff,ps,1);ps+=__shfl_xor_sync(0xffffffff,ps,2); l[r]+=ps; }
        uint32_t a0=pack_probs_f16(p[0][0],p[0][1]),a1=pack_probs_f16(p[1][0],p[1][1]),a2=pack_probs_f16(p[0][2],p[0][3]),a3=pack_probs_f16(p[1][2],p[1][3]);
        for(int dt=0;dt<16;dt+=2) {uint32_t b0,b1,b2,b3;dfly_ld4_trans(b0,b1,b2,b3,&sv[lane%16][(dt+lane/16)*8]);mma_f16_m16n8k16(o[dt][0],o[dt][1],o[dt][2],o[dt][3],a0,a1,a2,a3,b0,b1,o[dt][0],o[dt][1],o[dt][2],o[dt][3]);mma_f16_m16n8k16(o[dt+1][0],o[dt+1][1],o[dt+1][2],o[dt+1][3],a0,a1,a2,a3,b2,b3,o[dt+1][0],o[dt+1][1],o[dt+1][2],o[dt+1][3]);}
        if(fast && base+16<far) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    for(int r=0;r<2;++r) if(rows[r]<24) {int item=(b*8+rows[r]/3)*heads+kh*3+rows[r]%3;size_t pi=size_t(item)*kMaxSplits+split; if(!tg) ml[pi]=make_float2(l[r]>0?m[r]*0.6931471805599453f:-INFINITY,l[r]); for(int dt=0;dt<16;++dt) {int col=dt*8+tg*2;part[pi*128+col]=o[dt][r*2]*kTargetKvVInvScale;part[pi*128+col+1]=o[dt][r*2+1]*kTargetKvVInvScale;} }
}
__global__ void dfly_transpose_rel(const bf16* src, bf16* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<16*1024) dst[i]=src[(i%16)*1024+i/16];
}
__device__ void dfly_load4(const bf16* p, float* x) {
    uint2 packed=*reinterpret_cast<const uint2*>(p);
    const bf16* v=reinterpret_cast<const bf16*>(&packed);
    #pragma unroll
    for(int u=0;u<4;++u) x[u]=__bfloat162float(v[u]);
}
__device__ float dfly_dot4(const float* q, const bf16* k) {
    float v[4]; dfly_load4(k,v); float x=0;
    #pragma unroll
    for(int u=0;u<4;++u) x+=q[u]*v[u];
    for(int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x*0.08838834764831845f;
}
__device__ __forceinline__ void dfly_load4_fp8(const uint8_t* p, float* x) {
    __half2 a, b;
    fp8x4_e4m3_to_half2x2(*reinterpret_cast<const uint32_t*>(p), a, b);
    float2 af=__half22float2(a), bf=__half22float2(b);
    x[0]=af.x; x[1]=af.y; x[2]=bf.x; x[3]=bf.y;
}
// Stage B shares each tile across eight query slots; Stage C shares each token
// across the three heads in a GQA group.
template<bool StageB> __global__ void dfly_ctx_attn_shared(const bf16* q,const bf16* rel,DFly2TargetKvView view,
    const int32_t* slots,const int32_t* lengths,int heads,int kvheads,int layer,int slot,
    int splits,float* part,float2* ml) {
    int split=blockIdx.x, b=blockIdx.y/kvheads, kh=blockIdx.y%kvheads;
    int lane=threadIdx.x&31, qs=StageB?int(threadIdx.x>>5):slot;
    int len=lengths[b], sid=slots[b]; bool global=layer==1;
    int start=global?0:max(0,len+(StageB?0:slot)-1023);
    int total=max(0,len-start), j0=start+total*split/splits, j1=start+total*(split+1)/splits;
    int item[3];
    #pragma unroll
    for(int g=0;g<3;++g) item[g]=(StageB?(b*8+qs):b)*heads+kh*3+g;
    if(j0>=j1) {
        if(!lane) for(int g=0;g<3;++g) ml[size_t(item[g])*kMaxSplits+split]=make_float2(-INFINITY,0.f);
        return;
    }
    float qv[3][4],acc[3][4]={},mx[3]={-INFINITY,-INFINITY,-INFINITY},z[3]={};
    #pragma unroll
    for(int g=0;g<3;++g) dfly_load4(q+size_t(item[g])*128+lane*4,qv[g]);
    __shared__ __align__(16) uint8_t sk[StageB?8:1][128];
    __shared__ __align__(16) uint8_t sv[StageB?8:1][128];
    const uint8_t* ck=layer==0?view.l20_local_k:view.l22_local_k;
    const uint8_t* cv=layer==0?view.l20_local_v:view.l22_local_v;
    constexpr int tile=StageB?8:1;
    for(int jt=j0;jt<j1;jt+=tile) {
        int tlen=min(tile,j1-jt), warp=threadIdx.x>>5;
        const uint8_t *direct_k=nullptr,*direct_v=nullptr;
        if(warp<tlen) {
            int j=jt+warp; const uint8_t *k,*v;
            if(global) {
                int blk=view.block_table[sid*view.max_blocks_per_seq+(j>>5)];
                size_t off=((size_t(blk)*view.global_kv_planes+view.l23_global_layer_idx*2)*32+(j&31))*kvheads*128+kh*128;
                k=view.global_kv_pool+off; v=k+32*kvheads*128;
            } else {
                size_t off=((size_t(sid)*view.local_kv_stride+j%view.local_kv_stride)*kvheads+kh)*128;
                k=ck+off; v=cv+off;
            }
            if constexpr (StageB) {
                *reinterpret_cast<uint32_t*>(&sk[warp][lane*4])=*reinterpret_cast<const uint32_t*>(k+lane*4);
                *reinterpret_cast<uint32_t*>(&sv[warp][lane*4])=*reinterpret_cast<const uint32_t*>(v+lane*4);
            } else { direct_k=k; direct_v=v; }
        }
        if constexpr (StageB) __syncthreads();
        for(int t=0;t<tlen;++t) {
            int dist=len+qs-(jt+t);
            if(!global && dist>=1024) continue;
            float kv[4],vv[4];
            if constexpr (StageB) { dfly_load4_fp8(&sk[t][lane*4],kv); dfly_load4_fp8(&sv[t][lane*4],vv); }
            else { dfly_load4_fp8(direct_k+lane*4,kv); dfly_load4_fp8(direct_v+lane*4,vv); }
            #pragma unroll
            for(int g=0;g<3;++g) {
                float dot=0;
                #pragma unroll
                for(int u=0;u<4;++u) dot+=qv[g][u]*kv[u];
                for(int d=16;d;d>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,d);
                dot*=0.08838834764831845f * kTargetKvKInvScale;
                if(dist>=0 && dist<1024) dot+=__bfloat162float(rel[size_t(item[g])*1024+dist]);
                float nm=fmaxf(mx[g],dot),a=__expf(mx[g]-nm),w=__expf(dot-nm);
                z[g]=z[g]*a+w; mx[g]=nm;
                #pragma unroll
                for(int u=0;u<4;++u) acc[g][u]=acc[g][u]*a+w*vv[u];
            }
        }
        if constexpr (StageB) __syncthreads();
    }
    #pragma unroll
    for(int g=0;g<3;++g) {
        size_t pi=size_t(item[g])*kMaxSplits+split;
        #pragma unroll
        for(int u=0;u<4;++u) part[pi*128+lane*4+u]=acc[g][u]*kTargetKvVInvScale;
        if(!lane) ml[pi]=make_float2(mx[g],z[g]);
    }
}
template<bool Shared> __global__ void dfly_tree_ctx(const bf16* q,const bf16* rel,DFly2TargetKvView view,
 const int32_t* slots,const int32_t* lengths,int heads,int kvheads,int slot,int splits,int width,float* part,float2* ml) {
 int split=blockIdx.x,b=blockIdx.y/kvheads,kh=blockIdx.y%kvheads;
 int lane=threadIdx.x&31,w=threadIdx.x>>5,len=lengths[b],sid=slots[b];
 int start=max(0,len+slot-1023),total=max(0,len-start),j0=start+total*split/splits,j1=start+total*(split+1)/splits;
 int item[3]; for(int g=0;g<3;++g) item[g]=(b*width+w)*heads+kh*3+g;
 if(j0>=j1) { if(!lane) for(int g=0;g<3;++g) ml[size_t(item[g])*kMaxSplits+split]=make_float2(-INFINITY,0.f); return; }
 float qv[3][4],acc[3][4]={},mx[3]={-INFINITY,-INFINITY,-INFINITY},z[3]={};
 for(int g=0;g<3;++g) dfly_load4(q+size_t(item[g])*128+lane*4,qv[g]);
 __shared__ __align__(16) uint8_t sk[Shared?8:1][128],sv[Shared?8:1][128];
 int tile=Shared?8:1;
 for(int jt=j0;jt<j1;jt+=tile) {
  int n=min(tile,j1-jt);
  if constexpr (Shared) {
   for(int k=w;k<n;k+=width) { size_t off=((size_t(sid)*view.local_kv_stride+(jt+k)%view.local_kv_stride)*kvheads+kh)*128+lane*4;
    *reinterpret_cast<uint32_t*>(&sk[k][lane*4])=*reinterpret_cast<const uint32_t*>(view.l22_local_k+off);
    *reinterpret_cast<uint32_t*>(&sv[k][lane*4])=*reinterpret_cast<const uint32_t*>(view.l22_local_v+off); }
   __syncthreads();
  }
  for(int k=0;k<n;++k) {
   int dist=len+slot-jt-k; if(dist>=1024) continue;
   float kv[4],vv[4];
   if constexpr (!Shared) { size_t off=((size_t(sid)*view.local_kv_stride+(jt+k)%view.local_kv_stride)*kvheads+kh)*128+lane*4; dfly_load4_fp8(view.l22_local_k+off,kv);dfly_load4_fp8(view.l22_local_v+off,vv); }
   else { dfly_load4_fp8(&sk[k][lane*4],kv);dfly_load4_fp8(&sv[k][lane*4],vv); }
   for(int g=0;g<3;++g) { float dot=0; for(int u=0;u<4;++u) dot+=qv[g][u]*kv[u];
    for(int d=16;d;d>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,d);
    dot*=0.08838834764831845f * kTargetKvKInvScale; if(dist>=0) dot+=__bfloat162float(rel[size_t(item[g])*1024+dist]);
    float nm=fmaxf(mx[g],dot),a=__expf(mx[g]-nm),v=__expf(dot-nm);z[g]=z[g]*a+v;mx[g]=nm;
    for(int u=0;u<4;++u) acc[g][u]=acc[g][u]*a+v*vv[u]; }
  }
  if constexpr (Shared) __syncthreads();
 }
 for(int g=0;g<3;++g) {size_t pi=size_t(item[g])*kMaxSplits+split;for(int u=0;u<4;++u) part[pi*128+lane*4+u]=acc[g][u]*kTargetKvVInvScale;if(!lane) ml[pi]=make_float2(mx[g],z[g]);}
}
__device__ void dfly_merge_context(int item,int splits,const float* part,const float2* ml,
                                    float& mx,float& z,float* acc) {
    int lane=threadIdx.x; mx=-INFINITY;z=0;
    #pragma unroll
    for(int u=0;u<4;++u) acc[u]=0;
    for(int s=0;s<splits;++s) {
        size_t pi=size_t(item)*kMaxSplits+s; float2 p=ml[pi]; if(p.y==0) continue;
        float nm=fmaxf(mx,p.x),a=expf(mx-nm),w=expf(p.x-nm);
        z=z*a+p.y*w;mx=nm;
        #pragma unroll
        for(int u=0;u<4;++u) acc[u]=acc[u]*a+w*part[pi*128+lane*4+u];
    }
}
__global__ void dfly_b_merge_intra_gate_sink(const bf16* q,const bf16* kd,const bf16* vd,
 const bf16* packed,const bf16* rel,const bf16* bias,int heads,int kvheads,int width,
 int splits,const float* part,const float2* ml,bf16* out) {
    int item=blockIdx.x,lane=threadIdx.x,row=item/heads,head=item%heads,b=row/8,qs=row%8,kh=head/3;
    float mx,z,acc[4],qv[4];dfly_merge_context(item,splits,part,ml,mx,z,acc);
    dfly_load4(q+item*128+lane*4,qv);
    for(int ki=0;ki<8;++ki) {
        size_t off=((b*8+ki)*kvheads+kh)*128;
        float score=dfly_dot4(qv,kd+off+lane*4);int dist=qs-ki;
        if(dist>=0) score+=__bfloat162float(rel[size_t(item)*1024+dist]);
        score+=__bfloat162float(bias[head*31+dist+15]);
        float nm=fmaxf(mx,score),a=expf(mx-nm),w=expf(score-nm),vv[4];
        dfly_load4(vd+off+lane*4,vv);z=z*a+w;mx=nm;
        #pragma unroll
        for(int u=0;u<4;++u) acc[u]=acc[u]*a+w*vv[u];
    }
    float sg=1.f/(1.f+expf(__bfloat162float(packed[row*width+heads*272+head])-(mx+logf(z))));
    #pragma unroll
    for(int u=0;u<4;++u) {
        int d=lane*4+u; float a=__bfloat162float(__float2bfloat16(acc[u]/z));
        float g=1.f/(1.f+expf(-__bfloat162float(packed[row*width+heads*144+head*128+d])));
        out[item*128+d]=__float2bfloat16(a*g*sg);
    }
}
__global__ void dfly_c_merge_blk(const bf16* q,const bf16* bk,const bf16* bv,const bf16* gate,
 const bf16* rb,const bf16* gb,const bf16* sink,int heads,int kvheads,int inter,int slot,int splits,
 const float* part,const float2* ml,bf16* out) {
    int item=blockIdx.x,lane=threadIdx.x,b=item/heads,head=item%heads,kh=head/3;
    float mx,z,acc[4],qv[4],scores[8];dfly_merge_context(item,splits,part,ml,mx,z,acc);
    dfly_load4(q+item*128+lane*4,qv);float m=__bfloat162float(sink[head]);
    for(int t=0;t<=slot;++t) {
        size_t off=((b*8+t)*kvheads+kh)*128;
        scores[t]=dfly_dot4(qv,bk+off+lane*4)+__bfloat162float(rb[head*16+slot-t]);
        m=fmaxf(m,scores[t]);
    }
    float den=expf(__bfloat162float(sink[head])-m);
    for(int t=0;t<=slot;++t) den+=expf(scores[t]-m);
    float g=tanhf(__bfloat162float(gate[item])+__bfloat162float(gb[head*16+slot]));
    float read[4]={};
    for(int t=0;t<=slot;++t) {
        size_t off=((b*8+t)*kvheads+kh)*128;float vv[4];dfly_load4(bv+off+lane*4,vv);
        float w=expf(scores[t]-m)/den;
        #pragma unroll
        for(int u=0;u<4;++u) read[u]+=w*vv[u];
    }
    #pragma unroll
    for(int u=0;u<4;++u) {
        float ctx=z>0?__bfloat162float(__float2bfloat16(acc[u]/z)):0;
        float gated=__bfloat162float(__float2bfloat16(read[u]*g));
        out[b*(inter+heads*128)+inter+head*128+lane*4+u]=__float2bfloat16(ctx+gated);
    }
}

__global__ void dfly_c_merge_blk_tree(const bf16* q,const bf16* bk,const bf16* bv,const bf16* gate,
 const bf16* rb,const bf16* gb,const bf16* sink,int heads,int kvheads,int inter,int slot,int splits,int width,int blk_off,const int32_t* anc,
 const float* part,const float2* ml,bf16* out) {
    int item=blockIdx.x,lane=threadIdx.x,mrow=item/heads,b=mrow/width,w=mrow%width,head=item%heads,kh=head/3;
    float mx,z,acc[4],qv[4],scores[8];dfly_merge_context(item,splits,part,ml,mx,z,acc);
    dfly_load4(q+item*128+lane*4,qv);float m=__bfloat162float(sink[head]);
    for(int t=0;t<=slot;++t) {
        size_t off=((b*24+(t<slot?anc[(b*4+w)*8+t]:blk_off+w))*kvheads+kh)*128;
        scores[t]=dfly_dot4(qv,bk+off+lane*4)+__bfloat162float(rb[head*16+slot-t]);
        m=fmaxf(m,scores[t]);
    }
    float den=expf(__bfloat162float(sink[head])-m);
    for(int t=0;t<=slot;++t) den+=expf(scores[t]-m);
    float g=tanhf(__bfloat162float(gate[item])+__bfloat162float(gb[head*16+slot]));
    float read[4]={};
    for(int t=0;t<=slot;++t) {
        size_t off=((b*24+(t<slot?anc[(b*4+w)*8+t]:blk_off+w))*kvheads+kh)*128;float vv[4];dfly_load4(bv+off+lane*4,vv);
        float w=expf(scores[t]-m)/den;
        #pragma unroll
        for(int u=0;u<4;++u) read[u]+=w*vv[u];
    }
    #pragma unroll
    for(int u=0;u<4;++u) {
        float ctx=z>0?__bfloat162float(__float2bfloat16(acc[u]/z)):0;
        float gated=__bfloat162float(__float2bfloat16(read[u]*g));
        out[mrow*(inter+heads*128)+inter+head*128+lane*4+u]=__float2bfloat16(ctx+gated);
    }
}

__global__ void fusion_concat(const bf16* e, const bf16* h, bf16* out, int batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * 2304) {
        const int b = idx / 2304, c = idx % 2304;
        out[b * 4608 + c] = e[idx];
        out[b * 4608 + 2304 + c] = h[idx];
    }
}
__global__ void fusion_finish(const bf16* embedding, const bf16* delta, const bf16* gate,
                              const bf16* mask, bf16* result, int batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * 8 * 2304) {
        const int c = idx % 2304, row = idx / 2304, b = row / 8;
        if (row % 8) result[idx] = mask[c];
        else {
            // PyTorch rounds the elementwise gate product before the residual add.
            bf16 gated = __float2bfloat16(__bfloat162float(delta[b*2304+c]) * __bfloat162float(gate[c]));
            result[idx] = __float2bfloat16(__bfloat162float(embedding[b*2304+c]) + __bfloat162float(gated));
        }
    }
}
}
void dfly2_test_stage_b_mma(const bf16* q,const bf16* rel,DFly2TargetKvView view,const int32_t* slots,const int32_t* lengths,int batch,int layer,int splits,float* ref,float2* ref_ml,float* out,float2* out_ml,cudaStream_t stream) {
    constexpr int heads=3,kvheads=1;
    dfly_ctx_attn_shared<true><<<dim3(splits,batch*kvheads),256,0,stream>>>(q,rel,view,slots,lengths,heads,kvheads,layer,0,splits,ref,ref_ml);
    if(layer==1) dfly_stage_b_attn_mma<true><<<dim3(splits,batch*kvheads),64,0,stream>>>(q,rel,view,slots,lengths,heads,kvheads,layer,splits,out,out_ml);
    else dfly_stage_b_attn_mma<false><<<dim3(splits,batch*kvheads),64,0,stream>>>(q,rel,view,slots,lengths,heads,kvheads,layer,splits,out,out_ml);
    CUDA_CHECK(cudaGetLastError());
}
namespace {
__global__ void dfly_quantize_w4_lm_head(const bf16* w, uint32_t* packed, __half* scales) {
    int row=blockIdx.x, c=blockIdx.y, lane=threadIdx.x & 31, group=threadIdx.x >> 5;
    int i=c*256+group*32+lane;
    float a=fabsf(__bfloat162float(w[size_t(row)*2304+i]));
    for(int d=16;d;d>>=1) a=fmaxf(a,__shfl_down_sync(0xffffffff,a,d));
    float scale=__shfl_sync(0xffffffff,a,0)/7.f;
    if(lane==0) scales[size_t(row)*72+c*8+group]=__float2half(scale);
    // Each warp computes one group; its first four lanes pack eight values each.
    if(lane<4) {
        uint32_t p=0; float inv=scale>0.f?1.f/scale:0.f;
        for(int u=0;u<8;++u) {
            float x=__bfloat162float(w[size_t(row)*2304+c*256+group*32+lane*8+u]);
            int q=max(-7,min(7,__float2int_rn(x*inv)))+8;
            p|=uint32_t(q)<<(4*u);
        }
        packed[(size_t(row)*9+c)*32+group*4+lane]=p;
    }
}
__device__ __forceinline__ __half2 dfly_unpack_w4_h2(uint32_t p) {
    uint32_t bits=(p & 0x000f000fu)|0x64006400u;
    return __hadd2(*reinterpret_cast<const __half2*>(&bits),__float2half2_rn(-1032.f));
}
template<int BM> __global__ void dfly_w4_lm_head_kernel(const bf16* x,const uint32_t* packed,
        const __half* scales,float* logits,int local,int batch) {
    extern __shared__ __align__(16) __half2 sx[];
    int b0=blockIdx.y*BM;
    for(int i=threadIdx.x;i<BM*288;i+=blockDim.x) {
        int m=i/288, j=i%288;
        if(b0+m<batch) {
            int4 v=reinterpret_cast<const int4*>(x+size_t(b0+m)*2304)[j];
            const bf16* z=reinterpret_cast<const bf16*>(&v);
            __align__(16) __half2 h[4];
            #pragma unroll
            for(int u=0;u<4;++u) h[u]=__halves2half2(__float2half(__bfloat162float(z[u])),__float2half(__bfloat162float(z[u+4])));
            *reinterpret_cast<uint4*>(sx+i*4)=*reinterpret_cast<const uint4*>(h);
        }
    }
    __syncthreads();
    int lane=threadIdx.x&31, row=blockIdx.x*8+(threadIdx.x>>5);
    if(row>=local) return;
    float acc[BM]={};
    #pragma unroll
    for(int c=0;c<9;++c) {
        uint32_t p=packed[(size_t(row)*9+c)*32+lane];
        float sc=__half2float(scales[size_t(row)*72+c*8+(lane>>2)]);
        __half2 a=dfly_unpack_w4_h2(p),b=dfly_unpack_w4_h2(p>>4),d=dfly_unpack_w4_h2(p>>8),e=dfly_unpack_w4_h2(p>>12);
        #pragma unroll
        for(int m=0;m<BM;++m) if(b0+m<batch) {
            uint4 v=*reinterpret_cast<const uint4*>(sx+(m*288+c*32+lane)*4);
            const __half2* h=reinterpret_cast<const __half2*>(&v);
            __half2 sum=__hmul2(a,h[0]);
            sum=__hfma2(b,h[1],sum); sum=__hfma2(d,h[2],sum); sum=__hfma2(e,h[3],sum);
            float2 f=__half22float2(sum); acc[m]+=(f.x+f.y)*sc;
        }
    }
    #pragma unroll
    for(int m=0;m<BM;++m) {
        for(int d=16;d;d>>=1) acc[m]+=__shfl_down_sync(0xffffffff,acc[m],d);
        if(!lane && b0+m<batch) logits[size_t(b0+m)*local+row]=acc[m];
    }
}
}
// Internal test hook: exercises the production quantizer and tiled projection.
void dfly2_test_w4_projection(const bf16* w,const bf16* x,float* out,int local,int batch,cudaStream_t stream) {
    uint32_t* p=nullptr; __half* scales=nullptr;
    CUDA_CHECK(cudaMalloc(&p,size_t(local)*288*sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&scales,size_t(local)*72*sizeof(__half)));
    dfly_quantize_w4_lm_head<<<dim3(local,9),256,0,stream>>>(w,p,scales);
    int bm=batch==1?1:batch==2?2:batch<=4?4:8;
    dim3 grid((local+7)/8,(batch+bm-1)/bm);
    if(bm==1) dfly_w4_lm_head_kernel<1><<<grid,256,1*288*16,stream>>>(x,p,scales,out,local,batch);
    else if(bm==2) dfly_w4_lm_head_kernel<2><<<grid,256,2*288*16,stream>>>(x,p,scales,out,local,batch);
    else if(bm==4) dfly_w4_lm_head_kernel<4><<<grid,256,4*288*16,stream>>>(x,p,scales,out,local,batch);
    else dfly_w4_lm_head_kernel<8><<<grid,256,8*288*16,stream>>>(x,p,scales,out,local,batch);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(p)); CUDA_CHECK(cudaFree(scales));
}
void DFly2DraftEngine::init_w4_lm_head(const bf16* w,int local,cudaStream_t stream) {
    if(device_<0 || !w || local<=0 || local>201024) throw std::invalid_argument("invalid DFly2 W4 lm head");
    CUDA_CHECK(cudaSetDevice(device_));
    clear_draft_tree_graphs();
    if(w4_lm_packed_) CUDA_CHECK(cudaFree(w4_lm_packed_));
    if(w4_lm_scales_) CUDA_CHECK(cudaFree(w4_lm_scales_));
    w4_lm_packed_=nullptr; w4_lm_scales_=nullptr; w4_local_vocab_=0;
    CUDA_CHECK(cudaFuncSetAttribute(dfly_w4_lm_head_kernel<8>,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared));
    const char* disable=std::getenv("I2M_DFLY2_BF16_LMHEAD");
    if(disable && std::strcmp(disable,"1")==0) return;
    CUDA_CHECK(cudaMalloc(&w4_lm_packed_,size_t(local)*288*sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&w4_lm_scales_,size_t(local)*72*sizeof(__half)));
    w4_local_vocab_=local;
    dfly_quantize_w4_lm_head<<<dim3(local,9),256,0,stream>>>(w,w4_lm_packed_,w4_lm_scales_);
    CUDA_CHECK(cudaGetLastError());
}
DFly2DraftEngine::~DFly2DraftEngine() { clear(); }
void DFly2DraftEngine::clear_draft_tree_graphs() {
    for (auto& entry : draft_tree_graphs_) if (entry.exec) CUDA_CHECK(cudaGraphExecDestroy(entry.exec));
    draft_tree_graphs_.clear();
}
void DFly2DraftEngine::clear() {
    if (device_ >= 0) {
        CUDA_CHECK(cudaSetDevice(device_));
        clear_draft_tree_graphs();
        auto free_fp8=[](Fp8Matrix& w){if(w.data) CUDA_CHECK(cudaFree(w.data));if(w.row_scales) CUDA_CHECK(cudaFree(w.row_scales));if(w.row_scales_448) CUDA_CHECK(cudaFree(w.row_scales_448));w={};};
        free_fp8(fp8_lm_head_);fp8_lm_head_src_=nullptr;
        free_fp8(fp8_eh_proj_);free_fp8(fp8_c_mega_wh_);free_fp8(fp8_c_mega_we_);free_fp8(fp8_c_out_);
        for(int i=0;i<3;++i){free_fp8(fp8_b_qrgkv_[i]);free_fp8(fp8_b_wo_[i]);free_fp8(fp8_b_gate_up_[i]);free_fp8(fp8_b_down_[i]);}
        if(fp8_act_buf_)CUDA_CHECK(cudaFree(fp8_act_buf_));if(fp8_out_buf_)CUDA_CHECK(cudaFree(fp8_out_buf_));
        if(d_fp8_inv448_)CUDA_CHECK(cudaFree(d_fp8_inv448_));if(d_fp8_act_scale_)CUDA_CHECK(cudaFree(d_fp8_act_scale_));if(d_fp8_act_amax_)CUDA_CHECK(cudaFree(d_fp8_act_amax_));
        fp8_act_buf_=nullptr;fp8_out_buf_=nullptr;d_fp8_inv448_=d_fp8_act_scale_=nullptr;d_fp8_act_amax_=nullptr;use_fp8_weights_=false;
        for (auto p : {embed_, enorm_, hnorm_, concat_, projected_}) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : {b_x_, b_q_, b_r_, b_sink_, b_k_, b_v_, b_ao_, b_mgate_, b_out_, b_qrgkv_, b_gu_, c_mega_wh_, c_mega_we_, c_out_w_, c_mega_h_, c_mega_e_, c_out_in_}) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : {c_h_, c_blk_k_, c_blk_v_}) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : b_qrgkv_w_) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : b_gate_up_w_) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : rel_proj_t_) if (p) CUDA_CHECK(cudaFree(p));
        if (b_rel_all_) CUDA_CHECK(cudaFree(b_rel_all_));
        if (attn_split_o_) CUDA_CHECK(cudaFree(attn_split_o_));
        if (attn_split_ml_) CUDA_CHECK(cudaFree(attn_split_ml_));
        if (c_logits_) CUDA_CHECK(cudaFree(c_logits_));
        if (t_hraw_pack_) CUDA_CHECK(cudaFree(t_hraw_pack_));
        if (t_short_ids_) CUDA_CHECK(cudaFree(t_short_ids_));
        if (t_short_logits_) CUDA_CHECK(cudaFree(t_short_logits_));
        if (w4_lm_packed_) CUDA_CHECK(cudaFree(w4_lm_packed_));
        if (w4_lm_scales_) CUDA_CHECK(cudaFree(w4_lm_scales_));
        for(auto p : {c_top_vals_, c_merged_vals_, c_split_vals_}) if(p) CUDA_CHECK(cudaFree(p));
        for(auto p : {c_top_ids_, c_merged_ids_, c_split_ids_}) if(p) CUDA_CHECK(cudaFree(p));
        if (c_tokens_) CUDA_CHECK(cudaFree(c_tokens_));
        for (auto p : {c_tree_blk_k_, c_tree_blk_v_}) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : {t_cand_tok_, t_cand_parent_, t_cand_depth_, t_beam_cand_[0], t_beam_cand_[1], t_beam_tok_, t_beam_anc_[0], t_beam_anc_[1], t_top4_i_, t_top4_gid_, t_split_i4_}) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : {t_cand_score_, t_beam_score_[0], t_beam_score_[1], t_top4_v_, t_top4_logp_, t_lse_max_, t_lse_sum_, t_split_v4_}) if (p) CUDA_CHECK(cudaFree(p));
        if (t_split_ms_) CUDA_CHECK(cudaFree(t_split_ms_));
    }
    embed_ = enorm_ = hnorm_ = concat_ = projected_ = nullptr;
    b_x_ = b_q_ = b_r_ = b_sink_ = b_k_ = b_v_ = b_ao_ = b_mgate_ = b_out_ = nullptr;
    b_qrgkv_ = b_gu_ = c_mega_wh_ = c_mega_we_ = c_out_w_ = c_mega_h_ = c_mega_e_ = c_out_in_ = nullptr;
    for(auto& p : b_qrgkv_w_) p=nullptr;
    for(auto& p : b_gate_up_w_) p=nullptr;
    c_h_ = c_blk_k_ = c_blk_v_ = nullptr; c_logits_ = nullptr; c_tokens_ = nullptr;
    c_top_vals_ = c_merged_vals_ = c_split_vals_ = nullptr; c_top_ids_ = c_merged_ids_ = c_split_ids_ = nullptr;
    for (auto& p : rel_proj_t_) p = nullptr;
    b_rel_all_ = nullptr; attn_split_o_ = nullptr; attn_split_ml_ = nullptr;
    w4_lm_packed_=nullptr; w4_lm_scales_=nullptr; w4_local_vocab_=0;
    c_tree_blk_k_=c_tree_blk_v_=nullptr;
    t_cand_tok_=t_cand_parent_=t_cand_depth_=nullptr; t_cand_score_=nullptr;
    for (int i=0;i<2;++i) { t_beam_cand_[i]=nullptr; t_beam_anc_[i]=nullptr; t_beam_score_[i]=nullptr; }
    t_beam_tok_=nullptr; t_top4_i_=t_top4_gid_=nullptr; t_split_i4_=nullptr;
    t_top4_v_=t_top4_logp_=t_lse_max_=t_lse_sum_=t_split_v4_=nullptr; t_split_ms_=nullptr; max_beam_m_=0;
    t_hraw_pack_=nullptr; t_short_ids_=nullptr; t_short_logits_=nullptr;
    c_logits_bf16_rows_=short_k_local_=0;
    max_batch_ = 0;
    device_ = -1;
    weights_.clear();
}
void DFly2DraftEngine::init(const std::string& directory, int device, int tp_size,
                            int tp_rank, int max_batch, cudaStream_t stream, int peer_device) {
    if (max_batch <= 0) throw std::invalid_argument("invalid DFly2 max batch");
    clear();
    weights_.load(directory, device, tp_size, tp_rank, stream);
    device_ = device; max_batch_ = max_batch; tp_size_ = tp_size; tp_rank_ = tp_rank;
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count_,cudaDevAttrMultiProcessorCount,device));
    auto dev_cc=[](int dev){int maj=0,min=0;CUDA_CHECK(cudaDeviceGetAttribute(&maj,cudaDevAttrComputeCapabilityMajor,dev));CUDA_CHECK(cudaDeviceGetAttribute(&min,cudaDevAttrComputeCapabilityMinor,dev));return maj*10+min;};
    int min_cc=dev_cc(device);
    if(tp_size>1 && peer_device>=0) min_cc=std::min(min_cc,dev_cc(peer_device));
    const char* fp8_env=std::getenv("I2M_DFLY2_FP8_WEIGHTS");use_fp8_weights_=min_cc>=89 && (!fp8_env || std::strcmp(fp8_env,"0")!=0);
    const char* tune_env=std::getenv("I2M_DFLY2_FP8_AUTOTUNE");fp8_autotune_=tune_env && std::strcmp(tune_env,"1")==0;
    max_beam_m_ = max_batch<=4 ? max_batch*4 : max_batch*3;
    const char* shortlist_env = std::getenv("I2M_DFLY2_SHORTLIST_K");
    long shortlist_global=1024;
    if(shortlist_env) {
        char* end=nullptr;shortlist_global=std::strtol(shortlist_env,&end,10);
        if(end==shortlist_env || *end!='\0' || shortlist_global<0) throw std::invalid_argument("invalid I2M_DFLY2_SHORTLIST_K");
    }
    shortlist_enabled_=shortlist_global!=0;
    if(shortlist_enabled_) {
        shortlist_global=std::clamp(shortlist_global,256L,4096L);
        const int alignment=64*tp_size;
        shortlist_global=((shortlist_global+alignment/2)/alignment)*alignment;
    }
    short_k_local_=int(shortlist_global)/tp_size;
    c_logits_bf16_rows_ = (std::max(max_beam_m_*2, max_batch<=12 ? max_batch*7 : max_batch*6)+15)&~15;
    const size_t bytes = size_t(max_batch) * 2304 * sizeof(bf16);
    const size_t beam_bytes = size_t(max_beam_m_) * 2304 * sizeof(bf16);
    CUDA_CHECK(cudaMalloc(&embed_, beam_bytes)); CUDA_CHECK(cudaMalloc(&enorm_, beam_bytes));
    CUDA_CHECK(cudaMalloc(&hnorm_, beam_bytes)); CUDA_CHECK(cudaMalloc(&concat_, 2 * bytes));
    CUDA_CHECK(cudaMalloc(&projected_, bytes));
    const size_t rows = size_t(max_batch) * 8;
    auto alloc = [rows](bf16** p, int width) { CUDA_CHECK(cudaMalloc(p, rows * width * sizeof(bf16))); };
    alloc(&b_x_, 2304); alloc(&b_q_, 3072/tp_size); alloc(&b_r_, 384/tp_size);
    alloc(&b_sink_, 24/tp_size);
    alloc(&b_k_, 1024/tp_size); alloc(&b_v_, 1024/tp_size); alloc(&b_ao_, 3072/tp_size);
    alloc(&b_mgate_, 8192/tp_size); alloc(&b_out_, 2304);
    alloc(&c_h_, 2304); alloc(&c_blk_k_, 1024/tp_size); alloc(&c_blk_v_, 1024/tp_size);
    const int nh=24/tp_size,nk=8/tp_size,bi=8192/tp_size,ci=2304/tp_size;
    const int qw=nh*273+nk*256, mega=2*ci+nh*145+nk*256, ow=ci+nh*128;
    alloc(&b_qrgkv_,qw);
    CUDA_CHECK(cudaMalloc(&b_gu_,((rows+15)&~size_t(15))*size_t(2*bi)*sizeof(bf16)));
    alloc(&c_mega_h_,mega);
    CUDA_CHECK(cudaMalloc(&c_mega_e_,size_t(max_beam_m_)*mega*sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&c_out_in_,size_t(max_beam_m_)*ow*sizeof(bf16)));
    auto pack_rows=[&](bf16** dst,const std::vector<std::string>& names) {
        size_t total=0;for(const auto& name:names) total+=size_t(weights_.at(name).shape[0]);
        CUDA_CHECK(cudaMalloc(dst,total*2304*sizeof(bf16)));
        size_t off=0;
        for(const auto& name:names) {
            const auto& t=weights_.at(name);size_t n=size_t(t.shape[0])*2304;
            CUDA_CHECK(cudaMemcpyAsync(*dst+off,t.data,n*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));off+=n;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for(const auto& name:names) weights_.erase(name);
    };
    for(int l=0;l<3;++l) {
        std::string base="layers."+std::to_string(l)+".", a=base+"self_attn.";
        pack_rows(&b_qrgkv_w_[l],{a+"wq_du.weight",a+"wr_du.weight",a+"gate_attn.weight",a+"attn_sink_proj.weight",a+"wk_dv.weight",a+"wv_dv.weight"});
        pack_rows(&b_gate_up_w_[l],{base+"mlp.gate_proj.weight",base+"mlp.up_proj.weight"});
    }
    const std::string cb="hidden_correction.",ca=cb+"attention.";
    const std::vector<std::string> cn={cb+"gate_proj.weight",cb+"up_proj.weight",ca+"q_in.weight",ca+"r_in.weight",ca+"k_blk_proj.weight",ca+"v_blk_proj.weight",ca+"block_gate.weight"};
    CUDA_CHECK(cudaMalloc(&c_mega_wh_,size_t(mega)*2304*sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&c_mega_we_,size_t(mega)*2304*sizeof(bf16)));
    size_t ro=0;const size_t half=2304*sizeof(bf16);
    for(const auto& name:cn) {
        const auto& t=weights_.at(name);size_t n=size_t(t.shape[0]);
        CUDA_CHECK(cudaMemcpy2DAsync(c_mega_wh_+ro*2304,half,t.data,2*half,half,n,cudaMemcpyDeviceToDevice,stream));
        CUDA_CHECK(cudaMemcpy2DAsync(c_mega_we_+ro*2304,half,t.data+2304,2*half,half,n,cudaMemcpyDeviceToDevice,stream));ro+=n;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));for(const auto& name:cn) weights_.erase(name);
    CUDA_CHECK(cudaMalloc(&c_out_w_,size_t(2304)*ow*sizeof(bf16)));
    CUDA_CHECK(cudaMemcpy2DAsync(c_out_w_,size_t(ow)*sizeof(bf16),weights_.at(cb+"down_proj.weight").data,size_t(ci)*sizeof(bf16),size_t(ci)*sizeof(bf16),2304,cudaMemcpyDeviceToDevice,stream));
    CUDA_CHECK(cudaMemcpy2DAsync(c_out_w_+ci,size_t(ow)*sizeof(bf16),weights_.at(ca+"o_proj.weight").data,size_t(nh*128)*sizeof(bf16),size_t(nh*128)*sizeof(bf16),2304,cudaMemcpyDeviceToDevice,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));weights_.erase(cb+"down_proj.weight");weights_.erase(ca+"o_proj.weight");
    if(use_fp8_weights_) {
        auto pack_named=[&](Fp8Matrix& dst,const std::string& name){const auto& t=weights_.at(name);pack_fp8(dst,t.data,int(t.shape[0]),int(t.shape[1]),stream);CUDA_CHECK(cudaStreamSynchronize(stream));weights_.erase(name);};
        auto pack_owned=[&](Fp8Matrix& dst,bf16*& src,int n,int k){pack_fp8(dst,src,n,k,stream);CUDA_CHECK(cudaStreamSynchronize(stream));CUDA_CHECK(cudaFree(src));src=nullptr;};
        pack_named(fp8_eh_proj_,"mtp_fusion.eh_proj.weight");
        for(int l=0;l<3;++l){std::string base="layers."+std::to_string(l)+".";
            pack_owned(fp8_b_qrgkv_[l],b_qrgkv_w_[l],qw,2304);pack_named(fp8_b_wo_[l],base+"self_attn.wo_ud.weight");
            pack_owned(fp8_b_gate_up_[l],b_gate_up_w_[l],2*bi,2304);pack_named(fp8_b_down_[l],base+"mlp.down_proj.weight");}
        pack_owned(fp8_c_mega_wh_,c_mega_wh_,mega,2304);pack_owned(fp8_c_mega_we_,c_mega_we_,mega,2304);pack_owned(fp8_c_out_,c_out_w_,2304,ow);
        int mp=(std::max(max_batch*8,max_beam_m_)+15)&~15, maxk=std::max(4608,8192/tp_size), maxn=std::max(16384/tp_size,(mega+15)&~15);
        CUDA_CHECK(cudaMalloc(&fp8_act_buf_,size_t(mp)*maxk));CUDA_CHECK(cudaMalloc(&fp8_out_buf_,size_t(mp)*maxn*sizeof(bf16)));
        CUDA_CHECK(cudaMalloc(&d_fp8_inv448_,sizeof(float)));CUDA_CHECK(cudaMalloc(&d_fp8_act_scale_,sizeof(float)));CUDA_CHECK(cudaMalloc(&d_fp8_act_amax_,sizeof(unsigned)));
        float inv=1.f/448.f;CUDA_CHECK(cudaMemcpyAsync(d_fp8_inv448_,&inv,sizeof(inv),cudaMemcpyHostToDevice,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    size_t items=rows*(24/tp_size);
    CUDA_CHECK(cudaMalloc(&b_rel_all_,items*1024*sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&attn_split_o_,items*kMaxSplits*128*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&attn_split_ml_,items*kMaxSplits*sizeof(float2)));
    for(int l=0;l<4;++l) {
        CUDA_CHECK(cudaMalloc(&rel_proj_t_[l],16*1024*sizeof(bf16)));
        std::string name=l<3?"layers."+std::to_string(l)+".self_attn.rel_logits_proj":"hidden_correction.attention.rel_logits_proj";
        dfly_transpose_rel<<<64,256,0,stream>>>(weights_.at(name).data,rel_proj_t_[l]);
    }
    CUDA_CHECK(cudaMalloc(&c_logits_, std::max(size_t(max_beam_m_)*sizeof(float), size_t(c_logits_bf16_rows_)*sizeof(bf16))*(201024/tp_size)));
    CUDA_CHECK(cudaMalloc(&t_hraw_pack_, size_t(max_batch)*7*2304*sizeof(bf16)));
    if(shortlist_enabled_) {
        CUDA_CHECK(cudaMalloc(&t_short_ids_, size_t(max_batch)*7*short_k_local_*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t_short_logits_, size_t(max_beam_m_)*short_k_local_*sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&c_top_vals_, size_t(max_batch)*64*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_merged_vals_, size_t(max_batch)*64*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_top_ids_, size_t(max_batch)*64*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&c_merged_ids_, size_t(max_batch)*64*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&c_tokens_, size_t(max_beam_m_)*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&c_split_vals_, size_t(max_beam_m_)*16*64*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_split_ids_, size_t(max_beam_m_)*16*64*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&c_tree_blk_k_,size_t(max_batch)*24*nk*128*sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&c_tree_blk_v_,size_t(max_batch)*24*nk*128*sizeof(bf16)));
    for (auto p : {&t_cand_tok_, &t_cand_parent_, &t_cand_depth_}) CUDA_CHECK(cudaMalloc(p,size_t(max_batch)*64*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&t_cand_score_,size_t(max_batch)*64*sizeof(float)));
    for (int i=0;i<2;++i) {
        CUDA_CHECK(cudaMalloc(&t_beam_cand_[i],size_t(max_batch)*4*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&t_beam_score_[i],size_t(max_batch)*4*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&t_beam_anc_[i],size_t(max_batch)*4*8*sizeof(int32_t)));
    }
    CUDA_CHECK(cudaMalloc(&t_beam_tok_,size_t(max_batch)*4*sizeof(int32_t)));
    for (auto p : {&t_top4_v_, &t_top4_logp_}) CUDA_CHECK(cudaMalloc(p,size_t(max_beam_m_)*4*sizeof(float)));
    for (auto p : {&t_top4_i_, &t_top4_gid_}) CUDA_CHECK(cudaMalloc(p,size_t(max_beam_m_)*4*sizeof(int32_t)));
    for (auto p : {&t_lse_max_, &t_lse_sum_}) CUDA_CHECK(cudaMalloc(p,size_t(max_beam_m_)*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&t_split_ms_,size_t(max_beam_m_)*16*sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&t_split_v4_,size_t(max_beam_m_)*16*4*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&t_split_i4_,size_t(max_beam_m_)*16*4*sizeof(int32_t)));
}
void DFly2DraftEngine::stage_a(int batch, const int32_t* anchors, const bf16* previous_hidden,
                                const DFly2TargetKvView& target, bf16* result,
                                CublasCtx& cublas, cudaStream_t stream) {
    if (batch <= 0 || batch > max_batch_) throw std::invalid_argument("invalid DFly2 batch");
    constexpr int H = 2304;
    launch_embed_rmsnorm(anchors, target.embed_w, target.embed_norm_w, embed_, batch, H, 1e-6f, stream);
    launch_rmsnorm(embed_, weights_.at("mtp_fusion.enorm.weight").data, enorm_, batch, H, 1e-6f, stream);
    launch_rmsnorm(previous_hidden, weights_.at("mtp_fusion.hnorm.weight").data, hnorm_, batch, H, 1e-6f, stream);
    fusion_concat<<<(batch * H + 255)/256, 256, 0, stream>>>(enorm_, hnorm_, concat_, batch);
    if(use_fp8_weights_) linear_fp8(batch,concat_,fp8_eh_proj_,projected_,cublas,stream);
    else cublas.gemm_bf16_nt(batch, H, 2*H, concat_, 2*H, weights_.at("mtp_fusion.eh_proj.weight").data,
                         2*H, projected_, H, 1.f, 0.f, false);
    fusion_finish<<<(batch * 8 * H + 255)/256, 256, 0, stream>>>(embed_, projected_,
        weights_.at("mtp_fusion.gate").data, weights_.at("mask_embedding").data, result, batch);
    CUDA_CHECK(cudaGetLastError());
}
}

namespace i2m {
namespace {
// One warp owns one head; packed projection values are rounded to BF16 by GEMM.
__global__ void dfly_stage_b_qkrv_prep(const bf16* packed,const bf16* qs,const bf16* rs,
    const int32_t* lengths,int nh,int nk,int width,bool tau,bf16* q,bf16* r,bf16* k,bf16* v) {
    int row=blockIdx.x,lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int qoff=0,roff=nh*128,koff=nh*273,voff=koff+nk*128;
    for(int h=warp;h<2*nh+2*nk;h+=8) {
        int head,dim,off;const bf16* scale=nullptr;bf16* dst;float threshold;bool rms=false;
        if(h<nh){head=h;dim=128;off=qoff+head*dim;scale=qs+head*dim;dst=q+(row*nh+head)*dim;threshold=22.627416997969522f;}
        else if(h<2*nh){head=h-nh;dim=16;off=roff+head*dim;scale=rs+head*dim;dst=r+(row*nh+head)*dim;threshold=8.f;}
        else if(h<2*nh+nk){head=h-2*nh;dim=128;off=koff+head*dim;dst=k+(row*nk+head)*dim;threshold=22.627416997969522f;}
        else {head=h-2*nh-nk;dim=128;off=voff+head*dim;dst=v+(row*nk+head)*dim;threshold=0;rms=true;}
        float sum=0;for(int d=lane;d<dim;d+=32){float x=__bfloat162float(packed[row*width+off+d]);if(scale)x*=__bfloat162float(scale[d]);sum+=x*x;}
        for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);sum=__shfl_sync(0xffffffff,sum,0);
        float f=rms?rsqrtf(sum/dim+1e-6f):fminf(1.f,threshold/(sqrtf(sum)+1e-6f));
        if(tau && h<2*nh) f*=1.f+.1f*logf(fmaxf((lengths[row/8]+row%8+1.f)/8192.f,1.f));
        for(int d=lane;d<dim;d+=32){float x=__bfloat162float(packed[row*width+off+d]);if(scale)x*=__bfloat162float(scale[d]);dst[d]=__float2bfloat16(x*f);}
    }
}
__global__ void dfly_swiglu_packed(const bf16* gu,bf16* out,int rows,int inter,const float* scales,unsigned* out_amax=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; float a=0.f;
    if(i<rows*inter) {
        int row=i/inter,col=i%inter;float x=__bfloat162float(gu[row*2*inter+col]);
        float up=__bfloat162float(gu[row*2*inter+inter+col]);
        if(scales) {x=__bfloat162float(__float2bfloat16(x*scales[col]));up=__bfloat162float(__float2bfloat16(up*scales[inter+col]));}
        bf16 silu=__float2bfloat16(x/(1.f+expf(-x)));
        bf16 q=__float2bfloat16(__bfloat162float(silu)*up);out[i]=q;a=fabsf(__bfloat162float(q));
    }
    if(out_amax) {
        for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_down_sync(0xffffffff,a,d));
        __shared__ float warp_max[8];int lane=threadIdx.x%32,warp=threadIdx.x/32;
        if(!lane)warp_max[warp]=a;__syncthreads();
        if(!warp){a=lane<8?warp_max[lane]:0.f;for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_down_sync(0xffffffff,a,d));if(!lane)atomicMax(out_amax,__float_as_uint(a));}
    }
}
__global__ void dfly_add_rmsnorm(bf16* h,const bf16* delta,const bf16* w,bf16* out) {
    int row=blockIdx.x,t=threadIdx.x,lane=t&31,warp=t>>5;__shared__ float sums[8],inv;
    float sum=0;
    for(int v=t;v<288;v+=256){int i=row*2304+v*8;int4 hp=*reinterpret_cast<int4*>(h+i),dp=*reinterpret_cast<const int4*>(delta+i),op;
        bf16* a=reinterpret_cast<bf16*>(&hp);const bf16* d=reinterpret_cast<const bf16*>(&dp);bf16* o=reinterpret_cast<bf16*>(&op);
        for(int j=0;j<8;++j){o[j]=__float2bfloat16(__bfloat162float(a[j])+__bfloat162float(d[j]));float x=__bfloat162float(o[j]);sum+=x*x;}
        *reinterpret_cast<int4*>(h+i)=op;
    }
    for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,d);
    if(!lane)sums[warp]=sum;__syncthreads();
    if(warp==0){float v=lane<8?sums[lane]:0;for(int d=16;d;d>>=1)v+=__shfl_xor_sync(0xffffffff,v,d);if(!lane)inv=rsqrtf(v/2304.f+1e-6f);}
    __syncthreads();
    for(int v=t;v<288;v+=256){int i=row*2304+v*8;int4 hp=*reinterpret_cast<const int4*>(h+i),wp=*reinterpret_cast<const int4*>(w+v*8),op;
        const bf16* a=reinterpret_cast<const bf16*>(&hp);const bf16* g=reinterpret_cast<const bf16*>(&wp);bf16* o=reinterpret_cast<bf16*>(&op);
        for(int j=0;j<8;++j)o[j]=__float2bfloat16(__bfloat162float(a[j])*inv*__bfloat162float(g[j]));
        *reinterpret_cast<int4*>(out+i)=op;
    }
}
__device__ float dfly_c_sum(const bf16* h,const bf16* e,int off) {
    return __bfloat162float(__float2bfloat16(__bfloat162float(h[off])+__bfloat162float(e[off])));
}
__global__ void dfly_c_prep(const bf16* mh,const bf16* me,const bf16* qs,const bf16* rs,
 int nh,int nk,int inter,int mega,int slot,bool slot0,bf16* q,bf16* r,bf16* bk,bf16* bv,bf16* gate,bf16* out) {
    int b=blockIdx.x,t=threadIdx.x,lane=t&31,warp=t>>5;
    int kv=2*inter+nh*144,ow=inter+nh*128;
    const bf16* h=mh+(size_t(b)*8+slot)*mega;const bf16* e=me+size_t(b)*(slot0?2*nk*128:mega);
    if(!slot0){
        for(int d=t;d<inter;d+=256){float x=dfly_c_sum(h,e,d),u=dfly_c_sum(h,e,inter+d);bf16 silu=__float2bfloat16(x/(1.f+expf(-x)));out[b*ow+d]=__float2bfloat16(__bfloat162float(silu)*u);}
        for(int d=t;d<nh;d+=256)gate[b*nh+d]=__float2bfloat16(dfly_c_sum(h,e,kv+2*nk*128+d));
    }
    int total=(slot0?0:2*nh)+2*nk;
    for(int ix=warp;ix<total;ix+=8){
        int head,dim,off;float threshold;bool rms=false;const bf16* scale=nullptr;bf16* dst;
        if(!slot0 && ix<nh){head=ix;dim=128;off=2*inter+head*dim;threshold=22.627416997969522f;scale=qs+head*dim;dst=q+(b*nh+head)*dim;}
        else if(!slot0 && ix<2*nh){head=ix-nh;dim=16;off=2*inter+nh*128+head*dim;threshold=8;scale=rs+head*dim;dst=r+(b*nh+head)*dim;}
        else {int kix=ix-(slot0?0:2*nh);head=kix%nk;dim=128;rms=kix>=nk;off=kv+(rms?nk*128:0)+head*dim;threshold=22.627416997969522f;dst=(rms?bv:bk)+((b*8+slot)*nk+head)*128;}
        float sum=0;for(int d=lane;d<dim;d+=32){float x=__bfloat162float(__float2bfloat16(__bfloat162float(h[off+d])+__bfloat162float(e[(slot0?off-kv:off)+d])));if(scale)x*=__bfloat162float(scale[d]);sum+=x*x;}
        for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);sum=__shfl_sync(0xffffffff,sum,0);
        float f=rms?rsqrtf(sum/dim+1e-6f):fminf(1.f,threshold/(sqrtf(sum)+1e-6f));
        for(int d=lane;d<dim;d+=32){float x=__bfloat162float(__float2bfloat16(__bfloat162float(h[off+d])+__bfloat162float(e[(slot0?off-kv:off)+d])));if(scale)x*=__bfloat162float(scale[d]);dst[d]=__float2bfloat16(x*f);}
    }
}
__global__ void dfly_c_prep_tree(const bf16* mh,const bf16* me,const bf16* qs,const bf16* rs,
 int nh,int nk,int inter,int mega,int slot,bool slot0,int width,int blk_off,bf16* q,bf16* r,bf16* bk,bf16* bv,bf16* gate,bf16* out) {
    int m=blockIdx.x,b=m/width,w=m%width,t=threadIdx.x,lane=t&31,warp=t>>5;
    int kv=2*inter+nh*144,ow=inter+nh*128;
    const bf16* h=mh+(size_t(b)*8+slot)*mega;const bf16* e=me+size_t(m)*(slot0?2*nk*128:mega);
    if(!slot0){
        for(int d=t;d<inter;d+=256){float x=dfly_c_sum(h,e,d),u=dfly_c_sum(h,e,inter+d);bf16 silu=__float2bfloat16(x/(1.f+expf(-x)));out[m*ow+d]=__float2bfloat16(__bfloat162float(silu)*u);}
        for(int d=t;d<nh;d+=256)gate[m*nh+d]=__float2bfloat16(dfly_c_sum(h,e,kv+2*nk*128+d));
    }
    int total=(slot0?0:2*nh)+2*nk;
    for(int ix=warp;ix<total;ix+=8){
        int head,dim,off;float threshold;bool rms=false;const bf16* scale=nullptr;bf16* dst;
        if(!slot0 && ix<nh){head=ix;dim=128;off=2*inter+head*dim;threshold=22.627416997969522f;scale=qs+head*dim;dst=q+(m*nh+head)*dim;}
        else if(!slot0 && ix<2*nh){head=ix-nh;dim=16;off=2*inter+nh*128+head*dim;threshold=8;scale=rs+head*dim;dst=r+(m*nh+head)*dim;}
        else {int kix=ix-(slot0?0:2*nh);head=kix%nk;dim=128;rms=kix>=nk;off=kv+(rms?nk*128:0)+head*dim;threshold=22.627416997969522f;dst=(rms?bv:bk)+((b*24+blk_off+w)*nk+head)*128;}
        float sum=0;for(int d=lane;d<dim;d+=32){float x=__bfloat162float(__float2bfloat16(__bfloat162float(h[off+d])+__bfloat162float(e[(slot0?off-kv:off)+d])));if(scale)x*=__bfloat162float(scale[d]);sum+=x*x;}
        for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);sum=__shfl_sync(0xffffffff,sum,0);
        float f=rms?rsqrtf(sum/dim+1e-6f):fminf(1.f,threshold/(sqrtf(sum)+1e-6f));
        for(int d=lane;d<dim;d+=32){float x=__bfloat162float(__float2bfloat16(__bfloat162float(h[off+d])+__bfloat162float(e[(slot0?off-kv:off)+d])));if(scale)x*=__bfloat162float(scale[d]);dst[d]=__float2bfloat16(x*f);}
    }
}
__global__ void dfly_c_add_slot_res(const bf16* h,const bf16* delta,bf16* out,int batch,int slot){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<batch*2304)out[i]=__float2bfloat16(__bfloat162float(h[((i/2304)*8+slot)*2304+i%2304])+__bfloat162float(delta[i]));}

}
void DFly2DraftEngine::stage_b(int batch, const int32_t* slots, const int32_t* lengths,
                               const DFly2TargetKvView& target, bf16* h, CublasCtx& c,
                               cudaStream_t stream, DualGpuComm* comm) {
    if(batch<=0 || batch>max_batch_ || (tp_size_==2 && !comm)) throw std::invalid_argument("invalid DFly2 stage B arguments");
    int rows=batch*8, nh=24/tp_size_, nk=8/tp_size_, inter=8192/tp_size_;
    auto gemm=[&](int n,int k,const bf16* a,const std::string& name,bf16* o) {
        c.gemm_bf16_nt(rows,n,k,a,k,weights_.at(name).data,k,o,n);
    };
    int width=nh*273+nk*256;
    launch_rmsnorm(h,weights_.at("layers.0.input_layernorm.weight").data,b_x_,rows,2304,1e-6f,stream);
    for(int l=0;l<3;++l) {
        std::string base="layers."+std::to_string(l)+".", a=base+"self_attn.";
        if(use_fp8_weights_) linear_fp8(rows,b_x_,fp8_b_qrgkv_[l],b_qrgkv_,c,stream); else c.gemm_bf16_nt(rows,width,2304,b_x_,2304,b_qrgkv_w_[l],2304,b_qrgkv_,width);
        dfly_stage_b_qkrv_prep<<<rows,256,0,stream>>>(b_qrgkv_,weights_.at(a+"q_scale").data,weights_.at(a+"r_scale").data,lengths,nh,nk,width,l==1,b_q_,b_r_,b_k_,b_v_);
        c.gemm_bf16_nt(rows*nh,1024,16,b_r_,16,rel_proj_t_[l],16,b_rel_all_,1024);
        int splits=l==1?std::clamp(4*sm_count_/std::max(1,batch*nk),1,kMaxSplits):std::clamp(2*sm_count_/std::max(1,batch*nk),1,8);
        if(l==1) dfly_stage_b_attn_mma<true><<<dim3(splits,batch*nk),64,0,stream>>>(b_q_,b_rel_all_,target,slots,lengths,nh,nk,l,splits,attn_split_o_,attn_split_ml_);
        else dfly_stage_b_attn_mma<false><<<dim3(splits,batch*nk),64,0,stream>>>(b_q_,b_rel_all_,target,slots,lengths,nh,nk,l,splits,attn_split_o_,attn_split_ml_);
        dfly_b_merge_intra_gate_sink<<<rows*nh,32,0,stream>>>(b_q_,b_k_,b_v_,b_qrgkv_,b_rel_all_,weights_.at(a+"intra_rel_bias").data,nh,nk,width,splits,attn_split_o_,attn_split_ml_,b_ao_);
        if(use_fp8_weights_) linear_fp8(rows,b_ao_,fp8_b_wo_[l],b_out_,c,stream); else gemm(2304,nh*128,b_ao_,a+"wo_ud.weight",b_out_);
        if(tp_size_==2) launch_allreduce_bf16_2gpu(*comm,tp_rank_,b_out_,b_out_,rows*2304,stream);
        dfly_add_rmsnorm<<<rows,256,0,stream>>>(h,b_out_,weights_.at(base+"post_attention_layernorm.weight").data,b_x_);
        bool deferred=use_fp8_weights_ && rows>8;
        if(use_fp8_weights_) linear_fp8(rows,b_x_,fp8_b_gate_up_[l],b_gu_,c,stream,deferred); else c.gemm_bf16_nt(rows,2*inter,2304,b_x_,2304,b_gate_up_w_[l],2304,b_gu_,2*inter);
        bool fuse_amax=use_fp8_weights_ && rows>8;
        if(fuse_amax) CUDA_CHECK(cudaMemsetAsync(d_fp8_act_amax_,0,sizeof(unsigned),stream));
        dfly_swiglu_packed<<<(rows*inter+255)/256,256,0,stream>>>(b_gu_,b_mgate_,rows,inter,deferred?fp8_b_gate_up_[l].row_scales_448:nullptr,fuse_amax?d_fp8_act_amax_:nullptr);
        if(use_fp8_weights_) linear_fp8(rows,b_mgate_,fp8_b_down_[l],b_out_,c,stream,false,fuse_amax); else gemm(2304,inter,b_mgate_,base+"mlp.down_proj.weight",b_out_);
        if(tp_size_==2) launch_allreduce_bf16_2gpu(*comm,tp_rank_,b_out_,b_out_,rows*2304,stream);
        std::string next=l==2?"norm.weight":"layers."+std::to_string(l+1)+".input_layernorm.weight";
        dfly_add_rmsnorm<<<rows,256,0,stream>>>(h,b_out_,weights_.at(next).data,b_x_);
    }
    CUDA_CHECK(cudaMemcpyAsync(h,b_x_,size_t(rows)*2304*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));
    CUDA_CHECK(cudaGetLastError());
}
}

namespace i2m {
namespace {
__global__ void dfly_prev_token(const int32_t* ids,int32_t* out,int batch,int gamma,int slot) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b<batch) out[b]=ids[b*gamma+slot-2];
}
__global__ void dfly_tap(const bf16* src,float* dst,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) dst[i]=__bfloat162float(src[i]);
}
__global__ void dfly_c_tap(const bf16* src,float* dst,int batch,int gamma,int slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<batch*2304) dst[((i/2304)*gamma+slot-1)*2304+i%2304]=__bfloat162float(src[i]);
}
__device__ bool dfly_better(float x,int id,float best,int bi);
__global__ void dfly_greedy_split(const float* logits, int local, int offset, int vocab,
                                  const float* temps, float* vals, int32_t* ids) {
    int b=blockIdx.x, split=blockIdx.y, t=threadIdx.x;
    if (temps[b] > 0.f) return;
    __shared__ float sv[256]; __shared__ int si[256];
    float best=-INFINITY; int bi=-1;
    int begin=local*split/16, end=local*(split+1)/16;
    size_t base=size_t(b)*local, first=(base+begin)&~size_t(3), last=base+end;
    for(size_t p=first+size_t(t)*4;p<last;p+=1024) {
        float v[4];
        if(p+4<=base+local) { float4 q=*reinterpret_cast<const float4*>(logits+p); v[0]=q.x;v[1]=q.y;v[2]=q.z;v[3]=q.w; }
        else for(int u=0;u<4;++u) v[u]=p+u<base+local?logits[p+u]:-INFINITY;
        for(int u=0;u<4;++u) { size_t pos=p+u; if(pos<base+begin || pos>=last) continue;
            int gid=offset+int(pos-base); if(gid<vocab && dfly_better(v[u],gid,best,bi)) {best=v[u];bi=gid;}
        }
    }
    sv[t]=best; si[t]=bi; __syncthreads();
    for(int d=128;d;d>>=1) {
        if(t<d && si[t+d]>=0 && (si[t]<0 || sv[t+d]>sv[t] ||
           (sv[t+d]==sv[t] && si[t+d]<si[t]))) { sv[t]=sv[t+d]; si[t]=si[t+d]; }
        __syncthreads();
    }
    if(!t) { vals[b*1024+split]=sv[0]; ids[b*1024+split]=si[0]; }
}
__global__ void dfly_greedy_merge(const float* vals, const int32_t* ids, const float* temps,
                                  float* out, int32_t* out_ids) {
    int b=blockIdx.x,t=threadIdx.x; if(temps[b]>0.f) return;
    float v=t<16?vals[b*1024+t]:-INFINITY; int id=t<16?ids[b*1024+t]:-1;
    for(int d=16;d;d>>=1) {
        float other=__shfl_down_sync(0xffffffff,v,d);
        int oi=__shfl_down_sync(0xffffffff,id,d);
        if(oi>=0 && (id<0 || other>v || (other==v && oi<id))) { v=other; id=oi; }
    }
    if(!t) { out[b*64]=30.f*tanhf(v/30.f); out_ids[b*64]=id; }
    if(t>0) { out[b*64+t]=-INFINITY; out_ids[b*64+t]=-1; }
    out[b*64+t+32]=-INFINITY; out_ids[b*64+t+32]=-1;
}
__device__ bool dfly_better(float x,int id,float best,int bi) {
    return id>=0 && (bi<0 || x>best || (x==best && id<bi));
}
__device__ int dfly_bin(float mx,float x) {
    if(x==mx) return 0;
    if(!isfinite(mx) || !isfinite(x)) return 127;
    return min(127,max(0,int(fminf((mx-x)*4.f,127.f))));
}
__global__ void dfly_top64_stochastic_split(const float* logits,int local,int offset,int vocab,
 const float* temps,float* vals,int32_t* ids) {
    int b=blockIdx.x,split=blockIdx.y,t=threadIdx.x;
    if(!(temps[b]>0.f)) return;
    __shared__ float sv[256],cand_v[512]; __shared__ int si[256],cand_i[512],hist[128],count,cut,overflow;
    int begin=local*split/16,end=local*(split+1)/16;
    float best=-INFINITY;int bi=-1;
    // Align the vector address independently of the split boundary and row stride.
    size_t base=size_t(b)*local; size_t first=(base+begin)&~size_t(3), last=base+end;
    for(size_t p=first+size_t(t)*4;p<last;p+=1024) {
        float v[4]; if(p+4<=base+local) {float4 vv=*reinterpret_cast<const float4*>(logits+p);v[0]=vv.x;v[1]=vv.y;v[2]=vv.z;v[3]=vv.w;}
        else for(int u=0;u<4;++u) v[u]=p+u<base+local?logits[p+u]:-INFINITY;
        #pragma unroll
        for(int u=0;u<4;++u) { size_t pos=p+u; if(pos<base+begin || pos>=last) continue;
            int gid=offset+int(pos-base);if(gid>=vocab) continue;
            if(dfly_better(v[u],gid,best,bi)) {best=v[u];bi=gid;}
        }
    }
    sv[t]=best;si[t]=bi;__syncthreads();
    for(int d=128;d;d>>=1) {if(t<d && dfly_better(sv[t+d],si[t+d],sv[t],si[t])){sv[t]=sv[t+d];si[t]=si[t+d];}__syncthreads();}
    float mx=sv[0]; if(t<128) hist[t]=0; __syncthreads();
    for(size_t p=first+size_t(t)*4;p<last;p+=1024) {
        // Last vector can extend past the allocated row: use scalar tail loads.
        float v[4]; if(p+4<=base+local) {float4 vv=*reinterpret_cast<const float4*>(logits+p);v[0]=vv.x;v[1]=vv.y;v[2]=vv.z;v[3]=vv.w;}
        else for(int u=0;u<4;++u) v[u]=p+u<base+local?logits[p+u]:-INFINITY;
        for(int u=0;u<4;++u) {size_t pos=p+u;if(pos<base+begin || pos>=last || offset+int(pos-base)>=vocab) continue;atomicAdd(&hist[dfly_bin(mx,v[u])],1);}
    }
    __syncthreads();
    if(!t){int sum=0;cut=127;for(int j=0;j<128;++j){sum+=hist[j];if(sum>=64){cut=j;break;}} count=0;overflow=sum>512;}
    __syncthreads();
    if(!overflow) {
        for(size_t p=first+size_t(t)*4;p<last;p+=1024) {
            float v[4];if(p+4<=base+local){float4 vv=*reinterpret_cast<const float4*>(logits+p);v[0]=vv.x;v[1]=vv.y;v[2]=vv.z;v[3]=vv.w;}
            else for(int u=0;u<4;++u)v[u]=p+u<base+local?logits[p+u]:-INFINITY;
            for(int u=0;u<4;++u){size_t pos=p+u;if(pos<base+begin || pos>=last)continue;int gid=offset+int(pos-base);if(gid>=vocab || dfly_bin(mx,v[u])>cut)continue;int idx=atomicAdd(&count,1);cand_v[idx]=v[u];cand_i[idx]=gid;}
        }
    }
    __syncthreads();
    float prev=INFINITY;int prev_id=-1;
    for(int k=0;k<64;++k) {
        best=-INFINITY;bi=-1;
        if(overflow) {
            for(int j=begin+t;j<end;j+=256){int gid=offset+j;if(gid>=vocab)continue;float x=logits[base+j];
                if(k && !(x<prev || (x==prev && gid>prev_id)))continue;
                if(dfly_better(x,gid,best,bi)){best=x;bi=gid;}}
        } else {
            for(int j=t;j<count;j+=256){float x=cand_v[j];int gid=cand_i[j];
                if(k && !(x<prev || (x==prev && gid>prev_id)))continue;
                if(dfly_better(x,gid,best,bi)){best=x;bi=gid;}}
        }
        sv[t]=best;si[t]=bi;__syncthreads();
        for(int d=128;d;d>>=1){if(t<d && dfly_better(sv[t+d],si[t+d],sv[t],si[t])){sv[t]=sv[t+d];si[t]=si[t+d];}__syncthreads();}
        prev=sv[0];prev_id=si[0];if(!t){size_t out=(size_t(b)*16+split)*64+k;vals[out]=prev;ids[out]=prev_id;}__syncthreads();
    }
}
__global__ void dfly_top64_stochastic_merge(const float* vals,const int32_t* ids,const float* temps,
 float* out,int32_t* out_ids) {
    int b=blockIdx.x;if(!(temps[b]>0.f) || threadIdx.x) return;
    int pos[16]={};float cv[64];int ci[64];
    for(int k=0;k<64;++k){float best=-INFINITY;int bi=-1,bs=-1;
        for(int s=0;s<16;++s){int idx=(b*16+s)*64+pos[s];float x=vals[idx];int id=ids[idx];if(dfly_better(x,id,best,bi)){best=x;bi=id;bs=s;}}
        if(bs>=0) ++pos[bs];float capped=bi<0?-INFINITY:30.f*tanhf(best/30.f);
        int j=k;while(j>0 && dfly_better(capped,bi,cv[j-1],ci[j-1])){cv[j]=cv[j-1];ci[j]=ci[j-1];--j;}cv[j]=capped;ci[j]=bi;
    }
    for(int k=0;k<64;++k){out[b*64+k]=cv[k];out_ids[b*64+k]=ci[k];}
}
__global__ void dfly_sample_from_top64(const float* allvals,const int32_t* allids,
                            const float* temp,const uint64_t* seeds,const uint64_t* steps,int gamma,
                            int s,int32_t* ids,int32_t* topids,float* probs,float* tap) {
    int b=blockIdx.x; if(threadIdx.x) return;
    const float* vals=allvals+b*64; const int32_t* indices=allids+b*64;
    int row=b*gamma+s-1; if(tap) tap[row]=vals[0];
    double sum=0; for(int j=0;j<64;++j) { double x=(temp[b]>0 && indices[j]>=0)?exp(double(vals[j]-vals[0])/temp[b]):(j==0?1.0:0.0); probs[row*64+j]=float(x); sum+=x; topids[row*64+j]=(temp[b]<=0 && j>0)?0:indices[j]; }
    double u=temp[b]>0?rng_u01(seeds[b],steps[b],s):0, cum=0; int chosen=indices[0];
    for(int j=0;j<64;++j) { probs[row*64+j]=float(probs[row*64+j]/sum); cum+=probs[row*64+j]; if(u<cum) {chosen=indices[j]; u=2;} }
    ids[row]=chosen;
}
}
namespace {
__device__ void tree_insert(float x,int id,float* v,int* ids) {
 if(id<0 || isnan(x)) return;
 for(int k=0;k<4;++k) if(x>v[k] || (x==v[k] && (ids[k]<0 || id<ids[k]))) {
  for(int j=3;j>k;--j) {v[j]=v[j-1];ids[j]=ids[j-1];} v[k]=x;ids[k]=id;break;
 }
}

__global__ void dfly_pack_hraw(const bf16* in, bf16* out, int rows, int max_s) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<rows*288) {int r=i/288, j=i%288; reinterpret_cast<int4*>(out)[i]=reinterpret_cast<const int4*>(in)[(r/max_s*8+r%max_s+1)*288+j];}
}
__global__ void dfly_shortlist_extract_64(const bf16* logits,int local,int off,int vocab,int K,int32_t* out,const float* row_scales=nullptr) {
 int row=blockIdx.x,stripe=blockIdx.y,t=threadIdx.x,ns=K/64;
 __shared__ float sm[128]; __shared__ int hist[128],cut,cnt;
 float mx=-INFINITY;
 for(int g=0;;++g) {int v=((g*2+t/64)*ns+stripe)*64+t%64;if((g*2*ns+stripe)*64>=local)break;
  if(v<local && off+v<vocab) {float x=__bfloat162float(logits[size_t(row)*local+v])*(row_scales?row_scales[v]:1.f);if(isfinite(x))mx=fmaxf(mx,x);}}
 sm[t]=mx;hist[t]=0;__syncthreads();
 for(int d=64;d;d>>=1){if(t<d)sm[t]=fmaxf(sm[t],sm[t+d]);__syncthreads();} mx=sm[0];
 for(int g=0;;++g){int v=((g*2+t/64)*ns+stripe)*64+t%64;if((g*2*ns+stripe)*64>=local)break;
  if(v<local && off+v<vocab){float x=__bfloat162float(logits[size_t(row)*local+v])*(row_scales?row_scales[v]:1.f);if(isfinite(x)){int bin=min(127,max(0,int(fminf((mx-x)*4.f,127.f))));atomicAdd(&hist[bin],1);}}}
 __syncthreads();if(!t){int n=0;cut=127;for(int j=0;j<128;++j){n+=hist[j];if(n>=64){cut=j;break;}}cnt=0;}__syncthreads();
 for(int phase=0;phase<2;++phase){for(int g=0;;++g){int v=((g*2+t/64)*ns+stripe)*64+t%64;if((g*2*ns+stripe)*64>=local)break;
  if(v<local && off+v<vocab){float x=__bfloat162float(logits[size_t(row)*local+v])*(row_scales?row_scales[v]:1.f);if(isfinite(x)){int bin=min(127,max(0,int(fminf((mx-x)*4.f,127.f))));if(phase==0?bin<cut:bin==cut){int p=atomicAdd(&cnt,1);if(p<64)out[size_t(row)*K+stripe*64+p]=v;}}}}
  __syncthreads();}
 for(int j=cnt+t;j<64;j+=128)out[size_t(row)*K+stripe*64+j]=-1;
}
template<int W> __global__ void dfly_shortlist_lm_head(const bf16* x,const bf16* weights,const int32_t* ids,int K,int slot,int max_s,float* out) {
 int b=blockIdx.x, warp=threadIdx.x/32,lane=threadIdx.x%32,k=blockIdx.y*8+warp;
 __shared__ __align__(16) bf16 sx[W][2304];
 for(int i=threadIdx.x;i<W*288;i+=256)reinterpret_cast<int4*>(sx)[i]=reinterpret_cast<const int4*>(x+size_t(b)*W*2304)[i];
 __syncthreads();int id=ids[(size_t(b)*max_s+slot)*K+k];
 if(id<0){if(!lane)for(int m=0;m<W;++m)out[size_t(b*W+m)*K+k]=-INFINITY;return;}
 float acc[W]={};
 #pragma unroll
 for(int c=0;c<9;++c){int4 wv=*reinterpret_cast<const int4*>(weights+size_t(id)*2304+c*256+lane*8);const bf16* wp=reinterpret_cast<const bf16*>(&wv);
  #pragma unroll
  for(int m=0;m<W;++m){int4 xv=*reinterpret_cast<const int4*>(&sx[m][c*256+lane*8]);const bf16* xp=reinterpret_cast<const bf16*>(&xv);
   #pragma unroll
   for(int j=0;j<8;++j)acc[m]=fmaf(__bfloat162float(wp[j]),__bfloat162float(xp[j]),acc[m]);}}
 #pragma unroll
 for(int m=0;m<W;++m){for(int d=16;d;d>>=1)acc[m]+=__shfl_down_sync(0xffffffff,acc[m],d);if(!lane)out[size_t(b*W+m)*K+k]=acc[m];}
}
template<int W> __global__ void dfly_shortlist_lm_head_fp8(const bf16* x,const uint8_t* weights,const float* scales,const int32_t* ids,int K,int slot,int max_s,float* out) {
 int b=blockIdx.x,warp=threadIdx.x/32,lane=threadIdx.x%32,k=blockIdx.y*8+warp;
 __shared__ __align__(16) bf16 sx[W][2304];
 for(int i=threadIdx.x;i<W*288;i+=256)reinterpret_cast<int4*>(sx)[i]=reinterpret_cast<const int4*>(x+size_t(b)*W*2304)[i];
 __syncthreads();int id=ids[(size_t(b)*max_s+slot)*K+k];
 if(id<0){if(!lane)for(int m=0;m<W;++m)out[size_t(b*W+m)*K+k]=-INFINITY;return;}
 float acc[W]={};
 #pragma unroll
 for(int c=0;c<9;++c){uint2 wv=*reinterpret_cast<const uint2*>(weights+size_t(id)*2304+c*256+lane*8);__half2 h[4];
  fp8x4_e4m3_to_half2x2(wv.x,h[0],h[1]);fp8x4_e4m3_to_half2x2(wv.y,h[2],h[3]);
  float2 wf[4];for(int j=0;j<4;++j)wf[j]=__half22float2(h[j]);
  #pragma unroll
  for(int m=0;m<W;++m){int4 xv=*reinterpret_cast<const int4*>(&sx[m][c*256+lane*8]);const bf16* xp=reinterpret_cast<const bf16*>(&xv);
   #pragma unroll
   for(int j=0;j<4;++j){acc[m]=fmaf(wf[j].x,__bfloat162float(xp[2*j]),acc[m]);acc[m]=fmaf(wf[j].y,__bfloat162float(xp[2*j+1]),acc[m]);}}}
 #pragma unroll
 for(int m=0;m<W;++m){for(int d=16;d;d>>=1)acc[m]+=__shfl_down_sync(0xffffffff,acc[m],d);if(!lane)out[size_t(b*W+m)*K+k]=acc[m]*scales[id];}
}
__global__ void dfly_shortlist_top4_lse(const int32_t* ids,const float* logits,int K,int width,int slot,int max_s,int off,float inv_tau,float* top,int32_t* ti,float* lm,float* ls,float* lp,int32_t* gid,bool tp){
 int m=blockIdx.x,t=threadIdx.x,b=m/width;const int32_t* ir=ids+(size_t(b)*max_s+slot)*K;const float* lr=logits+size_t(m)*K;
 float zreg[16],v[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY},mx=-INFINITY;int ix[4]={-1,-1,-1,-1};
 for(int j=0;j<16;++j)zreg[j]=-INFINITY;
 for(int k=t,j=0;k<K;k+=256,++j){int id=ir[k];float x=lr[k];if(id>=0 && isfinite(x)){float z=30.f*tanhf(x/30.f)*inv_tau;zreg[j]=z;mx=fmaxf(mx,z);tree_insert(z,off+id,v,ix);}}
 __shared__ float sm[256],sv[256][4];__shared__ int si[256][4];sm[t]=mx;for(int k=0;k<4;++k){sv[t][k]=v[k];si[t][k]=ix[k];}__syncthreads();
 for(int d=128;d;d>>=1){if(t<d){sm[t]=fmaxf(sm[t],sm[t+d]);for(int k=0;k<4;++k)tree_insert(sv[t+d][k],si[t+d][k],sv[t],si[t]);}__syncthreads();}
 mx=sm[0];float sum=0;if(isfinite(mx))for(int j=0;j<(K+255)/256;++j)sum+=expf(zreg[j]-mx);__syncthreads();sm[t]=sum;__syncthreads();
 for(int d=128;d;d>>=1){if(t<d)sm[t]+=sm[t+d];__syncthreads();}
 if(!t){lm[m]=mx;ls[m]=sm[0];for(int k=0;k<4;++k){top[m*4+k]=sv[0][k];ti[m*4+k]=si[0][k];if(!tp){lp[m*4+k]=sv[0][k]-(mx+logf(sm[0]));gid[m*4+k]=si[0][k];}}}
}
__global__ void tree_top_split(const float* logits,int local,int off,int vocab,float inv_tau,float eff_tau,float2* ms,float* vs,int32_t* ids) {
 int m=blockIdx.x,part=blockIdx.y,t=threadIdx.x,begin=local*part/16,end=local*(part+1)/16;
 float v[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};int ix[4]={-1,-1,-1,-1};float mx=-INFINITY;
 if(local%4==0) {
  for(int j=(begin/4+t)*4;j<end;j+=1024){float4 q=*reinterpret_cast<const float4*>(logits+size_t(m)*local+j);float x[4]={q.x,q.y,q.z,q.w};
   for(int k=0;k<4;++k){int vj=j+k,id=off+vj;if(vj>=begin && vj<end && id<vocab && isfinite(x[k])){mx=fmaxf(mx,x[k]);tree_insert(x[k],id,v,ix);}}}
 } else for(int j=begin+t;j<end;j+=256){int id=off+j;float x=logits[size_t(m)*local+j];if(id<vocab && isfinite(x)){mx=fmaxf(mx,x);tree_insert(x,id,v,ix);}}
 __shared__ float sm[256],sv[256][4];__shared__ int si[256][4];sm[t]=mx;
 for(int k=0;k<4;++k) {sv[t][k]=v[k];si[t][k]=ix[k];} __syncthreads();
 for(int d=128;d;d>>=1) {if(t<d) {sm[t]=fmaxf(sm[t],sm[t+d]);for(int k=0;k<4;++k)tree_insert(sv[t+d][k],si[t+d][k],sv[t],si[t]);} __syncthreads();}
 float raw_mx=sm[0];mx=30.f*tanhf(raw_mx/30.f)*inv_tau;float sum=0.f;
 float cutoff=(mx-24.f)*eff_tau; float raw_thresh=cutoff<=-30.f?-INFINITY:30.f*atanhf(fminf(29.999f,fmaxf(-29.999f,cutoff))/30.f);
 if(isfinite(raw_mx)) {
  if(local%4==0){for(int j=(begin/4+t)*4;j<end;j+=1024){float4 q=*reinterpret_cast<const float4*>(logits+size_t(m)*local+j);float x[4]={q.x,q.y,q.z,q.w};
   for(int k=0;k<4;++k){int vj=j+k;if(vj>=begin && vj<end && off+vj<vocab && isfinite(x[k]) && x[k]>=raw_thresh)sum+=expf(30.f*tanhf(x[k]/30.f)*inv_tau-mx);}}}
  else for(int j=begin+t;j<end;j+=256){float x=logits[size_t(m)*local+j];if(off+j<vocab && isfinite(x) && x>=raw_thresh)sum+=expf(30.f*tanhf(x/30.f)*inv_tau-mx);}
 }
 if(!isfinite(raw_mx))mx=-INFINITY;
 __syncthreads();sm[t]=sum;__syncthreads();for(int d=128;d;d>>=1){if(t<d)sm[t]+=sm[t+d];__syncthreads();}
 if(!t) {int at=m*16+part;ms[at]=make_float2(mx,sm[0]);for(int k=0;k<4;++k){vs[at*4+k]=si[0][k]>=0?30.f*tanhf(sv[0][k]/30.f)*inv_tau:-INFINITY;ids[at*4+k]=si[0][k];}}
}
__global__ void tree_top_merge(const float2* ms,const float* vs,const int32_t* ids,float* top,int32_t* ti,float* lm,float* ls,float* logp,int32_t* gid,bool tp) {
 if(threadIdx.x)return;int m=blockIdx.x;float mx=-INFINITY,sum=0,v[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};int ix[4]={-1,-1,-1,-1};
 for(int s=0;s<16;++s){float2 p=ms[m*16+s];if(p.y>0){float n=fmaxf(mx,p.x);sum=(sum>0?sum*expf(mx-n):0.f)+p.y*expf(p.x-n);mx=n;}for(int k=0;k<4;++k)tree_insert(vs[(m*16+s)*4+k],ids[(m*16+s)*4+k],v,ix);}
 lm[m]=mx;ls[m]=sum;for(int k=0;k<4;++k){top[m*4+k]=v[k];ti[m*4+k]=ix[k];if(!tp){logp[m*4+k]=v[k]-(mx+logf(sum));gid[m*4+k]=ix[k];}}
}
__global__ void tree_init(const int32_t* anchor,int32_t* tok,int32_t* par,int32_t* depth,float* score,int32_t* beam,float* bs,int32_t* anc,int B) {
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=B)return;tok[b*64]=anchor[b];par[b*64]=-1;depth[b*64]=0;score[b*64]=0;beam[b*4]=0;bs[b*4]=0;anc[b*32]=0;
}
__global__ void tree_expand(const float* lp,const int32_t* ids,int32_t* tok,int32_t* par,int32_t* depth,float* score,const int32_t* beam,const float* bs,const int32_t* anc,int32_t* next,float* ns,int32_t* na,int32_t* nt,int width,int children,int wn,int slot,int co,int bo) {
 if(threadIdx.x)return;int b=blockIdx.x;
 for(int w=0;w<width;++w)for(int c=0;c<children;++c){int i=co+w*children+c,id=ids[(b*width+w)*4+c];float p=lp[(b*width+w)*4+c];tok[b*64+i]=id;par[b*64+i]=beam[b*4+w];depth[b*64+i]=slot;score[b*64+i]=(id>=0 && isfinite(p))?bs[b*4+w]+p:-1e30f;}
 unsigned used=0;for(int w=0;w<wn;++w){int best=-1;for(int j=0;j<width*children;++j)if(!(used&(1u<<j)) && (best<0 || score[b*64+co+j]>score[b*64+co+best]))best=j;used|=1u<<best;int pw=best/children,cid=co+best;next[b*4+w]=cid;ns[b*4+w]=score[b*64+cid];nt[b*wn+w]=max(0,tok[b*64+cid]);for(int t=0;t<slot;++t)na[(b*4+w)*8+t]=anc[(b*4+pw)*8+t];na[(b*4+w)*8+slot]=bo+pw;}
}
__global__ void tree_res(const bf16* h,const bf16* delta,bf16* out,int M,int width,int slot) {int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<M*2304){int m=i/2304,b=m/width;out[i]=__float2bfloat16(__bfloat162float(h[(size_t(b)*8+slot)*2304+i%2304])+__bfloat162float(delta[i]));}}
}
void dfly2_test_shortlist_fp8(const bf16* x,const bf16* weights,const int32_t* ids,int batch,int width,int K,int N,float* ref,float* out,cudaStream_t stream) {
 uint8_t* packed;float *scales,*scales448;
 CUDA_CHECK(cudaMalloc(&packed,size_t(N)*2304));CUDA_CHECK(cudaMalloc(&scales,size_t(N)*sizeof(float)));CUDA_CHECK(cudaMalloc(&scales448,size_t(N)*sizeof(float)));
 fp8_pack_rows<<<N,256,0,stream>>>(weights,packed,scales,scales448,N,2304);
 dim3 grid(batch,K/8);
#define TEST_SHORTLIST(W) dfly_shortlist_lm_head<W><<<grid,256,0,stream>>>(x,weights,ids,K,0,1,ref);dfly_shortlist_lm_head_fp8<W><<<grid,256,0,stream>>>(x,packed,scales,ids,K,0,1,out)
 if(width==1){TEST_SHORTLIST(1);}else if(width==2){TEST_SHORTLIST(2);}else if(width==3){TEST_SHORTLIST(3);}else{TEST_SHORTLIST(4);}
#undef TEST_SHORTLIST
 CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaFree(packed));CUDA_CHECK(cudaFree(scales));CUDA_CHECK(cudaFree(scales448));
}
void DFly2DraftEngine::init_fp8_lm_head(const bf16* lm_head_w, int local_vocab, cudaStream_t stream) {
    const char* fp8_lm_env = std::getenv("I2M_DFLY2_FP8_LM_HEAD");
    if (!shortlist_enabled_ || !use_fp8_weights_ || tp_size_ != 1 || (fp8_lm_env && std::strcmp(fp8_lm_env, "0") == 0)) return;
    if (!lm_head_w || local_vocab <= 0 || local_vocab > 201024) return;
    if (fp8_lm_head_.data && fp8_lm_head_src_ == lm_head_w && fp8_lm_head_.N == local_vocab) return;
    CUDA_CHECK(cudaSetDevice(device_));
    clear_draft_tree_graphs();
    if (fp8_lm_head_.data) CUDA_CHECK(cudaFree(fp8_lm_head_.data));
    if (fp8_lm_head_.row_scales) CUDA_CHECK(cudaFree(fp8_lm_head_.row_scales));
    if (fp8_lm_head_.row_scales_448) CUDA_CHECK(cudaFree(fp8_lm_head_.row_scales_448));
    fp8_lm_head_ = {}; fp8_lm_head_src_ = nullptr;
    pack_fp8(fp8_lm_head_, lm_head_w, local_vocab, 2304, stream);
    fp8_lm_head_src_ = lm_head_w;
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
void DFly2DraftEngine::draft_tree(int batch,int tree_size,const int32_t* anchors,const bf16* prev,
 const int32_t* slots,const int32_t* lengths,const DFly2TargetKvView& target,int32_t* tokens,int32_t* parent,int32_t* depth,CublasCtx& c,cudaStream_t stream,DualGpuComm* comm,float tau_rank,bool allow_draft_graph) {
 static const float env_tau=[] { const char* v=std::getenv("I2M_DFLY2_TREE_TAU"); return v ? std::strtof(v,nullptr) : 0.f; }();
 const float eff_tau=env_tau>0.f ? env_tau : tau_rank;
 if(!(eff_tau>0.f) || !std::isfinite(eff_tau)) throw std::invalid_argument("invalid DFly2 tree temperature");
 const float inv_tau=1.f/eff_tau;
 const int max_s=tree_size==6?4:tree_size==7?5:tree_size==8?6:std::min(tree_size<=5?4:7,tree_size-1);
 if(batch<=0 || batch>max_batch_ || tree_size<2 || tree_size>16 || target.local_vocab<=0 || target.local_vocab>201024/tp_size_ || (tp_size_!=1 && !comm)) throw std::invalid_argument("invalid DFly2 tree arguments");
 const char* graph_env = std::getenv("I2M_DFLY2_DRAFT_GRAPH");
 cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
 CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
 const char* fp8_lm_env=std::getenv("I2M_DFLY2_FP8_LM_HEAD");
 bool want_fp8_lm=shortlist_enabled_ && use_fp8_weights_ && tp_size_==1 && (!fp8_lm_env || std::strcmp(fp8_lm_env,"0")!=0);
 if(want_fp8_lm && capture==cudaStreamCaptureStatusNone && (fp8_lm_head_src_!=target.lm_head_w || fp8_lm_head_.N!=target.local_vocab)) {
  clear_draft_tree_graphs();
  if(fp8_lm_head_.data) CUDA_CHECK(cudaFree(fp8_lm_head_.data));
  if(fp8_lm_head_.row_scales) CUDA_CHECK(cudaFree(fp8_lm_head_.row_scales));
  if(fp8_lm_head_.row_scales_448) CUDA_CHECK(cudaFree(fp8_lm_head_.row_scales_448));
  fp8_lm_head_={};fp8_lm_head_src_=nullptr;
  pack_fp8(fp8_lm_head_,target.lm_head_w,target.local_vocab,2304,stream);fp8_lm_head_src_=target.lm_head_w;
 }
 bool use_fp8_lm=want_fp8_lm && fp8_lm_head_.data && fp8_lm_head_src_==target.lm_head_w && fp8_lm_head_.N==target.local_vocab;

 if (allow_draft_graph && (!graph_env || std::strcmp(graph_env,"0") != 0) && tp_size_ == 1 && capture == cudaStreamCaptureStatusNone) {
  uint32_t tau_bits; std::memcpy(&tau_bits, &eff_tau, sizeof(tau_bits));
  auto ptr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  std::vector<uintptr_t> key = {uintptr_t(batch), uintptr_t(tree_size), uintptr_t(tau_bits),
   ptr(anchors),ptr(prev),ptr(slots),ptr(lengths),ptr(tokens),ptr(parent),ptr(depth),
   ptr(target.l20_local_k),ptr(target.l20_local_v),ptr(target.l22_local_k),ptr(target.l22_local_v),
   ptr(target.global_kv_pool),ptr(target.block_table),ptr(target.embed_w),ptr(target.embed_norm_w),ptr(target.lm_head_w),
   uintptr_t(target.local_vocab),uintptr_t(target.vocab_offset),uintptr_t(target.unpadded_vocab),
   uintptr_t(target.local_kv_stride),uintptr_t(target.global_kv_planes),uintptr_t(target.l23_global_layer_idx),
   uintptr_t(target.max_blocks_per_seq),ptr(&c),ptr(stream)};
  auto it = std::find_if(draft_tree_graphs_.begin(),draft_tree_graphs_.end(),[&](const auto& e){return e.key==key;});
  if (it == draft_tree_graphs_.end() && draft_tree_graphs_.size() < 32) {
   draft_tree_graphs_.push_back({std::move(key),nullptr,0});
   it = draft_tree_graphs_.end()-1;
  }
  if (it != draft_tree_graphs_.end()) {
   if (it->exec) { CUDA_CHECK(cudaGraphLaunch(it->exec,stream)); return; }
   if (it->warmup_hits > 0) {
    cudaError_t begin_status=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
    if (begin_status == cudaErrorStreamCaptureUnsupported) {
     // The legacy default stream cannot be captured.
     cudaGetLastError();
     it->warmup_hits=-1;
    } else {
    CUDA_CHECK(begin_status);
    try { draft_tree(batch,tree_size,anchors,prev,slots,lengths,target,tokens,parent,depth,c,stream,comm,tau_rank,allow_draft_graph); }
    catch (...) { cudaGraph_t abandoned=nullptr; cudaStreamEndCapture(stream,&abandoned); if (abandoned) cudaGraphDestroy(abandoned); throw; }
    cudaGraph_t graph=nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    cudaError_t status=cudaGraphInstantiateWithFlags(&it->exec,graph,0);
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(status);
    CUDA_CHECK(cudaGraphLaunch(it->exec,stream));
    return;
    }
   }
   if (it->warmup_hits == 0) it->warmup_hits=1;
  }
 }
 struct TuneGuard { CublasCtx& c; bool saved; ~TuneGuard(){c.enable_autotune=saved;} } guard{c,c.enable_autotune};
 c.enable_autotune=false;
 int nh=24/tp_size_,nk=8/tp_size_,inter=2304/tp_size_,mega=2*inter+nh*145+nk*256,kv_off=2*inter+nh*144,ow=inter+nh*128;
 const std::string base="hidden_correction.",a=base+"attention.";
 stage_a(batch,anchors,prev,target,c_h_,c,stream);stage_b(batch,slots,lengths,target,c_h_,c,stream,comm);
 if(shortlist_enabled_) {
  dfly_pack_hraw<<<(batch*max_s*288+255)/256,256,0,stream>>>(c_h_,t_hraw_pack_,batch*max_s,max_s);
  int chunk=std::max(1,(c_logits_bf16_rows_ & ~15)/max_s);
  for(int b0=0;b0<batch;b0+=chunk){int n=std::min(batch-b0,chunk)*max_s;bf16* raw=reinterpret_cast<bf16*>(c_logits_);
   bool fp8_raw=use_fp8_lm && n>8 && fp8_lm_head_.N==fp8_lm_head_.N_pad;
   if(fp8_raw) linear_fp8(n,t_hraw_pack_+size_t(b0)*max_s*2304,fp8_lm_head_,raw,c,stream,true);
   else c.gemm_bf16_nt(n,target.local_vocab,2304,t_hraw_pack_+size_t(b0)*max_s*2304,2304,target.lm_head_w,2304,raw,target.local_vocab);
   dfly_shortlist_extract_64<<<dim3(n,short_k_local_/64),128,0,stream>>>(raw,target.local_vocab,target.vocab_offset,target.unpadded_vocab,short_k_local_,t_short_ids_+size_t(b0)*max_s*short_k_local_,fp8_raw?fp8_lm_head_.row_scales_448:nullptr);
  }
 }
 launch_rmsnorm(c_h_,weights_.at(base+"hidden_norm.weight").data,b_x_,batch*8,2304,1e-6f,stream);
 if(use_fp8_weights_) linear_fp8(batch*8,b_x_,fp8_c_mega_wh_,c_mega_h_,c,stream); else c.gemm_bf16_nt(batch*8,mega,2304,b_x_,2304,c_mega_wh_,2304,c_mega_h_,mega);
 launch_rmsnorm(embed_,weights_.at(base+"embed_norm.weight").data,enorm_,batch,2304,1e-6f,stream);
 tree_init<<<(batch+255)/256,256,0,stream>>>(anchors,t_cand_tok_,t_cand_parent_,t_cand_depth_,t_cand_score_,t_beam_cand_[0],t_beam_score_[0],t_beam_anc_[0],batch);
 if(use_fp8_weights_) linear_fp8(batch,enorm_,fp8_c_mega_we_.slice_rows(kv_off,2*nk*128),c_mega_e_,c,stream); else c.gemm_bf16_nt(batch,2*nk*128,2304,enorm_,2304,c_mega_we_+size_t(kv_off)*2304,2304,c_mega_e_,2*nk*128);
 dfly_c_prep_tree<<<batch,256,0,stream>>>(c_mega_h_,c_mega_e_,weights_.at(a+"q_scale").data,weights_.at(a+"r_scale").data,nh,nk,inter,mega,0,true,1,0,b_q_,b_r_,c_tree_blk_k_,c_tree_blk_v_,b_sink_,c_out_in_);
 int widths16[8]={0,1,4,4,3,2,1,1},widths8[8]={0,1,3,3,2,2,1,0};int children16[8]={0,4,4,4,4,4,4,3};
 int widths6[8]={0,1,3,3,2,0,0,0},widths7[8]={0,1,3,3,2,1,0,0};
 int* table=tree_size>8?widths16:tree_size==6?widths6:tree_size==7?widths7:widths8;
 int widths[8]={};for(int s=1;s<=7;++s) widths[s]=std::min(table[s],max_beam_m_/batch);
 int co=1,bo=1,cur=0;
 for(int s=1;s<=max_s;++s) {
  int w=widths[s],M=batch*w,cs=tree_size>8?children16[s]:4,wn=s<max_s?widths[s+1]:0;
  if(s>=2){launch_embed_rmsnorm(t_beam_tok_,target.embed_w,target.embed_norm_w,embed_,M,2304,1e-6f,stream);launch_rmsnorm(embed_,weights_.at(base+"embed_norm.weight").data,enorm_,M,2304,1e-6f,stream);}
  if(use_fp8_weights_) linear_fp8(M,enorm_,fp8_c_mega_we_,c_mega_e_,c,stream); else c.gemm_bf16_nt(M,mega,2304,enorm_,2304,c_mega_we_,2304,c_mega_e_,mega);
  dfly_c_prep_tree<<<M,256,0,stream>>>(c_mega_h_,c_mega_e_,weights_.at(a+"q_scale").data,weights_.at(a+"r_scale").data,nh,nk,inter,mega,s,false,w,bo,b_q_,b_r_,c_tree_blk_k_,c_tree_blk_v_,b_sink_,c_out_in_);
  c.gemm_bf16_nt(M*nh,1024,16,b_r_,16,rel_proj_t_[3],16,b_rel_all_,1024);
  int splits=batch<=4?16:batch<=12?8:4;
  if(w==1) dfly_tree_ctx<false><<<dim3(splits,batch*nk),32,0,stream>>>(b_q_,b_rel_all_,target,slots,lengths,nh,nk,s,splits,w,attn_split_o_,attn_split_ml_);
  else dfly_tree_ctx<true><<<dim3(splits,batch*nk),w*32,0,stream>>>(b_q_,b_rel_all_,target,slots,lengths,nh,nk,s,splits,w,attn_split_o_,attn_split_ml_);
  dfly_c_merge_blk_tree<<<M*nh,32,0,stream>>>(b_q_,c_tree_blk_k_,c_tree_blk_v_,b_sink_,weights_.at(a+"block_rel_bias").data,weights_.at(a+"block_gate_bias").data,weights_.at(a+"block_sink").data,nh,nk,inter,s,splits,w,bo,t_beam_anc_[cur],attn_split_o_,attn_split_ml_,c_out_in_);
  if(use_fp8_weights_) linear_fp8(M,c_out_in_,fp8_c_out_,b_out_,c,stream); else c.gemm_bf16_nt(M,2304,ow,c_out_in_,ow,c_out_w_,ow,b_out_,2304);
  if(tp_size_==2)launch_allreduce_bf16_2gpu(*comm,tp_rank_,b_out_,b_out_,M*2304,stream);
  tree_res<<<(M*2304+255)/256,256,0,stream>>>(c_h_,b_out_,hnorm_,M,w,s);
  if(shortlist_enabled_) {
   dim3 grid(batch,short_k_local_/8);
   if(use_fp8_lm) {
    if(w==1) dfly_shortlist_lm_head_fp8<1><<<grid,256,0,stream>>>(hnorm_,fp8_lm_head_.data,fp8_lm_head_.row_scales,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
    else if(w==2) dfly_shortlist_lm_head_fp8<2><<<grid,256,0,stream>>>(hnorm_,fp8_lm_head_.data,fp8_lm_head_.row_scales,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
    else if(w==3) dfly_shortlist_lm_head_fp8<3><<<grid,256,0,stream>>>(hnorm_,fp8_lm_head_.data,fp8_lm_head_.row_scales,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
    else dfly_shortlist_lm_head_fp8<4><<<grid,256,0,stream>>>(hnorm_,fp8_lm_head_.data,fp8_lm_head_.row_scales,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
   } else {
   if(w==1)dfly_shortlist_lm_head<1><<<grid,256,0,stream>>>(hnorm_,target.lm_head_w,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
   else if(w==2)dfly_shortlist_lm_head<2><<<grid,256,0,stream>>>(hnorm_,target.lm_head_w,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
   else if(w==3)dfly_shortlist_lm_head<3><<<grid,256,0,stream>>>(hnorm_,target.lm_head_w,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
   else dfly_shortlist_lm_head<4><<<grid,256,0,stream>>>(hnorm_,target.lm_head_w,t_short_ids_,short_k_local_,s-1,max_s,t_short_logits_);
   }
   dfly_shortlist_top4_lse<<<M,256,0,stream>>>(t_short_ids_,t_short_logits_,short_k_local_,w,s-1,max_s,target.vocab_offset,inv_tau,t_top4_v_,t_top4_i_,t_lse_max_,t_lse_sum_,t_top4_logp_,t_top4_gid_,tp_size_==2);
  } else {
  if(w4_lm_packed_ && M<=8) {
   if(target.local_vocab!=w4_local_vocab_)throw std::invalid_argument("DFly2 W4 vocabulary mismatch");
   int bm=M==1?1:M==2?2:M<=4?4:8;dim3 grid((target.local_vocab+7)/8,(M+bm-1)/bm);
   if(bm==1)dfly_w4_lm_head_kernel<1><<<grid,256,1*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,M);
   else if(bm==2)dfly_w4_lm_head_kernel<2><<<grid,256,2*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,M);
   else if(bm==4)dfly_w4_lm_head_kernel<4><<<grid,256,4*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,M);
   else dfly_w4_lm_head_kernel<8><<<grid,256,8*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,M);
  } else c.gemm_bf16_nt_f32out(M,target.local_vocab,2304,hnorm_,2304,target.lm_head_w,2304,c_logits_,target.local_vocab);
  tree_top_split<<<dim3(M,16),256,0,stream>>>(c_logits_,target.local_vocab,target.vocab_offset,target.unpadded_vocab,inv_tau,eff_tau,t_split_ms_,t_split_v4_,t_split_i4_);
  tree_top_merge<<<M,32,0,stream>>>(t_split_ms_,t_split_v4_,t_split_i4_,t_top4_v_,t_top4_i_,t_lse_max_,t_lse_sum_,t_top4_logp_,t_top4_gid_,tp_size_==2);
  }
  if(tp_size_==2)launch_top4_lse_reduce_2gpu(*comm,tp_rank_,t_top4_v_,t_top4_i_,t_lse_max_,t_lse_sum_,t_top4_logp_,t_top4_gid_,M,stream);
  tree_expand<<<batch,32,0,stream>>>(t_top4_logp_,t_top4_gid_,t_cand_tok_,t_cand_parent_,t_cand_depth_,t_cand_score_,t_beam_cand_[cur],t_beam_score_[cur],t_beam_anc_[cur],t_beam_cand_[1-cur],t_beam_score_[1-cur],t_beam_anc_[1-cur],t_beam_tok_,w,cs,wn,s,co,bo);
  co+=w*cs;bo+=w;cur=1-cur;
 }
 launch_adaptive_select(t_cand_tok_,t_cand_parent_,t_cand_depth_,t_cand_score_,tokens,parent,depth,batch,tree_size,co,stream);
 CUDA_CHECK(cudaGetLastError());
}
void DFly2DraftEngine::draft_block(int batch,int gamma,const int32_t* anchors,const bf16* prev,
                                  const int32_t* slots,const int32_t* lengths,const DFly2TargetKvView& target,
                                  const float* temps,const uint64_t* seeds,const uint64_t* steps,
                                  int32_t* ids,int32_t* topids,float* probs,CublasCtx& c,cudaStream_t stream,
                                  DFly2DebugTaps* taps,DualGpuComm* comm,const float* peer) {
    if(batch<=0 || batch>max_batch_ || gamma<1 || gamma>7 || target.local_vocab<=0 || target.local_vocab>201024/tp_size_ ||
       (tp_size_==2 && !comm)) throw std::invalid_argument("invalid DFly2 draft arguments");
    (void)peer;
    int nh=24/tp_size_, nk=8/tp_size_, inter=2304/tp_size_;
    stage_a(batch,anchors,prev,target,c_h_,c,stream);
    if(taps && taps->stage_a_h) dfly_tap<<<(batch*8*2304+255)/256,256,0,stream>>>(c_h_,taps->stage_a_h,batch*8*2304);
    stage_b(batch,slots,lengths,target,c_h_,c,stream,comm);
    if(taps && taps->stage_b_h) dfly_tap<<<(batch*8*2304+255)/256,256,0,stream>>>(c_h_,taps->stage_b_h,batch*8*2304);
    const std::string base="hidden_correction.", a=base+"attention.";
    int mega=2*inter+nh*145+nk*256, kv_off=2*inter+nh*144, out_width=inter+nh*128;
    launch_rmsnorm(c_h_,weights_.at(base+"hidden_norm.weight").data,b_x_,batch*8,2304,1e-6f,stream);
    if(use_fp8_weights_) linear_fp8(batch*8,b_x_,fp8_c_mega_wh_,c_mega_h_,c,stream); else c.gemm_bf16_nt(batch*8,mega,2304,b_x_,2304,c_mega_wh_,2304,c_mega_h_,mega);
    launch_rmsnorm(embed_,weights_.at(base+"embed_norm.weight").data,enorm_,batch,2304,1e-6f,stream);
    for(int s=0;s<=gamma;++s) {
        if(s>=2) {
            dfly_prev_token<<<(batch+255)/256,256,0,stream>>>(ids,c_tokens_,batch,gamma,s);
            launch_embed_rmsnorm(c_tokens_,target.embed_w,target.embed_norm_w,embed_,batch,2304,1e-6f,stream);
            launch_rmsnorm(embed_,weights_.at(base+"embed_norm.weight").data,enorm_,batch,2304,1e-6f,stream);
        }
        int ew=s?mega:2*nk*128;
        if(use_fp8_weights_) linear_fp8(batch,enorm_,s?fp8_c_mega_we_:fp8_c_mega_we_.slice_rows(kv_off,ew),c_mega_e_,c,stream); else c.gemm_bf16_nt(batch,ew,2304,enorm_,2304,c_mega_we_+(s?0:size_t(kv_off)*2304),2304,c_mega_e_,ew);
        dfly_c_prep<<<batch,256,0,stream>>>(c_mega_h_,c_mega_e_,weights_.at(a+"q_scale").data,weights_.at(a+"r_scale").data,nh,nk,inter,mega,s,s==0,b_q_,b_r_,c_blk_k_,c_blk_v_,b_sink_,c_out_in_);
        if(!s) continue;
        c.gemm_bf16_nt(batch*nh,1024,16,b_r_,16,rel_proj_t_[3],16,b_rel_all_,1024);
        int splits=batch<=2?16:batch<=6?8:batch<=12?4:2;
        dfly_ctx_attn_shared<false><<<dim3(splits,batch*nk),32,0,stream>>>(b_q_,b_rel_all_,target,slots,lengths,nh,nk,2,s,splits,attn_split_o_,attn_split_ml_);
        dfly_c_merge_blk<<<batch*nh,32,0,stream>>>(b_q_,c_blk_k_,c_blk_v_,b_sink_,weights_.at(a+"block_rel_bias").data,weights_.at(a+"block_gate_bias").data,weights_.at(a+"block_sink").data,nh,nk,inter,s,splits,attn_split_o_,attn_split_ml_,c_out_in_);
        if(use_fp8_weights_) linear_fp8(batch,c_out_in_,fp8_c_out_,b_out_,c,stream); else c.gemm_bf16_nt(batch,2304,out_width,c_out_in_,out_width,c_out_w_,out_width,b_out_,2304);
        if(tp_size_==2) launch_allreduce_bf16_2gpu(*comm,tp_rank_,b_out_,b_out_,batch*2304,stream);
        dfly_c_add_slot_res<<<(batch*2304+255)/256,256,0,stream>>>(c_h_,b_out_,hnorm_,batch,s);
        if(taps && taps->stage_c_h_corr) dfly_c_tap<<<(batch*2304+255)/256,256,0,stream>>>(hnorm_,taps->stage_c_h_corr,batch,gamma,s);
        if(w4_lm_packed_ && batch<=8) {
            if(target.local_vocab!=w4_local_vocab_) throw std::invalid_argument("DFly2 W4 vocabulary mismatch");
            int bm=batch==1?1:batch==2?2:batch<=4?4:8;
            dim3 grid((target.local_vocab+7)/8,(batch+bm-1)/bm);
            if(bm==1) dfly_w4_lm_head_kernel<1><<<grid,256,1*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,batch);
            else if(bm==2) dfly_w4_lm_head_kernel<2><<<grid,256,2*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,batch);
            else if(bm==4) dfly_w4_lm_head_kernel<4><<<grid,256,4*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,batch);
            else dfly_w4_lm_head_kernel<8><<<grid,256,8*288*16,stream>>>(hnorm_,w4_lm_packed_,w4_lm_scales_,c_logits_,target.local_vocab,batch);
        } else c.gemm_bf16_nt_f32out(batch,target.local_vocab,2304,hnorm_,2304,target.lm_head_w,2304,c_logits_,target.local_vocab);
        dfly_greedy_split<<<dim3(batch,16),256,0,stream>>>(c_logits_,target.local_vocab,target.vocab_offset,target.unpadded_vocab,temps,c_split_vals_,c_split_ids_);
        dfly_greedy_merge<<<batch,32,0,stream>>>(c_split_vals_,c_split_ids_,temps,c_top_vals_,c_top_ids_);
        dfly_top64_stochastic_split<<<dim3(batch,16),256,0,stream>>>(c_logits_,target.local_vocab,target.vocab_offset,target.unpadded_vocab,temps,c_split_vals_,c_split_ids_);
        dfly_top64_stochastic_merge<<<batch,256,0,stream>>>(c_split_vals_,c_split_ids_,temps,c_top_vals_,c_top_ids_);
        if(tp_size_==2) launch_top64_reduce_2gpu(*comm,tp_rank_,c_top_vals_,c_top_ids_,c_merged_vals_,c_merged_ids_,batch,stream);
        dfly_sample_from_top64<<<batch,1,0,stream>>>(tp_size_==2?c_merged_vals_:c_top_vals_,tp_size_==2?c_merged_ids_:c_top_ids_,temps,seeds,steps,gamma,s,ids,topids,probs,taps?taps->draft_top1_logit:nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}
namespace {
__device__ void residual_choose(float& v,int& id,float x,int j) {
    if(j>=0 && (id<0 || x>v || (x==v && j<id))){v=x;id=j;}
}
__global__ void residual_kernel(const bf16* logits,const SamplingRow* rows,const int32_t* qids,const float* qp,int qk,
                                 float* out,int32_t* ids,int V,int off,int unpad,float cap,int splits) {
    int row=blockIdx.x,t=threadIdx.x,split=blockIdx.y; SamplingRow r=rows[row];
    __shared__ int qi[64],minid,maxid,wi[16]; __shared__ float qv[64],wv[16];
    if(t<qk){qi[t]=qids[row*qk+t];qv[t]=qp[row*qk+t];}
    __syncthreads();
    if(!t){minid=2147483647;maxid=-1;for(int j=0;j<qk;++j)if(qi[j]>=0 && qv[j]>0){minid=min(minid,qi[j]);maxid=max(maxid,qi[j]);}}
    __syncthreads();
    float best=-INFINITY;int bi=-1;
    for(int v=V*split/splits+t;v<V*(split+1)/splits;v+=blockDim.x){
        int gid=off+v;if(gid>=unpad)continue;float x=__bfloat162float(logits[size_t(r.row)*V+v]);
        if(cap>0)x=cap*tanhf(x/cap);float z=x/r.temp;
        if(!(z>r.tau || (z==r.tau && gid<=r.cut)))continue;
        double q=0;if(gid>=minid && gid<=maxid)for(int j=0;j<qk;++j)if(qi[j]==gid)q+=double(qv[j]);
        double lw;if(q<=0)lw=double(z-r.lse)-log(double(r.mass));else {double diff=exp(double(z-r.lse))/double(r.mass)-q;lw=diff>0?log(diff):-INFINITY;}
        if(!isfinite(lw))continue;double u=rng_u01(r.seed,r.pos,uint64_t(gid)+1000000ULL);u=fmax(1e-16,fmin(1.0-1e-16,u));
        float score=float(lw-log(-log(u)));residual_choose(best,bi,score,gid);
    }
    for(int d=16;d;d>>=1){float x=__shfl_xor_sync(0xffffffff,best,d);int j=__shfl_xor_sync(0xffffffff,bi,d);residual_choose(best,bi,x,j);}
    if(!(t&31)){wv[t/32]=best;wi[t/32]=bi;}__syncthreads();
    if(t<32){best=t<16?wv[t]:-INFINITY;bi=t<16?wi[t]:-1;for(int d=16;d;d>>=1){float x=__shfl_xor_sync(0xffffffff,best,d);int j=__shfl_xor_sync(0xffffffff,bi,d);residual_choose(best,bi,x,j);}if(!t){out[row*splits+split]=best;ids[row*splits+split]=bi;}}
}
__global__ void residual_finish(const float* v,const int32_t* ids,float* out,int32_t* oi,int splits){int r=blockIdx.x,t=threadIdx.x;float best=t<splits?v[r*splits+t]:-INFINITY;int bi=t<splits?ids[r*splits+t]:-1;for(int d=16;d;d>>=1){float x=__shfl_xor_sync(0xffffffff,best,d);int j=__shfl_xor_sync(0xffffffff,bi,d);residual_choose(best,bi,x,j);}if(!t){out[r]=best;oi[r]=bi;}}
}
void launch_sampling_residual_gumbel(const bf16* logits,const SamplingRow* rows,const int32_t* qids,const float* qp,int qk,
 float* out,int32_t* ids,int n,int V,int off,int unpad,float cap,float* scratch,int32_t* scratch_ids,cudaStream_t stream){
    if(qk<0 || qk>64)throw std::invalid_argument("invalid residual support size");
    if(n<=0)return;int splits=(scratch && scratch_ids && V>=8192)?(n<=16?8:n<=48?4:1):1;
    residual_kernel<<<dim3(n,splits),512,0,stream>>>(logits,rows,qids,qp,qk,splits>1?scratch:out,splits>1?scratch_ids:ids,V,off,unpad,cap,splits);
    if(splits>1)residual_finish<<<n,32,0,stream>>>(scratch,scratch_ids,out,ids,splits);
}

}

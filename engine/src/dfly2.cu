#include "dfly2.hpp"
#include "comm.cuh"
#include "kernels_core.cuh"
#include "safetensors.hpp"
#include <stdexcept>

namespace i2m {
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
            if (q > 0 && rng_u01(seeds[b], steps[b], k) < p / q) {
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
DFly2DraftEngine::~DFly2DraftEngine() { clear(); }
void DFly2DraftEngine::clear() {
    if (device_ >= 0) {
        CUDA_CHECK(cudaSetDevice(device_));
        for (auto p : {embed_, enorm_, hnorm_, concat_, projected_}) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : {b_x_, b_q_, b_r_, b_gate_, b_sink_, b_k_, b_v_, b_ao_, b_up_, b_mgate_, b_out_}) if (p) CUDA_CHECK(cudaFree(p));
        for (auto p : {c_h_, c_blk_k_, c_blk_v_}) if (p) CUDA_CHECK(cudaFree(p));
        if (c_logits_) CUDA_CHECK(cudaFree(c_logits_));
        for(auto p : {c_top_vals_, c_merged_vals_}) if(p) CUDA_CHECK(cudaFree(p));
        for(auto p : {c_top_ids_, c_merged_ids_}) if(p) CUDA_CHECK(cudaFree(p));
        if (c_tokens_) CUDA_CHECK(cudaFree(c_tokens_));
    }
    embed_ = enorm_ = hnorm_ = concat_ = projected_ = nullptr;
    b_x_ = b_q_ = b_r_ = b_gate_ = b_sink_ = b_k_ = b_v_ = b_ao_ = b_up_ = b_mgate_ = b_out_ = nullptr;
    c_h_ = c_blk_k_ = c_blk_v_ = nullptr; c_logits_ = nullptr; c_tokens_ = nullptr;
    c_top_vals_ = c_merged_vals_ = nullptr; c_top_ids_ = c_merged_ids_ = nullptr;
    max_batch_ = 0;
    device_ = -1;
    weights_.clear();
}
void DFly2DraftEngine::init(const std::string& directory, int device, int tp_size,
                            int tp_rank, int max_batch, cudaStream_t stream) {
    if (max_batch <= 0) throw std::invalid_argument("invalid DFly2 max batch");
    clear();
    weights_.load(directory, device, tp_size, tp_rank, stream);
    device_ = device; max_batch_ = max_batch; tp_size_ = tp_size; tp_rank_ = tp_rank;
    CUDA_CHECK(cudaSetDevice(device));
    const size_t bytes = size_t(max_batch) * 2304 * sizeof(bf16);
    CUDA_CHECK(cudaMalloc(&embed_, bytes)); CUDA_CHECK(cudaMalloc(&enorm_, bytes));
    CUDA_CHECK(cudaMalloc(&hnorm_, bytes)); CUDA_CHECK(cudaMalloc(&concat_, 2 * bytes));
    CUDA_CHECK(cudaMalloc(&projected_, bytes));
    const size_t rows = size_t(max_batch) * 8;
    auto alloc = [rows](bf16** p, int width) { CUDA_CHECK(cudaMalloc(p, rows * width * sizeof(bf16))); };
    alloc(&b_x_, 2304); alloc(&b_q_, 3072/tp_size); alloc(&b_r_, 384/tp_size);
    alloc(&b_gate_, 3072/tp_size); alloc(&b_sink_, 24/tp_size);
    alloc(&b_k_, 1024/tp_size); alloc(&b_v_, 1024/tp_size); alloc(&b_ao_, 3072/tp_size);
    alloc(&b_up_, 8192/tp_size); alloc(&b_mgate_, 8192/tp_size); alloc(&b_out_, 2304);
    alloc(&c_h_, 2304); alloc(&c_blk_k_, 1024/tp_size); alloc(&c_blk_v_, 1024/tp_size);
    CUDA_CHECK(cudaMalloc(&c_logits_, size_t(max_batch)*201024*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_top_vals_, size_t(max_batch)*64*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_merged_vals_, size_t(max_batch)*64*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_top_ids_, size_t(max_batch)*64*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&c_merged_ids_, size_t(max_batch)*64*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&c_tokens_, size_t(max_batch)*sizeof(int32_t)));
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
    cublas.gemm_bf16_nt(batch, H, 2*H, concat_, 2*H, weights_.at("mtp_fusion.eh_proj.weight").data,
                         2*H, projected_, H, 1.f, 0.f, false);
    fusion_finish<<<(batch * 8 * H + 255)/256, 256, 0, stream>>>(embed_, projected_,
        weights_.at("mtp_fusion.gate").data, weights_.at("mask_embedding").data, result, batch);
    CUDA_CHECK(cudaGetLastError());
}
}

namespace i2m {
namespace {
__global__ void dfly_clip(bf16* x, const bf16* scale, int heads, int dim,
                          int rows, float threshold, bool rms, bool tau,
                          const int32_t* lengths) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads) return;
    int row = i / heads, head = i % heads;
    float sum = 0;
    for (int d = 0; d < dim; ++d) {
        float a = __bfloat162float(x[i*dim+d]);
        if (scale) a *= __bfloat162float(scale[head*dim+d]);
        sum += a*a;
    }
    float fac = rms ? rsqrtf(sum/dim + 1e-6f) : fminf(1.f, threshold/(sqrtf(sum)+1e-6f));
    if (tau) fac *= 1.f + .1f*logf(fmaxf((lengths[row/8] + row%8 + 1.f)/8192.f, 1.f));
    for (int d = 0; d < dim; ++d) {
        float a = __bfloat162float(x[i*dim+d]);
        if (scale) a *= __bfloat162float(scale[head*dim+d]);
        x[i*dim+d] = __float2bfloat16(a*fac);
    }
}
__global__ void dfly_b_attn(const bf16* q, const bf16* r, const bf16* kd, const bf16* vd,
                            const bf16* gate, const bf16* sink, const bf16* rel,
                            const bf16* bias, DFly2TargetKvView view, const int32_t* slots,
                            const int32_t* lengths, int heads, int kvheads, int layer, int rows, bf16* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads) return;
    int row=i/heads, head=i%heads, b=row/8, qs=row%8, kh=head/3;
    int len=lengths[b], sid=slots[b];
    const bf16* ck=layer==0?view.l20_local_k:view.l22_local_k;
    const bf16* cv=layer==0?view.l20_local_v:view.l22_local_v;
    float acc[128] = {}; float mx=-INFINITY, z=0;
    int start=layer==1?0:max(0,len+qs-1023);
    for (int j=start; j<len+8; ++j) {
        bool block=j>=len;
        const bf16 *k, *v;
        if (block) {
            int idx=((b*8+j-len)*kvheads+kh)*128;
            k=kd+idx; v=vd+idx;
        } else if (layer==1) {
            int blk=view.block_table[sid*view.max_blocks_per_seq+(j>>5)];
            size_t idx=((size_t(blk)*view.global_kv_planes+view.l23_global_layer_idx*2)*32+(j&31))*kvheads*128+kh*128;
            k=view.global_kv_pool+idx; v=k+32*kvheads*128;
        } else {
            size_t idx=((size_t(sid)*view.local_kv_stride+j%view.local_kv_stride)*kvheads+kh)*128;
            k=ck+idx; v=cv+idx;
        }
        float score=0;
        for(int d=0;d<128;++d) score+=__bfloat162float(q[i*128+d])*__bfloat162float(k[d]);
        score*=0.08838834764831845f;
        int dist=block?qs-(j-len):len+qs-j;
        if(dist>=0 && dist<1024) {
            float rr=0;
            for(int d=0;d<16;++d) rr+=__bfloat162float(r[i*16+d])*__bfloat162float(rel[d*1024+dist]);
            score+=__bfloat162float(__float2bfloat16(rr));
        }
        if(block) score+=__bfloat162float(bias[head*31+dist+15]);
        float nm=fmaxf(mx,score), a=expf(mx-nm), w=expf(score-nm);
        z=z*a+w;
        for(int d=0;d<128;++d) acc[d]=acc[d]*a+w*__bfloat162float(v[d]);
        mx=nm;
    }
    float sg=1.f/(1.f+expf(__bfloat162float(sink[i])-(mx+logf(z))));
    for(int d=0;d<128;++d) {
        float ao=__bfloat162float(__float2bfloat16(acc[d]/z));
        float g=1.f/(1.f+expf(-__bfloat162float(gate[i*128+d])));
        out[i*128+d]=__float2bfloat16(ao*g*sg);
    }
}
__global__ void dfly_add(bf16* h, const bf16* x, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) h[i]=__float2bfloat16(__bfloat162float(h[i])+__bfloat162float(x[i]));
}
__global__ void dfly_swiglu(bf16* g, const bf16* u, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        float x=__bfloat162float(g[i]);
        bf16 silu=__float2bfloat16(x/(1.f+expf(-x)));
        g[i]=__float2bfloat16(__bfloat162float(silu)*__bfloat162float(u[i]));
    }
}
}
void DFly2DraftEngine::stage_b(int batch, const int32_t* slots, const int32_t* lengths,
                               const DFly2TargetKvView& target, bf16* h, CublasCtx& c,
                               cudaStream_t stream, DualGpuComm* comm) {
    if(batch<=0 || batch>max_batch_ || (tp_size_==2 && !comm)) throw std::invalid_argument("invalid DFly2 stage B arguments");
    int rows=batch*8, nh=24/tp_size_, nk=8/tp_size_, inter=8192/tp_size_;
    auto gemm=[&](int n,int k,const bf16* a,const std::string& name,bf16* o) {
        c.gemm_bf16_nt(rows,n,k,a,k,weights_.at(name).data,k,o,n);
    };
    auto clip=[&](bf16* x,const bf16* sc,int heads,int dim,float t,bool rms,bool tau) {
        dfly_clip<<<(rows*heads+127)/128,128,0,stream>>>(x,sc,heads,dim,rows,t,rms,tau,lengths);
    };
    for(int l=0;l<3;++l) {
        std::string base="layers."+std::to_string(l)+".", a=base+"self_attn.";
        launch_rmsnorm(h,weights_.at(base+"input_layernorm.weight").data,b_x_,rows,2304,1e-6f,stream);
        gemm(nh*128,2304,b_x_,a+"wq_du.weight",b_q_); gemm(nh*16,2304,b_x_,a+"wr_du.weight",b_r_);
        gemm(nh*128,2304,b_x_,a+"gate_attn.weight",b_gate_); gemm(nh,2304,b_x_,a+"attn_sink_proj.weight",b_sink_);
        gemm(nk*128,2304,b_x_,a+"wk_dv.weight",b_k_); gemm(nk*128,2304,b_x_,a+"wv_dv.weight",b_v_);
        clip(b_q_,weights_.at(a+"q_scale").data,nh,128,22.627416997969522f,false,l==1);
        clip(b_r_,weights_.at(a+"r_scale").data,nh,16,8.f,false,l==1);
        clip(b_k_,nullptr,nk,128,22.627416997969522f,false,false); clip(b_v_,nullptr,nk,128,0,true,false);
        dfly_b_attn<<<(rows*nh+127)/128,128,0,stream>>>(b_q_,b_r_,b_k_,b_v_,b_gate_,b_sink_,weights_.at(a+"rel_logits_proj").data,weights_.at(a+"intra_rel_bias").data,target,slots,lengths,nh,nk,l,rows,b_ao_);
        gemm(2304,nh*128,b_ao_,a+"wo_ud.weight",b_out_);
        if(tp_size_ == 2) launch_allreduce_bf16_2gpu(*comm,tp_rank_,b_out_,b_out_,rows*2304,stream);
        dfly_add<<<(rows*2304+255)/256,256,0,stream>>>(h,b_out_,rows*2304);
        launch_rmsnorm(h,weights_.at(base+"post_attention_layernorm.weight").data,b_x_,rows,2304,1e-6f,stream);
        gemm(inter,2304,b_x_,base+"mlp.gate_proj.weight",b_mgate_); gemm(inter,2304,b_x_,base+"mlp.up_proj.weight",b_up_);
        dfly_swiglu<<<(rows*inter+255)/256,256,0,stream>>>(b_mgate_,b_up_,rows*inter);
        gemm(2304,inter,b_mgate_,base+"mlp.down_proj.weight",b_out_);
        if(tp_size_ == 2) launch_allreduce_bf16_2gpu(*comm,tp_rank_,b_out_,b_out_,rows*2304,stream);
        dfly_add<<<(rows*2304+255)/256,256,0,stream>>>(h,b_out_,rows*2304);
    }
    launch_rmsnorm(h,weights_.at("norm.weight").data,b_x_,rows,2304,1e-6f,stream);
    CUDA_CHECK(cudaMemcpyAsync(h,b_x_,size_t(rows)*2304*sizeof(bf16),cudaMemcpyDeviceToDevice,stream));
    CUDA_CHECK(cudaGetLastError());
}
}

namespace i2m {
namespace {
__global__ void dfly_gather_slot(const bf16* h, bf16* dst, int batch, int slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<batch*2304) dst[i]=h[((i/2304)*8+slot)*2304+i%2304];
}
__global__ void dfly_cat(const bf16* h, const bf16* e, bf16* out, int batch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<batch*2304) { int b=i/2304,d=i%2304; out[b*4608+d]=h[i]; out[b*4608+2304+d]=e[i]; }
}
__global__ void dfly_cache_slot(const bf16* k,const bf16* v,bf16* bk,bf16* bv,int batch,int width,int slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<batch*width) { int dst=((i/width)*8+slot)*width+i%width; bk[dst]=k[i]; bv[dst]=v[i]; }
}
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
__global__ void dfly_c_attention(const bf16* q,const bf16* r,const bf16* bk,const bf16* bv,
                                 const bf16* gate,const bf16* rel,const bf16* rb,const bf16* gb,
                                 const bf16* sink,DFly2TargetKvView view,const int32_t* slots,
                                 const int32_t* lengths,int batch,int heads,int kvheads,int s,bf16* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=batch*heads) return;
    int b=i/heads,head=i%heads,kh=head/3,len=lengths[b],sid=slots[b];
    float acc[128]={}, mx=-INFINITY,z=0;
    for(int j=max(0,len+s-1023);j<len;++j) {
        size_t off=((size_t(sid)*view.local_kv_stride+j%view.local_kv_stride)*kvheads+kh)*128;
        float x=0; for(int d=0;d<128;++d) x+=__bfloat162float(q[i*128+d])*__bfloat162float(view.l22_local_k[off+d]);
        x*=0.08838834764831845f;
        int dist=len+s-j; float rr=0;
        for(int d=0;d<16;++d) rr+=__bfloat162float(r[i*16+d])*__bfloat162float(rel[d*1024+dist]);
        x+=__bfloat162float(__float2bfloat16(rr));
        float m=fmaxf(mx,x), a=expf(mx-m), w=expf(x-m); z=z*a+w;
        for(int d=0;d<128;++d) acc[d]=acc[d]*a+w*__bfloat162float(view.l22_local_v[off+d]);
        mx=m;
    }
    float score[8],m=__bfloat162float(sink[head]);
    for(int t=0;t<=s;++t) {
        size_t off=((b*8+t)*kvheads+kh)*128; float x=0;
        for(int d=0;d<128;++d) x+=__bfloat162float(q[i*128+d])*__bfloat162float(bk[off+d]);
        x=x*0.08838834764831845f+__bfloat162float(rb[head*16+s-t]); score[t]=x; m=fmaxf(m,x);
    }
    float den=expf(__bfloat162float(sink[head])-m);
    for(int t=0;t<=s;++t) den+=expf(score[t]-m);
    float g=tanhf(__bfloat162float(gate[i])+__bfloat162float(gb[head*16+s]));
    for(int d=0;d<128;++d) {
        float read=0; for(int t=0;t<=s;++t) read+=expf(score[t]-m)/den*__bfloat162float(bv[((b*8+t)*kvheads+kh)*128+d]);
        float ctx=z>0?__bfloat162float(__float2bfloat16(acc[d]/z)):0;
        float gated=__bfloat162float(__float2bfloat16(read*g));
        out[i*128+d]=__float2bfloat16(ctx+gated);
    }
}
__global__ void dfly_top64(const float* logits,int local,int offset,int vocab,float* out,int32_t* ids) {
    int b=blockIdx.x,t=threadIdx.x; __shared__ float sv[256]; __shared__ int si[256];
    // Repeated parallel maxima keep the complete ordering exact.
    float previous=INFINITY; int previous_id=-1;
    for(int k=0;k<64;++k){
        float best=-INFINITY; int bi=-1;
        for(int v=t;v<local;v+=blockDim.x){int gid=offset+v;if(gid>=vocab)continue;
            float x=30.f*tanhf(logits[size_t(b)*local+v]/30.f);
            if(k && !(x<previous || (x==previous && gid>previous_id)))continue;
            if(bi<0 || x>best || (x==best && gid<bi)){best=x;bi=gid;}}
        sv[t]=best;si[t]=bi;__syncthreads();
        for(int d=128;d;d>>=1){if(t<d && si[t+d]>=0 && (si[t]<0 || sv[t+d]>sv[t] || (sv[t+d]==sv[t] && si[t+d]<si[t]))){sv[t]=sv[t+d];si[t]=si[t+d];}__syncthreads();}
        previous=sv[0];previous_id=si[0]; if(!t){out[b*64+k]=previous;ids[b*64+k]=previous_id;} __syncthreads();
        if(previous_id<0){if(!t)for(int j=k+1;j<64;++j){out[b*64+j]=-INFINITY;ids[b*64+j]=-1;}break;}
    }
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
void DFly2DraftEngine::draft_block(int batch,int gamma,const int32_t* anchors,const bf16* prev,
                                  const int32_t* slots,const int32_t* lengths,const DFly2TargetKvView& target,
                                  const float* temps,const uint64_t* seeds,const uint64_t* steps,
                                  int32_t* ids,int32_t* topids,float* probs,CublasCtx& c,cudaStream_t stream,
                                  DFly2DebugTaps* taps,DualGpuComm* comm,const float* peer) {
    if(batch<=0 || batch>max_batch_ || gamma<1 || gamma>7 || target.local_vocab<=0 || target.local_vocab>201024 ||
       (tp_size_==2 && !comm)) throw std::invalid_argument("invalid DFly2 draft arguments");
    (void)peer;
    int nh=24/tp_size_, nk=8/tp_size_, inter=2304/tp_size_;
    stage_a(batch,anchors,prev,target,c_h_,c,stream);
    if(taps && taps->stage_a_h) dfly_tap<<<(batch*8*2304+255)/256,256,0,stream>>>(c_h_,taps->stage_a_h,batch*8*2304);
    stage_b(batch,slots,lengths,target,c_h_,c,stream,comm);
    if(taps && taps->stage_b_h) dfly_tap<<<(batch*8*2304+255)/256,256,0,stream>>>(c_h_,taps->stage_b_h,batch*8*2304);
    const std::string base="hidden_correction.", a=base+"attention.";
    auto gemm=[&](int n,int k,const bf16* x,const std::string& w,bf16* out) { c.gemm_bf16_nt(batch,n,k,x,k,weights_.at(w).data,k,out,n); };
    auto clip=[&](bf16* x,const bf16* scale,int heads,int dim,float thresh,bool rms) {
        dfly_clip<<<(batch*heads+127)/128,128,0,stream>>>(x,scale,heads,dim,batch,thresh,rms,false,lengths);
    };
    launch_rmsnorm(embed_,weights_.at(base+"embed_norm.weight").data,enorm_,batch,2304,1e-6f,stream);
    for(int s=0;s<=gamma;++s) {
        if(s>=2) {
            dfly_prev_token<<<(batch+255)/256,256,0,stream>>>(ids,c_tokens_,batch,gamma,s);
            launch_embed_rmsnorm(c_tokens_,target.embed_w,target.embed_norm_w,embed_,batch,2304,1e-6f,stream);
            launch_rmsnorm(embed_,weights_.at(base+"embed_norm.weight").data,enorm_,batch,2304,1e-6f,stream);
        }
        dfly_gather_slot<<<(batch*2304+255)/256,256,0,stream>>>(c_h_,hnorm_,batch,s);
        launch_rmsnorm(hnorm_,weights_.at(base+"hidden_norm.weight").data,projected_,batch,2304,1e-6f,stream);
        dfly_cat<<<(batch*2304+255)/256,256,0,stream>>>(projected_,enorm_,concat_,batch);
        gemm(nk*128,4608,concat_,a+"k_blk_proj.weight",b_k_); gemm(nk*128,4608,concat_,a+"v_blk_proj.weight",b_v_);
        clip(b_k_,nullptr,nk,128,22.627416997969522f,false); clip(b_v_,nullptr,nk,128,0,true);
        dfly_cache_slot<<<(batch*nk*128+255)/256,256,0,stream>>>(b_k_,b_v_,c_blk_k_,c_blk_v_,batch,nk*128,s);
        if(!s) continue;
        gemm(inter,4608,concat_,base+"gate_proj.weight",b_mgate_); gemm(inter,4608,concat_,base+"up_proj.weight",b_up_);
        dfly_swiglu<<<(batch*inter+255)/256,256,0,stream>>>(b_mgate_,b_up_,batch*inter);
        gemm(2304,inter,b_mgate_,base+"down_proj.weight",b_x_);
        gemm(nh*128,4608,concat_,a+"q_in.weight",b_q_); gemm(nh*16,4608,concat_,a+"r_in.weight",b_r_);
        gemm(nh,4608,concat_,a+"block_gate.weight",b_sink_);
        clip(b_q_,weights_.at(a+"q_scale").data,nh,128,22.627416997969522f,false);
        clip(b_r_,weights_.at(a+"r_scale").data,nh,16,8.f,false);
        dfly_c_attention<<<(batch*nh+127)/128,128,0,stream>>>(b_q_,b_r_,c_blk_k_,c_blk_v_,b_sink_,weights_.at(a+"rel_logits_proj").data,weights_.at(a+"block_rel_bias").data,weights_.at(a+"block_gate_bias").data,weights_.at(a+"block_sink").data,target,slots,lengths,batch,nh,nk,s,b_ao_);
        gemm(2304,nh*128,b_ao_,a+"o_proj.weight",b_out_);
        dfly_add<<<(batch*2304+255)/256,256,0,stream>>>(b_x_,b_out_,batch*2304);
        if(tp_size_==2) launch_allreduce_bf16_2gpu(*comm,tp_rank_,b_x_,b_x_,batch*2304,stream);
        dfly_add<<<(batch*2304+255)/256,256,0,stream>>>(hnorm_,b_x_,batch*2304);
        if(taps && taps->stage_c_h_corr) dfly_c_tap<<<(batch*2304+255)/256,256,0,stream>>>(hnorm_,taps->stage_c_h_corr,batch,gamma,s);
        c.gemm_bf16_nt_f32out(batch,target.local_vocab,2304,hnorm_,2304,target.lm_head_w,2304,c_logits_,target.local_vocab);
        dfly_top64<<<batch,256,0,stream>>>(c_logits_,target.local_vocab,target.vocab_offset,target.unpadded_vocab,c_top_vals_,c_top_ids_);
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

#pragma once

#include "cuda_utils.cuh"
#include <cstdint>
#include <cuda_fp16.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace i2m {
struct CublasCtx;
struct DualGpuComm;
struct SamplingRow;
void launch_sampling_residual_gumbel(const __nv_bfloat16*, const SamplingRow*, const int32_t*, const float*, int, float*, int32_t*, int, int, int, int, float, float*, int32_t*, cudaStream_t);

// The device arrays are owned by this object and remain on the loading device.
struct DFly2Tensor {
    __nv_bfloat16* data = nullptr;
    std::vector<int64_t> shape;
};
class DFly2Weights {
public:
    DFly2Weights() = default;
    ~DFly2Weights();
    DFly2Weights(const DFly2Weights&) = delete;
    DFly2Weights& operator=(const DFly2Weights&) = delete;
    void load(const std::string& directory, int device, int tp_size, int tp_rank,
              cudaStream_t stream);
    void clear();
    const DFly2Tensor& at(const std::string& name) const { return tensors_.at(name); }
private:
    friend class DFly2DraftEngine;
    void erase(const std::string& name);
    int device_ = -1;
    std::unordered_map<std::string, DFly2Tensor> tensors_;
};

struct DFly2TargetKvView {
    const uint8_t *l20_local_k = nullptr, *l20_local_v = nullptr;
    const uint8_t *l22_local_k = nullptr, *l22_local_v = nullptr;
    const uint8_t* global_kv_pool = nullptr;
    const int32_t* block_table = nullptr;
    int local_kv_stride = 1056, global_kv_planes = 16;
    int l23_global_layer_idx = -1, max_blocks_per_seq = 0;
    const __nv_bfloat16 *embed_w = nullptr, *embed_norm_w = nullptr, *lm_head_w = nullptr;
    int local_vocab = 0, vocab_offset = 0, unpadded_vocab = 200058;
};
struct DFly2DebugTaps {
    float *stage_a_h = nullptr, *stage_b_h = nullptr, *stage_c_h_corr = nullptr;
    float *draft_top1_logit = nullptr;
};
struct Fp8Matrix {
    uint8_t* data = nullptr;
    float *row_scales = nullptr, *row_scales_448 = nullptr;
    int N = 0, N_pad = 0, K = 0;
    Fp8Matrix slice_rows(int off,int rows) const {
        return {data+size_t(off)*K,row_scales+off,row_scales_448+off,rows,(rows+15)&~15,K};
    }
};
// Persistent storage for the first stage of the draft network. All temporary
// buffers are allocated by init rather than during graph capture.
class DFly2DraftEngine {
public:
    DFly2DraftEngine() = default;
    ~DFly2DraftEngine();
    DFly2DraftEngine(const DFly2DraftEngine&) = delete;
    DFly2DraftEngine& operator=(const DFly2DraftEngine&) = delete;
    void init(const std::string& directory, int device, int tp_size, int tp_rank,
              int max_batch, cudaStream_t stream, int peer_device = -1);
    bool uses_shortlist() const { return shortlist_enabled_ && short_k_local_ > 0; }
    void init_w4_lm_head(const __nv_bfloat16* lm_head_w, int local_vocab, cudaStream_t stream);
    void init_fp8_lm_head(const __nv_bfloat16* lm_head_w, int local_vocab, cudaStream_t stream);
    void stage_a(int batch, const int32_t* anchors, const __nv_bfloat16* previous_hidden,
                 const DFly2TargetKvView& target, __nv_bfloat16* result,
                 CublasCtx& cublas, cudaStream_t stream);
    void stage_b(int batch, const int32_t* slot_ids, const int32_t* ctx_lens,
                 const DFly2TargetKvView& target, __nv_bfloat16* h,
                 CublasCtx& cublas, cudaStream_t stream, DualGpuComm* comm = nullptr);
    void draft_block(int batch, int gamma, const int32_t* anchors, const __nv_bfloat16* previous_hidden,
                     const int32_t* slot_ids, const int32_t* ctx_lens,
                     const DFly2TargetKvView& target, const float* temperatures,
                     const uint64_t* seeds, const uint64_t* steps, int32_t* draft_ids,
                     int32_t* top64_ids, float* top64_probs, CublasCtx& cublas,
                     cudaStream_t stream, DFly2DebugTaps* taps = nullptr,
                     DualGpuComm* comm = nullptr, const float* peer_lm_logits = nullptr);
    void draft_tree(int batch, int tree_size, const int32_t* anchors,
                    const __nv_bfloat16* previous_hidden, const int32_t* slot_ids,
                    const int32_t* ctx_lens, const DFly2TargetKvView& target,
                    int32_t* out_tokens, int32_t* out_parent, int32_t* out_depth,
                    CublasCtx& cublas, cudaStream_t stream, DualGpuComm* comm = nullptr, float tau_rank = 1.0f,
                    bool allow_draft_graph = true);
    void clear();
    const float* c_logits_ptr() const { return c_logits_; }
private:
    friend void dfly2_test_fp8_linear(const __nv_bfloat16*,const __nv_bfloat16*,__nv_bfloat16*,int,int,int,cudaStream_t);
    void linear_fp8(int M,const __nv_bfloat16* A,const Fp8Matrix& W,__nv_bfloat16* C,CublasCtx& c,cudaStream_t stream,bool defer_row_scale=false,bool skip_amax=false);
    void pack_fp8(Fp8Matrix& dst,const __nv_bfloat16* src,int N,int K,cudaStream_t stream);
    int sm_count_ = 0;
    bool use_fp8_weights_ = false, fp8_autotune_ = false;
    Fp8Matrix fp8_eh_proj_, fp8_b_qrgkv_[3], fp8_b_wo_[3], fp8_b_gate_up_[3], fp8_b_down_[3], fp8_c_mega_wh_, fp8_c_mega_we_, fp8_c_out_;
    Fp8Matrix fp8_lm_head_{};
    const __nv_bfloat16* fp8_lm_head_src_ = nullptr;
    uint8_t* fp8_act_buf_ = nullptr;
    __nv_bfloat16* fp8_out_buf_ = nullptr;
    float *d_fp8_inv448_ = nullptr, *d_fp8_act_scale_ = nullptr;
    unsigned* d_fp8_act_amax_ = nullptr;
    struct DraftTreeGraphEntry {
        std::vector<uintptr_t> key;
        cudaGraphExec_t exec = nullptr;
        int warmup_hits = 0;
    };
    void clear_draft_tree_graphs();
    std::vector<DraftTreeGraphEntry> draft_tree_graphs_;
    DFly2Weights weights_;
    int device_ = -1, max_batch_ = 0, tp_size_ = 1, tp_rank_ = 0;
    __nv_bfloat16 *embed_ = nullptr, *enorm_ = nullptr, *hnorm_ = nullptr;
    __nv_bfloat16 *concat_ = nullptr, *projected_ = nullptr;
    __nv_bfloat16 *b_x_ = nullptr, *b_q_ = nullptr, *b_r_ = nullptr;
    __nv_bfloat16 *b_sink_ = nullptr, *b_k_ = nullptr, *b_v_ = nullptr, *b_ao_ = nullptr;
    __nv_bfloat16 *b_mgate_ = nullptr, *b_out_ = nullptr;
    __nv_bfloat16 *b_qrgkv_w_[3] = {}, *b_gate_up_w_[3] = {};
    __nv_bfloat16 *b_qrgkv_ = nullptr, *b_gu_ = nullptr;
    __nv_bfloat16 *c_mega_wh_ = nullptr, *c_mega_we_ = nullptr, *c_out_w_ = nullptr;
    __nv_bfloat16 *c_mega_h_ = nullptr, *c_mega_e_ = nullptr, *c_out_in_ = nullptr;
    __nv_bfloat16 *c_h_ = nullptr, *c_blk_k_ = nullptr, *c_blk_v_ = nullptr;
    __nv_bfloat16 *rel_proj_t_[4] = {}, *b_rel_all_ = nullptr;
    float *attn_split_o_ = nullptr;
    float2 *attn_split_ml_ = nullptr;
    uint32_t* w4_lm_packed_ = nullptr;
    __half* w4_lm_scales_ = nullptr;
    int w4_local_vocab_ = 0;
    float* c_logits_ = nullptr;
    float *c_top_vals_ = nullptr, *c_merged_vals_ = nullptr, *c_split_vals_ = nullptr;
    int32_t *c_top_ids_ = nullptr, *c_merged_ids_ = nullptr, *c_split_ids_ = nullptr;
    int32_t* c_tokens_ = nullptr;
    int max_beam_m_ = 0, c_logits_bf16_rows_ = 0, short_k_local_ = 0;
    bool shortlist_enabled_ = true;
    __nv_bfloat16* t_hraw_pack_ = nullptr;
    int32_t* t_short_ids_ = nullptr;
    float* t_short_logits_ = nullptr;
    __nv_bfloat16 *c_tree_blk_k_ = nullptr, *c_tree_blk_v_ = nullptr;
    int32_t *t_cand_tok_ = nullptr, *t_cand_parent_ = nullptr, *t_cand_depth_ = nullptr;
    float* t_cand_score_ = nullptr;
    int32_t *t_beam_cand_[2] = {}, *t_beam_tok_ = nullptr, *t_beam_anc_[2] = {};
    float *t_beam_score_[2] = {};
    float *t_top4_v_ = nullptr, *t_top4_logp_ = nullptr, *t_lse_max_ = nullptr, *t_lse_sum_ = nullptr;
    int32_t *t_top4_i_ = nullptr, *t_top4_gid_ = nullptr;
    float2* t_split_ms_ = nullptr;
    float* t_split_v4_ = nullptr;
    int32_t* t_split_i4_ = nullptr;
};

// `peer_logits` is an optional directly addressable second vocabulary shard;
// both shards have local_vocab columns and consecutive vocabulary offsets.
// One invocation handles a complete batch, including mixed temperatures.
void dfly2_verify_linear_block(
    int batch, int gamma, int local_vocab, int unpadded_vocab,
    const float* logits, const float* peer_logits, bool raw_logits,
    const int32_t* draft_ids, const int32_t* top64_ids, const float* top64_probs,
    const float* temperatures, const float* top_ps, const uint64_t* seeds,
    const uint64_t* steps, int32_t* accept_lens, int32_t* emitted_tokens,
    cudaStream_t stream);

// Both ranks must call in the same order, with directly addressable peer logits.
void dfly2_verify_linear_block_tp2(
    int batch, int gamma, int local_vocab, int unpadded_vocab,
    const float* logits, const float* peer_logits, bool raw_logits,
    const int32_t* draft_ids, const int32_t* top64_ids, const float* top64_probs,
    const float* temperatures, const float* top_ps, const uint64_t* seeds,
    const uint64_t* steps, int32_t* accept_lens, int32_t* emitted_tokens,
    DualGpuComm& comm, int rank, cudaStream_t stream);

}

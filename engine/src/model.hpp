#pragma once

#include "bench_loader.hpp"
#include "comm.cuh"
#include "config.hpp"
#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"
#include "dspark_kernels.cuh"
#include "dfly2.hpp"
#include "dflash2.hpp"
#include "kernels_attn.cuh"
#include "kernels_core.cuh"
#include "kernels_moe.cuh"
#include "weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace i2m {

enum class SpecMode { None, DSpark, DFly2, DFlash2 };

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 0;
};

struct PrefillItem {
    int slot = 0;
    int start_pos = 0;
    const int32_t* tokens = nullptr;
    int num_tokens = 0;
    bool compute_logit = false;
    SamplingParams sampling{};
};

// After prefill of L tokens, pass the first generated token at cur_pos=L.
// A decode commits a inputs and returns a tokens; emit them, then use the
// last returned token at cur_pos+a. On EOS, truncate the emitted output;
// extra speculative inputs may already have been committed to the cache.
struct DecodeSlot {
    int slot = 0;
    int32_t cur_token = 0;
    int cur_pos = 0;
    SamplingParams sampling{};
};

struct LayerPtrs {
    bool is_local = true;
    bool is_nvfp4 = true;
    bool is_core = false;

    const bf16* q_side_weight = nullptr; // [padded(2*q_dim + r_dim + local_q_heads), H]
    const bf16* qkv_side_weight = nullptr;
    const bf16* wk_dv = nullptr;         // [kv_dim, H]
    const bf16* wk_dyn_weight = nullptr;
    const bf16* wv_dyn_weight = nullptr;
    const bf16* wv_dv = nullptr;         // [kv_dim, H]
    const bf16* wo_ud = nullptr;         // [H, q_dim]

    const bf16* q_scale = nullptr;       // [local_q_heads, 128]
    const bf16* r_scale = nullptr;       // [local_q_heads, 16]
    const bf16* rel_proj = nullptr;      // [16, 1024]

    // Static K/V sconv (local) OR dynamic K/V sconv (global)
    const bf16* k_sconv_w = nullptr;     // local: [kv_dim, 1, 4]; global: static_w [4, kv_dim]
    const bf16* v_sconv_w = nullptr;
    const bf16* k_sconv_proj = nullptr;  // global only: [local_kv_heads*4, H]
    const bf16* v_sconv_proj = nullptr;

    const bf16* attn_sconv_w = nullptr;  // [H, 1, 4]
    const bf16* mlp_sconv_w = nullptr;   // [H, 1, 4]

    const bf16* attn_norm = nullptr;     // local: [H]; global: stacked [3, H] (owned separately)
    const bf16* mlp_norm = nullptr;      // [H]

    const bf16* gate_w = nullptr;        // [128, H]
    const float* gate_bias = nullptr;    // [128]

    MoeWeights moe{};

    // Loop core controllers (layers 6..17): streams 0=attn, 1=k, 2=v, 3=mlp
    const bf16* ctrl_down_attn3 = nullptr;
    const bf16* ctrl_up_attn3 = nullptr;
    const bf16* ctrl_down[4] = {};       // [64, 4608]
    const bf16* ctrl_up[4] = {};         // stacked [4608, 64] = [gain_weight; forget_weight]
};

struct MtpLayerPtrs {
    bool is_local = true;
    const bf16* dflare_norm = nullptr;
    const bf16* input_norm = nullptr;
    const bf16* post_attn_norm = nullptr;
    bf16* qkv_proj = nullptr;
    bf16* gate_up_proj = nullptr;
    bf16* kv_proj_ctx = nullptr;
    const bf16* q_proj = nullptr;
    const bf16* k_proj = nullptr;
    const bf16* v_proj = nullptr;
    const bf16* o_proj = nullptr;
    const bf16* q_norm = nullptr;
    const bf16* k_norm = nullptr;
    const bf16* k_norm_ctx = nullptr;
    const bf16* k_proj_ctx = nullptr;
    const bf16* v_proj_ctx = nullptr;
    const bf16* gate_proj = nullptr;
    const bf16* up_proj = nullptr;
    const bf16* down_proj = nullptr;
};

struct GenMetrics {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    int total_prompt_tokens = 0;
    int total_gen_tokens = 0;
    int decode_steps = 0;
    int64_t acceptance_samples = 0;
    double mean_accept_len = 1.0;
    std::vector<std::vector<int32_t>> outputs;
};

struct ProfileBreakdown {
    bool enabled = false;
    double attn_res_ms = 0.0;
    double loop_ctrl_ms = 0.0;
    double attn_proj_ms = 0.0;
    double sconv_ms = 0.0;
    double attn_core_ms = 0.0;
    double moe_ms = 0.0;
    double allreduce_ms = 0.0;
    double lm_head_ms = 0.0;
    double dspark_ctx_ms = 0.0;
    double dspark_draft_ms = 0.0;
    double dfly2_draft_ms = 0.0, dfly2_verify_ms = 0.0, dflash2_draft_ms = 0.0;
    int calls = 0;
    void reset() {
        attn_res_ms = loop_ctrl_ms = attn_proj_ms = sconv_ms = attn_core_ms = 0.0;
        moe_ms = allreduce_ms = lm_head_ms = dspark_ctx_ms = dspark_draft_ms = 0.0;
        dfly2_draft_ms = dfly2_verify_ms = dflash2_draft_ms = 0.0;
        calls = 0;
    }
};

struct Inkling2Worker {
    static constexpr int kMaxVisits = 48;
    static constexpr int kMaxTreeSize = 16;
    static constexpr int kKvBlockSize = 32;
    static constexpr int kNumGlobalKvLayers = 9;
    static constexpr int kLocalKvStride = 1056;
    static constexpr int kSconvRing = 12;
    static constexpr int kSconvStride = kSconvRing + kMaxTreeSize;

    int global_kv_layers() const { return spec_mode == SpecMode::DSpark ? kNumGlobalKvLayers : 8; }
    int global_kv_planes() const { return global_kv_layers() * 2; }

    int markov_top_l = 128;
    SpecMode spec_mode = SpecMode::DSpark;
    std::string draft_model_dir;
    int dfly2_gamma = 7;
    DFly2DraftEngine dfly2_;
    DFlash2DraftEngine dflash2_;
    int32_t *h_lin_ids = nullptr, *h_lin_topids = nullptr, *d_res_q_ids = nullptr;
    float *h_lin_probs = nullptr, *d_res_q_probs = nullptr;
    bf16* buf_prev_hidden_normed = nullptr;
    bf16* buf_dfly2_previous = nullptr;
    float *d_dfly2_temps = nullptr, *d_dfly2_top_ps = nullptr, *d_dfly2_probs = nullptr;
    int32_t *d_dfly2_anchors = nullptr, *d_dfly2_slots = nullptr, *d_dfly2_lengths = nullptr;
    int32_t *d_dfly2_ids = nullptr, *d_dfly2_topids = nullptr, *d_dfly2_emitted = nullptr;
    uint64_t *d_dfly2_seeds = nullptr, *d_dfly2_steps = nullptr;
    bool det_w2 = true;
    bool moe_bf16 = true;
    bool sconv_vec4 = true;
    int short_splits = 0;
    int tail_max_a = 0;
    bool gpu_loop = true;
    int gpu_chunk = 8;
    bool precomp_bank = true;
    bool fuse_wo_sconv = false;
    float *d_base_topl_val = nullptr, *d_base_partial_val = nullptr;
    int32_t *d_base_topl_idx = nullptr, *d_base_partial_idx = nullptr;
    ModelConfig cfg;
    ModelWeights weights;
    CublasCtx cublas;
    cudaStream_t stream = nullptr;
    DualGpuComm* comm = nullptr; // non-null only when tp_size == 2
    ProfileBreakdown prof;

    int device = 0;
    int sm_count = 0;
    int tp_size = 1;
    int tp_rank = 0;
    int local_q_heads = 24;
    int local_kv_heads = 8;
    int local_experts = 128;
    int expert_start = 0;
    int max_batch = 8;
    int max_seq_len = 6144;
    int max_tokens = 8192;
    int visit_global_idx[kMaxVisits] = {};
    int visit_local_idx[kMaxVisits] = {};
    int32_t* d_seq_max_pos = nullptr;
    bf16* global_kv_pool = nullptr;
    int num_gpu_blocks = 0;
    int max_blocks_per_seq = 0;
    int32_t* d_block_table = nullptr;

    LayerPtrs layers[24]{};
    MtpLayerPtrs mtp_layers[3]{};

    // Derived device buffers owned by worker
    std::vector<void*> owned_allocs;
    const bf16* embed_w = nullptr;
    const bf16* embed_norm_w = nullptr;
    const bf16* final_norm_w = nullptr;
    const bf16* lm_head_w = nullptr;
    const float* attn_queries[23] = {};
    const float* mlp_queries[24] = {};
    const float* output_query = nullptr;
    const float* message_queries = nullptr; // [12, 4, H]

    // MTP derived device buffers
    float* mtp_fuse_alpha = nullptr; // [4, 4] FP32
    const bf16* mtp_mask_embed = nullptr;
    const bf16* mtp_norm_w = nullptr;
    const bf16* mtp_markov_dflare_norm = nullptr;
    const bf16* mtp_markov_w1 = nullptr;
    const bf16* mtp_rnn_proj_w = nullptr;    // [768, 5120]
    bf16* mtp_rnn_proj_state_w = nullptr;    // [768, 512] (first 512 cols)
    bf16* mtp_rnn_proj_ctx_w = nullptr;      // [768, 4608] (last 4608 cols)
    float* mtp_rnn_bias_f32 = nullptr;       // [768] FP32
    const bf16* mtp_fold_weight = nullptr;   // [local_vocab, 256]
    const bf16* mtp_fold_bias = nullptr;     // [local_vocab]

    // KV caches & sconv histories (48 visits)
    bf16* k_cache[kMaxVisits] = {};
    bf16* v_cache[kMaxVisits] = {};
    bf16* k_sconv_hist[kMaxVisits] = {};
    bf16* v_sconv_hist[kMaxVisits] = {};
    bf16* attn_sconv_hist[kMaxVisits] = {};
    bf16* mlp_sconv_hist[kMaxVisits] = {};

    // DSpark KV caches (3 draft layers, replicated full 8 KV heads)
    bf16* dspark_k_cache[3] = {};
    bf16* dspark_v_cache[3] = {};

    // Activation scratch buffers (preallocated for max_tokens)
    bf16* buf_stack = nullptr;         // [5, max_tokens, H]
    bf16* buf_prelude_partial = nullptr; // [max_tokens, H]
    bf16* buf_bank = nullptr;          // [2, max_tokens, H]
    float* buf_prelude_dests = nullptr;// [max_tokens, H]
    bf16* buf_inputs_bf16 = nullptr;   // [3, max_tokens, H]
    float* buf_inputs_f32 = nullptr;   // [3, max_tokens, H]
    bf16* buf_next_bf16 = nullptr;     // [3, max_tokens, H]
    float* buf_next_f32 = nullptr;     // [3, max_tokens, H]
    float* buf_bank_norms = nullptr;
    float* buf_bank_weights = nullptr;
    float* buf_messages_f32 = nullptr; // [4, max_tokens, H]
    bf16* buf_ctrl_pair = nullptr;     // [3, max_tokens, 2*H]
    bf16* buf_ctrl_hidden = nullptr;   // [3, max_tokens, 64]
    float* buf_ctrl_gf = nullptr;      // [3, max_tokens, 2*H]

    bf16* buf_qside = nullptr;         // [max_tokens, padded(2*q_dim + r_dim + local_q_heads) + 2*kv_dim]
    bf16* buf_q = nullptr;             // [max_tokens, q_dim]
    bf16* buf_r = nullptr;             // [max_tokens, r_dim]
    bf16* buf_gate = nullptr;          // [max_tokens, q_dim]
    bf16* buf_sink = nullptr;          // [max_tokens, local_q_heads]
    bf16* buf_k_raw = nullptr;         // [max_tokens, kv_dim]
    bf16* buf_v_raw = nullptr;         // [max_tokens, kv_dim]
    bf16* buf_k_conv = nullptr;        // [max_tokens, kv_dim]
    bf16* buf_v_conv = nullptr;        // [max_tokens, kv_dim]
    bf16* buf_dyn_k = nullptr;         // [max_tokens, local_kv_heads * 4]
    bf16* buf_dyn_v = nullptr;         // [max_tokens, local_kv_heads * 4]
    bf16* buf_attn_out_heads = nullptr;// [max_tokens, q_dim]
    bf16* buf_attn_proj = nullptr;     // [max_tokens, H]
    bf16* buf_attn_out = nullptr;      // [max_tokens, H]
    bf16* buf_mlp_in_bf16 = nullptr;   // [max_tokens, H]
    float* buf_mlp_in_f32 = nullptr;   // [max_tokens, H]
    float* buf_router_logits = nullptr;// [max_tokens, 128]
    int32_t* buf_topk_ids = nullptr;   // [max_tokens, 8]
    float* buf_topk_weights = nullptr; // [max_tokens, 8]
    bf16* buf_moe_out = nullptr;       // [max_tokens, H]
    bf16* buf_final_hidden = nullptr;  // [max_batch * 8, H] (for logits)
    bf16* buf_logits = nullptr;        // [max_batch * 8, local_vocab]
    float* buf_max_val = nullptr;      // [max_batch * 8]
    int32_t* buf_max_id = nullptr;     // [max_batch * 8]
    int32_t* buf_global_id = nullptr;  // [max_batch * 8]

    // Attention & MoE workspaces
    float* buf_attn_ws = nullptr;
    size_t attn_ws_bytes = 0;
    MoeWorkspace moe_ws{};

    // DSpark buffers
    bf16* buf_aux_features = nullptr;  // [max_tokens, 4, H]
    bf16* buf_last_aux = nullptr;      // [max_batch, 4, H]
    bf16* buf_ds_propose_aux = nullptr; // [max_batch, 4, H], proposal scratch
    SamplingRow* h_sampling_rows = nullptr;
    float* h_sampling_values = nullptr;
    int32_t* h_sampling_ids = nullptr;
    float* d_sampling_split_vals = nullptr;
    int32_t* d_sampling_split_ids = nullptr;
    SamplingRow* d_sampling_rows = nullptr;
    float* d_sampling_values = nullptr;
    int32_t* d_sampling_ids = nullptr;
    int32_t* d_sampling_global = nullptr;
    bf16* buf_ds_x = nullptr;          // [max_batch * 8, H]
    bf16* buf_ds_res = nullptr;        // [max_batch * 8, H]
    bf16* buf_ds_norm = nullptr;       // [max_batch * 8, H]
    bf16* buf_ds_q = nullptr;          // [max_batch * 8, 3072]
    bf16* buf_ds_qkv = nullptr;
    bf16* buf_ds_attn_out = nullptr;   // [max_batch * 8, 3072]
    bf16* buf_ds_gate_up = nullptr;
    bf16* buf_ds_mlp_mid = nullptr;    // [max_batch * 8, 9216]
    bf16* buf_ds_ctx_mix = nullptr;    // [max_tokens, H]
    bf16* buf_ds_ctx_kv = nullptr;
    bf16* buf_ds_f_rnn = nullptr;      // [max_batch, H]
    bf16* buf_ds_sample_h = nullptr;   // [max_batch * 7, H]
    bf16* buf_ds_ctx_in = nullptr;     // [7 * max_batch, 2 * H]
    float* buf_ds_markov_ctx = nullptr;// [7 * max_batch, 768]
    bf16* buf_ds_base_logits = nullptr;// [max_batch * 7, local_vocab]
    bf16* buf_ds_state[2] = {};        // [max_batch, 256] ping-pong
    bf16* buf_ds_latent = nullptr;     // [max_batch, 256]
    bf16* buf_ds_m_in = nullptr;       // [max_batch, 512]
    float* buf_ds_m_raw = nullptr;     // [max_batch, 768]
    float* buf_ds_split_val = nullptr;
    int32_t* buf_ds_split_id = nullptr;
    bf16* buf_ds_bias = nullptr;       // [max_batch, local_vocab]

    // Metadata device buffers (copied async from pinned host memory)
    int32_t* d_token_ids = nullptr;
    int32_t* d_seq_ids = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_cu_seqlens_q = nullptr;
    int32_t* d_req_seq_ids = nullptr;
    int32_t* d_start_pos = nullptr;
    int32_t* d_logit_indices = nullptr;
    int32_t* d_prev_tokens = nullptr;
    int32_t* d_draft_out = nullptr;
    int32_t* d_serve_in = nullptr;
    int32_t* h_serve_in = nullptr;
    int32_t* d_fast_meta = nullptr;
    int32_t* h_fast_meta = nullptr;
    int32_t *d_tree_tokens=nullptr, *d_tree_parent=nullptr, *d_tree_depth=nullptr;
    uint32_t* d_tree_mask=nullptr;
    int16_t* d_tree_lag=nullptr;
    float *d_beam_logp[2]{}, *d_top4_val=nullptr, *d_lse_max=nullptr, *d_lse_sum=nullptr, *d_global_logp=nullptr;
    int32_t *d_beam_prev=nullptr, *d_top4_id=nullptr, *d_global_top_id=nullptr;
    float *d_partial_val=nullptr, *d_partial_max=nullptr, *d_partial_sum=nullptr;
    int32_t* d_partial_id=nullptr;
    bf16* d_beam_state=nullptr;
    float* d_cand_score=nullptr;
    int32_t *d_cand_tokens=nullptr, *d_cand_parent=nullptr, *d_cand_depth=nullptr, *d_beam_cand[2]{};
    int32_t *d_accept_path=nullptr, *d_accept_len=nullptr, *d_accept_sids=nullptr, *d_accept_pos0=nullptr, *d_kv_positions=nullptr;
    int32_t* d_tree_cu=nullptr;
    bf16** d_visit_caches=nullptr;
    int32_t *d_state_cur_tok=nullptr, *d_state_cur_pos=nullptr, *d_state_last_aux=nullptr, *d_state_out_len=nullptr, *d_state_out_tokens=nullptr;
    int32_t *d_state_max_tokens=nullptr, *d_state_active_sids=nullptr;
    int64_t* d_state_accept_total=nullptr;
    int32_t* h_state_sync=nullptr;
    struct ServingStepGraphKey { int B, tree_size, kv_bucket, top_l; float tau; bool compute_argmax; };
    struct ServingStepGraphEntry { ServingStepGraphKey key; int hits = 0; cudaGraphExec_t exec = nullptr; };
    std::vector<ServingStepGraphEntry> serving_step_graphs;
    struct FullStepGraphKey { int B, tree_size, kv_bucket, top_l; float tau; };
    struct FullStepGraphEntry { FullStepGraphKey key; int hits = 0; cudaGraphExec_t exec = nullptr; };
    std::vector<FullStepGraphEntry> full_step_graphs;
    struct TargetGraphKey { int B, T, max_q_len, num_logits, kv_bucket; bool capture_aux, tree_mode; };
    struct DsparkGraphKey { int B, block_size, tree_size, top_l, kv_bucket; float tau; };
    struct TargetGraphEntry { TargetGraphKey key; int hits = 0; cudaGraphExec_t exec = nullptr; };
    struct DsparkGraphEntry { DsparkGraphKey key; int hits = 0; cudaGraphExec_t exec = nullptr; };
    std::vector<TargetGraphEntry> target_graphs;
    std::vector<DsparkGraphEntry> dspark_graphs;


    // Pinned host staging
    int32_t* h_meta = nullptr;
    int32_t* h_out_ids = nullptr;

    void init(const std::string& model_dir, int dev, int tp_sz, int tp_rk,
              DualGpuComm* comm_ptr, int max_b, int max_seq, int max_tok, int num_kv_blocks = 0);
    void destroy();
    void reset_caches();
    void reset_slot_state(int slot);
    size_t kv_block_bytes() const;
    size_t tail_snapshot_bytes() const;
    void snapshot_slot_tail_d2h(int slot, void* dst_host);
    void restore_slot_tail_h2d(int slot, const void* src_host);
    void copy_slot_tail_d2d(int dst_slot, int src_slot);
    size_t estimate_free_kv_blocks(float gpu_mem_util = 0.88f, size_t extra_reserve_bytes = 3ULL << 30) const;
    void allocate_kv_pool(int num_blocks);
    void set_slot_block_table(int slot, const int32_t* host_blocks, int num_blocks);
    void copy_kv_block_d2h(int block_id, void* dst_host);
    void copy_kv_block_h2d(int block_id, const void* src_host);
    void copy_kv_block_d2d(int dst_block_id, int src_block_id);
    void copy_kv_block_partial_d2d(int dst_block_id, int src_block_id, int num_tokens);

    void serving_prefill_chunk(const std::vector<PrefillItem>& items, std::vector<int32_t>& first_tokens_out);
    void serving_decode_step(const std::vector<DecodeSlot>& active, int tree_size, float tree_tau,
                             std::vector<std::vector<int32_t>>& accepted_tokens_out,
                             int64_t* accept_len_sum = nullptr);

    void enqueue_forward_target_body(int B, int T, int max_q_len, int num_logits, int kv_bucket, bool capture_aux, bool tree_mode, int32_t* d_token_ids_ptr, int32_t* d_seq_ids_ptr, int32_t* d_positions_ptr, int32_t* d_cu_seqlens_q_ptr, int32_t* d_req_seq_ids_ptr, int32_t* d_start_pos_ptr, int32_t* d_logit_indices_ptr, bool copy_d2h, bool compute_argmax = true);
    void enqueue_dspark_propose_body(int B, int block_size, int tree_size, float tree_tau, int kv_bucket, int32_t* d_token_ids_ptr, int32_t* d_seq_ids_ptr, int32_t* d_positions_ptr, int32_t* d_cu_seqlens_q_ptr, int32_t* d_req_seq_ids_ptr, int32_t* d_start_pos_ptr, int32_t* d_logit_indices_ptr, bool copy_d2h);

    void enqueue_dspark_store_context_device(int T, const int32_t* seq_ids_dev, const int32_t* pos_dev, const int32_t* aux_idx_dev);

    // Forward target model on a packed batch of B sequences.
    // `logit_indices` specifies which `num_logits` token positions (0..T-1) to run lm_head + argmax on.
    // Writes argmax token IDs into `out_ids_host` (size num_logits).
    // If `capture_aux` is true, writes 4 target features into `buf_aux_features[T, 4, H]`.
    void forward_target(
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& seq_ids,
        const std::vector<int32_t>& positions,
        const std::vector<int32_t>& cu_seqlens_q,
        const std::vector<int32_t>& req_seq_ids,
        const std::vector<int32_t>& start_pos,
        int max_q_len,
        const std::vector<int32_t>& logit_indices,
        std::vector<int32_t>& out_ids_host,
        bool capture_aux, bool tree_mode = false, bool sync = true);

    // Update DSpark context KV caches for newly committed tokens whose aux features live at
    // indices `aux_indices` inside `buf_aux_features` (or contiguous 0..T-1 when aux_indices empty).
    void dspark_store_context(
        const std::vector<int32_t>& seq_ids,
        const std::vector<int32_t>& positions,
        const std::vector<int32_t>& aux_indices);

    // Propose 7 speculative tokens per sequence in `B` using DSpark.
    // `last_aux_indices[b]` gives row in `buf_aux_features` for sequence b's last committed token.
    // Writes `[B * 7]` proposed token IDs into `draft_out_host`.
    void dspark_propose(
        const std::vector<int32_t>& anchor_ids,
        const std::vector<int32_t>& req_seq_ids,
        const std::vector<int32_t>& block_start_pos,
        const std::vector<int32_t>& last_aux_indices,
        std::vector<int32_t>& draft_out_host, int tree_size = 1, float tree_tau = 1.0f,
        std::vector<int32_t>* tree_parent = nullptr, std::vector<int32_t>* tree_depth = nullptr,
        const std::vector<int32_t>* remaining = nullptr, float urgency = -1.f, std::vector<int32_t>* tree_cu = nullptr);

    // High-level greedy generation for a batch of prompts (used on single GPU or per DP worker).
    GenMetrics generate_batch(
        const std::vector<BenchPrompt>& prompts,
        int max_new_tokens,
        bool use_dspark, int tree_size = 8, int tail_tree_size = 16, float tree_tau = 1.0f, float tree_urgency = -1.f);

private:
    template <typename T>
    T* dev_alloc(size_t count) {
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        owned_allocs.push_back(ptr);
        return ptr;
    }

    void setup_layer_ptrs();
    void run_controller_blend(
        int layer_idx,
        const int* stream_ids,
        int num_streams,
        const float* dest_f32,
        int dest_S,
        const float* msg_f32,
        const bf16* norm_gammas,
        int gamma_S,
        bf16* out_bf16,
        int T, const float* bank_weights = nullptr);
};

// Multi-GPU coordinated generation for TP=2 (2 threads sharing DualGpuComm).
GenMetrics generate_batch_het4(
    Inkling2Worker& w0, Inkling2Worker& w1, Inkling2Worker& w2, Inkling2Worker& w3,
    const std::vector<BenchPrompt>& prompts, int split, int max_new_tokens,
    bool use_dspark, int tree_size, int pair2_tree_size, int tail_tree_size, float tree_tau, float tree_urgency);

GenMetrics generate_batch_tp2(
    Inkling2Worker& w0,
    Inkling2Worker& w1,
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    bool use_dspark, int tree_size = 8, int tail_tree_size = 16, float tree_tau = 1.0f, float tree_urgency = -1.f,
    Inkling2Worker* dp0 = nullptr, Inkling2Worker* dp1 = nullptr);

// Multi-GPU independent DP=2 generation (splits 8 prompts 4+4 across 2 workers).
GenMetrics generate_batch_dp2(
    Inkling2Worker& w0,
    Inkling2Worker& w1,
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    bool use_dspark, int tree_size = 8, int tail_tree_size = 16, float tree_tau = 1.0f, float tree_urgency = -1.f);

} // namespace i2m

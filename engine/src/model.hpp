#pragma once

#include "bench_loader.hpp"
#include "comm.cuh"
#include "config.hpp"
#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"
#include "tree_kernels.cuh"
#include "dfly2.hpp"
#include "kernels_attn.cuh"
#include "kernels_core.cuh"
#include "kernels_moe.cuh"
#include "weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace i2m {

enum class SpecMode { None, DFly2 };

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
    double dfly2_draft_ms = 0.0, dfly2_verify_ms = 0.0;
    int calls = 0;
    void reset() {
        attn_res_ms = loop_ctrl_ms = attn_proj_ms = sconv_ms = attn_core_ms = 0.0;
        dfly2_draft_ms = dfly2_verify_ms = 0.0;
        calls = 0;
    }
};

struct Inkling2Worker {
    static constexpr int kMaxVisits = 48;
    static constexpr int kMaxTreeSize = 16;
    static constexpr int kKvBlockSize = 32;
    static constexpr int kNumGlobalKvLayers = 8;
    static constexpr int kLocalKvStride = 1056;
    static constexpr int kSconvRing = 12;
    static constexpr int kSconvStride = kSconvRing + kMaxTreeSize;

    int global_kv_layers() const { return kNumGlobalKvLayers; }
    int global_kv_planes() const { return global_kv_layers() * 2; }

    SpecMode spec_mode = SpecMode::DFly2;
    std::string draft_model_dir;
    int dfly2_gamma = 7;
    DFly2DraftEngine dfly2_;
    bf16* buf_prev_hidden_normed = nullptr;
    bf16* buf_dfly2_previous = nullptr;
    int32_t *d_dfly2_anchors = nullptr, *d_dfly2_slots = nullptr, *d_dfly2_lengths = nullptr;
    bool det_w2 = true;
    bool moe_bf16 = true;
    bool sconv_vec4 = true;
    int short_splits = 0;
    int tail_max_a = 0;
    bool gpu_loop = true;
    int gpu_chunk = 8;
    bool precomp_bank = true;
    bool fuse_wo_sconv = false;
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
    uint8_t* global_kv_pool = nullptr;
    int num_gpu_blocks = 0;
    int max_blocks_per_seq = 0;
    int32_t* d_block_table = nullptr;

    LayerPtrs layers[24]{};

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

    // KV caches & sconv histories (48 visits)
    uint8_t* k_cache[kMaxVisits] = {};
    uint8_t* v_cache[kMaxVisits] = {};
    bf16* k_sconv_hist[kMaxVisits] = {};
    bf16* v_sconv_hist[kMaxVisits] = {};
    bf16* attn_sconv_hist[kMaxVisits] = {};
    bf16* mlp_sconv_hist[kMaxVisits] = {};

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
    uint8_t* buf_k_conv = nullptr;        // [max_tokens, kv_dim]
    uint8_t* buf_v_conv = nullptr;        // [max_tokens, kv_dim]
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

    SamplingRow* h_sampling_rows = nullptr;
    float* h_sampling_values = nullptr;
    int32_t* h_sampling_ids = nullptr;
    float* d_sampling_split_vals = nullptr;
    int32_t* d_sampling_split_ids = nullptr;
    SamplingRow* d_sampling_rows = nullptr;
    float* d_sampling_values = nullptr;
    int32_t* d_sampling_ids = nullptr;
    int32_t* d_sampling_global = nullptr;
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
    int32_t *d_accept_path=nullptr, *d_accept_len=nullptr, *d_accept_sids=nullptr, *d_accept_pos0=nullptr, *d_kv_positions=nullptr;
    int32_t* d_tree_cu=nullptr;
    bf16** d_visit_caches=nullptr;
    int32_t *d_state_cur_tok=nullptr, *d_state_cur_pos=nullptr, *d_state_last_aux=nullptr, *d_state_out_len=nullptr, *d_state_out_tokens=nullptr;
    int32_t *d_state_max_tokens=nullptr, *d_state_active_sids=nullptr;
    int64_t* d_state_accept_total=nullptr;
    int32_t* h_state_sync=nullptr;
    float *h_serve_temps=nullptr, *d_serve_temps=nullptr;
    uint64_t *h_serve_seeds=nullptr, *d_serve_seeds=nullptr;
    int32_t *d_tree_children=nullptr, *d_tree_num_children=nullptr, *d_fast_stoch_out=nullptr, *h_fast_stoch_out=nullptr;
    SamplingRow* d_final_sampling_rows=nullptr;
    struct ServingStepGraphKey { int B, tree_size, kv_bucket; float tau; bool compute_argmax, fast_stochastic; };
    struct ServingStepGraphEntry { ServingStepGraphKey key; int hits = 0; cudaGraphExec_t exec = nullptr; };
    std::vector<ServingStepGraphEntry> serving_step_graphs;
    struct FullStepGraphKey { int B, tree_size, kv_bucket; float tau; };
    struct FullStepGraphEntry { FullStepGraphKey key; int hits = 0; cudaGraphExec_t exec = nullptr; };
    std::vector<FullStepGraphEntry> full_step_graphs;
    struct TargetGraphKey { int B, T, max_q_len, num_logits, kv_bucket; bool capture_aux, tree_mode; };
    struct TargetGraphEntry { TargetGraphKey key; int hits = 0; cudaGraphExec_t exec = nullptr; };
    std::vector<TargetGraphEntry> target_graphs;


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

    // High-level greedy generation for a batch of prompts (used on single GPU or per DP worker).
    GenMetrics generate_batch(
        const std::vector<BenchPrompt>& prompts,
        int max_new_tokens,
        int tree_size = 8, int tail_tree_size = 16, float tree_tau = 1.0f);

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
    int tree_size, int pair2_tree_size, int tail_tree_size, float tree_tau);

GenMetrics generate_batch_tp2(
    Inkling2Worker& w0,
    Inkling2Worker& w1,
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    int tree_size = 8, int tail_tree_size = 16, float tree_tau = 1.0f,
    Inkling2Worker* dp0 = nullptr, Inkling2Worker* dp1 = nullptr);

// Multi-GPU independent DP=2 generation (splits 8 prompts 4+4 across 2 workers).
GenMetrics generate_batch_dp2(
    Inkling2Worker& w0,
    Inkling2Worker& w1,
    const std::vector<BenchPrompt>& prompts,
    int max_new_tokens,
    int tree_size = 8, int tail_tree_size = 16, float tree_tau = 1.0f);

} // namespace i2m

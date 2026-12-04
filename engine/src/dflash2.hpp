#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace i2m {
inline constexpr int kDFlash2Hidden = 2304;
inline constexpr int kDFlash2Groups = 144;
inline constexpr int kDFlash2Block = 8;
inline constexpr int kDFlash2Proposals = 7;
inline constexpr int kDFlash2TopK = 16;
inline constexpr int kDFlash2Rank = 256;
inline constexpr int kDFlash2ValidVocab = 200058;

// Raw FP32 logits [rows, stride], covering global IDs [offset, offset+width).
// Excludes padded IDs and returns sorted global IDs, padding with -1/-inf.
void dflash2_top16(const float* logits, int rows, int stride, int offset, int width,
                   int32_t* ids, float* values, cudaStream_t stream);
// Both inputs are sorted top-16 lists with global IDs; output must not alias inputs.
void dflash2_merge_top16(const int32_t* ids0, const float* values0,
                         const int32_t* ids1, const float* values1, int rows,
                         int32_t* ids, float* values, cudaStream_t stream);
// Projected states [B,7,256]; candidates and unary [B,7,16], codebooks
// [201024,256], anchors/temperature/seeds/steps [B]. Probabilities are sparse
// over the supplied candidates; output ids preserve candidate order.
void dflash2_selector_walk(const __nv_bfloat16* projected,
                           const __nv_bfloat16* predecessor,
                           const __nv_bfloat16* successor,
                           const int32_t* anchors, const int32_t* candidates,
                           const float* unary, const float* temperatures,
                           const uint64_t* seeds, const uint64_t* steps, int batch,
                           int32_t* tokens, int32_t* out_ids, float* probs,
                           cudaStream_t stream);
// Input/output [rows,2304], delta [rows,2,2,144], base [2,2,2304].
void dflash2_grouped_conv(const __nv_bfloat16* input, const __nv_bfloat16* delta,
                          const __nv_bfloat16* base, int rows, int side,
                          __nv_bfloat16* output, cudaStream_t stream);
}

#include <memory>
#include <string>
#include <cstddef>
namespace i2m {
struct DualGpuComm;
class DFlash2DraftEngine {
public:
    DFlash2DraftEngine();
    ~DFlash2DraftEngine();
    DFlash2DraftEngine(const DFlash2DraftEngine&) = delete;
    DFlash2DraftEngine& operator=(const DFlash2DraftEngine&) = delete;
    bool init(const std::string& draft_dir, int device, int tp_size, int tp_rank,
              int max_slots, int max_active_batch, cudaStream_t stream);
    // Snapshot buffer contains snapshot_slot_bytes() bytes.
    size_t snapshot_slot_bytes() const;
    void reset_slot(int slot, cudaStream_t stream);
    void set_slot_min_pos(int slot, int32_t pos, cudaStream_t stream);
    void snapshot_slot(int slot, void* dst, cudaStream_t stream, cudaMemcpyKind kind = cudaMemcpyDeviceToDevice);
    void restore_slot(int slot, const void* src, cudaStream_t stream, cudaMemcpyKind kind = cudaMemcpyDeviceToDevice);
    void copy_slot(int dst, int src, cudaStream_t stream);
    // aux [num_tokens,4,2304]; invalid negative slots or positions are ignored.
    // Processes at most 2048 rows per chunk. Optional indices select aux rows.
    void materialize_context(int num_tokens, const int32_t* seq_ids,
        const int32_t* positions, const __nv_bfloat16* aux, cudaStream_t stream,
        const int32_t* aux_indices = nullptr);
    // lm_head is a contiguous row-major local shard [vocab_width,2304] whose
    // first global token is vocab_offset. Both TP ranks invoke with identical
    // batch/metadata and matching DualGpuComm. All pointers are device memory.
    void draft_block(int batch, const int32_t* slots, const int32_t* anchors,
        const int32_t* lengths, const __nv_bfloat16* embed,
        const __nv_bfloat16* embed_norm, const __nv_bfloat16* lm_head,
        int vocab_offset, int vocab_width, const float* temperatures,
        const uint64_t* seeds, const uint64_t* steps, int32_t* draft_ids,
        int32_t* top16_ids, float* top16_probs, DualGpuComm* comm,
        cudaStream_t stream);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}

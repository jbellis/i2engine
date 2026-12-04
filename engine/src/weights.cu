#include "weights.hpp"
#include "safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace i2m {

WeightMap::~WeightMap() {
    if (!tensors.empty()) {
        cudaSetDevice(device);
        for (auto& kv : tensors) cudaFree(kv.second.data);
    }
}
WeightMap::WeightMap(WeightMap&& o) noexcept : tensors(std::move(o.tensors)), device(o.device) {
    o.tensors.clear();
}
WeightMap& WeightMap::operator=(WeightMap&& o) noexcept {
    if (this != &o) {
        if (!tensors.empty()) {
            cudaSetDevice(device);
            for (auto& kv : tensors) cudaFree(kv.second.data);
        }
        tensors = std::move(o.tensors);
        device = o.device;
        o.tensors.clear();
        cudaSetDevice(device);
    }
    return *this;
}

namespace {

size_t dtype_size(const std::string& d) {
    if (d == "BF16") return 2;
    if (d == "F32") return 4;
    if (d == "U8" || d == "F8_E4M3") return 1;
    throw std::runtime_error("unsupported dtype " + d);
}

bool ends(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

__global__ void bf16_to_f64_kernel(const __nv_bfloat16* __restrict__ src, double* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<double>(__bfloat162float(src[i]));
}

__global__ void f64_to_bf16_kernel(const double* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(static_cast<float>(src[i]));
}

// Fast reusable pinned staging buffer to avoid repeated cudaMallocHost/cudaFreeHost overhead.
struct PinnedStager {
    uint8_t* buf = nullptr;
    size_t cap = 0;

    void ensure(size_t bytes) {
        if (bytes <= cap) return;
        if (buf) cudaFreeHost(buf);
        cap = std::max(bytes, size_t(64 * 1024 * 1024));
        CUDA_CHECK(cudaMallocHost(&buf, cap));
    }

    ~PinnedStager() {
        if (buf) cudaFreeHost(buf);
    }
};

void put(WeightMap& dst, const std::string& name, const void* host, size_t bytes,
         std::vector<int64_t> shape, const std::string& dtype, cudaStream_t stream) {
    WeightTensor w;
    w.shape = std::move(shape);
    w.dtype = dtype;
    w.nbytes = bytes;
    CUDA_CHECK(cudaMalloc(&w.data, bytes));
    try {
        CUDA_CHECK(cudaMemcpyAsync(w.data, host, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dst.tensors.emplace(name, std::move(w));
    } catch (...) {
        cudaFree(w.data);
        throw;
    }
}

void copy_tensor(WeightMap& dst, const TensorInfo& t, int axis, int tp, int rank, bool scale,
                 PinnedStager& stager, cudaStream_t stream) {
    if (ends(t.name, ".rel_logits_proj.proj")) {
        if (t.dtype != "BF16" || t.shape != std::vector<int64_t>{16, 1024} ||
            t.nbytes != 16 * 1024 * sizeof(uint16_t) || axis != -1 || scale)
            throw std::runtime_error("invalid relative projection " + t.name);
        std::vector<uint16_t> transposed(16 * 1024);
        for (int j = 0; j < 16; ++j)
            for (int d = 0; d < 1024; ++d)
                std::memcpy(&transposed[d * 16 + j], t.ptr + (j * 1024 + d) * 2, 2);
        put(dst, t.name, transposed.data(), t.nbytes, {1024, 16}, t.dtype, stream);
        return;
    }
    auto shape = t.shape;
    size_t elem = dtype_size(t.dtype);
    size_t outer = 1, inner = 1, dim = 1;
    if (axis >= 0) {
        dim = shape[axis];
        if (dim % tp) throw std::runtime_error("invalid shard " + t.name);
        for (int i = 0; i < axis; i++) outer *= shape[i];
        for (size_t i = axis + 1; i < shape.size(); i++) inner *= shape[i];
        shape[axis] /= tp;
    } else {
        inner = t.nbytes / elem;
    }
    size_t chunk = inner * (axis < 0 ? 1 : dim / tp) * elem;
    size_t total = outer * chunk;

    // Expert shards are interleaved by global expert ID.
    if (tp > 1 && axis == 0 && t.name.find(".mlp.experts.") != std::string::npos) {
        size_t expert_bytes = inner * elem;
        stager.ensure(total);
        for (size_t e = 0; e < dim / tp; ++e)
            std::memcpy(stager.buf + e * expert_bytes, t.ptr + (e * tp + rank) * expert_bytes, expert_bytes);
        put(dst, t.name, stager.buf, total, shape, t.dtype, stream);
        return;
    }

    // Fast path: contiguous slice with no scaling -> copy directly from mmap in chunks through reusable pinned buffer
    if (outer == 1 && !scale) {
        const uint8_t* src = t.ptr + (axis < 0 ? 0 : size_t(rank) * (dim / tp) * inner * elem);
        WeightTensor w;
        w.shape = std::move(shape);
        w.dtype = t.dtype;
        w.nbytes = total;
        CUDA_CHECK(cudaMalloc(&w.data, total));
        try {
            constexpr size_t kChunk = 64 * 1024 * 1024;
            stager.ensure(std::min(total, kChunk));
            for (size_t off = 0; off < total; off += kChunk) {
                size_t n = std::min(kChunk, total - off);
                std::memcpy(stager.buf, src + off, n);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(w.data) + off, stager.buf, n,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            dst.tensors.emplace(t.name, std::move(w));
        } catch (...) {
            cudaFree(w.data);
            throw;
        }
        return;
    }

    stager.ensure(total);
    for (size_t i = 0; i < outer; i++) {
        const uint8_t* src = t.ptr + (axis < 0 ? 0 : (i * dim + rank * (dim / tp)) * inner * elem);
        std::memcpy(stager.buf + i * chunk, src, chunk);
    }
    if (scale) {
        if (t.dtype != "F32") throw std::runtime_error("query not F32");
        auto* p = reinterpret_cast<float*>(stager.buf);
        const float factor = 1.0f / std::sqrt(2304.0f);
        for (size_t i = 0; i < total / 4; i++) p[i] *= factor;
    }
    put(dst, t.name, stager.buf, total, shape, t.dtype, stream);
}

int target_axis(const std::string& n) {
    if (n == "model.llm.unembed.weight") return 0;
    if (n.find(".mlp.experts.") != std::string::npos &&
        (ends(n, "w13_weight") || ends(n, "w13_weight_scale") ||
         ends(n, "w2_weight") || ends(n, "w2_weight_scale") || ends(n, "weight_amax"))) {
        return 0;
    }
    if (n.find(".attn.") == std::string::npos) return -1;
    if (ends(n, ".wo_ud.weight")) return 1;
    if (ends(n, ".k_sconv.static_w") || ends(n, ".v_sconv.static_w")) return 1;
    if (ends(n, ".wq_du.weight") || ends(n, ".wr_du.weight") ||
        ends(n, ".wk_dv.weight") || ends(n, ".wv_dv.weight") ||
        ends(n, ".gate_attn.weight") || ends(n, ".attn_sink_proj.weight") ||
        ends(n, ".q_l2_clip.scale") || ends(n, ".rel_l2_clip.scale") ||
        ends(n, ".k_sconv.weight") || ends(n, ".v_sconv.weight") ||
        ends(n, ".k_sconv.weight_proj") || ends(n, ".v_sconv.weight_proj")) {
        return 0;
    }
    return -1;
}

// Reorder bytes only: the original quantized values and scales are unchanged.
template<bool FP4, bool SCALE, bool FIRST>
__global__ void repack_moe(const uint8_t* src, uint8_t* dst, int K, int experts) {
    constexpr int rows = 2304;
    int chunks = K / (FP4 ? 64 : 32);
    int lanes = SCALE ? 8 : 32;
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(experts) * 144 * chunks * lanes;
    if (idx >= total) return;
    int lane = idx % lanes, kc = (idx / lanes) % chunks;
    int mt = (idx / lanes / chunks) % 144, e = idx / lanes / chunks / 144;
    int gid = SCALE ? lane : lane / 4, tg = lane % 4;
    int r0 = FIRST ? 2 * (mt * 8 + gid) : mt * 16 + gid;
    int r1 = FIRST ? r0 + 1 : r0 + 8;
    int64_t row0 = int64_t(e) * rows + r0, row1 = int64_t(e) * rows + r1;
    if constexpr (SCALE && FP4) {
        const uint32_t* a = reinterpret_cast<const uint32_t*>(src);
        reinterpret_cast<uint2*>(dst)[idx] = make_uint2(a[row0 * (K/64) + kc], a[row1 * (K/64) + kc]);
    } else if constexpr (SCALE) {
        reinterpret_cast<uint16_t*>(dst)[idx] = uint16_t(src[row0 * (K/32) + kc]) | (uint16_t(src[row1 * (K/32) + kc]) << 8);
    } else if constexpr (FP4) {
        uint32_t v[4];
        #pragma unroll
        for (int kg=0; kg<4; ++kg) {
            int off = kc*32 + kg*8 + tg;
            v[kg] = uint32_t(src[row0*(K/2)+off]) | (uint32_t(src[row1*(K/2)+off])<<8) |
                (uint32_t(src[row0*(K/2)+off+4])<<16) | (uint32_t(src[row1*(K/2)+off+4])<<24);
        }
        reinterpret_cast<uint4*>(dst)[idx] = make_uint4(v[0],v[1],v[2],v[3]);
    } else {
        const uint16_t* a = reinterpret_cast<const uint16_t*>(src);
        int off=kc*16+tg;
        uint32_t v[4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            int k=off+(j/2)*8+(j%2)*4;
            v[j]=uint32_t(a[row0*(K/2)+k]) | (uint32_t(a[row1*(K/2)+k])<<16);
        }
        reinterpret_cast<uint4*>(dst)[idx]=make_uint4(v[0],v[1],v[2],v[3]);
    }
}

template<bool FP4, bool FIRST>
void repack_tensor(WeightTensor& w, bool scale, int experts, cudaStream_t stream) {
    constexpr int K = FIRST ? 2304 : 1152;
    size_t expected = size_t(experts)*2304*(scale ? K/(FP4 ? 16 : 32) : K/(FP4 ? 2 : 1));
    if (w.nbytes != expected) throw std::runtime_error("unexpected MoE tensor size");
    void* out = nullptr;
    CUDA_CHECK(cudaMalloc(&out, w.nbytes));
    try {
        int64_t n = int64_t(experts)*144*(K/(FP4 ? 64 : 32))*(scale ? 8 : 32);
        if (scale) repack_moe<FP4,true,FIRST><<<(n+255)/256,256,0,stream>>>(static_cast<const uint8_t*>(w.data),static_cast<uint8_t*>(out),K,experts);
        else repack_moe<FP4,false,FIRST><<<(n+255)/256,256,0,stream>>>(static_cast<const uint8_t*>(w.data),static_cast<uint8_t*>(out),K,experts);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) { cudaFree(out); throw; }
    CUDA_CHECK(cudaFree(w.data));
    w.data=out;
}

// GPU FP64 folding matching vLLM dspark.py Inkling2MarkovHead.fold (takes ~30ms instead of 30s on CPU!)
void fold_markov_head_gpu(ModelWeights& result, cudaStream_t stream) {
    const int V = result.local_vocab;
    const int H = 2304;
    const int R = 256;
    const int chunk_rows = 4096;

    const auto* lm_dev = result.at("model.llm.unembed.weight").as<__nv_bfloat16>();
    const auto* hw_dev = result.mtp.at("markov_head.hidden_out.weight").as<__nv_bfloat16>();
    const auto* hb_dev = result.mtp.at("markov_head.hidden_out.bias").as<__nv_bfloat16>();

    WeightTensor fw, fb;
    fw.shape = {V, R};
    fw.dtype = "BF16";
    fw.nbytes = static_cast<size_t>(V) * R * sizeof(__nv_bfloat16);
    fb.shape = {V};
    fb.dtype = "BF16";
    fb.nbytes = static_cast<size_t>(V) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&fw.data, fw.nbytes));
    CUDA_CHECK(cudaMalloc(&fb.data, fb.nbytes));

    double *d_head = nullptr, *d_proj = nullptr, *d_bias = nullptr, *d_out_w = nullptr, *d_out_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_head, static_cast<size_t>(chunk_rows) * H * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_proj, static_cast<size_t>(H) * R * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_bias, static_cast<size_t>(H) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_w, static_cast<size_t>(chunk_rows) * R * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_b, static_cast<size_t>(chunk_rows) * sizeof(double)));

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    bf16_to_f64_kernel<<<(H * R + 255) / 256, 256, 0, stream>>>(hw_dev, d_proj, size_t(H) * R);
    bf16_to_f64_kernel<<<(H + 255) / 256, 256, 0, stream>>>(hb_dev, d_bias, H);

    const double one = 1.0, zero = 0.0;
    for (int start = 0; start < V; start += chunk_rows) {
        int rows = std::min(chunk_rows, V - start);
        size_t n_head = static_cast<size_t>(rows) * H;
        bf16_to_f64_kernel<<<(n_head + 255) / 256, 256, 0, stream>>>(lm_dev + static_cast<size_t>(start) * H, d_head, n_head);

        // Row-major out_w[rows, R] = head[rows, H] * proj[H, R]
        // Col-major: out_w^T[R, rows] = proj^T[R, H] * head^T[H, rows]
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 R, rows, H, &one,
                                 d_proj, R,
                                 d_head, H,
                                 &zero, d_out_w, R));
        // Row-major out_b[rows, 1] = head[rows, H] * bias[H, 1]
        // Col-major: out_b[rows] = head^T[H, rows]^T * bias[H]
        CUBLAS_CHECK(cublasDgemv(handle, CUBLAS_OP_T, H, rows, &one,
                                 d_head, H, d_bias, 1, &zero, d_out_b, 1));

        size_t n_ow = static_cast<size_t>(rows) * R;
        f64_to_bf16_kernel<<<(n_ow + 255) / 256, 256, 0, stream>>>(
            d_out_w, static_cast<__nv_bfloat16*>(fw.data) + static_cast<size_t>(start) * R, n_ow);
        f64_to_bf16_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(
            d_out_b, static_cast<__nv_bfloat16*>(fb.data) + start, rows);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUBLAS_CHECK(cublasDestroy(handle));
    cudaFree(d_head);
    cudaFree(d_proj);
    cudaFree(d_bias);
    cudaFree(d_out_w);
    cudaFree(d_out_b);

    result.mtp.tensors.emplace("fold_weight", std::move(fw));
    result.mtp.tensors.emplace("fold_bias", std::move(fb));
    result.mtp.erase_free("markov_head.hidden_out.weight");
    result.mtp.erase_free("markov_head.hidden_out.bias");
}

} // namespace

ModelWeights load_weights(const std::string& dir, int device, int tp, int rank, cudaStream_t stream, bool load_mtp) {
    if ((tp != 1 && tp != 2) || rank < 0 || rank >= tp) {
        throw std::invalid_argument("invalid TP size/rank");
    }
    CUDA_CHECK(cudaSetDevice(device));
    ModelWeights result;
    result.device = device;
    result.mtp.device = device;
    result.tp_size = tp;
    result.tp_rank = rank;
    result.local_vocab = 201024 / tp;
    result.vocab_offset = rank * result.local_vocab;

    SafeTensorsFile target, mtp;
    target.open(dir + "/model-00001-of-00001.safetensors");
    if (load_mtp) mtp.open(dir + "/mtp.safetensors");

    PinnedStager stager;

    for (const auto& [name, t] : target.tensors()) {
        if (name.rfind("model.llm.", 0) != 0) continue;
        bool query = (name.find("model.llm.attn_res.attn_queries.") == 0) ||
                     (name.find("model.llm.attn_res.mlp_queries.") == 0) ||
                     (name == "model.llm.attn_res.output_query");
        copy_tensor(result, t, target_axis(name), tp, rank, query, stager, stream);
        if (name.find(".mlp.experts.") != std::string::npos) {
            bool first = ends(name, "w13_weight") || ends(name, "w13_weight_scale");
            bool second = ends(name, "w2_weight") || ends(name, "w2_weight_scale");
            if (first || second) {
                size_t p = name.find("model.llm.layers.");
                if (p != 0) throw std::runtime_error("unexpected MoE tensor name " + name);
                int layer = std::stoi(name.substr(17));
                bool scale = ends(name, "_scale");
                auto& w = result.tensors.at(name);
                if (layer < 20) {
                    if (first) repack_tensor<true,true>(w,scale,128/tp,stream);
                    else repack_tensor<true,false>(w,scale,128/tp,stream);
                } else {
                    if (first) repack_tensor<false,true>(w,scale,128/tp,stream);
                    else repack_tensor<false,false>(w,scale,128/tp,stream);
                }
            }
        }
    }
    for (const auto& [name, t] : mtp.tensors()) {
        int axis = -1;
        if (name.rfind("layers.", 0) == 0) {
            if (ends(name, "self_attn.o_proj.weight") || ends(name, "mlp.down_proj.weight")) axis = 1;
            else if (ends(name, "self_attn.q_proj.weight") || ends(name, "self_attn.k_proj.weight") ||
                     ends(name, "self_attn.v_proj.weight") || ends(name, "self_attn.k_proj_ctx.weight") ||
                     ends(name, "self_attn.v_proj_ctx.weight") || ends(name, "mlp.gate_proj.weight") ||
                     ends(name, "mlp.up_proj.weight")) axis = 0;
        }
        copy_tensor(result.mtp, t, axis, tp, rank, false, stager, stream);
    }

    for (int i = 0; i < 24; i++) {
        std::string base = "model.llm.layers." + std::to_string(i);
        std::string a = base + ".attn.";
        std::string names[] = {a + "wq_du.weight", a + "wr_du.weight", a + "gate_attn.weight", a + "attn_sink_proj.weight"};
        size_t total = 0;
        int64_t rows = 0;
        for (const auto& n : names) {
            const auto& w = result.at(n);
            total += w.nbytes;
            rows += w.shape[0];
        }
        const int64_t padded_rows = (rows + 15) & ~int64_t(15);
        const size_t padded_bytes = size_t(padded_rows) * 2304 * sizeof(__nv_bfloat16);
        WeightTensor fused;
        fused.shape = {padded_rows, 2304};
        fused.dtype = "BF16";
        fused.nbytes = padded_bytes;
        CUDA_CHECK(cudaMalloc(&fused.data, padded_bytes));
        size_t off = 0;
        try {
            for (const auto& n : names) {
                const auto& w = result.at(n);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(fused.data) + off, w.data, w.nbytes,
                                           cudaMemcpyDeviceToDevice, stream));
                off += w.nbytes;
            }
            if (padded_bytes > total)
                CUDA_CHECK(cudaMemsetAsync(static_cast<char*>(fused.data) + total, 0, padded_bytes - total, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            result.tensors.emplace(a + "q_side_weight", std::move(fused));
        } catch (...) {
            cudaFree(fused.data);
            throw;
        }
        for (const auto& n : names) result.erase_free(n);
        if (i < 20) {
            for (const char* which : {"w13", "w2"}) {
                std::string prefix = base + ".mlp.experts." + which;
                const auto& am = target.get(prefix + "_weight_amax");
                const auto& de = target.get(prefix + "_weight_outer_scale_denominator");
                float denom = 1.0f;
                std::memcpy(&denom, de.ptr, 4);
                std::vector<float> v(128 / tp);
                for (size_t e = 0; e < v.size(); e++) {
                    float x = 0.0f;
                    std::memcpy(&x, am.ptr + (e * tp + rank) * 4, 4);
                    v[e] = x / denom;
                }
                put(result, prefix + "_global_scale", v.data(), v.size() * 4, {int64_t(v.size())}, "F32", stream);
            }
        }
    }

    {
        const auto& x = target.get("model.llm.middle_cycle_cross_pass_queries");
        const auto& y = target.get("model.llm.middle_cycle_cross_pass_kv_queries");
        std::vector<float> msgs(12 * 4 * 2304);
        const auto* xp = reinterpret_cast<const float*>(x.ptr);
        const auto* yp = reinterpret_cast<const float*>(y.ptr);
        const float factor = 1.0f / std::sqrt(2304.0f);
        for (int i = 0; i < 12; i++) {
            for (int h = 0; h < 2304; h++) {
                msgs[(i * 4 + 0) * 2304 + h] = xp[(i * 2 + 0) * 2304 + h] * factor;
                msgs[(i * 4 + 1) * 2304 + h] = yp[(i * 2 + 0) * 2304 + h] * factor;
                msgs[(i * 4 + 2) * 2304 + h] = yp[(i * 2 + 1) * 2304 + h] * factor;
                msgs[(i * 4 + 3) * 2304 + h] = xp[(i * 2 + 1) * 2304 + h] * factor;
            }
        }
        put(result, "message_queries", msgs.data(), msgs.size() * 4, {12, 4, 2304}, "F32", stream);
    }

    if (load_mtp) fold_markov_head_gpu(result, stream);
    return result;
}

} // namespace i2m

#pragma once

#include "cuda_utils.cuh"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace i2m {

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct CudaTimer {
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t stop_ev = nullptr;

    void init() {
        CUDA_CHECK(cudaEventCreate(&start_ev));
        CUDA_CHECK(cudaEventCreate(&stop_ev));
    }

    void destroy() {
        if (start_ev) cudaEventDestroy(start_ev);
        if (stop_ev) cudaEventDestroy(stop_ev);
        start_ev = stop_ev = nullptr;
    }

    void begin(cudaStream_t stream) { CUDA_CHECK(cudaEventRecord(start_ev, stream)); }
    void end(cudaStream_t stream) { CUDA_CHECK(cudaEventRecord(stop_ev, stream)); }

    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(stop_ev));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_ev, stop_ev));
        return ms;
    }
};

struct GemmCacheKey {
    int M, N, K, lda, ldb, ldc;
    bool f32_out;
    bool operator==(const GemmCacheKey& o) const = default;
};

struct GemmCacheHash {
    size_t operator()(const GemmCacheKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.M) * 1315423911ULL;
        h ^= static_cast<size_t>(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.lda) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ldb) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ldc) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.f32_out) * 0x517cc1b727220a95ULL;
        return h;
    }
};

struct CachedLtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct Fp8GemmCacheKey {
    int M, N, K, lda, ldb, ldc;
    const float *a_scale, *b_scale;
    bool fast_accum;
    bool operator==(const Fp8GemmCacheKey&) const = default;
};
struct Fp8GemmCacheHash {
    size_t operator()(const Fp8GemmCacheKey& k) const noexcept {
        size_t h=GemmCacheHash{}({k.M,k.N,k.K,k.lda,k.ldb,k.ldc,false});
        for (auto x : {reinterpret_cast<size_t>(k.a_scale), reinterpret_cast<size_t>(k.b_scale), size_t(k.fast_accum)})
            h ^= x + 0x9e3779b97f4a7c15ULL + (h<<6) + (h>>2);
        return h;
    }
};

struct CublasCtx {
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    cudaStream_t stream = nullptr;
    void* workspace = nullptr;
    bool enable_autotune = true;
    size_t workspace_size = 32 * 1024 * 1024; // 32 MB
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    mutable std::unordered_map<GemmCacheKey, CachedLtPlan, GemmCacheHash> plan_cache;
    mutable std::unordered_map<Fp8GemmCacheKey, CachedLtPlan, Fp8GemmCacheHash> fp8_plan_cache;

    void init(int dev, cudaStream_t s) {
        CUDA_CHECK(cudaSetDevice(dev));
        stream = s;
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        CUBLAS_CHECK(cublasLtCreate(&lt_handle));
        CUDA_CHECK(cudaMalloc(&workspace, workspace_size));
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
    }

    void destroy(int dev) {
        CUDA_CHECK(cudaSetDevice(dev));
        for (auto& kv : plan_cache) {
            if (kv.second.op_desc) cublasLtMatmulDescDestroy(kv.second.op_desc);
            if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
            if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
            if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
        }
        plan_cache.clear();
        for (auto& kv : fp8_plan_cache) {
            auto& p=kv.second;
            if(p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
            if(p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
            if(p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
            if(p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
        }
        fp8_plan_cache.clear();
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        ev0 = ev1 = nullptr;
        if (workspace) cudaFree(workspace);
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (handle) cublasDestroy(handle);
        workspace = nullptr;
        lt_handle = nullptr;
        handle = nullptr;
        stream = nullptr;
    }

    bool gemm_fp8_nt(int M,int N,int K,const uint8_t* A,int lda,const uint8_t* B,int ldb,
                     __nv_bfloat16* C,int ldc,const float* a_scale,const float* b_scale,
                     bool allow_tune=true) const {
        for (int fast=1;fast>=0;--fast) {
            Fp8GemmCacheKey key{M,N,K,lda,ldb,ldc,a_scale,b_scale,bool(fast)};
            auto it=fp8_plan_cache.find(key);
            if(it==fp8_plan_cache.end()) {
                CachedLtPlan p{};
                cublasOperation_t trans=CUBLAS_OP_T, normal=CUBLAS_OP_N;
                int8_t fast_value=fast;
                bool ok=cublasLtMatmulDescCreate(&p.op_desc,CUBLAS_COMPUTE_32F,CUDA_R_32F)==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.op_desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans))==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.op_desc,CUBLASLT_MATMUL_DESC_TRANSB,&normal,sizeof(normal))==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.op_desc,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&b_scale,sizeof(b_scale))==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.op_desc,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&a_scale,sizeof(a_scale))==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.op_desc,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast_value,sizeof(fast_value))==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.a_desc,CUDA_R_8F_E4M3,K,N,ldb)==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.b_desc,CUDA_R_8F_E4M3,K,M,lda)==CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.c_desc,CUDA_R_16BF,N,M,ldc)==CUBLAS_STATUS_SUCCESS;
                if(ok) {
                    cublasLtMatmulPreference_t pref=nullptr;
                    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
                    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_size,sizeof(workspace_size)));
                    cudaStreamCaptureStatus cap=cudaStreamCaptureStatusNone;
                    CUDA_CHECK(cudaStreamIsCapturing(stream,&cap));
                    bool hot=M==16||M==32||M==48||M==64||M==80||M==96||M==128;
                    bool want_tune=enable_autotune && allow_tune && hot && cap==cudaStreamCaptureStatusNone;
                    int req_algos=want_tune?64:1;
                    cublasLtMatmulHeuristicResult_t results[64]{}; int count=0;
                    ok=cublasLtMatmulAlgoGetHeuristic(lt_handle,p.op_desc,p.a_desc,p.b_desc,p.c_desc,p.c_desc,pref,req_algos,results,&count)==CUBLAS_STATUS_SUCCESS && count>0 && results[0].state==CUBLAS_STATUS_SUCCESS;
                    cublasLtMatmulPreferenceDestroy(pref);
                    if(ok) {
                        p.algo=results[0].algo;p.valid=true;
                        if(want_tune) {
                            std::vector<cublasLtMatmulAlgo_t> candidates;
                            for(int i=0;i<count;++i) if(results[i].state==CUBLAS_STATUS_SUCCESS && results[i].workspaceSize<=workspace_size) candidates.push_back(results[i].algo);
                            for(int i=0;i<std::min(count,12);++i) {
                                int supported=0; size_t sz=0;
                                if(cublasLtMatmulAlgoCapGetAttribute(&results[i].algo,CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,&supported,sizeof(supported),&sz)!=CUBLAS_STATUS_SUCCESS || !supported) continue;
                                for(int split : {2,3,4,6,8,12,16}) {
                                    auto algo=results[i].algo;
                                    if(cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&split,sizeof(split))!=CUBLAS_STATUS_SUCCESS) continue;
                                    int reduction=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                                    cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&reduction,sizeof(reduction));
                                    cublasLtMatmulHeuristicResult_t check{};
                                    if(cublasLtMatmulAlgoCheck(lt_handle,p.op_desc,p.a_desc,p.b_desc,p.c_desc,p.c_desc,&algo,&check)==CUBLAS_STATUS_SUCCESS && check.state==CUBLAS_STATUS_SUCCESS && check.workspaceSize<=workspace_size) candidates.push_back(algo);
                                }
                            }
                            const float one=1.f,zero=0.f; float best=1e30f;
                            for(const auto& algo:candidates) {
                                auto run=[&] {return cublasLtMatmul(lt_handle,p.op_desc,&one,B,p.a_desc,A,p.b_desc,&zero,C,p.c_desc,C,p.c_desc,&algo,workspace,workspace_size,stream);};
                                if(run()!=CUBLAS_STATUS_SUCCESS) continue;
                                CUDA_CHECK(cudaEventRecord(ev0,stream));
                                bool valid=true; for(int i=0;i<8;++i) if(run()!=CUBLAS_STATUS_SUCCESS) {valid=false;break;}
                                if(!valid) continue;
                                CUDA_CHECK(cudaEventRecord(ev1,stream)); CUDA_CHECK(cudaEventSynchronize(ev1));
                                float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
                                if(ms<best) {best=ms;p.algo=algo;}
                            }
                        }
                    }
                }
                it=fp8_plan_cache.emplace(key,p).first;
            }
            const auto& p=it->second;
            if(!p.valid) continue;
            const float one=1.f, zero=0.f;
            return cublasLtMatmul(lt_handle,p.op_desc,&one,B,p.a_desc,A,p.b_desc,&zero,C,p.c_desc,C,p.c_desc,&p.algo,workspace,workspace_size,stream)==CUBLAS_STATUS_SUCCESS;
        }
        return false;
    }

    const CachedLtPlan* get_or_tune_plan(
        int M, int N, int K,
        int lda_rm, int ldb_rm, int ldc_rm,
        bool f32_out,
        const __nv_bfloat16* A,
        const __nv_bfloat16* B,
        void* C,
        float beta,
        bool allow_tune = true) const {

        GemmCacheKey key{M, N, K, lda_rm, ldb_rm, ldc_rm, f32_out};
        auto it = plan_cache.find(key);
        if (it != plan_cache.end()) {
            return it->second.valid ? &it->second : nullptr;
        }

        CachedLtPlan plan{};
        cudaDataType_t out_type = f32_out ? CUDA_R_32F : CUDA_R_16BF;
        cublasOperation_t opA = CUBLAS_OP_T;
        cublasOperation_t opB = CUBLAS_OP_N;

        if (cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, ldb_rm) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, lda_rm) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.c_desc, out_type, N, M, ldc_rm) != CUBLAS_STATUS_SUCCESS) {
            if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
            if (plan.a_desc) cublasLtMatrixLayoutDestroy(plan.a_desc);
            if (plan.b_desc) cublasLtMatrixLayoutDestroy(plan.b_desc);
            if (plan.c_desc) cublasLtMatrixLayoutDestroy(plan.c_desc);
            plan_cache.emplace(key, CachedLtPlan{});
            return nullptr;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));

        constexpr int kMaxAlgos = 64;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, kMaxAlgos, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatmulDescDestroy(plan.op_desc);
            cublasLtMatrixLayoutDestroy(plan.a_desc);
            cublasLtMatrixLayoutDestroy(plan.b_desc);
            cublasLtMatrixLayoutDestroy(plan.c_desc);
            plan_cache.emplace(key, CachedLtPlan{});
            return nullptr;
        }

        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap);

        plan.algo = results[0].algo;
        plan.valid = true;

        // Autotune hot A=8 decode/tree M shapes (including K=5 M=40) + explicit split-K variants
        const bool hot_m = enable_autotune && allow_tune && (M == 176 || M == 128 || M == 64 || M == 56 || M == 48 || M == 40 || M == 32 || M == 24 || M == 16 || M == 8);
        if (cap == cudaStreamCaptureStatusNone && beta == 0.0f && hot_m) {
            std::vector<cublasLtMatmulAlgo_t> candidates;
            candidates.reserve(returned + 12);
            for (int i = 0; i < returned; ++i) {
                if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= workspace_size) {
                    candidates.push_back(results[i].algo);
                }
            }
            // Add explicit split-K variants for top heuristics that support split-K
            const int split_vals[7] = {2, 3, 4, 6, 8, 12, 16};
            int n_base = std::min(returned, 12);
            for (int i = 0; i < n_base; ++i) {
                int split_sup = 0;
                size_t sz = 0;
                if (cublasLtMatmulAlgoCapGetAttribute(&results[i].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,
                                                      &split_sup, sizeof(split_sup), &sz) == CUBLAS_STATUS_SUCCESS &&
                    split_sup != 0) {
                    for (int sk : split_vals) {
                        cublasLtMatmulAlgo_t a_sk = results[i].algo;
                        if (cublasLtMatmulAlgoConfigSetAttribute(&a_sk, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                                 &sk, sizeof(sk)) == CUBLAS_STATUS_SUCCESS) {
                            int red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                            cublasLtMatmulAlgoConfigSetAttribute(&a_sk, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                                 &red, sizeof(red));
                            cublasLtMatmulHeuristicResult_t chk{};
                            if (cublasLtMatmulAlgoCheck(lt_handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                                        plan.c_desc, plan.c_desc, &a_sk, &chk) == CUBLAS_STATUS_SUCCESS &&
                                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= workspace_size) {
                                candidates.push_back(a_sk);
                            }
                        }
                    }
                }
            }

            float best_ms = 1e30f;
            const float one = 1.0f, zero = 0.0f;
            for (const auto& cand : candidates) {
                // 1 warmup + 8 timed calls
                cublasStatus_t st = cublasLtMatmul(
                    lt_handle, plan.op_desc, &one, B, plan.a_desc, A, plan.b_desc,
                    &zero, C, plan.c_desc, C, plan.c_desc, &cand, workspace, workspace_size, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                for (int r = 0; r < 8; ++r) {
                    st = cublasLtMatmul(
                        lt_handle, plan.op_desc, &one, B, plan.a_desc, A, plan.b_desc,
                        &zero, C, plan.c_desc, C, plan.c_desc, &cand, workspace, workspace_size, stream);
                    if (st != CUBLAS_STATUS_SUCCESS) break;
                }
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 1e30f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (ms < best_ms) {
                    best_ms = ms;
                    plan.algo = cand;
                }
            }
        }

        auto [ins_it, _] = plan_cache.emplace(key, plan);
        return &ins_it->second;
    }

    // Row-major C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C[M, N]
    void gemm_bf16_nt(int M, int N, int K,
                      const __nv_bfloat16* A, int lda_rm,
                      const __nv_bfloat16* B, int ldb_rm,
                      __nv_bfloat16* C, int ldc_rm,
                      float alpha = 1.0f, float beta = 0.0f, bool allow_tune = true) const {
        const CachedLtPlan* plan = get_or_tune_plan(M, N, K, lda_rm, ldb_rm, ldc_rm, false, A, B, C, beta, allow_tune);
        if (plan) {
            CUBLAS_CHECK(cublasLtMatmul(
                lt_handle, plan->op_desc, &alpha,
                B, plan->a_desc, A, plan->b_desc,
                &beta, C, plan->c_desc, C, plan->c_desc,
                &plan->algo, workspace, workspace_size, stream));
            return;
        }
        CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            B, CUDA_R_16BF, ldb_rm,
            A, CUDA_R_16BF, lda_rm,
            &beta, C, CUDA_R_16BF, ldc_rm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major C[M, N] (FP32) = alpha * A[M, K] (BF16) * B[N, K]^T (BF16) + beta * C[M, N] (FP32)
    void gemm_bf16_nt_f32out(int M, int N, int K,
                             const __nv_bfloat16* A, int lda_rm,
                             const __nv_bfloat16* B, int ldb_rm,
                             float* C, int ldc_rm,
                             float alpha = 1.0f, float beta = 0.0f) const {
        const CachedLtPlan* plan = get_or_tune_plan(M, N, K, lda_rm, ldb_rm, ldc_rm, true, A, B, C, beta);
        if (plan) {
            CUBLAS_CHECK(cublasLtMatmul(
                lt_handle, plan->op_desc, &alpha,
                B, plan->a_desc, A, plan->b_desc,
                &beta, C, plan->c_desc, C, plan->c_desc,
                &plan->algo, workspace, workspace_size, stream));
            return;
        }
        CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            B, CUDA_R_16BF, ldb_rm,
            A, CUDA_R_16BF, lda_rm,
            &beta, C, CUDA_R_32F, ldc_rm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};

} // namespace i2m

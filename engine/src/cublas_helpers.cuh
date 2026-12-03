#pragma once

#include "cuda_utils.cuh"

#include <chrono>
#include <cstdio>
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

struct CublasCtx {
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_size = 32 * 1024 * 1024; // 32 MB

    void init(int dev, cudaStream_t stream) {
        CUDA_CHECK(cudaSetDevice(dev));
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        CUBLAS_CHECK(cublasLtCreate(&lt_handle));
        CUDA_CHECK(cudaMalloc(&workspace, workspace_size));
    }

    void destroy(int dev) {
        CUDA_CHECK(cudaSetDevice(dev));
        if (workspace) cudaFree(workspace);
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (handle) cublasDestroy(handle);
        workspace = nullptr;
        lt_handle = nullptr;
        handle = nullptr;
    }

    // Row-major C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C[M, N]
    // All matrices BF16, FP32 accumulation.
    // In column-major view: C^T[N, M] = B^T_cm^T[N, K] * A^T_cm[K, M]
    // Since B is stored row-major [N, K], its col-major interpretation is [K, N] (lda = K), so OP_T gives [N, K].
    // Since A is stored row-major [M, K], its col-major interpretation is [K, M] (ldb = K), so OP_N gives [K, M].
    // Result C^T is col-major [N, M] (ldc = N) == row-major C[M, N].
    void gemm_bf16_nt(int M, int N, int K,
                      const __nv_bfloat16* A, int lda_rm,
                      const __nv_bfloat16* B, int ldb_rm,
                      __nv_bfloat16* C, int ldc_rm,
                      float alpha = 1.0f, float beta = 0.0f) const {
        CUBLAS_CHECK(cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, ldb_rm,
            A, CUDA_R_16BF, lda_rm,
            &beta,
            C, CUDA_R_16BF, ldc_rm,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major C[M, N] (FP32) = alpha * A[M, K] (BF16) * B[N, K]^T (BF16) + beta * C[M, N] (FP32)
    void gemm_bf16_nt_f32out(int M, int N, int K,
                             const __nv_bfloat16* A, int lda_rm,
                             const __nv_bfloat16* B, int ldb_rm,
                             float* C, int ldc_rm,
                             float alpha = 1.0f, float beta = 0.0f) const {
        CUBLAS_CHECK(cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, ldb_rm,
            A, CUDA_R_16BF, lda_rm,
            &beta,
            C, CUDA_R_32F, ldc_rm,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};

} // namespace i2m

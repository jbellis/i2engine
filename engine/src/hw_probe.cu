#include "comm.cuh"
#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"

#include <cstdio>
#include <thread>
#include <vector>

__global__ void bw_copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::printf("CUDA device count: %d\n", count);

    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        int mem_clk_khz = 0;
        cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, d);
        double theo_gbs = 2.0 * (static_cast<double>(mem_clk_khz) * 1e3) * (p.memoryBusWidth / 8.0) / 1e9;

        // Measure actual streaming copy bandwidth (256 MB read + 256 MB write = 512 MB)
        CUDA_CHECK(cudaSetDevice(d));
        size_t bytes = 256ull * 1024 * 1024;
        size_t n_vec = bytes / sizeof(float4);
        float4 *a = nullptr, *b = nullptr;
        CUDA_CHECK(cudaMalloc(&a, bytes));
        CUDA_CHECK(cudaMalloc(&b, bytes));
        CUDA_CHECK(cudaMemset(a, 1, bytes));
        int blocks = p.multiProcessorCount * 8;
        bw_copy_kernel<<<blocks, 256>>>(a, b, n_vec);
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        for (int it = 0; it < 20; ++it) bw_copy_kernel<<<blocks, 256>>>(a, b, n_vec);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        double meas_gbs = (20.0 * 2.0 * static_cast<double>(bytes)) / (ms * 1e6);

        std::printf("GPU %d: %-34s | SM %d.%d | %3d SMs | L2 %4.1f MB | VRAM %5.1f GB | Bus %3d-bit | Theo %6.0f GB/s | Meas %6.1f GB/s\n",
                    d, p.name, p.major, p.minor, p.multiProcessorCount,
                    p.l2CacheSize / (1024.0 * 1024.0),
                    p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                    p.memoryBusWidth, theo_gbs, meas_gbs);

        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(a);
        cudaFree(b);
    }

    std::printf("\nPeer-to-Peer Access Matrix:\n    ");
    for (int j = 0; j < count; ++j) std::printf("  G%d", j);
    std::printf("\n");
    for (int i = 0; i < count; ++i) {
        std::printf("G%d: ", i);
        for (int j = 0; j < count; ++j) {
            if (i == j) { std::printf("   -"); continue; }
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, i, j));
            std::printf("   %d", can);
        }
        std::printf("\n");
    }

    // Benchmark DualGpuComm AllReduce latency between first two devices (when >= 2 visible)
    if (count >= 2) {
        int d0 = (count == 4) ? 1 : 0;
        int d1 = (count == 4) ? 3 : 1;
        i2m::DualGpuComm comm;
        comm.init(d0, d1, 1024 * 1024);
        std::printf("\nDualGpuComm(%d, %d): p2p_enabled=%d\n", d0, d1, comm.p2p_enabled ? 1 : 0);

        cudaStream_t s0, s1;
        __nv_bfloat16 *x0, *x1;
        CUDA_CHECK(cudaSetDevice(d0));
        CUDA_CHECK(cudaStreamCreate(&s0));
        CUDA_CHECK(cudaMalloc(&x0, 1024 * 1024));
        CUDA_CHECK(cudaSetDevice(d1));
        CUDA_CHECK(cudaStreamCreate(&s1));
        CUDA_CHECK(cudaMalloc(&x1, 1024 * 1024));

        for (int elems : {8 * 2304, 64 * 2304}) {
            // Warmup
            for (int w = 0; w < 20; ++w) {
                std::thread t1([&]() { cudaSetDevice(d1); i2m::launch_allreduce_bf16_2gpu(comm, 1, x1, x1, elems, s1); });
                cudaSetDevice(d0); i2m::launch_allreduce_bf16_2gpu(comm, 0, x0, x0, elems, s0);
                t1.join();
            }
            CUDA_CHECK(cudaSetDevice(d0)); CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(d1)); CUDA_CHECK(cudaStreamSynchronize(s1));

            const int N = 200;
            double t0 = i2m::now_ms();
            for (int it = 0; it < N; ++it) {
                std::thread t1([&]() { cudaSetDevice(d1); i2m::launch_allreduce_bf16_2gpu(comm, 1, x1, x1, elems, s1); });
                cudaSetDevice(d0); i2m::launch_allreduce_bf16_2gpu(comm, 0, x0, x0, elems, s0);
                t1.join();
            }
            CUDA_CHECK(cudaSetDevice(d0)); CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(d1)); CUDA_CHECK(cudaStreamSynchronize(s1));
            double us = (i2m::now_ms() - t0) * 1000.0 / N;
            std::printf("  AllReduce BF16 elems=%6d (%5.1f KB): %.2f us/call (96 calls = %.2f ms)\n",
                        elems, elems * 2.0 / 1024.0, us, us * 96.0 / 1000.0);
        }

        CUDA_CHECK(cudaSetDevice(d0)); cudaFree(x0); cudaStreamDestroy(s0);
        CUDA_CHECK(cudaSetDevice(d1)); cudaFree(x1); cudaStreamDestroy(s1);
        comm.destroy();
    }
    return 0;
}

// Startup only: call after device selection and before loading Qwen4 weights.
#pragma once

#include <cstddef>

struct Qwen4Transfer {
    int device = -1;
    std::size_t free_mib = 0;
    double gbps = 0.;
};

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>

// Pinned host-to-device payload in decimal GB/s. Zero means no usable estimate.
inline double qwen4_probe_gbps() {
    // Leave any pre-existing CUDA error for the caller.
    if (cudaPeekAtLastError() != cudaSuccess) return 0.0;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0.0;
    }
    static const int device = current;
    if (current != device) return 0.0;

    static const double gbps = [] {
        constexpr std::size_t bytes = 4u << 20;
        constexpr int copies = 4;
        void* host = nullptr;
        void* gpu = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr, stop = nullptr;

        const auto measure = [&]() -> double {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess ||
                cudaMallocHost(&host, bytes) != cudaSuccess || cudaMalloc(&gpu, bytes) != cudaSuccess)
                return 0.0;

            std::memset(host, 0x5a, bytes);
            const auto copy = [&] {
                return cudaMemcpyAsync(gpu, host, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
            };
            // Both warm-up copies precede the first start event on the same stream.
            if (!copy() || !copy()) return 0.0;
            std::array<float, 5> times{};
            for (float& ms : times) {
                if (cudaEventRecord(start, stream) != cudaSuccess) return 0.0;
                for (int i = 0; i < copies; ++i)
                    if (!copy()) return 0.0;
                if (cudaEventRecord(stop, stream) != cudaSuccess ||
                    cudaEventSynchronize(stop) != cudaSuccess ||
                    cudaEventElapsedTime(&ms, start, stop) != cudaSuccess ||
                    !std::isfinite(ms) || ms <= 0.0)
                    return 0.0;
            }
            std::sort(times.begin(), times.end());
            return bytes * copies / (times[times.size() / 2] * 1.0e6);
        };

        double result = measure();
        // A failed enqueue can leave earlier copies in flight. Drain before freeing either buffer.
        if (stream && cudaStreamSynchronize(stream) != cudaSuccess) result = 0.0;
        if (gpu && cudaFree(gpu) != cudaSuccess) result = 0.0;
        if (host && cudaFreeHost(host) != cudaSuccess) result = 0.0;
        if (stop && cudaEventDestroy(stop) != cudaSuccess) result = 0.0;
        if (start && cudaEventDestroy(start) != cudaSuccess) result = 0.0;
        if (stream && cudaStreamDestroy(stream) != cudaSuccess) result = 0.0;
        if (result == 0.0) (void) cudaGetLastError();
        return result;
    }();
    return gbps;
}
inline Qwen4Transfer qwen4_transfer() {
    int dev = -1;
    std::size_t avail = 0, total = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess ||
        !p.canMapHostMemory || !p.unifiedAddressing || p.warpSize != 32 || p.maxThreadsPerBlock < 256 ||
        cudaMemGetInfo(&avail, &total) != cudaSuccess) return {};
    return {dev, avail >> 20, qwen4_probe_gbps()};
}
#else
// These backends have no mapped-host direct-cache kernels.
inline Qwen4Transfer qwen4_transfer() { return {}; }
#endif

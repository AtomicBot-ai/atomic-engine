#pragma once

// Private to Muse on CUDA. Configure on the model's device, before
// any graph capture. Resource limits select the normal path. CUDA errors
// (including errors from earlier asynchronous work) must reach the caller.
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly::muse {
inline void prefill_check(cudaError_t err, const char* op) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(err));
}

template<class Kernel>
bool prefill_ready(Kernel kernel, int threads, int bytes, size_t limit, int min_ptx = 120) {
    cudaFuncAttributes a{};
    // Never clear an earlier launch failure as a missing optional kernel.
    prefill_check(cudaPeekAtLastError(), "Muse before prefill probe");
    const auto status = cudaFuncGetAttributes(&a, kernel);
    if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
        const auto last = cudaGetLastError();
        if (last != status) prefill_check(last, "Muse prefill device");
        return false;
    }
    prefill_check(status, "Muse prefill kernel attributes");
    if (a.ptxVersion < min_ptx || a.binaryVersion < min_ptx ||
        a.maxThreadsPerBlock < threads || a.sharedSizeBytes + bytes > limit)
        return false;
    prefill_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
                  "Muse prefill shared memory");
    return true;
}

bool prepare_swa(size_t limit);
bool prepare_xxs(size_t limit);
void prefill_swa(const float* q, const uint16_t* k, const uint16_t* v, float* out,
                 int64_t pos, float scale, void* stream);
void prefill_xxs(const void* w, const void* x, int width, float* y, void* stream);
} // namespace strata::poly::muse

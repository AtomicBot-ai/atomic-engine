#pragma once
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP) && defined(STRATA_HIP_VMM_CACHE_COPY)
#include "hip_cache_rows.hpp"
#endif

namespace strata::poly {
// Only synchronous session transfers. The native runtime handles other kinds.
inline cudaError_t cache_copy_2d(void* dst, size_t dp, const void* src, size_t sp, size_t width, size_t rows,
                                 cudaMemcpyKind kind) {
#if defined(STRATA_USE_HIP) && defined(STRATA_HIP_VMM_CACHE_COPY)
    if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyHostToDevice) {
        return hip_cache_rows(dst, dp, src, sp, width, rows, kind == cudaMemcpyDeviceToHost,
                              [kind](void* d, const void* s, size_t n) { return cudaMemcpy(d, s, n, kind); });
    }
#endif
    return cudaMemcpy2D(dst, dp, src, sp, width, rows, kind);
}
}  // namespace strata::poly

// PolyStrata 25c777690869 and 461eeedf3863 (VecSzn).
#pragma once
#include "qwen4_kv_nvfp4.hpp"
#include <cuda_runtime.h>

namespace strata::poly {
__global__ void q4_kv_store_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                         uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                         int n_kv, int head_dim, int64_t pos, const long long* __restrict__ at,
                                         int row_off, int ring) {
    const size_t t = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(t * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        const long long base_row = at ? *at : (long long) pos;
        long long dst_row = base_row + (long long) row_off + (long long) t;
        if (ring > 0) dst_row %= ring;
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = (is_v ? v_nvfp4 : k_nvfp4) + ((size_t) dst_row * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

}  // namespace strata::poly

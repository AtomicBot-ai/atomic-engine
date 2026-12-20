#pragma once

#include "hip_iq4_nl_kv.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdexcept>

namespace strata::poly {
namespace {

// ggml IQ4_NL. Follow the GPU set-rows quantizer's signed peak, nearest
// code (ties go up), then its x^2-weighted least-squares fit for the scale.
__device__ __constant__ int8_t kv_iq4_levels[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ int kv_iq4_index(float x) {
    int lo = 0, hi = 15;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mid = (lo + hi) / 2;
        if (x < kv_iq4_levels[mid]) hi = mid;
        else lo = mid;
    }
    return x - kv_iq4_levels[lo] < kv_iq4_levels[hi] - x ? lo : hi;
}

template<bool encode>
__global__ void iq4_nl_rows(const float* src, block_q4_0* packed, int8_t* codes, uint16_t* scales,
                            int blocks, int total, int64_t pos, const long long* at) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t dst = size_t(at ? *at : pos) * blocks + i;
    block_q4_0& b = packed[dst];
    float inv = 0.f, peak = 0.f;
    if constexpr (encode) {
        src += size_t(i) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j)
            if (fabsf(src[j]) > fabsf(peak)) peak = src[j];
        const float d = peak / -127.f;
        inv = d != 0.f ? 1.f / d : 0.f;
    }
    float numerator = 0.f, denominator = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int a, c;
        if constexpr (encode) {
            a = kv_iq4_index(src[j] * inv);
            c = kv_iq4_index(src[j + 16] * inv);
            b.qs[j] = uint8_t(a | (c << 4));
        } else {
            a = b.qs[j] & 15;
            c = b.qs[j] >> 4;
        }
        const int8_t u = kv_iq4_levels[a], v = kv_iq4_levels[c];
        codes[dst * 32 + j] = u;
        codes[dst * 32 + j + 16] = v;
        if constexpr (encode) {
            const float x = src[j], y = src[j + 16];
            const float wx = x * x, wy = y * y;
            numerator += wx * u * x + wy * v * y;
            denominator += wx * u * u + wy * v * v;
        }
    }
    if constexpr (encode) {
        const float d = denominator > 0.f ? numerator / denominator : peak / -127.f;
        b.d = __half_as_ushort(__float2half(d));
    }
    scales[dst] = b.d;
}
}  // namespace

void hip_iq4_nl_kv(const float* src, block_q4_0* packed, int8_t* codes, uint16_t* scales,
                   int width, int rows, int64_t pos, const long long* at, void* stream) {
    if (width <= 0 || width % 32) throw std::invalid_argument("iq4_nl KV requires whole 32-value blocks");
    if (rows <= 0) return;
    const int blocks = width / 32, total = blocks * rows;
    const int grid = (total + 63) / 64;
    const auto s = reinterpret_cast<hipStream_t>(stream);
    if (src)
        iq4_nl_rows<true><<<grid, 64, 0, s>>>(src, packed, codes, scales, blocks, total, pos, at);
    else
        iq4_nl_rows<false><<<grid, 64, 0, s>>>(nullptr, packed, codes, scales, blocks, total, pos, at);
}

}  // namespace strata::poly

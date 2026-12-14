// PolyStrata 71ceb110f973 and 289781b27edb. Eight consecutive HD256
// elements per lane. Keep loads ordinary for programmatic dependencies.
#pragma once

#include "qwen4_kv_nvfp4.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::poly::nv4 {

constexpr int stride = kv_nvfp4_bytes_per_head(256);

__device__ __forceinline__ uint32_t pair(uint32_t byte, half2 scale) {
    // The high bytes of the eight FP16 magnitudes form a byte-permute LUT.
    const uint32_t sel = ((byte & 7u) << 4) | (((byte >> 4) & 7u) << 12);
    const uint32_t bits = __byte_perm(0x3E3C3800u, 0x46444240u, sel) |
                          ((byte & 8u) << 12) | ((byte & 128u) << 24);
    const half2 h = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    const half2 product = __hmul2(h, scale);
    return uint32_t(__half_as_ushort(product.x)) | (uint32_t(__half_as_ushort(product.y)) << 16);
}

__device__ __forceinline__ uint4 expand(uint32_t codes, uint8_t scale) {
    const half2 s = __float2half2_rn(kv_nvfp4_ue4m3_to_f32(scale));
    return make_uint4(pair(codes, s), pair(codes >> 8, s), pair(codes >> 16, s), pair(codes >> 24, s));
}

__device__ __forceinline__ uint4 load(const void* plane, size_t head, int lane) {
    const auto* p = static_cast<const uint8_t*>(plane) + head * stride;
    return expand(reinterpret_cast<const uint32_t*>(p)[lane], p[128 + lane / 2]);
}

}  // namespace strata::poly::nv4

#pragma once

#include "qwen4_kv_nvfp4.hpp"
#include <cuda_fp16.h>

namespace strata::poly {

// Compare readers against the host codec, never against pre-quantization floats.
inline void nvfp4_fixture(uint8_t* packed, uint16_t* ref, int heads, int seed) {
    for (int h = 0; h < heads; ++h) {
        float x[256];
        auto* p = packed + h * kv_nvfp4_bytes_per_head(256);
        for (int d = 0; d < 256; ++d)
            x[d] = float((seed + 97 * h + 19 * d + d * h) % 251 - 125) * ((h + d / 16) % 9 + 1) / 512.f;
        kv_nvfp4_quantize_head_host(x, 256, p);
        // Include subnormal, zero and reserved scale bytes at different offsets.
        p[128 + h % 16] = uint8_t(h % 10 < 8 ? h % 10 : h % 10 == 8 ? 127 : 255);
        kv_nvfp4_dequantize_head_host(p, 256, x);
        for (int d = 0; d < 256; ++d) {
            const __half value = __float2half(x[d]);
            std::memcpy(ref + 256 * h + d, &value, sizeof(value));
        }
    }
}

}  // namespace strata::poly

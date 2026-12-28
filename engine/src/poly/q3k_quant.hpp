// Load-time Q3_K packing. Adapted from make_q3_quants and quantize_row_q3_K_ref
// in third_party/strata-ggml/ggml/src/ggml-quants.c (ggml authors, MIT).
// Keep the runtime independent of ggml, as for the Q4_K packer.
#pragma once

#include "q4k_quant.hpp"

namespace strata::poly {
namespace detail {

struct BlockQ3K {
    uint8_t high[32], low[64], scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3K) == 110);

// Fit a signed scale for a group of sixteen. A negative scale puts
// the extra level (-4 rather than +3) on the side of the largest value.
inline float q3k_fit(const float* x, int8_t* levels) {
    float peak = 0;
    for (int j = 0; j < 16; ++j)
        if (std::fabs(x[j]) > std::fabs(peak)) peak = x[j];
    if (std::fabs(peak) < 1e-15f) {
        std::memset(levels, 0, 16);
        return 0;
    }
    const float inv = -4.f / peak;
    float cross = 0, norm = 0;
    for (int j = 0; j < 16; ++j) {
        const int q = std::clamp(q4k_nearest_int(x[j] * inv), -4, 3);
        levels[j] = int8_t(q);
        const float w = x[j] * x[j];
        cross += w * x[j] * q;
        norm += w * q * q;
    }
    for (int pass = 0; pass < 5; ++pass) {
        bool changed = false;
        for (int j = 0; j < 16; ++j) {
            const float w = x[j] * x[j];
            const int old = levels[j];
            const float a = cross - w * x[j] * old;
            if (a <= 0) continue;
            const float b = norm - w * old * old;
            const int q = std::clamp(q4k_nearest_int(x[j] * b / a), -4, 3);
            if (old == q) continue;
            const float ca = a + w * x[j] * q;
            const float cb = b + w * q * q;
            if (cb > 0 && ca * ca * norm > cross * cross * cb) {
                levels[j] = int8_t(q);
                cross = ca;
                norm = cb;
                changed = true;
            }
        }
        if (!changed) break;
    }
    for (int j = 0; j < 16; ++j) levels[j] += 4;
    return norm > 0 ? cross / norm : 0;
}

}  // namespace detail

inline void quantize_q3_K_ref(const float* x, void* dest, int64_t n) {
    assert(n % 256 == 0);
    auto* out = static_cast<uint8_t*>(dest);
    for (; n > 0; n -= 256, x += 256, out += sizeof(detail::BlockQ3K)) {
        detail::BlockQ3K block{};
        float peak = 0, scales[16];
        int8_t levels[256];
        for (int j = 0; j < 16; ++j) {
            scales[j] = detail::q3k_fit(x + 16 * j, levels + 16 * j);
            if (std::fabs(scales[j]) > std::fabs(peak)) peak = scales[j];
        }
        if (peak != 0) {
            const float inv = -32.f / peak;
            block.d = strata::quant::fp32_to_fp16(1.f / inv);
            const float base = strata::quant::fp16_to_fp32(block.d);
            for (int j = 0; j < 16; ++j) {
                const int scale = std::clamp(detail::q4k_nearest_int(scales[j] * inv), -32, 31);
                const unsigned code = unsigned(scale + 32);
                block.scales[j % 8] |= uint8_t((code & 15u) << (4 * (j / 8)));
                block.scales[8 + j % 4] |= uint8_t((code >> 4) << (2 * (j / 4)));
                const float d = base * scale;
                if (d == 0) continue;
                for (int k = 16 * j; k < 16 * (j + 1); ++k)
                    levels[k] = int8_t(std::clamp(detail::q4k_nearest_int(x[k] / d), -4, 3) + 4);
            }
        }
        for (int k = 0; k < 256; ++k) {
            const int bit = k / 32;
            const int lane = k % 32;
            block.high[lane] |= uint8_t((levels[k] >> 2) << bit);
            block.low[(bit / 4) * 32 + lane] |= uint8_t((levels[k] & 3) << (2 * (bit % 4)));
        }
        std::memcpy(out, &block, sizeof(block));
    }
}

}  // namespace strata::poly

// Adapted from PolyStrata e301357b898b (#554, VecSzn). The callback performs
// one synchronous transfer and returns a runtime status, with zero for success.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::poly {
template<class Copy>
auto hip_cache_rows(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows,
                    bool to_host, Copy copy, size_t budget = size_t(8) << 20) -> decltype(copy(dst, src, width)) {
    if (!rows || !width) return {};
    if (dpitch == width && spitch == width) return copy(dst, src, rows * width);
    auto* d = static_cast<uint8_t*>(dst);
    auto* s = static_cast<const uint8_t*>(src);
    if (!to_host && dpitch != width) {
        // Never overwrite the intervening layers of an interleaved device cache.
        // One-dimensional transfers also cover a row split across two mappings.
        for (size_t i = 0; i < rows; ++i) {
            if (auto err = copy(d + i * dpitch, s + i * spitch, width)) return err;
        }
        return {};
    }

    // Read only through the last valid byte, even for a short final chunk.
    const size_t pitch = to_host ? spitch : width;
    const size_t chunk = std::min(rows, std::max<size_t>(1, budget / pitch));
    std::vector<uint8_t> stage((chunk - 1) * pitch + width);
    for (size_t start = 0; start < rows;) {
        const size_t n = std::min(chunk, rows - start);
        if (to_host) {
            if (auto err = copy(stage.data(), s + start * spitch, (n - 1) * spitch + width)) return err;
            for (size_t i = 0; i < n; ++i)
                std::memcpy(d + (start + i) * dpitch, stage.data() + i * spitch, width);
        } else {
            for (size_t i = 0; i < n; ++i)
                std::memcpy(stage.data() + i * width, s + (start + i) * spitch, width);
            if (auto err = copy(d + start * dpitch, stage.data(), n * width)) return err;
        }
        start += n;
    }
    return {};
}
}  // namespace strata::poly

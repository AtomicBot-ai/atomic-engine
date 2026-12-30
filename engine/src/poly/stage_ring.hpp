#pragma once

#include <cstddef>

namespace strata::poly {

// One half stores all gate/up weights, then the down weights. These two
// maxima can come from different layers in a mixed GGUF. The allocation
// includes one alignment unit and one read-ahead guard after the ring.
struct StageRing {
    std::size_t gate_up = 0, down = 0;

    void include(std::size_t gu, std::size_t d) {
        if (gu > gate_up) gate_up = gu;
        if (d > down) down = d;
    }

    static constexpr std::size_t aligned(std::size_t n) { return (n + 255) & ~std::size_t(255); }

    std::size_t stride(std::size_t count, std::size_t tail) const {
        return aligned(aligned(count * gate_up) + count * down + tail);
    }

    std::size_t capacity(std::size_t bytes, std::size_t tail) const {
        if (!gate_up || !down) return 0;
        std::size_t n = bytes / (gate_up + down) / 2;
        while (n && stride(n, tail) > (bytes + 256 + tail) / 2) --n;
        return n;
    }
};

}  // namespace strata::poly

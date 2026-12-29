#pragma once

#include <cmath>
#include <cstdint>

namespace strata::poly::metal_detail {

// muse_tree_attend fixes 8 rows, 32 query heads, 2 FP16 KV heads and dim 128.
// The oldest key and all seven DFS successors must fit within one revolution.
constexpr bool muse_ring_shape(bool fast, bool direct, bool vec4, bool stable, int splits,
                               int window, int ring, int64_t pos) {
    return fast && direct && vec4 && stable && splits > 1 && window == 2048 &&
           ring >= window + 7 && pos >= window && pos <= 65536 && pos + 8 > ring;
}

struct MuseRingTrial {
    bool matched = false;
    double tree[4]{}, ring[4]{};

    bool use_ring() const {
        if (!matched) return false;
        int wins = 0;
        for (int i = 0; i < 4; ++i) {
            if (!std::isfinite(tree[i]) || !std::isfinite(ring[i]) || tree[i] <= 0 || ring[i] <= 0)
                return false;
            if (ring[i] <= 0.95 * tree[i]) ++wins;
        }
        return wins >= 3;
    }
};

const MuseRingTrial& muse_ring_trial();

} // namespace strata::poly::metal_detail

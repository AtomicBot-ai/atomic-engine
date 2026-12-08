#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::poly {

// Best-first expansion as in Strata's UBTree. Each selector row is conditioned
// on its own parent token. Indices are topological, never logical positions.
struct DFlashTree {
    int n = 1;
    int32_t token[8]{};
    int parent[8]{-1}, depth[8]{};
    float reach[8]{1};
    unsigned shape() const {
        unsigned bits = 1u << 24;
        for (int i = 1; i < n; ++i) bits |= unsigned(parent[i]) << (3 * i);
        return bits;
    }
    int child(int node, int32_t id) const {
        for (int i = node + 1; i < n; ++i)
            if (parent[i] == node && token[i] == id) return i;
        return -1;
    }
    int path(int leaf, int* out) const {
        const int rows = depth[leaf] + 1;
        for (int i = rows; i-- > 0; leaf = parent[leaf]) out[i] = leaf;
        return rows;
    }
    // Trace pairs are (adjusted score, token ID). Edges contain the anchor
    // distribution followed by 16 distributions per subsequent depth.
    bool build(int32_t anchor, int rows, int limit, const float* pairs, const float* edges) {
        *this = {};
        token[0] = anchor;
        if (rows < 2 || rows > 7 || limit < 3 || limit > 8) return false;
        int rank[8]{}, children[8]{}, leaves = 1;
        float pending[8][16]{};
        while (n < limit) {
            const int last = n - 1, d = depth[last];
            if (d < rows) {
                const float* score = edges + 16 * (d ? 1 + (d - 1) * 16 + rank[last] : 0);
                const float peak = *std::max_element(score, score + 16);
                float sum = 0;
                for (int k = 0; k < 16; ++k)
                    sum += (pending[last][k] = std::exp(score[k] - peak));
                if (!(sum > 0)) return false;
                for (float& p : pending[last]) p *= reach[last] / sum;
            }
            // Require stronger evidence for opening another path than
            // extending one. The budget prices the surviving prefixes.
            int from = -1, kbest = 0;
            float best = .10f;
            for (int i = 0; i < n; ++i) {
                const float floor = children[i] ? .18f : .10f;
                for (int k = 0; k < 16; ++k)
                    if (pending[i][k] >= floor && pending[i][k] > best) {
                        best = pending[i][k];
                        from = i;
                        kbest = k;
                    }
            }
            if (from < 0) break;
            const float id = pairs[32 * depth[from] + 2 * kbest + 1];
            if (!(id >= 0 && id < 248320)) return false;
            if (children[from]++) ++leaves;
            pending[from][kbest] = 0;
            parent[n] = from;
            depth[n] = depth[from] + 1;
            reach[n] = best;
            rank[n] = kbest;
            token[n++] = int32_t(id);
        }
        return leaves > 1;
    }
};
} // namespace strata::poly

#pragma once
#include "poly_tree.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::poly::muse {
// Match the suffix against earlier positions in this request only. Keep
// at most 16 recent continuations tied for the longest match, including
// short periods that overlap the suffix (e.g. alternating delimiters).
inline int repeat_tree(const std::vector<int32_t>& history, int room,
                       PolyTreeSpec& tree, int32_t* tokens) {
    const int end = int(history.size());
    if (end < 2 || room < 2) return 1;
    int starts[16], count = 0, best = 0;
    for (int i = end - 2; i >= 0; --i) {
        if (history[i] != history.back()) continue;
        int k = 1;
        while (k < 16 && i >= k && history[i-k] == history[end-1-k]) ++k;
        if (k > best) { best = k; count = 0; }
        if (k == best && count < 16) starts[count++] = i+1;
    }
    if (!count) return 1;
    const int rows = best >= 3 && room >= 4 ? 4 : 2;
    struct Node { int parent, token, votes, depth; };
    Node nodes[1 + 16*3]{};
    int size = 1;
    for (int m = 0; m < count; ++m) {
        int parent = 0;
        for (int d = 0; d < rows-1; ++d) {
            const int token = history[starts[m] + d % (end-starts[m])];
            int child = 1;
            while (child < size && (nodes[child].parent != parent || nodes[child].token != token)) ++child;
            if (child == size) nodes[size++] = {parent, token, 0, d};
            ++nodes[child].votes;
            parent = child;
        }
    }
    // Vote for shared prefixes. A deeper node has to overcome the cost
    // of getting every previous token right. Ties prefer recent suffixes.
    constexpr int discount[] = {625,400,256};
    int slot[1 + 16*3] = {};
    int8_t parents[4] = {-1};
    int32_t ids[4] = {};
    for (int i = 1; i < rows; ++i) {
        int winner = 0, score = 0;
        for (int j = 1; j < size; ++j) {
            const auto& node = nodes[j];
            const int value = node.votes * discount[node.depth];
            if (!slot[j] && value > score) { winner = j; score = value; }
        }
        if (i == 1 && best == 1 && 2*nodes[winner].votes < count) return 1;
        // A parent has at least as many votes and a strictly larger discount.
        slot[winner] = i;
        parents[i] = int8_t(slot[nodes[winner].parent]);
        ids[i] = nodes[winner].token;
    }
    tokens[0] = history.back();
    rebuild_poly_tree_dfs(rows, parents, ids, nullptr, tree, tokens+1);
    return rows;
}
} // namespace strata::poly::muse

#include "dflash_tree.hpp"
#include <algorithm>

int main() {
    using strata::poly::DFlashTree;
    float pairs[3 * 32]{}, edges[33 * 16];
    for (int i = 0; i < 48; ++i) pairs[2 * i + 1] = float(100 + i);
    std::fill_n(edges, 33 * 16, -80.f);
    edges[0] = .2f;
    edges[1] = 0.f;
    edges[16 + 3] = 0.f;
    edges[32 + 4] = 0.f;
    for (int i = 17; i < 33; ++i) edges[16 * i] = 0.f;
    DFlashTree t;
    if (!t.build(42, 3, 7, pairs, edges) || t.n != 7) return 1;
    const int a = t.child(0, 100), b = t.child(0, 101);
    if (a < 0 || b < 0 || t.child(a, 120) >= 0 || t.child(b, 119) >= 0) return 2;
    const int c = t.child(a, 119), e = t.child(b, 120);
    if (c < 0 || e < 0 || t.child(c, 132) < 0 || t.child(e, 132) < 0) return 3;
    int path[8];
    if (t.path(t.child(e, 132), path) != 4 || path[0] || path[1] != b || path[2] != e) return 4;
    for (int i = 1; i < t.n; ++i)
        if (int((t.shape() >> (3 * i)) & 7) != t.parent[i]) return 5;
    edges[2] = 0.f;
    if (!t.build(42, 3, 8, pairs, edges) || t.child(0, 102) < 0) return 8;
    edges[2] = edges[1] = -80.f;
    if (t.build(42, 3, 7, pairs, edges)) return 6;
    if (t.build(42, 1, 2, pairs, edges)) return 7;
    return 0;
}

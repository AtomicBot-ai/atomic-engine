#pragma once
#include "poly_tree.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace strata::poly::muse {

// The candidate generator is shared by trace training and live decoding.
// Each match can add at most three nodes. Index zero is the anchor.
struct RepeatCandidates {
    struct Node {
        int parent, token, depth, start, length;
        int votes, strong, prompt;
    };
    Node nodes[49]{};
    int size = 1, count = 0, best = 0;
    float features[49][32];

    RepeatCandidates(const std::vector<int32_t>& h, int prompt_end) {
        const int end = int(h.size());
        if (end < 2) return;
        struct Match { int start, length; };
        Match match[16];
        // Sort by suffix length, then by recency. Only committed tokens
        // may extend the suffix. A short overlapping period may repeat.
        for (int i = end-2; i >= 0; --i) {
            if (h[i] != h.back()) continue;
            int k = 1;
            while (k < 16 && k <= i && h[i-k] == h[end-1-k]) ++k;
            int m = count;
            while (m && match[m-1].length < k) {
                if (m < 16) match[m] = match[m-1];
                --m;
            }
            if (m < 16) match[m] = {i+1,k};
            count = std::min(16,count+1);
        }
        if (!count) return;
        best = match[0].length;
        nodes[0].token = h.back();
        nodes[0].votes = count;
        for (int i = 0; i < count; ++i) {
            const auto [start,k] = match[i];
            int parent = 0;
            for (int d = 0; d < 3; ++d) {
                const int id = h[start + d % (end-start)];
                int j = 1;
                while (j < size && (nodes[j].parent != parent || nodes[j].token != id)) ++j;
                if (j == size) nodes[size++] = {parent, id, d, start, k, 0, 0, 0};
                ++nodes[j].votes;
                nodes[j].strong += k == best;
                nodes[j].prompt += start+d < prompt_end;
                parent = j;
            }
        }
        int strong = 0;
        for (int j = 1; j < size; ++j) if (!nodes[j].parent) strong += nodes[j].strong;
        for (int j = 1; j < size; ++j) {
            const auto& x = nodes[j];
            const int id = x.token, prev = nodes[x.parent].token;
            const int gap = end-x.start;
            int nt = 0, np = 0, pairs = 0, last = -1, recent = 0;
            for (int i = 0; i < end; ++i) {
                np += h[i] == prev;
                if (h[i] != id) continue;
                ++nt;
                last = i;
                recent += i >= end-32;
                pairs += i && h[i-1] == prev;
            }
            float* f = features[j];
            f[0] = std::log1p(float(x.length));
            f[1] = std::log1p(float(best));
            f[2] = x.length == best;
            f[3] = std::log1p(float(gap))/6.f;
            f[4] = std::log1p(float(end-last))/6.f;
            f[5] = x.votes/float(count);
            f[6] = x.strong/float(strong);
            f[7] = x.votes/float(nodes[x.parent].votes);
            f[8] = std::log1p(float(x.votes));
            f[9] = std::log1p(float(strong));
            f[10] = x.prompt/float(x.votes);
            f[11] = x.start+x.depth < prompt_end;
            f[12] = gap <= x.depth;
            f[13] = gap <= 8;
            f[14] = std::log1p(float(recent));
            f[15] = std::log1p(float(end-prompt_end))/6.f;
            f[16] = gap <= 32;
            f[17] = std::log1p(float(count));
            f[18] = x.depth/6.f;
            f[19] = x.depth == 0;
            f[20] = id >= 15 && id <= 24;
            f[21] = prev >= 15 && prev <= 24;
            // Keep the same token and pair channels as the small Muse tree MLP.
            f[22] = id == prev;
            f[23] = id == h.back();
            f[24] = id >= 200000;
            f[25] = id < 256;
            f[26] = std::log1p(float(id))/12.f;
            f[27] = prev < 256;
            f[28] = std::log1p(float(nt))/3.f;
            f[29] = std::log1p(float(pairs))/2.f;
            f[30] = pairs/(np+.5f);
            f[31] = std::log1p(float(np))/3.f;
        }
    }
};

// The weights live on the CPU. Even the largest candidate list needs
// only 48 independent 32 -> 32 -> 16 -> 1 evaluations, no CUDA readback.
class RepeatNet {
    float w[1601]{};

    static float dot(const float* x, const float* weights, int n, float b) {
        float a = 0, c = 0, d = 0, e = 0;
        for (int i = 0; i < n; i += 4) {
            a += x[i] * weights[i];
            c += x[i+1] * weights[i+1];
            d += x[i+2] * weights[i+2];
            e += x[i+3] * weights[i+3];
        }
        return (a+c) + (d+e) + b;
    }
    static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
    float probability(const float* x) const {
        float p[32], q[16];
        for (int i = 0; i < 32; ++i) {
            const float v = dot(x, w+32*i, 32, w[1024+i]);
            p[i] = v * sigmoid(v);
        }
        for (int i = 0; i < 16; ++i) {
            const float v = dot(p, w+1056+32*i, 32, w[1568+i]);
            q[i] = v * sigmoid(v);
        }
        return sigmoid(dot(q, w+1584, 16, w[1600]));
    }
public:
    explicit RepeatNet(const char* path) {
        std::ifstream in(path, std::ios::binary);
        char magic[8];
        if (!in.read(magic,8) || std::memcmp(magic,"MUSERP01",8) ||
            !in.read(reinterpret_cast<char*>(w), sizeof(w)) || in.peek() != EOF)
            throw std::runtime_error("Invalid Muse repeat net (expected MUSERP01)");
        for (float v : w)
            if (!std::isfinite(v)) throw std::runtime_error("Nonfinite Muse repeat weight");
    }

    int select(const std::vector<int32_t>& h, int prompt_end, int room,
               PolyTreeSpec& tree, int32_t* tokens) const {
        if (room < 2 || h.size() < 2) return 1;
        RepeatCandidates c(h, prompt_end);
        if (!c.count) return 1;
        float p[49] = {1.f};
        for (int i = 1; i < c.size; ++i) {
            // Each score estimates the probability of the complete path.
            // A child cannot be more likely than its prefix.
            p[i] = std::min(p[c.nodes[i].parent]*.999f, probability(c.features[i]));
        }
        int ranks[49]{};
        int8_t parents[4] = {-1};
        int32_t ids[4]{};
        int rows = 1;
        float expected = 0, gain = 0;
        for (int i = 1; i < std::min(4,room); ++i) {
            int best = 0;
            for (int j = 1; j < c.size; ++j)
                if (!ranks[j] && (!best || p[j] > p[best])) best = j;
            if (!best) break;
            ranks[best] = i;
            parents[i] = int8_t(ranks[c.nodes[best].parent]);
            ids[i] = c.nodes[best].token;
            expected += p[best];
            // Incremental cost on RTX 3070 (three rows interpolated), priced
            // in tokens at the operating point chosen on held-out traces.
            constexpr float extra_ms[] = {0.f, 2.94f, 6.89f, 12.38f};
            const float price = .052f * extra_ms[i];
            if (expected-price > gain) {
                gain = expected-price;
                rows = i+1;
            }
        }
        if (rows > 1) {
            tokens[0] = h.back();
            rebuild_poly_tree_dfs(rows, parents, ids, nullptr, tree, tokens+1);
        }
        return rows;
    }
};
} // namespace strata::poly::muse

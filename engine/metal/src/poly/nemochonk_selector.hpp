#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace strata::poly::nano_metal {
inline float bf16(uint16_t word) {
    return std::bit_cast<float>(uint32_t(word) << 16);
}

inline float round_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return bf16(uint16_t(bits >> 16));
}

// The vocabulary shortlist depends on position. Siblings share it, but
// their children have different transition scores.
struct Candidate { float logit; int id; };
using Shortlist = std::array<Candidate,32>;
inline Shortlist shortlist(const float* logits, int vocab) {
    constexpr int K = 32;
    if (vocab < K) throw std::invalid_argument("invalid TensorFold vocabulary");
    auto better = [](Candidate a, Candidate b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    };
    std::array<Candidate,K> top;
    for (int j = 0; j < vocab; ++j) {
        Candidate c{round_bf16(logits[j]),j};
        if (!std::isfinite(c.logit)) throw std::runtime_error("non-finite TensorFold logit");
        if (j < K) {
            top[j] = c;
            if (j == K-1) std::make_heap(top.begin(),top.end(),better);
        } else if (better(c,top.front())) {
            std::pop_heap(top.begin(),top.end(),better);
            top.back() = c;
            std::push_heap(top.begin(),top.end(),better);
        }
    }
    // A tied transition goes to the first token in the ordered shortlist.
    std::sort_heap(top.begin(),top.end(),better);
    return top;
}

inline Shortlist transitions(Shortlist top, const float* hidden, int from,
                             const uint16_t* prev, const uint16_t* next) {
    constexpr int Rank = 256;
    float h[Rank];
    for (int k = 0; k < Rank; ++k)
        h[k] = round_bf16(round_bf16(hidden[k]) * bf16(prev[from*Rank+k]));
    for (auto& c : top) {
        float pair = 0;
        for (int k = 0; k < Rank; ++k) pair += h[k] * bf16(next[c.id*Rank+k]);
        c.logit = round_bf16(c.logit + round_bf16(pair));
        if (!std::isfinite(c.logit)) throw std::runtime_error("non-finite TensorFold score");
    }
    return top;
}

inline int draft_pick(const float* logits, int vocab, const float* hidden, int from,
                      const uint16_t* prev, const uint16_t* next) {
    if (from < 0 || from >= vocab) throw std::invalid_argument("invalid TensorFold selector input");
    auto scores = transitions(shortlist(logits,vocab),hidden,from,prev,next);
    return std::max_element(scores.begin(),scores.end(),
                            [](auto a,auto b) { return a.logit < b.logit; })->id;
}

// TensorFold's best-first expansion. The node budget includes alternatives.
// Expand the highest cumulative probability, preferring shallower ties.
template<int MaxNodes, class Score>
int expand_tree(int anchor, int eos, int count, int* ids, int* parents, Score scores) {
    if (count < 1 || count > MaxNodes) throw std::invalid_argument("invalid tree budget");
    struct Node { float prob; int token, parent, depth; };
    std::array<Node,8+4*(MaxNodes-1)> pending{};
    Node current{1.f,anchor,0,0};
    int used = 0;
    for (int i = 0; i < count; ++i) {
        if (current.token != eos) {
            auto top = scores(current.depth,current.token);
            std::stable_sort(top.begin(),top.end(),[](auto a,auto b) { return a.logit > b.logit; });
            const float peak = top.front().logit;
            float sum = 0;
            for (auto& c : top) {
                c.logit = std::exp(c.logit-peak);
                sum += c.logit;
            }
            for (int j = 0; j < (i ? 4 : 8); ++j) {
                float p = current.prob * (top[j].logit / sum);
                if (p < .01f && (i || j)) break;
                int at = 0;
                while (at < used && pending[at].prob > 0) ++at;
                if (at == used) ++used;
                pending[at] = {p,top[j].id,i,current.depth+1};
            }
        }
        int best = -1;
        for (int j = 0; j < used; ++j) {
            if (pending[j].prob == 0) continue;
            if (best < 0 || pending[j].prob > pending[best].prob ||
                (pending[j].prob == pending[best].prob && pending[j].depth < pending[best].depth)) best = j;
        }
        if (best < 0) return i;
        current = pending[best];
        pending[best].prob = 0;
        ids[i] = current.token;
        parents[i+1] = current.parent;
    }
    return count;
}
} // namespace strata::poly::nano_metal

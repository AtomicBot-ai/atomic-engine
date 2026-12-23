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

// TensorFold greedy chain, one masked position. First rank the BF16 head
// logits, then score transitions from the immediately preceding token.
inline int draft_pick(const float* logits, int vocab, const float* hidden, int from,
                      const uint16_t* prev, const uint16_t* next) {
    constexpr int Rank = 256, K = 32;
    if (vocab < K || from < 0 || from >= vocab) throw std::invalid_argument("invalid TensorFold selector input");
    struct Candidate { float logit; int id; };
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
    float h[Rank];
    for (int k = 0; k < Rank; ++k)
        h[k] = round_bf16(round_bf16(hidden[k]) * bf16(prev[from*Rank+k]));
    int pick = -1;
    float best = -INFINITY;
    for (auto c : top) {
        float pair = 0;
        for (int k = 0; k < Rank; ++k) pair += h[k] * bf16(next[c.id*Rank+k]);
        float score = round_bf16(c.logit + round_bf16(pair));
        if (score > best) { best = score; pick = c.id; }
    }
    if (pick < 0 || !std::isfinite(best)) throw std::runtime_error("non-finite TensorFold score");
    return pick;
}
} // namespace strata::poly::nano_metal

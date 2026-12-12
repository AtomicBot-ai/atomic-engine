// CUDA Qwen host fallback for #645. Both scratch arrays have one entry per expert.
#pragma once

#include <algorithm>
#include <cmath>

namespace strata::poly {

template<class Bias>
inline void ranked_route(const float* scores, int experts, int used, int keep, Bias bias,
                         int* ids, float* w, float* pick, float* chosen) {
    std::fill_n(chosen, experts, 0.f);
    auto raw = [&](int e) { return std::isfinite(scores[e]) ? scores[e] : -INFINITY; };
    for (int e = 0; e < experts; ++e) pick[e] = raw(e);
    for (int k = 0; k < used; ++k) {
        if (k == keep)
            for (int e = 0; e < experts; ++e)
                pick[e] += bias(e);
        int best = -1;
        for (int e = 0; e < experts; ++e)
            if (!chosen[e] && (best < 0 || pick[e] > pick[best])) best = e;
        ids[k] = best;
        chosen[best] = 1.f;  // already selected, distinct even on an all-invalid row
    }
    std::sort(ids + keep, ids + used, [&](int a, int b) {
        return raw(a) != raw(b) ? raw(a) > raw(b) : a < b;
    });
    const float top = raw(ids[0]);
    float sum = 0.f;
    for (int k = 0; k < used; ++k)
        sum += w[k] = std::isfinite(top) ? std::exp(raw(ids[k]) - top) : 0.f;
    for (int k = 0; k < used; ++k) w[k] /= std::max(sum, 6.103515625e-5f);
}

}  // namespace strata::poly

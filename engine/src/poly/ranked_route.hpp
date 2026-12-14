// CUDA Qwen host fallback for #645. Both scratch arrays have one entry per expert.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cfloat>

namespace strata::poly {

// PolyStrata a4fc612c9. Qwen uses the raw router weights here, before
// the expert-specific down scales are applied. Keep both leading ranks.
template<class Resident>
inline int prune_prefill_row(int32_t* ids, float* weights, int used, int experts,
                             float threshold, bool renorm, Resident resident) {
    if (used <= 2 || !(threshold > 0.f)) return 0;
    float total = 0.f;
    for (int k = 0; k < used; ++k) total += weights[k];
    if (!(total > 0.f && std::isfinite(total))) return 0;
    float kept = weights[0] + weights[1];
    int dropped = 0;
    for (int k = 2; k < used; ++k) {
        const int e = ids[k];
        if (e >= 0 && e < experts && weights[k] / total < threshold && !resident(e)) {
            ids[k] = -1;
            weights[k] = 0.f;
            ++dropped;
        } else {
            kept += weights[k];
        }
    }
    if (dropped && renorm && kept > 0.f && std::isfinite(kept)) {
        const float scale = total / std::max(kept, 6.103515625e-5f * total);
        if (std::isfinite(scale))
            for (int k = 0; k < used; ++k)
                if (ids[k] >= 0) weights[k] *= scale;
    }
    return dropped;
}

// #645. Use router mass before quantization scales. An empty tail, an
// empty retained set or non-finite mass must not change any weight.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline float route_tail_scale(const float* w, int used, uint32_t removed) {
    if (!removed) return 1.f;
    float total = 0.f, kept = 0.f;
    for (int k = 0; k < used; ++k) {
        total += w[k];
        if (!(removed & (1u << k))) kept += w[k];
    }
    if (!(total > 0.f && total <= FLT_MAX && kept > 0.f && kept <= FLT_MAX)) return 1.f;
    const float floor = 6.103515625e-5f * total;
    const float scale = total / (kept < floor ? floor : kept);
    return scale > 0.f && scale <= FLT_MAX ? scale : 1.f;
}

// Reconstruct the surviving ranks from the actual compacted job lists.
// A miss shared by several rows can survive even at a low rank.
template<class Cached, class Host, int Rows, int Width>
inline void renorm_host_jobs(const int (&ids)[Rows][Width], const float (&w)[Rows][Width], int used,
                             int at, int rows, Cached* cached, int nc, Host* host, const int32_t* experts, int nh) {
    static_assert(Width <= 32);
    for (int t = 0; t < rows; ++t) {
        uint32_t removed = 0;
        for (int k = 0; k < used; ++k) {
            bool kept = false;
            for (int i = 0; i < nc && !kept; ++i)
                kept = cached[i].row == at + t && cached[i].e == ids[t][k];
            for (int i = 0; i < nh && !kept; ++i)
                kept = host[i].row == t && experts[i] == ids[t][k];
            if (!kept) removed |= 1u << k;
        }
        const float sc = route_tail_scale(w[t], used, removed);
        if (sc == 1.f) continue;
        for (int i = 0; i < nc; ++i)
            if (cached[i].row == at + t) cached[i].w *= sc;
        for (int i = 0; i < nh; ++i)
            if (host[i].row == t) host[i].weight *= sc;
    }
}

void bell_tail_renorm(const void* const* slots, const int32_t* ids, float* w, int experts, int used,
                      int skip_from, int rows, void* stream);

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

// #645. Only the mandatory ranks of real rows may nominate cold experts.
// Keep the nominations local to this layer and apply either bonus once.
// ranked_route sorts the tail and computes weights from the original scores.
template<class Resident, int Rows, int Width>
inline void consensus_route(const float* scores, int rows, int experts, int used, int keep,
                            Resident resident, float cache_bias, float consensus_bias,
                            int (&ids)[Rows][Width], float (&w)[Rows][Width],
                            float* pick, float* chosen, uint8_t* forced) {
    std::fill_n(forced, experts, uint8_t{0});
    for (int t = 0; t < rows; ++t) {
        const float* raw = scores + t * experts;
        ranked_route(raw, experts, keep, keep, [](int) { return 0.f; }, ids[t], w[t], pick, chosen);
        for (int k = 0; k < keep; ++k) {
            const int e = ids[t][k];
            if (!resident(e) && std::isfinite(raw[e])) forced[e] = 1;
        }
    }
    const auto bonus = [&](int e) { return resident(e) ? cache_bias : (forced[e] ? consensus_bias : 0.f); };
    for (int t = 0; t < rows; ++t)
        ranked_route(scores + t * experts, experts, used, keep, bonus, ids[t], w[t], pick, chosen);
}

}  // namespace strata::poly

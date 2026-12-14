#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::poly {
// The backup contains the previous four raw keys followed by the proposed rows.
// A completed pool has its own absolute slot. Only the open group can wrap.
template<class Copy>
inline void q4_restore_open(int tail, int width, int keep, Copy copy) {
    if (!tail || tail + width - keep <= 4) return;
    const int fresh = keep < tail ? keep : tail;
    const int old = tail - fresh;
    if (old) copy(0, 0, old);
    if (fresh) copy(old, 4 + keep - fresh, fresh);
}

// Operation numbers are the dispatch ABI shared with qwen4.metal.
enum class Q4Op : int {
    StreamNorm = 0,
    LowSilu = 1,
    MixStreams = 2,
    Inject = 3,
    PleGate = 4,
    PleConv = 5,
    StoreIndex = 6,
    PoolIndex = 7,
    ScorePools = 8,
    SelectPools = 9,
    ScoreKeys = 10,
    SumValues = 11,
    JoinDraft = 12,
    PartialValues = 13,
    MergeValues = 14,
    DenseQ8 = 15,
    CompactPools = 16,
    HcDown = 17,
    HcUp = 18,
    ExpertGate = 19,
    ExpertDown = 20,
    HcNorm = 21,
    DenseK = 22,
    DfPack = 23, DfConv, DfRope, DfStore, DfScores, DfValues, DfSilu, DfTop, DfSelect,
};
constexpr int kDFlashBf16Codes = 64;  // DfSelect stride flag, shared with qwen4.metal.

struct Q4Args {
#ifdef STRATA_GPU_METAL
    static constexpr int pointers = 7; // partial attention also binds separate K and V scales
#else
    static constexpr int pointers = 6;
#endif
    const void* p[pointers];
    Q4Op op;
    int n, pos = 0, stride = 0;
    float theta = 0;
};
} // namespace strata::poly
#ifdef STRATA_GPU_METAL
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/launch.hpp"
namespace strata::poly {
struct Q4SharedArgs {
    const void* p[8];
    float limit;
};
struct Q4GdnArgs {
    const void* p[10];
};

template <class Args>
inline void q4_dispatch(void* stream, unsigned groups, Args a, const char* name, unsigned threads, bool expert = false,
                        const gpu::metal::Access* modes = nullptr, const size_t* sizes = nullptr) {
    for (auto& p : a.p)
        if (p) {
            void* mapped = nullptr;
            auto rc = gpu::host_device_pointer_raw(&mapped, const_cast<void*>(p));
            if (rc != gpu::kSuccess)
                throw std::runtime_error(gpu::error_string(rc));
            p = mapped;
        }
    static const auto source = metal_detail::read_source(STRATA_POLY_Q4_SOURCE);
    std::string error;
    auto* pipeline = gpu::metal::pipeline("poly_qwen4", source.c_str(), name, error);
    if (!pipeline)
        throw std::runtime_error(error);
    auto rc =
        gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipeline, &a, sizeof(a), {groups, 1, 1}, {threads, 1, 1},
                             0, {a.p, sizeof(a.p) / sizeof(a.p[0]), true, expert ? a.p[0] : nullptr, modes, sizes});
    if (rc != gpu::kSuccess)
        throw std::runtime_error(gpu::error_string(rc));
}

inline void q4_run(void* stream, unsigned groups, Q4Args a) {
    if (a.op >= Q4Op::DfPack) return q4_dispatch(stream,groups,a,"q4_df",256);
    const char* name = "q4_op";
    switch (a.op) {
    case Q4Op::DenseK: {
        using A = gpu::metal::Access;
        const A modes[Q4Args::pointers] = {A::R, A::R, A::W};
        const size_t sizes[Q4Args::pointers] = {size_t(a.pos) * (a.stride / 256) * 210, size_t(a.n) * a.stride * 4,
                                 size_t(a.n) * a.pos * 4};
        return q4_dispatch(stream, groups, a, a.n == 2 ? "q4_dense_q6_pair" : "q4_dense_q6", 128, false, modes, sizes);
    }
    case Q4Op::DenseQ8: {
        // Independent projections share an input. Give Metal exact ranges so
        // it can schedule them together, as Window::layer does.
        using A = gpu::metal::Access;
        const A modes[Q4Args::pointers] = {A::R, A::R, A::W};
        const size_t sizes[Q4Args::pointers] = {size_t(a.pos) * (a.stride / 32) * 34, size_t(a.n) * a.stride * 4,
                                 size_t(a.n) * a.pos * 4};
        return q4_dispatch(stream, groups / a.n, a, a.n == 2 ? "q4_dense_pair" : "q4_dense_q8", 128, false, modes,
                           sizes);
    }
    case Q4Op::ExpertGate:
        return q4_dispatch(stream, groups, a, a.pos ? "q4_gate_5" : "q4_gate_4", 128, true);
    case Q4Op::ExpertDown:
        return q4_dispatch(stream, groups, a, a.pos ? "q4_down_6" : "q4_down_5", 128, true);
    case Q4Op::HcNorm: {
        static const bool vec4 = [] {
            const char* v = std::getenv("STRATA_METAL_GR_NORM_VEC4");
            return v && !std::strcmp(v, "1");
        }();
        const auto address = uintptr_t(a.p[0]) | uintptr_t(a.p[1]) | uintptr_t(a.p[2]) | uintptr_t(a.p[3]);
        if (vec4 && !(address & 15u)) {
            static const int logged = std::fprintf(stderr, "Qwen4 Metal: GR norm vec4 active\n");
            (void) logged;
            name = "q4_hc_norm_vec4";
        } else {
            name = "q4_hc_norm";
        }
        break;
    }
    // Only the paired kernels process two tokens per threadgroup. The
    // regular kernels use the group index to locate each complete row.
    case Q4Op::HcDown:
        if (a.n == 2) groups /= 2;
        if (a.stride)
            return q4_dispatch(stream, groups, a, a.n == 2 ? "q4_down_pair_5" : "q4_hc_down_5", 128);
        name = a.n == 2 ? "q4_down_pair" : "q4_hc_down";
        break;
    case Q4Op::HcUp:
        if (a.n == 2) groups /= 2;
        if (a.stride)
            return q4_dispatch(stream, groups, a, a.n == 2 ? "q4_up_pair_5" : "q4_hc_up_5", 256);
        name = a.n == 2 ? "q4_up_pair" : "q4_hc_up";
        break;
    case Q4Op::ScorePools:
        // Eight pools per group. Share each summary across four prompt rows.
        return q4_dispatch(stream, ((a.stride + 7) / 8) * ((a.n + 3) / 4), a, "q4_score_tile", 256);
    case Q4Op::CompactPools:
        name = "q4_select";
        break;
    case Q4Op::PartialValues:
        if (a.p[3] && a.stride == 64)
            return q4_dispatch(stream, groups / 8, a, "q4_sparse_group", 256);
        name = "q4_partial";
        break;
    case Q4Op::MergeValues:
        name = "q4_merge";
        break;
    default:
        break;
    }
    q4_dispatch(stream, groups, a, name, 256);
}
} // namespace strata::poly
#else
namespace strata::poly {
void q4_run(void* stream, unsigned groups, Q4Args a);
#if !defined(STRATA_USE_HIP)
// Pack 256 low-rank values per row after the four-stream SiLU.
void qwen4_low_silu_q8(const float* low, void* packed, int rows, void* stream);
void q4_combine(void* stream, const float* experts, const float* weights, const float* shared,
                const float* gate, const float* inject, float* residual, int n);
void q4_pages(void* stream, int* pages, int n);
void q4_tree_parent(void* stream, float* past, const float* snap, size_t stride, int count,
                    const long long* at, int row);
void q4_tree_select(void* stream, const long long* at, const float* index, const float* norm,
                    const float* raw, const float* query, const float* k, const float* v,
                    int width, float theta, float eps, float* branches, uint16_t* keys, uint16_t* vals,
                    float* scores, int stride, int* ids, int* steps, int* owner, int n);
void q4_live_index(void* stream, const float* raw, const float* norm, float* index,
                   const long long* live, int n, float theta, float eps);
void q4_live_score(void* stream, float* query, float* index, float* scores,
                   const long long* live, int n, int pools);
void q4_index_append(void* stream, const float* raw, const float* norm, float* index,
                     int pos, int n, float theta, float eps);
void q4_index_score_tiled(void* stream, const float* query, const float* index, float* scores,
                          int pos, int n, int pools);
void q4_cells_tiled(void* stream, const float* scores, int stride, int pos, int n, int* ids, int* steps);
void q4_index_score_grouped(void* stream, const float* query, const float* index, float* scores,
                            int pos, int n, int pools);
void q4_index_score(void* stream, float* query, float* index, float* scores, int pos, int n, int pools);
void q4_cells(void* stream, const float* scores, int stride, const long long* live, int pos, int n,
              int* ids, int* steps, bool complete = false);
void q4_prefill_g8(void* stream, const float* q, const void* keys, const void* vals,
                   const int* ids, const int* steps, float* out, int n, bool reference_order = false);
void q4_mark_selected(void* stream, const int* ids, const int* steps, int n, int* rows);
// Single-sequence Qwen4 FP16 cache or prompt staging. The recorded
// projection reads its row at replay time from the first position word.
bool q4_batch_kv_f16_enabled();
void q4_kv_append_f16(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                      int width, int64_t pos, int rows, void* stream, const long long* live = nullptr);
struct Q4PairPlan {
    unsigned long long ptr[64];
    int count, start[65], dst[64], token[64];
};
void q4_plan_pair(void* stream, Q4PairPlan* plan, const void* const* slots, const int* ids, int entries);
#endif
} // namespace strata::poly
#endif

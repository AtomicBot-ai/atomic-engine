// Included once per x86 ISA, after the common CPU IQ kernels. Function
// addresses are selected on the host without executing the other ISA.
#ifdef STRATA_POLY_HAVE_CPU_IQ8
#include "dsv41_groups.hpp"
#include <cstdio>
#include <stdexcept>

// DSpark verification. IQ1_M has two independent
// accumulators in the AVX2 contract (quant/x86/x86_dots.inc). Decode a block
// once for the tokens routed to this expert, keeping both lane orders intact.
namespace strata::poly::detail {
namespace {
inline __m256i iq1_acc(__m256i sum, __m256i scale, __m256i values) {
#if STRATA_POLY_IQ8_VNNI
    return _mm256_dpbusd_avx_epi32(sum, scale, values);
#else
    // IQ1_M scales are 1..15. Even two products with -128 fit in
    // int16_t, so maddubs does not saturate. Preserve the four-byte sums.
    return iq_acc(sum, _mm256_maddubs_epi16(scale, values), _mm256_set1_epi16(1));
#endif
}

// Each grid entry is eight bytes. The lowest index stays in lane zero.
// Gather changes only the lookup, never the signed dot or reduction order.
inline __m256i ds41_grid4(const uint64_t* grid, __m128i indices) noexcept {
    return _mm256_i32gather_epi64(reinterpret_cast<const long long*>(grid), indices, 8);
}

template <int M, bool Gather = false>
void iq1m_group(int n, float* dst, const void* w, const void* const* act) noexcept {
    const auto* x = static_cast<const block_iq1_m*>(w);
    const block_q8_K* y[M];
    __m256 sum[M], shift[M];
    for (int t = 0; t < M; ++t) {
        y[t] = static_cast<const block_q8_K*>(act[t]);
        sum[t] = shift[t] = _mm256_setzero_ps();
    }
    for (int b = 0; b < n / QK_K; ++b) {
        const auto* sc = x[b].scales;
        const uint16_t d16 = (u16_le(sc) >> 12) | ((u16_le(sc + 2) >> 8) & 0x00f0) |
                             ((u16_le(sc + 4) >> 4) & 0x0f00) | (u16_le(sc + 6) & 0xf000);
        // Low lane has the first scale of each 32 values, high lane the second.
        const __m256i bits = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) u64_le(sc)),
                                               _mm256_set_epi64x(9, 3, 6, 0));
        const __m256i scales = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(bits, 1),
                                                                _mm256_set1_epi16(14)), _mm256_set1_epi16(1));
        // qh stores a pair of 3-bit high indices and two shift signs in each byte.
        const __m256i h = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) x[b].qh));
        const __m256i h4 = _mm256_slli_epi16(h, 4);
        const __m256i hi = _mm256_and_si256(_mm256_or_si256(h, h4), _mm256_set1_epi16(0x0707));
        const __m256i lo = _mm256_loadu_si256((const __m256i*) x[b].qs);
        const __m256i even = _mm256_unpacklo_epi8(lo, hi);
        const __m256i odd = _mm256_unpackhi_epi8(lo, hi);
        alignas(32) uint16_t idx[32];
        _mm256_store_si256((__m256i*) idx, _mm256_permute2x128_si256(even, odd, 0x20));
        _mm256_store_si256((__m256i*) (idx + 16), _mm256_permute2x128_si256(even, odd, 0x31));
        // PSIGNB only needs a nonzero byte with the sign bit in the right place.
        const __m256i signs = _mm256_or_si256(_mm256_or_si256(h4, _mm256_slli_epi16(h, 8)), _mm256_set1_epi8(1));
        __m256i grid_sum[M], delta_sum[M];
        for (int t = 0; t < M; ++t) grid_sum[t] = delta_sum[t] = _mm256_setzero_si256();
        for (int half = 0; half < 2; ++half) {
            const __m256i src = half ? _mm256_permute2x128_si256(signs, signs, 0x11)
                                     : _mm256_permute2x128_si256(signs, signs, 0x00);
            __m256i pat = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                             0x0101010101010101LL, 0);
            for (int j = 0; j < 4; ++j) {
                const int g = half * 4 + j;
                const auto* id = idx + 4 * g;
                __m256i grid;
                if constexpr (Gather) {
                    // Widen four 11-bit indices directly, avoiding 32
                    // dependent scalar index reloads per 256-weight block.
                    grid = ds41_grid4(iq1s_grid, _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*) id)));
                } else {
                    grid = _mm256_set_epi64x(iq1s_grid[id[3]], iq1s_grid[id[2]],
                                             iq1s_grid[id[1]], iq1s_grid[id[0]]);
                }
                const __m256i delta = _mm256_shuffle_epi8(src, pat);
                pat = _mm256_add_epi8(pat, _mm256_set1_epi8(4));
                const __m256i scale = _mm256_shuffle_epi8(scales, _mm256_set1_epi8((char) ((g & 6) + 8 * (g & 1))));
                for (int t = 0; t < M; ++t) {
                    const __m256i q = _mm256_loadu_si256((const __m256i*) (y[t][b].qs + 32 * g));
                    // A ternary grid has magnitudes 0 or 1. PSIGNB also zeros
                    // the zero entries, so the scale itself is the unsigned operand.
                    grid_sum[t] = iq1_acc(grid_sum[t], scale, _mm256_sign_epi8(q, grid));
                    delta_sum[t] = iq1_acc(delta_sum[t], scale, _mm256_sign_epi8(q, delta));
                }
            }
        }
        const float dx = h2f(d16);
        for (int t = 0; t < M; ++t) {
            const __m256 scale = _mm256_set1_ps(y[t][b].d * dx);
            sum[t] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(grid_sum[t]), sum[t]);
            shift[t] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(delta_sum[t]), shift[t]);
        }
    }
    for (int t = 0; t < M; ++t) dst[t] = hsum_iq2xs(sum[t]) + IQ1M_DELTA * hsum_iq2xs(shift[t]);
}
template <bool Gather = false>
void ds41_iq1m_one(int n, float* dst, const void* w, const void* a) {
    iq1m_group<1, Gather>(n, dst, w, &a);
}

template <bool Gather = false>
void ds41_iq1m_rows(int n, int m, float* dst, const void* w, const void* const* a) {
    while (m >= 6) {
        iq1m_group<6, Gather>(n, dst, w, a);
        m -= 6;
        dst += 6;
        a += 6;
    }
    switch (m) {
        case 5: return iq1m_group<5, Gather>(n, dst, w, a);
        case 4: return iq1m_group<4, Gather>(n, dst, w, a);
        case 3: return iq1m_group<3, Gather>(n, dst, w, a);
        case 2: return iq1m_group<2, Gather>(n, dst, w, a);
        case 1: return iq1m_group<1, Gather>(n, dst, w, a);
    }
}

// Lookup both 16-element scale factors with a single load. XXS uses one
// scale for the entire 32-element group. Both tables fit in 8.5 KiB.
struct Iq2Factors {
    int16_t xs[256][16]{};
    int16_t xxs[16][16]{};
    constexpr Iq2Factors() {
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 16; ++j) {
                xs[i][j] = (int16_t) (2 * (j < 8 ? i & 15 : i >> 4) + 1);
                if (i < 16) xxs[i][j] = (int16_t) (2 * i + 1);
            }
    }
};
alignas(32) constexpr Iq2Factors iq2_factors{};

// Eight group scales per 128-bit lane, one for each 16-value half.
inline __m256i ds41_group_scale(__m256i scales, int g) noexcept {
    return _mm256_shuffle_epi8(scales, _mm256_set1_epi16(short(0x0100 + 0x0202 * g)));
}

// Once per kernel, after CPU/GPU assignment and single/multi-use selection.
// A fully resident layer never executes the CPU dot.
template<int Type>
inline void ds41_report_fast() {
    static const int reported = std::fprintf(stderr, "DS41_CPU_FAST active=1 type=%d vector_scales=1 vnni=%d\n",
                                              Type, STRATA_POLY_IQ8_VNNI);
    (void) reported;
}

// Expand all 32 seven-bit sign codes together. Each byte's parity bit
// selects the sign of the eighth element. The grid loads are independent.
template <bool XS, bool VectorScales>
inline __m256i iq2_signs(const uint8_t* src, __m256i& scales) {
    const __m256i a = _mm256_loadu_si256((const __m256i*) src);
    const __m256i b = _mm256_loadu_si256((const __m256i*) (src + 32));
    __m256i codes;
    if constexpr (XS) {
        const __m256i packed = _mm256_packus_epi16(_mm256_srli_epi16(a, 9), _mm256_srli_epi16(b, 9));
        codes = _mm256_permute4x64_epi64(packed, 0xd8);
        if constexpr (VectorScales) {
            // One byte per group. Low nibbles scale the low 128-bit lane,
            // high nibbles the high lane. Keep each factor in a 16-bit word.
            const __m128i s = _mm_loadl_epi64((const __m128i*) (src + 64));
            const __m128i halves = _mm_unpacklo_epi64(s, _mm_srli_epi16(s, 4));
            scales = _mm256_cvtepu8_epi16(_mm_and_si128(halves, _mm_set1_epi8(15)));
        }
    } else {
        const __m256 words = _mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0xdd);
        const __m256i x = _mm256_permute4x64_epi64(_mm256_castps_si256(words), 0xd8);
        if constexpr (VectorScales) {
            // The sign load already contains all eight scale nibbles. Pack
            // [0..3,0..3,4..7,4..7] and mirror the group order in both lanes.
            const __m256i s = _mm256_srli_epi32(x, 28);
            scales = _mm256_permute4x64_epi64(_mm256_packus_epi32(s, s), 0xd8);
        }
        // Insert one vacant bit after each set of seven.
        // The byte masks below also discard the top two bits of each pair.
        const __m256i pairs = VectorScales ? _mm256_blend_epi16(x, _mm256_slli_epi32(x, 2), 0xaa)
            : _mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi32(0x3fff)),
                              _mm256_and_si256(_mm256_slli_epi32(x, 2), _mm256_set1_epi32(0x3fff0000)));
        codes = _mm256_or_si256(_mm256_and_si256(pairs, _mm256_set1_epi16(127)),
                               _mm256_and_si256(_mm256_slli_epi16(pairs, 1), _mm256_set1_epi16(0x7f00)));
    }
    if constexpr (VectorScales)
        scales = _mm256_or_si256(_mm256_slli_epi16(scales, 1), _mm256_set1_epi16(1));
    const __m256i folded = _mm256_and_si256(_mm256_xor_si256(codes, _mm256_srli_epi16(codes, 4)),
                                             _mm256_set1_epi8(15));
    return _mm256_or_si256(codes, _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) kIq2xsBitHelp), folded));
}

template <bool XS, int M, bool ScalarOrder = false, bool Gather = false, bool VectorScales = false>
void iq2_group(int n, float* dst, const void* w, const void* const* act) noexcept {
    // Match the existing dispatch including its different horizontal sum
    // for the 8-row kernels. A change to that order can change later routes.
    const bool exact = ScalarOrder || (XS ? (M == 1 || exact_iq2xs_order()) : M < 5);
    const __m256i sel = _mm256_loadu_si256((const __m256i*) kIq2xsBitSel);
    const block_q8_K* y[M];
    __m256 sum[M];
    for (int t = 0; t < M; ++t) {
        y[t] = static_cast<const block_q8_K*>(act[t]);
        sum[t] = _mm256_setzero_ps();
    }
    for (int b = 0; b < n / QK_K; ++b) {
        const auto* blk = static_cast<const uint8_t*>(w) + (size_t) b * (XS ? 74 : 66);
        __m256i scales;
        const __m256i codes = iq2_signs<XS, VectorScales>(blk + 2, scales);
        // Two chains on short runs, one per activation on longer runs.
        constexpr int chains = M <= 2 ? 2 : 1;
        __m256i acc[M][chains];
        for (int t = 0; t < M; ++t)
            for (int c = 0; c < chains; ++c) acc[t][c] = _mm256_setzero_si256();
        for (int half = 0; half < 2; ++half) {
            const __m256i signs = half ? _mm256_permute2x128_si256(codes, codes, 0x11)
                                       : _mm256_permute2x128_si256(codes, codes, 0x00);
            __m256i pattern = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                                 0x0101010101010101LL, 0);
            for (int j = 0; j < 4; ++j) {
                const int g = half * 4 + j;
                const uint8_t* q = blk + 2 + 8 * g;
                __m256i grid, sc;
                if constexpr (XS) {
                    if constexpr (Gather) {
                        const __m128i ids = _mm_and_si128(_mm_loadl_epi64((const __m128i*) q), _mm_set1_epi16(511));
                        grid = ds41_grid4(iq2xs_grid, _mm_cvtepu16_epi32(ids));
                    } else {
                        grid = _mm256_set_epi64x(iq2xs_grid[u16_le(q + 6) & 511], iq2xs_grid[u16_le(q + 4) & 511],
                                                 iq2xs_grid[u16_le(q + 2) & 511], iq2xs_grid[u16_le(q) & 511]);
                    }
                    if constexpr (!VectorScales)
                        sc = _mm256_load_si256((const __m256i*) iq2_factors.xs[blk[66 + g]]);
                } else {
                    if constexpr (Gather) {
                        grid = ds41_grid4(iq2xxs_grid, _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)u32_le(q))));
                    } else {
                        grid = _mm256_set_epi64x(iq2xxs_grid[q[3]], iq2xxs_grid[q[2]], iq2xxs_grid[q[1]], iq2xxs_grid[q[0]]);
                    }
                    if constexpr (!VectorScales)
                        sc = _mm256_load_si256((const __m256i*) iq2_factors.xxs[q[7] >> 4]);
                }
                if constexpr (VectorScales) sc = ds41_group_scale(scales, g);
                const __m256i mask = _mm256_shuffle_epi8(signs, pattern);
                pattern = _mm256_add_epi8(pattern, _mm256_set1_epi8(4));
                // PSIGNB only observes the sign and zero. 127 + {0,1,2,...,128}
                // gives +127 for a clear bit and a negative byte for every set bit.
                const __m256i bit = _mm256_and_si256(mask, sel);
                const __m256i sgn = VectorScales ? _mm256_add_epi8(bit, _mm256_set1_epi8(127))
                    : _mm256_or_si256(_mm256_cmpeq_epi8(bit, sel), _mm256_set1_epi8(1));
                for (int t = 0; t < M; ++t) {
                    const __m256i raw = _mm256_loadu_si256((const __m256i*) (y[t][b].qs + 32 * g));
                    const __m256i dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(raw, sgn));
                    auto& part = acc[t][j % chains];
                    part = iq_acc(part, dot, sc);
                }
            }
        }
        const float dx = h2f(u16_le(blk)) * (exact ? 1.f : 0.125f);
        for (int t = 0; t < M; ++t) {
            __m256i total = acc[t][0];
            if constexpr (chains == 2) total = _mm256_add_epi32(total, acc[t][1]);
            sum[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][b].d), _mm256_cvtepi32_ps(total), sum[t]);
        }
    }
    for (int t = 0; t < M; ++t) dst[t] = exact ? 0.125f * hsum_iq2xs(sum[t]) : hsum8(sum[t]);
}

template <bool XS, bool ScalarOrder = false, bool Gather = false, bool VectorScales = false>
void iq2_dispatch(int n, int m, float* dst, const void* w, const void* const* a) {
    if constexpr (VectorScales) ds41_report_fast<XS ? 17 : 16>();
    switch (m) {
        case 1: return iq2_group<XS, 1, ScalarOrder, Gather, VectorScales>(n, dst, w, a);
        case 2: return iq2_group<XS, 2, ScalarOrder, Gather, VectorScales>(n, dst, w, a);
        case 3: return iq2_group<XS, 3, ScalarOrder, Gather, VectorScales>(n, dst, w, a);
        case 4: return iq2_group<XS, 4, ScalarOrder, Gather, VectorScales>(n, dst, w, a);
        case 5: return iq2_group<XS, 5, ScalarOrder, Gather, VectorScales>(n, dst, w, a);
        case 6: return iq2_group<XS, 6, ScalarOrder, Gather, VectorScales>(n, dst, w, a);
    }
    throw std::logic_error("DS41 IQ2 requires a verification window of 1..6 rows");
}
void ds41_iq2xs_rows(int n, int m, float* dst, const void* w, const void* const* a) {
    iq2_dispatch<true>(n, m, dst, w, a);
}
void ds41_iq2xxs_rows(int n, int m, float* dst, const void* w, const void* const* a) {
    iq2_dispatch<false>(n, m, dst, w, a);
}
}  // namespace

#if STRATA_POLY_IQ8_VNNI
const Dsv41Dots ds41_vnni = {
#else
const Dsv41Dots ds41_avx2 = {
#endif
    ds41_iq1m_one<false>, ds41_iq1m_rows<false>, ds41_iq2xs_rows, ds41_iq2xxs_rows
};
#ifdef STRATA_DS41_R2_CUDA
// Single-use Q2_K. Deinterleave all 16 scales once, using the same
// low/high-lane representation as IQ2_XS. Multi-use stays in dot_avx2.
#if STRATA_POLY_IQ8_VNNI
void ds41_q2_one_vnni(int n, float* out, const void* w, const void* a) {
#else
void ds41_q2_one_avx2(int n, float* out, const void* w, const void* a) {
#endif
    ds41_report_fast<10>();
    const auto* x = static_cast<const block_q2_K*>(w);
    const auto* y = static_cast<const block_q8_K*>(a);
    const __m128i order = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m128i mask = _mm_set1_epi8(15);
    __m256 sum = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; ++b) {
        const __m128i meta = _mm_loadu_si128((const __m128i*) x[b].scales);
        const __m256i scales = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_and_si128(meta, mask), order));
        const __m256i mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(meta, 4), mask));
        const __m256i m = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) y[b].bsums));
        // Keep the minimum FMA before the dot, as in dot_q2_K_q8_K.
        sum = _mm256_fmadd_ps(_mm256_set1_ps(-y[b].d * h2f(x[b].dmin)), _mm256_cvtepi32_ps(m), sum);
        __m256i acc[2]{};
        for (int j = 0; j < 2; ++j) {
            const __m256i packed = _mm256_loadu_si256((const __m256i*) (x[b].qs + 32 * j));
            for (int k = 0; k < 4; ++k) {
                const int g = 4 * j + k;
                const __m256i q = _mm256_and_si256(_mm256_srli_epi16(packed, 2 * k), _mm256_set1_epi8(3));
                const __m256i raw = _mm256_loadu_si256((const __m256i*) (y[b].qs + 32 * g));
                acc[k & 1] = iq_acc(acc[k & 1], _mm256_maddubs_epi16(q, raw), ds41_group_scale(scales, g));
            }
        }
        const __m256i total = _mm256_add_epi32(acc[0], acc[1]);
        sum = _mm256_fmadd_ps(_mm256_set1_ps(y[b].d * h2f(x[b].d)), _mm256_cvtepi32_ps(total), sum);
    }
    *out = hsum_iq2xs(sum);
}

// A verification group must give the same answer as the corresponding
// one-token products even at the 2-use XS and 5-use XXS switch points.
#if STRATA_POLY_IQ8_VNNI
const Dsv41Dots ds41_scalar_order_vnni = {
#else
const Dsv41Dots ds41_scalar_order_avx2 = {
#endif
    ds41_iq1m_one<false>, ds41_iq1m_rows<false>, iq2_dispatch<true, true>, iq2_dispatch<false, true>
};
#if STRATA_POLY_IQ8_VNNI
extern const Dsv41Dots ds41_fast_vnni = {
#else
extern const Dsv41Dots ds41_fast_avx2 = {
#endif
    ds41_iq1m_one<false>, ds41_iq1m_rows<false>, iq2_dispatch<true, true, false, true>,
    iq2_dispatch<false, true, false, true>
};
#if STRATA_POLY_IQ8_VNNI
extern const Dsv41Dots ds41_gather_vnni = {
#else
extern const Dsv41Dots ds41_gather_avx2 = {
#endif
    ds41_iq1m_one<true>, ds41_iq1m_rows<true>, iq2_dispatch<true, true, true>, iq2_dispatch<false, true, true>
};
#endif
}  // namespace strata::poly::detail
#endif  // STRATA_POLY_HAVE_CPU_IQ8

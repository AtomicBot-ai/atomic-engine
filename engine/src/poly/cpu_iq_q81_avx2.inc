// Included by the AVX2 and AVX-VNNI translation units. Mirrors the IQ dot products and 32-lane
// reduction in kernels/cuda/iq_kernels.cu for x86 CPU misses.
#include "cpu_iq_q81.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace strata::poly::detail {
namespace {

#if !STRATA_POLY_IQ8_VNNI
// CUDA roundf rounds half away from zero. Adding 0.5 before truncation would
// also round the representable float immediately below 0.5 up to one.
inline __m256i quant_codes(__m256 x, __m256 d) {
    const __m256 q = _mm256_div_ps(x, d);
    const __m256 mag = _mm256_min_ps(_mm256_set1_ps(127.f), _mm256_andnot_ps(_mm256_set1_ps(-0.f), q));
    const __m256 base = _mm256_floor_ps(mag);
    const __m256 up = _mm256_cmp_ps(_mm256_sub_ps(mag, base), _mm256_set1_ps(0.5f), _CMP_GE_OQ);
    const __m256i codes = _mm256_sub_epi32(_mm256_cvttps_epi32(base), _mm256_castps_si256(up));
    const __m256i sign = _mm256_srai_epi32(_mm256_castps_si256(q), 31);
    return _mm256_sub_epi32(_mm256_xor_si256(codes, sign), sign);
}

template<bool ExactDivision = false>
inline void quant_group(const float* x, float& scale, int8_t* dst) {
    const __m256 a = _mm256_loadu_ps(x), b = _mm256_loadu_ps(x + 8);
    const __m256 c = _mm256_loadu_ps(x + 16), d = _mm256_loadu_ps(x + 24);
    const auto mag = [](__m256 v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.f), v); };
    const __m256 m = _mm256_max_ps(_mm256_max_ps(mag(a), mag(b)), _mm256_max_ps(mag(c), mag(d)));
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
    const float step = std::min(ExactDivision ? amax / 127.f : amax * (1.f / 127.f), 65504.f);
    const __m128i half_step = _mm_cvtps_ph(_mm_set_ss(step), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    scale = h2f(static_cast<uint16_t>(_mm_cvtsi128_si32(half_step)));
    const __m256 div = _mm256_set1_ps(step > 0.f ? step : 1.f);
    const __m256i ab = _mm256_packs_epi32(quant_codes(a, div), quant_codes(b, div));
    const __m256i cd = _mm256_packs_epi32(quant_codes(c, div), quant_codes(d, div));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), order));
}

#endif

// CUDA divides signed integer partial sums before applying the floating point scale.
template <int Bits>
inline __m256i div_trunc(__m256i v) {
    const __m256i bias = _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 32 - Bits);
    return _mm256_srai_epi32(_mm256_add_epi32(v, bias), Bits);
}

template <int Type>
inline void iq_group(const uint8_t* w, int g, __m256i& grid, __m256i& signs) {
    if constexpr (Type == 17) {
        const uint8_t* q = w + 2 + 8 * g;
        const int a = u16_le(q), b = u16_le(q + 2), c = u16_le(q + 4), d = u16_le(q + 6);
        grid = _mm256_set_epi64x(iq2xs_grid[d & 511], iq2xs_grid[c & 511], iq2xs_grid[b & 511], iq2xs_grid[a & 511]);
        signs = _mm256_set_epi64x(kEvenSigns.v[d >> 9], kEvenSigns.v[c >> 9], kEvenSigns.v[b >> 9], kEvenSigns.v[a >> 9]);
    } else {
        __m256i unused;
        Fmt32<Type>::decode(w, g / 2, g % 2, grid, signs, unused);
    }
}

// Do not look up an IQ2_S codebook entry for eight zero activation codes.
// A missing octet contributes zero before integer scaling and truncation.
inline __m256i sparse_iq2s_grid(const uint8_t* w, int g, unsigned bits) {
    const uint8_t* q = w + 2 + g*4;
    unsigned h = w[66+g];
    return _mm256_set_epi64x(
        bits & 8 ? static_cast<long long>(iq2s_grid[q[3] | ((h << 2) & 768)]) : 0,
        bits & 4 ? static_cast<long long>(iq2s_grid[q[2] | ((h << 4) & 768)]) : 0,
        bits & 2 ? static_cast<long long>(iq2s_grid[q[1] | ((h << 6) & 768)]) : 0,
        bits & 1 ? static_cast<long long>(iq2s_grid[q[0] | ((h << 8) & 768)]) : 0);
}

template<int Type>
constexpr int iq_block_bytes() {
    if constexpr (Type == 17) return sizeof(block_iq2_xs);
    else return Fmt32<Type>::bytes;
}

template <int Type, int M, bool Sparse = false, int Blocks = 0>
void iq_tile(int n, float* out, const uint8_t* w, const void* const* a, const uint8_t* live = nullptr) {
    constexpr int bytes = iq_block_bytes<Type>();
    __m256 acc[M][4] = {};
    for (int i = 0; i < (Blocks ? Blocks : n / 256); ++i, w += bytes) {
        __m256i lo, hi;
        if constexpr (Type == 16) {
            // The high nibble of each second word selects the odd Q2 scale.
            auto index = _mm256_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15);
            auto words = _mm256_i32gather_epi32(reinterpret_cast<const int*>(w + 2), index, 4);
            lo = _mm256_or_si256(_mm256_srli_epi32(words, 27), _mm256_set1_epi32(1));
        } else if constexpr (Type == 21) {
            // IQ3_S packs two odd multipliers per byte, one per 32 values.
            uint32_t packed = u32_le(w + 106);
            __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
            __m256i nibble = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(packed), shifts),
                                              _mm256_set1_epi32(15));
            lo = _mm256_or_si256(_mm256_slli_epi32(nibble, 1), _mm256_set1_epi32(1));
        } else if constexpr (Type == 18) {
            lo = _mm256_srli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 66)), 28);
        } else {
            const __m256i sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + bytes - 8)));
            lo = _mm256_and_si256(sc, _mm256_set1_epi32(15));
            hi = _mm256_srli_epi32(sc, 4);
        }
        // Each group contributes two 16-value sums. Decode once for all M uses.
        __m256i half[M][2];
        for (int j = 0; j < 2; ++j) {
            __m256i parts[M][4];
            for (int k = 0; k < 4; ++k) {
                __m256i grid, signs;
                const int g = 4 * j + k;
                if constexpr (Sparse) {
                    static_assert(Type == 22);
                    unsigned bits = live[i*8+g];
                    if (!bits) {
                        for (int t = 0; t < M; ++t) parts[t][k] = _mm256_setzero_si256();
                        continue;
                    }
                    if (bits == 15) iq_group<22>(w, g, grid, signs);
                    else {
                        grid = sparse_iq2s_grid(w, g, bits);
                        signs = sgn_vec(u32_le(w + 34 + g*4));
                    }
                } else iq_group<Type>(w, g, grid, signs);
                for (int t = 0; t < M; ++t) {
                    const auto& x = static_cast<const IqQ81Block*>(a[t])[i];
                    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.qs + g * 32));
                    const __m256i signed_q = _mm256_sign_epi8(q, signs);
#if STRATA_POLY_IQ8_VNNI
                    // Unsigned magnitudes and signed Q8_1 codes. Each dword
                    // still contains exactly four products as in the AVX2 path.
                    parts[t][k] = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), grid, signed_q);
#else
                    const __m256i v = _mm256_maddubs_epi16(grid, signed_q);
                    parts[t][k] = _mm256_madd_epi16(v, _mm256_set1_epi16(1));
#endif
                }
            }
            for (int t = 0; t < M; ++t) {
                const auto* p = parts[t];
                half[t][j] = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
            }
        }
        const __m256 dw = _mm256_set1_ps(h2f(u16_le(w)));
        for (int t = 0; t < M; ++t) {
            const auto& x = static_cast<const IqQ81Block*>(a[t])[i];
            const __m256i u = _mm256_permute2x128_si256(half[t][0], half[t][1], 0x20);
            const __m256i v = _mm256_permute2x128_si256(half[t][0], half[t][1], 0x31);
            const __m256i total = _mm256_add_epi32(u, v);
            __m256i dot;
            if constexpr (Type == 16) {
                dot = div_trunc<3>(_mm256_mullo_epi32(total, lo));
            } else if constexpr (Type == 21) {
                dot = _mm256_mullo_epi32(total, lo);
            } else if constexpr (Type == 18) {
                dot = div_trunc<1>(_mm256_add_epi32(_mm256_mullo_epi32(total, lo), div_trunc<1>(total)));
            } else {
                const __m256i scaled = _mm256_add_epi32(_mm256_mullo_epi32(u, lo), _mm256_mullo_epi32(v, hi));
                dot = div_trunc<2>(_mm256_add_epi32(scaled, div_trunc<1>(total)));
            }
            const __m256 scale = _mm256_mul_ps(dw, _mm256_loadu_ps(x.scale));
            acc[t][i & 3] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dot), acc[t][i & 3]);
        }
    }
    for (int t = 0; t < M; ++t) {
        // Match the warp's XOR 16, 8, 4, 2, 1 order even for a two-block down projection.
        const auto* s = acc[t];
        out[t] = hsum_iq2xs(_mm256_add_ps(_mm256_add_ps(s[0], s[2]), _mm256_add_ps(s[1], s[3])));
    }
}

template<bool Sparse>
void nano_iq2s_dot(int n, int rows, float* out, const void* w, const void* const* a, const uint8_t* live) {
    const auto* row = static_cast<const uint8_t*>(w);
    if (rows == 1) return iq_tile<22, 1, Sparse>(n, out, row, a, live);
    for (; rows >= 4; rows -= 4, out += 4, a += 4) iq_tile<22, 4, Sparse>(n, out, row, a, live);
    if (rows >= 2) {
        iq_tile<22, 2, Sparse>(n, out, row, a, live);
        rows -= 2;
        out += 2;
        a += 2;
    }
    if (rows) iq_tile<22, 1, Sparse>(n, out, row, a, live);
}

template<bool Sparse>
void nano_iq2s_tile(int n, int rows, float* out, int pitch, const void* w, const void* const* a, const uint8_t* live) {
    const auto* row = static_cast<const uint8_t*>(w);
    const int stride = n/256 * Fmt32<22>::bytes;
    // One dispatch per CPU task instead of per dot. The common single-token
    // projections have fixed widths and need no temporary output transpose.
    if (rows == 1) {
        if (n == 768) {
            for (int k = 0; k < NanoIq2sTile; ++k)
                iq_tile<22, 1, Sparse, 3>(n, out+k, row+k*stride, a, live);
        } else {
            assert(n == 4096);
            for (int k = 0; k < NanoIq2sTile; ++k)
                iq_tile<22, 1, Sparse, 16>(n, out+k, row+k*stride, a, live);
        }
        return;
    }
    assert(rows <= 5);
    for (int k = 0; k < NanoIq2sTile; ++k) {
        float values[5];
        nano_iq2s_dot<Sparse>(n, rows, values, row+k*stride, a, live);
        for (int t = 0; t < rows; ++t) out[t*pitch+k] = values[t];
    }
}
}  // namespace

#if STRATA_POLY_IQ8_VNNI
void nano_iq2s_vnni(int n, int rows, float* out, int pitch, const void* w, const void* const* a, const uint8_t* live) {
    if (live) nano_iq2s_tile<true>(n, rows, out, pitch, w, a, live);
    else nano_iq2s_tile<false>(n, rows, out, pitch, w, a, nullptr);
}
#else
void nano_iq2s_avx2(int n, int rows, float* out, int pitch, const void* w, const void* const* a, const uint8_t* live) {
    if (live) nano_iq2s_tile<true>(n, rows, out, pitch, w, a, live);
    else nano_iq2s_tile<false>(n, rows, out, pitch, w, a, nullptr);
}

int nano_iq2s_mask(int n, int rows, const void* const* a, uint8_t* live) {
    int skipped = 0;
    for (int i = 0; i < n/256; ++i) {
        for (int g = 0; g < 8; ++g) {
            __m256i all = _mm256_setzero_si256();
            for (int t = 0; t < rows; ++t) {
                const auto* q = static_cast<const IqQ81Block*>(a[t])[i].qs + g*32;
                all = _mm256_or_si256(all, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)));
            }
            const auto eq = _mm256_cmpeq_epi64(all, _mm256_setzero_si256());
            int mask = _mm256_movemask_pd(_mm256_castsi256_pd(eq));
            live[i*8+g] = static_cast<uint8_t>(mask ^ 15);
            skipped += (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + (mask >> 3);
        }
    }
    return skipped;
}

// Two CUDA lanes handle one MXFP4 block. Lane 0 takes codes 0..7
// and 16..23, lane 1 takes the other halves. Keep the two integer
// sums separate until the final warp reduction.
static inline __m128i mx_partials(const uint8_t* w, const int8_t* x) {
    const auto table = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const auto codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w+1));
    const auto split = _mm256_set_m128i(_mm_srli_epi16(codes, 4), codes);
    const auto v = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table),
                                       _mm256_and_si256(split, _mm256_set1_epi8(15)));
    const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(v, q));
    const auto sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    return _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
}

// Four blocks yield eight adjacent lanes of native_mmvq_slots_kernel.
// The down projection takes two iterations per warp, the up takes one.
static inline __m256 mx_accumulate(__m256 acc, const uint8_t* w, const IqQ81Block* x, int block) {
    const auto& a = x[block/8];
    const int g = block%8;
    const auto* q = a.qs + 32*g;
    const auto lo = _mm_hadd_epi32(mx_partials(w, q), mx_partials(w+17, q+32));
    const auto hi = _mm_hadd_epi32(mx_partials(w+34, q+64), mx_partials(w+51, q+96));
    const auto dots = _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
    const auto e = _mm_setr_epi32(w[0], w[17], w[34], w[51]);
    const auto bits = _mm_max_epi32(_mm_slli_epi32(e, 23), _mm_set1_epi32(0x00400000));
    const auto dw = _mm_mul_ps(_mm_castsi128_ps(bits), _mm_set1_ps(0.5f));
    const auto scale = _mm_mul_ps(dw, _mm_loadu_ps(a.scale+g));
    return _mm256_fmadd_ps(_mm256_set_m128(_mm_unpackhi_ps(scale, scale), _mm_unpacklo_ps(scale, scale)),
                           dots, acc);
}

void nano_mxfp4_avx2(int n, int rows, float* out, int pitch, const void* weights, const void* const* a) {
    assert(n == 768 || n == 4096);
    const int blocks = n/32;
    auto* w = static_cast<const uint8_t*>(weights);
    for (int k = 0; k < NanoIq2sTile; ++k, w += blocks*17) {
        for (int t = 0; t < rows; ++t) {
            auto* x = static_cast<const IqQ81Block*>(a[t]);
            __m256 warp[4]{};
            for (int b = 0; b < std::min(blocks, 64); b += 4) {
                auto v = mx_accumulate(_mm256_setzero_ps(), w+b*17, x, b);
                if (blocks > 64) v = mx_accumulate(v, w+(b+64)*17, x, b+64);
                const int lane = (b/4)%4;
                warp[lane] = _mm256_add_ps(warp[lane], v);
            }
            const auto even = _mm256_add_ps(warp[0], warp[2]);
            const auto odd = _mm256_add_ps(warp[1], warp[3]);
            out[t*pitch+k] = hsum_iq2xs(_mm256_add_ps(even, odd));
        }
    }
}

// K-quant cold experts use the same lane assignment and floating-point
// reduction as Q4KTraits/Q6KTraits in native_mmvq_slots_kernel.
static inline __m256i sums4(__m256i mag, __m256i signed_values) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(mag, signed_values), _mm256_set1_epi16(1));
}

static inline __m128 q4k_scaled(__m256i dots, int scale) {
    auto pairs = _mm_add_epi32(_mm256_castsi256_si128(dots), _mm256_extracti128_si256(dots, 1));
    return _mm_cvtepi32_ps(_mm_mullo_epi32(pairs, _mm_set1_epi32(scale)));
}

static float nano_q4k_dot(int blocks, const uint8_t* w, const IqQ81Block* x) {
    __m128 lanes[32]{};
    for (int b = 0; b < blocks; ++b, w += 144) {
        const auto d = _mm_set1_ps(h2f(u16_le(w)));
        const auto dm = _mm_set1_ps(h2f(u16_le(w+2)));
        const uint8_t* s = w+4;
        for (int g = 0; g < 4; ++g) {
            const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+16+32*g));
            __m128 sd = _mm_setzero_ps(), sm = _mm_setzero_ps();
            for (int i = 0; i < 2; ++i) {
                int j = 2*g+i;
                int sc = j < 4 ? s[j]&63 : (s[j+4]&15) | ((s[j-4]>>6)<<4);
                int mn = j < 4 ? s[j+4]&63 : (s[j+4]>>4) | ((s[j]>>6)<<4);
                const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs+32*j));
                const auto q = _mm256_and_si256(i ? _mm256_srli_epi16(v, 4) : v, _mm256_set1_epi8(15));
                const auto dx = _mm_set1_ps(x[b].scale[j]);
                sd = _mm_fmadd_ps(dx, q4k_scaled(sums4(q, a), sc), sd);
                sm = _mm_fmadd_ps(dx, q4k_scaled(sums4(_mm256_set1_epi8(1), a), mn), sm);
            }
            auto& lane = lanes[(b%8)*4+g];
            lane = _mm_add_ps(lane, _mm_fmsub_ps(d, sd, _mm_mul_ps(dm, sm)));
        }
    }
    for (int i = 8; i < 32; ++i) lanes[i%8] = _mm_add_ps(lanes[i%8], lanes[i]);
    for (int n = 4; n; n /= 2)
        for (int i = 0; i < n; ++i) lanes[i] = _mm_add_ps(lanes[i], lanes[i+n]);
    auto v = _mm_add_ps(lanes[0], _mm_movehl_ps(lanes[0], lanes[0]));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));
}

static float nano_q6k_dot(int blocks, const uint8_t* w, const IqQ81Block* x) {
    __m256 lanes[16]{};
    for (int b = 0; b < blocks; ++b, w += 210) {
        const auto d = _mm256_set1_ps(h2f(u16_le(w+208)));
        const auto* scales = reinterpret_cast<const int8_t*>(w+192);
        for (int g = 0; g < 4; ++g) {
            const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+32*g));
            auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+128+32*(g/2)));
            if (g%2) hi = _mm256_srli_epi16(hi, 2);
            const auto high = _mm256_and_si256(_mm256_slli_epi16(hi, 4), _mm256_set1_epi8(0x30));
            const auto qlo = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi8(15)), high);
            const auto qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), _mm256_set1_epi8(15)),
                                             _mm256_and_si256(hi, _mm256_set1_epi8(0x30)));
            __m256 sum = _mm256_setzero_ps();
            for (int i = 0; i < 2; ++i) {
                const int j = 4*(g/2) + g%2 + 2*i;
                const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs+32*j));
                const auto q = _mm256_sub_epi8(i ? qhi : qlo, _mm256_set1_epi8(32));
                const auto dots = sums4(_mm256_abs_epi8(a), _mm256_sign_epi8(q, a));
                const auto sc = _mm256_set_m128i(_mm_set1_epi32(scales[2*j+1]), _mm_set1_epi32(scales[2*j]));
                const auto term = _mm256_cvtepi32_ps(_mm256_mullo_epi32(dots, sc));
                sum = _mm256_fmadd_ps(_mm256_set1_ps(x[b].scale[j]), term, sum);
            }
            auto& lane = lanes[(b%4)*4+g];
            lane = _mm256_fmadd_ps(d, sum, lane);
        }
    }
    for (int i = 4; i < 16; ++i) lanes[i%4] = _mm256_add_ps(lanes[i%4], lanes[i]);
    return hsum_iq2xs(_mm256_add_ps(_mm256_add_ps(lanes[0], lanes[2]), _mm256_add_ps(lanes[1], lanes[3])));
}

void nano_k_avx2(int type, int n, int rows, float* out, int pitch, const void* weights, const void* const* a) {
    assert((type == 12 || type == 14) && (n == 768 || n == 4096));
    const int blocks = n/256;
    auto* w = static_cast<const uint8_t*>(weights);
    for (int k = 0; k < NanoIq2sTile; ++k, w += blocks*(type == 12 ? 144 : 210)) {
        for (int t = 0; t < rows; ++t) {
            auto* x = static_cast<const IqQ81Block*>(a[t]);
            out[t*pitch+k] = type == 12 ? nano_q4k_dot(blocks, w, x) : nano_q6k_dot(blocks, w, x);
        }
    }
}

void nano_activate_q81(float* tile, IqQ81Block& block, int group) {
    // Match the small-argument polynomial and FMA order emitted for the
    // CUDA 13.0 activation kernel. A one-ulp change can move a Q8_1 code.
    for (int k = 0; k < 32; k += 8) {
        const __m256 x = _mm256_max_ps(_mm256_loadu_ps(tile+k), _mm256_setzero_ps());
        const __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(1.f/16.f));
        const __m256 zz = _mm256_mul_ps(z, z);
        __m256 p = _mm256_fmadd_ps(zz, _mm256_set1_ps(0x1.01e104p-6f), _mm256_set1_ps(-0x1.ac795cp-5f));
        p = _mm256_fmadd_ps(p, zz, _mm256_set1_ps(0x1.10b282p-3f));
        p = _mm256_fmadd_ps(p, zz, _mm256_set1_ps(-0x1.5553dap-2f));
        p = _mm256_fmadd_ps(_mm256_mul_ps(p, zz), z, z);
        const __m256 a = _mm256_mul_ps(_mm256_set1_ps(16.f), p);
        const int large = _mm256_movemask_ps(_mm256_cmp_ps(z, _mm256_set1_ps(0.6f), _CMP_GE_OQ));
        if (!large) {
            _mm256_storeu_ps(tile+k, _mm256_mul_ps(a, a));
        } else {
            // CUDA uses approximate hardware exp2/reciprocal in this range.
            alignas(32) float values[8];
            _mm256_store_ps(values, a);
            for (int i = 0; i < 8; ++i) {
                float v = (large & (1<<i)) ? 16.f*std::tanh(tile[k+i]*(1.f/16.f)) : values[i];
                tile[k+i] = v*v;
            }
        }
    }
    quant_group<true>(tile, block.scale[group], block.qs + group*32);
}

void quantize_iq_q81(const float* x, void* dst, int64_t n) {
    assert(n % 256 == 0);
    auto* y = static_cast<IqQ81Block*>(dst);
    for (int64_t i = 0; i < n / 256; ++i)
        for (int g = 0; g < 8; ++g) quant_group(x + i * 256 + g * 32, y[i].scale[g], y[i].qs + g * 32);
}

template <int Type>
void iq_q81_one(int n, float* out, const void* w, const void* a) {
    iq_tile<Type, 1>(n, out, static_cast<const uint8_t*>(w), &a);
}

template <int Type>
void iq_q81_rows(int n, int rows, float* out, const void* w, const void* const* a) {
    const auto* row = static_cast<const uint8_t*>(w);
    for (; rows >= 4; rows -= 4, out += 4, a += 4) iq_tile<Type, 4>(n, out, row, a);
    if (rows >= 2) {
        iq_tile<Type, 2>(n, out, row, a);
        rows -= 2;
        out += 2;
        a += 2;
    }
    if (rows) iq_tile<Type, 1>(n, out, row, a);
}

#define STRATA_INSTANTIATE_IQ_Q81(T) \
    template void iq_q81_rows<T>(int, int, float*, const void*, const void* const*); \
    template void iq_q81_one<T>(int, float*, const void*, const void*)
STRATA_INSTANTIATE_IQ_Q81(17);
STRATA_INSTANTIATE_IQ_Q81(18);
STRATA_INSTANTIATE_IQ_Q81(21);
STRATA_INSTANTIATE_IQ_Q81(22);
#undef STRATA_INSTANTIATE_IQ_Q81
#endif
}  // namespace strata::poly::detail

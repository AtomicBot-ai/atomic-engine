// AVX-VNNI, dispatched only on compatible CPUs. One lane per output,
// one decode of each group for the whole speculative window.
#include "muse_cpu.hpp"
#include "strata/quant/types.hpp"
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVXVNNI__)
#define __AVXVNNI__ 1
#endif
#include <immintrin.h>
#include <cstring>
#include <stdexcept>
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

namespace strata::poly::muse {
namespace {
float half_float(const uint8_t* p) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(p[0] | (int(p[1]) << 8))));
}
}

void pack(Tile* dst, const uint8_t* w, int width, int first, int end) {
    const int blocks = width / 256;
    for (int r = first; r < end; r += 8) {
        for (int b = 0; b < blocks; ++b) {
            Tile& tile = dst[size_t(r / 8) * blocks + b];
            for (int lane = 0; lane < 8; ++lane) {
                const uint8_t* p = w + (size_t(r + lane) * blocks + b) * 136;
                tile.base[lane] = half_float(p);
                const int hi = p[2] | (int(p[3]) << 8);
                for (int g = 0; g < 8; ++g) {
                    int lo = (p[4 + g/2] >> (4 * (g%2))) & 15;
                    tile.scale[g][lane] = int8_t(lo + 16 * ((hi >> (2*g)) & 3) - 32);
                    for (int j = 0; j < 4; ++j)
                        std::memcpy(tile.codes[g][j] + lane * 4, p + 8 + g * 16 + j * 4, 4);
                }
            }
        }
    }
}

void prepare(Input* dst, const uint8_t* q81, int groups) {
    for (int g = 0; g < groups; ++g, q81 += 36) {
        auto& x = dst[g];
        x.scale = half_float(q81);
        std::memcpy(x.words, q81 + 4, 32);
        // VPDPBUSD wants unsigned weights. Cancel the offset exactly before
        // scaling. CUDA's stored half sum is a sum of unquantized inputs.
        int sum = 0;
        for (int i = 0; i < 32; ++i) sum += int(int8_t(q81[4+i]));
        x.bias = -128 * sum;
    }
}

template<int N>
static void product(const Tile* w, const Input* x, float* y, int width, int channels, int first, int end) {
    const int groups = width / 32;
    const auto lut = _mm256_xor_si256(_mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl))), _mm256_set1_epi8(-128));
    const auto mask = _mm256_set1_epi8(15);
    for (int r = first; r < end; r += 8) {
        __m256 acc[N]{};
        const Tile* row = w + size_t(r / 8) * (groups / 8);
        for (int g = 0; g < groups; ++g) {
            const auto& t = row[g / 8];
            __m256i dots[N];
            for (int k = 0; k < N; ++k) dots[k] = _mm256_set1_epi32(x[k * groups + g].bias);
            for (int j = 0; j < 4; ++j) {
                const auto q = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.codes[g%8][j]));
                const auto lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, mask));
                const auto hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), mask));
                for (int k = 0; k < N; ++k) {
                    const auto& a = x[k * groups + g];
                    dots[k] = _mm256_dpbusd_avx_epi32(dots[k], lo, _mm256_set1_epi32(a.words[j]));
                    dots[k] = _mm256_dpbusd_avx_epi32(dots[k], hi, _mm256_set1_epi32(a.words[j+4]));
                }
            }
            const auto sub = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(t.scale[g%8])));
            const auto scales = _mm256_mul_ps(_mm256_cvtepi32_ps(sub), _mm256_load_ps(t.base));
            for (int k = 0; k < N; ++k) {
                auto scale = _mm256_mul_ps(scales, _mm256_set1_ps(x[k * groups + g].scale));
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[k]), scale, acc[k]);
            }
        }
        for (int k = 0; k < N; ++k) _mm256_storeu_ps(y + k * channels + r, acc[k]);
    }
}

void mul(const Tile* w, const Input* x, float* y, int width, int channels, int n, int first, int end) {
    // Four rows keep the dot accumulators and running sums in registers.
    while (n >= 4) {
        product<4>(w,x,y,width,channels,first,end);
        n -= 4; x += 4 * (width / 32); y += 4 * channels;
    }
    if (n == 3) product<3>(w,x,y,width,channels,first,end);
    if (n == 2) product<2>(w,x,y,width,channels,first,end);
    if (n == 1) product<1>(w,x,y,width,channels,first,end);
}
} // namespace strata::poly::muse

namespace strata::poly::muse {

void prepare_native(detail::IqQ81Block* x, Sums* sums, const uint8_t* src, int blocks) {
    for (int b = 0; b < blocks; ++b) {
        for (int g = 0; g < 8; ++g, src += 36) {
            x[b].scale[g] = half_float(src);
            auto* q = x[b].qs + 32*g;
            std::memcpy(q, src+4, 32);
            if (sums) {
                int lo = 0, hi = 0;
                for (int j = 0; j < 16; ++j) { lo += q[j]; hi += q[j+16]; }
                sums[b].lower[g] = lo;
                sums[b].upper[g] = hi;
            }
        }
    }
}

namespace {
inline __m256i load32(const void* p) {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

// Restore the 32 unsigned codes of one group, shared by up to four tokens.
template<int Type>
inline __m256i k_codes(const uint8_t* w, int g) {
    if constexpr (Type == 10) {
        const auto q = load32(w + 16 + 32*(g/4));
        return _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2*(g%4))), _mm256_set1_epi8(3));
    } else if constexpr (Type == 14) {
        const auto q = load32(w + 64*(g/4) + 32*(g%2));
        const auto h = load32(w + 128 + 32*(g/4));
        const auto low = _mm256_and_si256((g & 2) ? _mm256_srli_epi16(q,4) : q, _mm256_set1_epi8(15));
        const auto hi = _mm256_and_si256(_mm256_srl_epi16(h, _mm_cvtsi32_si128(2*(g%4))), _mm256_set1_epi8(3));
        return _mm256_or_si256(low, _mm256_slli_epi16(hi,4));
    } else {
        const auto q = load32(w + (Type == 13 ? 48 : 16) + 32*(g/2));
        auto codes = _mm256_and_si256((g & 1) ? _mm256_srli_epi16(q,4) : q, _mm256_set1_epi8(15));
        if constexpr (Type == 13) {
            const auto bits = _mm256_srl_epi16(load32(w+16), _mm_cvtsi32_si128(g));
            const auto high = _mm256_and_si256(bits, _mm256_set1_epi8(1));
            codes = _mm256_or_si256(codes, _mm256_slli_epi16(high,4));
        }
        return codes;
    }
}

inline __m256i dot4(__m256i a, __m256i b, __m256i c, __m256i d) {
    // Each 128-bit half now holds four 16-element partial sums.
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a,b), _mm256_hadd_epi32(c,d));
}
inline __m256i expand(const uint8_t* p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}
inline __m256i k_scales(const uint8_t* p, bool minimum) {
    // Q4_K and Q5_K store sixteen six-bit factors in twelve bytes.
    const auto head = expand(p + (minimum ? 4 : 0));
    const auto tail = expand(p + 4);
    const auto low = _mm256_and_si256(head, _mm256_set1_epi32(63));
    const auto high = _mm256_slli_epi32(_mm256_srli_epi32(head, 6), 4);
    const auto nibble = minimum ? _mm256_srli_epi32(tail,4) : _mm256_and_si256(tail,_mm256_set1_epi32(15));
    return _mm256_blend_epi32(low, _mm256_or_si256(_mm256_permute2x128_si256(high, high, 0), nibble), 0xf0);
}

template<int Type, int M>
void k_rows(const uint8_t* w, const detail::IqQ81Block* x, const Sums* sums, float* y,
            int blocks, int channels, int first, int end) {
    constexpr size_t bytes = Type == 10 ? 84 : Type == 12 ? 144 : Type == 13 ? 176 : 210;
    for (int r = first; r < end; ++r) {
        __m256 acc[M]{};
        auto* p = w + size_t(r)*blocks*bytes;
        for (int b = 0; b < blocks; ++b, p += bytes) {
            __m256i half[M][2];
            for (int h = 0; h < 2; ++h) {
                __m256i dots[M][4];
                for (int j = 0; j < 4; ++j) {
                    const int g = h*4+j;
                    const auto codes = k_codes<Type>(p,g);
                    for (int t = 0; t < M; ++t)
                        dots[t][j] = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), codes,
                                                              load32(x[t*blocks+b].qs + 32*g));
                }
                for (int t = 0; t < M; ++t)
                    half[t][h] = dot4(dots[t][0], dots[t][1], dots[t][2], dots[t][3]);
            }
            const auto d = _mm256_set1_ps(half_float(p + (Type == 10 ? 80 : Type == 14 ? 208 : 0)));
            for (int t = 0; t < M; ++t) {
                const auto lo = _mm256_permute2x128_si256(half[t][0], half[t][1], 0x20);
                const auto hi = _mm256_permute2x128_si256(half[t][0], half[t][1], 0x31);
                const auto& s = sums[t*blocks+b];
                const auto sl = load32(s.lower), sh = load32(s.upper);
                __m256i dot, minimum;
                if constexpr (Type == 14) {
                    const auto sc = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+192)));
                    const auto a = _mm256_srai_epi32(_mm256_slli_epi32(sc,24),24);
                    const auto c = _mm256_srai_epi32(sc,8);
                    dot = _mm256_add_epi32(_mm256_mullo_epi32(a,_mm256_sub_epi32(lo,_mm256_slli_epi32(sl,5))),
                                           _mm256_mullo_epi32(c,_mm256_sub_epi32(hi,_mm256_slli_epi32(sh,5))));
                } else if constexpr (Type == 10) {
                    const auto sc = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
                    const auto mask = _mm256_set1_epi32(15);
                    const auto a = _mm256_and_si256(sc, mask);
                    const auto c = _mm256_and_si256(_mm256_srli_epi32(sc,8), mask);
                    const auto ml = _mm256_and_si256(_mm256_srli_epi32(sc,4), mask);
                    const auto mh = _mm256_srli_epi32(sc,12);
                    dot = _mm256_add_epi32(_mm256_mullo_epi32(lo,a), _mm256_mullo_epi32(hi,c));
                    minimum = _mm256_add_epi32(_mm256_mullo_epi32(sl,ml), _mm256_mullo_epi32(sh,mh));
                } else {
                    dot = _mm256_mullo_epi32(_mm256_add_epi32(lo,hi), k_scales(p+4,false));
                    minimum = _mm256_mullo_epi32(_mm256_add_epi32(sl,sh), k_scales(p+4,true));
                }
                auto weighted = _mm256_mul_ps(d, _mm256_cvtepi32_ps(dot));
                if constexpr (Type != 14) {
                    const auto dm = _mm256_set1_ps(half_float(p + (Type == 10 ? 82 : 2)));
                    weighted = _mm256_fnmadd_ps(dm, _mm256_cvtepi32_ps(minimum), weighted);
                }
                acc[t] = _mm256_fmadd_ps(weighted, _mm256_loadu_ps(x[t*blocks+b].scale), acc[t]);
            }
        }
        for (int t = 0; t < M; ++t) {
            auto v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t],1));
            v = _mm_add_ps(v, _mm_movehl_ps(v,v));
            y[t*channels+r] = _mm_cvtss_f32(_mm_add_ss(v,_mm_movehdup_ps(v)));
        }
    }
}

template<int Type>
void k_product(const uint8_t* w, const detail::IqQ81Block* x, const Sums* sums, float* y,
               int width, int channels, int n, int first, int end) {
    const int blocks = width / 256;
    while (n >= 4) {
        k_rows<Type,4>(w,x,sums,y,blocks,channels,first,end);
        x += 4*blocks; sums += 4*blocks; y += 4*channels; n -= 4;
    }
    if (n == 3) k_rows<Type,3>(w,x,sums,y,blocks,channels,first,end);
    if (n == 2) k_rows<Type,2>(w,x,sums,y,blocks,channels,first,end);
    if (n == 1) k_rows<Type,1>(w,x,sums,y,blocks,channels,first,end);
}
} // namespace

void mul_native(int type, const uint8_t* w, const detail::IqQ81Block* x, const Sums* sums,
                float* y, int width, int channels, int n, int first, int end) {
    switch (type) {
        case 10: return k_product<10>(w,x,sums,y,width,channels,n,first,end);
        case 12: return k_product<12>(w,x,sums,y,width,channels,n,first,end);
        case 13: return k_product<13>(w,x,sums,y,width,channels,n,first,end);
        case 14: return k_product<14>(w,x,sums,y,width,channels,n,first,end);
    }
    const size_t stride = quant::row_bytes(type, width);
    detail::dense_iq_q81_vnni(type, width, n, y+first, channels, end-first, w + size_t(first)*stride, x);
}
} // namespace strata::poly::muse

namespace strata::poly::muse {
template<int N>
static void prepare_iq_rows(IqInput* dst, const uint8_t* src, int blocks) {
    for (int k = 0; k < N; ++k) for (int b = 0; b < blocks; ++b) {
        auto& t = dst[b*N+k];
        for (int g = 0; g < 8; ++g, src += 36) {
            t.scale[g] = half_float(src);
            for (int j = 0; j < 8; ++j)
                std::memcpy(t.words[j]+4*g, src+4+4*j, 4);
        }
        // VNNI multiplies unsigned weights by signed activations. Cancel
        // the lookup table's +128 separately for each 16-value scale.
        for (int h = 0; h < 2; ++h) {
            auto bias = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j)
                bias = _mm256_dpbusd_avx_epi32(bias, _mm256_set1_epi8(-128),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(t.words[h*4+j])));
            _mm256_store_si256(reinterpret_cast<__m256i*>(t.bias[h]), _mm256_sub_epi32(_mm256_setzero_si256(), bias));
        }
    }
}

void prepare_iq(IqInput* dst, const uint8_t* src, int blocks) {
    prepare_iq_rows<1>(dst, src, blocks);
}

void prepare_iq2_8(IqInput* dst, const uint8_t* src, int blocks_per_row) {
    prepare_iq_rows<8>(dst, src, blocks_per_row);
}

// Four adjacent XXS output rows reuse a hot 8-token input block (2.75 KiB).
// Keep eight independent VNNI chains. The first bias contains the sum of
// both half-block biases, valid only for XXS with its single integer scale.
void prepare_xxs8(IqInput* dst, const uint8_t* src, int blocks) {
    prepare_iq_rows<8>(dst, src, blocks);
    for (int i = 0; i < 8 * blocks; ++i) {
        auto* p = reinterpret_cast<__m256i*>(dst[i].bias);
        _mm256_store_si256(p, _mm256_add_epi32(_mm256_load_si256(p), _mm256_load_si256(p+1)));
    }
}

void pack_compact(int type, CompactIq2Tile* dst, const uint8_t* src, int count) {
    if (!iq2(type)) throw std::invalid_argument("Muse compact cache requires IQ2");
    const int stride = type == 16 ? 66 : type == 17 ? 74 : 82;
    constexpr int batch = 32;
    IqTile tmp[batch];
    for (int i = 0; i < count; i += batch) {
        const int n = count-i < batch ? count-i : batch;
        pack_iq(type, tmp, src + size_t(i)*stride, n);
        for (int j = 0; j < n; ++j) {
            auto& out = dst[i+j];
            const auto& t = tmp[j];
            out.base = t.base;
            std::memcpy(out.scale, t.scale, sizeof(t.scale));
            for (int k = 0; k < 32; ++k) {
                const int v = t.codes[3][k];
                out.codes[0][k] = t.codes[0][k] | ((v & 0x11) << 2);
                out.codes[1][k] = t.codes[1][k] | ((v & 0x22) << 1);
                out.codes[2][k] = t.codes[2][k] | ((v & 0x88) >> 1);
            }
        }
    }
}

namespace {
inline __m256i iq_codes(const IqTile& t, int j) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.codes[j]));
}
inline __m256i iq_codes(const CompactIq2Tile& t, int j) {
    const auto tag = _mm256_set1_epi8(0x44);
    auto load = [&](int i) {return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.codes[i]));};
    if (j < 3) return _mm256_andnot_si256(tag, load(j));
    const auto a = _mm256_srli_epi16(_mm256_and_si256(tag, load(0)), 2);
    const auto b = _mm256_srli_epi16(_mm256_and_si256(tag, load(1)), 1);
    const auto c = _mm256_slli_epi16(_mm256_and_si256(tag, load(2)), 1);
    return _mm256_or_si256(_mm256_or_si256(a, b), c);
}

template<int J, class T>
inline void xxs8_step(__m256i (&dot)[8], const IqInput* x, const T& t, __m256i lut) {
    const auto p = iq_codes(t, J);
    const auto mask = _mm256_set1_epi8(15);
    const auto lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(p, mask));
    const auto hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask));
    for (int k = 0; k < 8; ++k)
        dot[k] = _mm256_dpbusd_avx_epi32(dot[k], lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(x[k].words[J])));
    for (int k = 0; k < 8; ++k)
        dot[k] = _mm256_dpbusd_avx_epi32(dot[k], hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(x[k].words[J+4])));
}
} // namespace

template<bool MergeBias = false, class T>
static void xxs8_product(const T* w, const IqInput* x, float* y,
              int width, int pitch, int first, int end) {
    const int blocks = width / 256;
    const auto table = _mm_setr_epi8(8,25,43,0,0,0,0,0,-8,-25,-43,0,0,0,0,0);
    const auto lut = _mm256_xor_si256(_mm256_broadcastsi128_si256(table), _mm256_set1_epi8(-128));
    for (int r = first; r < end; r += 4) {
        const int rows = end-r < 4 ? end-r : 4;
        __m256 acc[4][4][8]{};
        for (int b = 0; b < blocks; ++b) {
            const auto* input = x + 8*b;
            for (int i = 0; i < rows; ++i) {
                const auto& t = w[size_t(r+i)*blocks+b];
                __m256i dots[8];
                for (int k = 0; k < 8; ++k) {
                    const auto* bias = reinterpret_cast<const __m256i*>(input[k].bias);
                    dots[k] = _mm256_load_si256(bias);
                    if constexpr (MergeBias)
                        dots[k] = _mm256_add_epi32(dots[k], _mm256_load_si256(bias+1));
                }
                xxs8_step<0>(dots, input, t, lut);
                xxs8_step<1>(dots, input, t, lut);
                xxs8_step<2>(dots, input, t, lut);
                xxs8_step<3>(dots, input, t, lut);
                const auto sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t.scale)));
                const auto base = _mm256_set1_ps(t.base);
                for (int k = 0; k < 8; ++k) {
                    const auto z = _mm256_mullo_epi32(dots[k], sc);
                    // Divide towards zero. Even 32 * 128 * 43 * 31 fits in int32.
                    const auto dot = _mm256_sign_epi32(_mm256_srli_epi32(_mm256_abs_epi32(z), 3), z);
                    const auto scale = _mm256_mul_ps(base, _mm256_load_ps(input[k].scale));
                    auto& sum = acc[b&3][i][k];
                    sum = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dot), sum);
                }
            }
        }
        for (int i = 0; i < rows; ++i) for (int k = 0; k < 8; ++k) {
            const auto sum = _mm256_add_ps(_mm256_add_ps(acc[0][i][k], acc[2][i][k]),
                                           _mm256_add_ps(acc[1][i][k], acc[3][i][k]));
            auto h = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
            h = _mm_add_ps(h, _mm_movehl_ps(h,h));
            y[k*pitch+r+i] = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
        }
    }
}

void mul_xxs8(const IqTile* w, const IqInput* x, float* y,
              int width, int pitch, int first, int end) {
    xxs8_product(w, x, y, width, pitch, first, end);
}

namespace {
template<int Bits>
inline __m256i truncate_iq(__m256i v) {
    const auto fix = _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 32-Bits);
    return _mm256_srai_epi32(_mm256_add_epi32(v, fix), Bits);
}

// Format 17 also covers IQ2_S, which has the same scales after unpacking.
// Keep the CUDA-compatible per-group integer division and reduction tree.
template<int Format, int N, class T>
void iq_product(const T* w, const IqInput* x, float* y, int blocks, int pitch, int first, int end) {
    const auto values = Format == 21 ?
        _mm_setr_epi8(1,3,5,7,9,11,13,15,-1,-3,-5,-7,-9,-11,-13,-15) :
        Format == 18 ?
        _mm_setr_epi8(4,12,20,28,36,44,52,62,-4,-12,-20,-28,-36,-44,-52,-62) :
        _mm_setr_epi8(8,25,43,0,0,0,0,0,-8,-25,-43,0,0,0,0,0);
    const auto lut = _mm256_xor_si256(_mm256_broadcastsi128_si256(values), _mm256_set1_epi8(-128));
    const auto mask = _mm256_set1_epi8(15);
    for (int r = first; r < end; ++r) {
        __m256 acc[N][4]{};
        const auto* row = w + size_t(r)*blocks;
        for (int b = 0; b < blocks; ++b) {
            const auto& t = row[b];
            __m256i u[N], v[N];
            for (int k = 0; k < N; ++k) {
                const auto& a = x[k*blocks+b];
                u[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.bias[0]));
                v[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.bias[1]));
            }
            for (int j = 0; j < 4; ++j) {
                const auto p = iq_codes(t, j);
                const auto lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(p, mask));
                const auto hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask));
                for (int k = 0; k < N; ++k) {
                    const auto& a = x[k*blocks+b];
                    u[k] = _mm256_dpbusd_avx_epi32(u[k], lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(a.words[j])));
                    v[k] = _mm256_dpbusd_avx_epi32(v[k], hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(a.words[j+4])));
                }
            }
            const auto sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t.scale)));
            for (int k = 0; k < N; ++k) {
                const auto total = _mm256_add_epi32(u[k], v[k]);
                __m256i dot;
                if constexpr (Format == 16) {
                    dot = truncate_iq<3>(_mm256_mullo_epi32(total, sc));
                } else if constexpr (Format == 21) {
                    dot = _mm256_mullo_epi32(total, sc);
                } else if constexpr (Format == 18) {
                    dot = truncate_iq<1>(_mm256_add_epi32(_mm256_mullo_epi32(total, sc), truncate_iq<1>(total)));
                } else {
                    const auto scaled = _mm256_add_epi32(
                        _mm256_mullo_epi32(u[k], _mm256_and_si256(sc, _mm256_set1_epi32(15))),
                        _mm256_mullo_epi32(v[k], _mm256_srli_epi32(sc, 4)));
                    dot = truncate_iq<2>(_mm256_add_epi32(scaled, truncate_iq<1>(total)));
                }
                const auto scale = _mm256_mul_ps(_mm256_set1_ps(t.base), _mm256_load_ps(x[k*blocks+b].scale));
                auto& sum = acc[k][b&3];
                sum = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dot), sum);
            }
        }
        for (int k = 0; k < N; ++k) {
            const auto* a = acc[k];
            const auto sum = _mm256_add_ps(_mm256_add_ps(a[0], a[2]), _mm256_add_ps(a[1], a[3]));
            auto h = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
            h = _mm_add_ps(h, _mm_movehl_ps(h,h));
            y[k*pitch+r] = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
        }
    }
}

// Process one block across all eight tokens. XXS uses a single integer
// scale for both halves, so the VNNI chains can share one accumulator
// per token. XS and S keep the halves separate until the scale step.
// Preserve the four independent float sums and the generic reduction.
template<bool XXS, class T>
void iq2_window8(const T* w, const IqInput* x, float* y, int blocks, int pitch, int first, int end) {
    const auto table = _mm_setr_epi8(8,25,43,0,0,0,0,0,-8,-25,-43,0,0,0,0,0);
    const auto lut = _mm256_xor_si256(_mm256_broadcastsi128_si256(table), _mm256_set1_epi8(-128));
    const auto mask = _mm256_set1_epi8(15);
    for (int r = first; r < end; ++r) {
        __m256 acc[4][8]{};
        const auto* row = w + size_t(r)*blocks;
        for (int b = 0; b < blocks; ++b) {
            const auto& t = row[b];
            const auto* input = x + 8*b;
            __m256i totals[8], lo[4], hi[4];
            if constexpr (XXS) {
                for (int k = 0; k < 8; ++k)
                    totals[k] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(input[k].bias[0])),
                                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(input[k].bias[1])));
            }
            for (int j = 0; j < 4; ++j) {
                const auto p = iq_codes(t, j);
                const auto l = _mm256_shuffle_epi8(lut, _mm256_and_si256(p, mask));
                const auto h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask));
                if constexpr (XXS) {
                    for (int k = 0; k < 8; ++k) {
                        const auto* words = input[k].words;
                        totals[k] = _mm256_dpbusd_avx_epi32(totals[k], l, _mm256_load_si256(reinterpret_cast<const __m256i*>(words[j])));
                        totals[k] = _mm256_dpbusd_avx_epi32(totals[k], h, _mm256_load_si256(reinterpret_cast<const __m256i*>(words[j+4])));
                    }
                } else {
                    lo[j] = l;
                    hi[j] = h;
                }
            }
            const auto sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t.scale)));
            const auto lower = _mm256_and_si256(sc, _mm256_set1_epi32(15));
            const auto upper = _mm256_srli_epi32(sc, 4);
            const auto base = _mm256_set1_ps(t.base);
            for (int k = 0; k < 8; ++k) {
                const auto& a = input[k];
                __m256i dot;
                if constexpr (XXS) {
                    dot = truncate_iq<3>(_mm256_mullo_epi32(totals[k], sc));
                } else {
                    auto u = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.bias[0]));
                    auto v = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.bias[1]));
                    for (int j = 0; j < 4; ++j) {
                        u = _mm256_dpbusd_avx_epi32(u, lo[j], _mm256_load_si256(reinterpret_cast<const __m256i*>(a.words[j])));
                        v = _mm256_dpbusd_avx_epi32(v, hi[j], _mm256_load_si256(reinterpret_cast<const __m256i*>(a.words[j+4])));
                    }
                    const auto total = _mm256_add_epi32(u, v);
                    const auto scaled = _mm256_add_epi32(_mm256_mullo_epi32(u, lower), _mm256_mullo_epi32(v, upper));
                    dot = truncate_iq<2>(_mm256_add_epi32(scaled, truncate_iq<1>(total)));
                }
                auto& sum = acc[b&3][k];
                sum = _mm256_fmadd_ps(_mm256_mul_ps(base, _mm256_load_ps(a.scale)), _mm256_cvtepi32_ps(dot), sum);
            }
        }
        for (int k = 0; k < 8; ++k) {
            const auto sum = _mm256_add_ps(_mm256_add_ps(acc[0][k], acc[2][k]), _mm256_add_ps(acc[1][k], acc[3][k]));
            auto h = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
            h = _mm_add_ps(h, _mm_movehl_ps(h,h));
            y[k*pitch+r] = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
        }
    }
}

template<int Format, class T>
void iq_rows(const T* w, const IqInput* x, float* y, int blocks, int pitch, int n, int first, int end) {
    while (n >= 4) {
        iq_product<Format,4>(w,x,y,blocks,pitch,first,end);
        n -= 4; x += 4*blocks; y += 4*pitch;
    }
    if (n == 3) iq_product<Format,3>(w,x,y,blocks,pitch,first,end);
    if (n == 2) iq_product<Format,2>(w,x,y,blocks,pitch,first,end);
    if (n == 1) iq_product<Format,1>(w,x,y,blocks,pitch,first,end);
}
} // namespace

void mul_compact(int type, bool combined_bias, const CompactIq2Tile* w, const IqInput* x, float* y,
                 int width, int pitch, int n, int first, int end) {
    if (type != 16) {
        if (n == 8) return iq2_window8<false>(w,x,y,width/256,pitch,first,end);
        return iq_rows<17>(w,x,y,width/256,pitch,n,first,end);
    }
    if (n == 8) {
        if (!combined_bias) return xxs8_product<true>(w,x,y,width,pitch,first,end);
        return xxs8_product(w,x,y,width,pitch,first,end);
    }
    iq_rows<16>(w, x, y, width/256, pitch, n, first, end);
}

void mul_iq2_8(int type, const IqTile* w, const IqInput* x, float* y,
               int width, int channels, int first, int end) {
    if (type == 16) return iq2_window8<true>(w,x,y,width/256,channels,first,end);
    iq2_window8<false>(w,x,y,width/256,channels,first,end);
}

void mul_iq(int type, const IqTile* w, const IqInput* x, float* y,
            int width, int channels, int n, int first, int end) {
    if (type == 16) return iq_rows<16>(w,x,y,width/256,channels,n,first,end);
    if (type == 21) return iq_rows<21>(w,x,y,width/256,channels,n,first,end);
    if (type == 18) return iq_rows<18>(w,x,y,width/256,channels,n,first,end);
    iq_rows<17>(w,x,y,width/256,channels,n,first,end);
}
} // namespace strata::poly::muse

namespace strata::poly::muse {
void prepare_down(Input* x, const uint8_t* q8, const uint8_t* live, int groups, int rows) {
    for (int k=0;k<rows;k++) for (int i=0;i<groups;i++,q8+=36,++x) {
        x->scale=half_float(q8);
        std::memcpy(x->words,q8+4,32);
        int sum=0;
        for (int o=0;o<4;o++) if (live[i] & (1<<o))
            for (int j=0;j<8;j++) sum+=int(int8_t(q8[4+8*o+j]));
        x->bias=-128*sum;
    }
}

template<int N>
static void down_rows(const Tile* w, const Input* x, const uint8_t* live, float* y,
                      int groups, int channels, int first, int end) {
    const auto flip=_mm256_set1_epi8(-128);
    const auto lut=_mm256_xor_si256(flip,_mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl))));
    const auto mask=_mm256_set1_epi8(15);
    for (int r=first;r<end;r+=8) {
        const auto* row=w+size_t(r/8)*(groups/8);
        __m256 acc[N]{};
        for (int i=0;i<groups;i++) {
            const unsigned active=live[i];
            if (!active) continue;
            const auto& t=row[i/8];
            __m256i dots[N];
            for (int k=0;k<N;k++) dots[k]=_mm256_set1_epi32(x[k*groups+i].bias);
            // Skip both the packed IQ4 load and the two VNNI operations.
            for (int o=0;o<4;o++) {
                if (!(active & (1u<<o))) continue;
                const auto q=_mm256_load_si256(reinterpret_cast<const __m256i*>(t.codes[i%8][o]));
                const auto lo=_mm256_shuffle_epi8(lut,_mm256_and_si256(q,mask));
                const auto hi=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_srli_epi16(q,4),mask));
                for (int k=0;k<N;k++) {
                    const auto& in=x[k*groups+i];
                    dots[k]=_mm256_dpbusd_avx_epi32(dots[k],lo,_mm256_set1_epi32(in.words[2*o]));
                    dots[k]=_mm256_dpbusd_avx_epi32(dots[k],hi,_mm256_set1_epi32(in.words[2*o+1]));
                }
            }
            auto sub=_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(t.scale[i%8])));
            auto scales=_mm256_mul_ps(_mm256_cvtepi32_ps(sub),_mm256_load_ps(t.base));
            for (int k=0;k<N;k++) {
                auto d=_mm256_mul_ps(scales,_mm256_set1_ps(x[k*groups+i].scale));
                acc[k]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[k]),d,acc[k]);
            }
        }
        for(int k=0;k<N;k++) _mm256_storeu_ps(y+k*channels+r,acc[k]);
    }
}
void mul_down(const Tile* w,const Input* x,const uint8_t* live,float* y,int width,
              int channels,int n,int first,int end) {
    while(n>=4) {
        down_rows<4>(w,x,live,y,width/32,channels,first,end);
        n-=4; x+=4*(width/32); y+=4*channels;
    }
    if(n==3) down_rows<3>(w,x,live,y,width/32,channels,first,end);
    if(n==2) down_rows<2>(w,x,live,y,width/32,channels,first,end);
    if(n==1) down_rows<1>(w,x,live,y,width/32,channels,first,end);
}
}

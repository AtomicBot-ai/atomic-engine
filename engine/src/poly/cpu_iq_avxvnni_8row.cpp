// src/poly/cpu_iq_avxvnni_8row.cpp - AVX-VNNI 8-token IQ CPU expert dot kernels (STRATA_POLY_CPU_IQ8=1).
// Compiled with -mavx2 -mfma -mf16c -mavxvnni (GCC/Clang) or /arch:AVX2 (MSVC). Zero static constructors.
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVXVNNI__)
#define __AVXVNNI__ 1
#endif
#include "cpu_iq_avx2_8row.hpp"
#include "muse_cpu.hpp"

#define STRATA_POLY_IQ8_VNNI 1
#define STRATA_POLY_IQ8_FN cpu_iq8_dot_rows_avxvnni
#include "cpu_iq_avx2_8row.inc"
#include "dsv41_iq.inc"

// Separate translation unit keeps VEX VNNI out of the AVX2 fallback.
#include "cpu_iq_q81_avx2.inc"

namespace strata::poly::detail {
namespace {
template<int Type>
void dense_rows(int width, int rows, float* out, int pitch, int count, const uint8_t* weights, const IqQ81Block* x) {
    const int blocks = width / 256;
    constexpr size_t bytes = iq_block_bytes<Type>();
    const void* a[8];
    for (int r = 0; r < rows; ++r) a[r] = x + r * blocks;
    for (int c = 0; c < count; ++c, weights += blocks * bytes) {
        float tmp[8];
        int r = 0;
        for (; r + 4 <= rows; r += 4) iq_tile<Type, 4>(width, tmp + r, weights, a + r);
        if (r + 2 <= rows) {
            iq_tile<Type, 2>(width, tmp + r, weights, a + r);
            r += 2;
        }
        if (r < rows) iq_tile<Type, 1>(width, tmp + r, weights, a + r);
        for (int j = 0; j < rows; ++j) out[j * pitch + c] = tmp[j];
    }
}
}

void dense_iq_q81_vnni(int type, int width, int rows, float* out, int pitch, int count,
                       const uint8_t* weights, const IqQ81Block* x) {
    assert(rows >= 1 && rows <= 8);
    switch (type) {
        case 16: return dense_rows<16>(width, rows, out, pitch, count, weights, x);
        case 17: return dense_rows<17>(width, rows, out, pitch, count, weights, x);
        case 18: return dense_rows<18>(width, rows, out, pitch, count, weights, x);
        case 21: return dense_rows<21>(width, rows, out, pitch, count, weights, x);
        case 22: return dense_rows<22>(width, rows, out, pitch, count, weights, x);
        default: assert(false);
    }
}
} // namespace strata::poly::detail

namespace strata::poly::muse {
namespace {
template<int Type>
void pack_blocks(IqTile* dst, const uint8_t* src, int count) {
    constexpr int bytes = detail::iq_block_bytes<Type>();
    for (int i = 0; i < count; ++i, src += bytes) {
        auto& t = dst[i];
        t.base = detail::h2f(detail::u16_le(src));
        for (int g = 0; g < 8; ++g) {
            if constexpr (Type == 16) t.scale[g] = 1 + 2 * (src[9 + g*8] >> 4);
            else if constexpr (Type == 18) t.scale[g] = src[69 + g*4] >> 4;
            else if constexpr (Type == 21) t.scale[g] = 1 + 2*((src[106+g/2] >> (4*(g&1))) & 15);
            else t.scale[g] = src[bytes - 8 + g];
            __m256i grid, signs;
            detail::iq_group<Type>(src, g, grid, signs);
            // IQ2 magnitudes 8,25,43 map to 0,1,2. IQ3_XXS has eight
            // magnitudes from 4 to 62. Mask off bits shifted in from adjacent bytes.
            // IQ3_S magnitudes are the odd numbers from 1 to 15.
            constexpr int shift = Type == 21 ? 1 : Type == 18 ? 3 : 4;
            const auto mag = _mm256_and_si256(_mm256_srli_epi16(grid, shift),
                                               _mm256_set1_epi8(7));
            const auto code = _mm256_or_si256(mag, _mm256_and_si256(signs, _mm256_set1_epi8(8)));
            const auto pair = _mm_or_si128(_mm256_castsi256_si128(code),
                                           _mm_slli_epi16(_mm256_extracti128_si256(code, 1), 4));
            alignas(16) uint32_t words[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(words), pair);
            for (int j = 0; j < 4; ++j) std::memcpy(t.codes[j] + 4*g, words + j, 4);
        }
    }
}
} // namespace

void pack_iq(int type, IqTile* dst, const uint8_t* src, int count) {
    switch (type) {
        case 16: return pack_blocks<16>(dst, src, count);
        case 17: return pack_blocks<17>(dst, src, count);
        case 18: return pack_blocks<18>(dst, src, count);
        case 21: return pack_blocks<21>(dst, src, count);
        case 22: return pack_blocks<22>(dst, src, count);
        default: assert(false);
    }
}
} // namespace strata::poly::muse

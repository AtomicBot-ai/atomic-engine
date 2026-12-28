#pragma once
#include <cstdint>
#include "cpu_iq_q81.hpp"

namespace strata::poly::muse {
// Eight rows of a 256-value IQ4_XS block. Keep the base and 6-bit
// factors separate so the GPU can recover the original 136-byte blocks.
struct alignas(32) Tile {
    float base[8];
    int8_t scale[8][8];
    uint8_t codes[8][4][32];
};
static_assert(sizeof(Tile) == 1120);
struct Input {
    uint32_t words[8];
    int bias;
    float scale;
};

// Lossless, CPU-only IQ2 / IQ3_XXS cache. Each dword lane follows one
// group of 32 values. A nibble stores a magnitude index and one sign bit.
struct alignas(16) IqTile {
    uint8_t codes[4][32];
    uint8_t scale[8];
    float base;
};
static_assert(sizeof(IqTile) == 144);
struct alignas(32) IqInput {
    int8_t words[8][32];
    int bias[2][8];
    float scale[8];
};
inline bool tileable(int type) { return type == 16 || type == 17 || type == 18 || type == 22; }
void pack_iq(int type, IqTile* dst, const uint8_t* src, int count);
void prepare_iq(IqInput* dst, const uint8_t* q81, int blocks);
inline bool iq2(int type) { return type == 16 || type == 17 || type == 22; }
// Lossless IQ2_XXS, IQ2_XS and IQ2_S cache. The unused magnitude bit in each nibble of
// the first three vectors stores one bit from the fourth vector.
struct alignas(16) CompactIq2Tile {
    uint8_t codes[3][32];
    uint8_t scale[8];
    float base;
};
static_assert(sizeof(CompactIq2Tile) == 112);
void pack_compact(int type, CompactIq2Tile* dst, const uint8_t* src, int count);
// Window 8 uses prepare_iq2_8 unless both halves share an XXS bias
// prepared with prepare_xxs8. Other window sizes use prepare_iq.
void mul_compact(int type, bool combined_bias, const CompactIq2Tile* w, const IqInput* x, float* y,
                 int width, int pitch, int n, int first, int end);
// XXS only. The two half-block biases are combined by prepare_xxs8.
void prepare_xxs8(IqInput* dst, const uint8_t* src, int blocks);
void mul_xxs8(const IqTile* w, const IqInput* x, float* y, int width, int pitch, int first, int end);
// Convert eight input rows to block-major order, keeping both half-block biases.
void prepare_iq2_8(IqInput* dst, const uint8_t* src, int blocks_per_row);
void mul_iq2_8(int type, const IqTile* w, const IqInput* x, float* y,
               int width, int channels, int first, int end);
void mul_iq(int type, const IqTile* w, const IqInput* x, float* y,
            int width, int channels, int n, int first, int end);

// Original GGUF matrix storage for K and codebook types. K blocks need
// the two exact integer activation sums per group, independent of the
// sum of unrounded floats stored in a Q8_1 block.
struct Sums {
    int lower[8], upper[8];
};
void prepare_native(detail::IqQ81Block* x, Sums* sums, const uint8_t* src, int blocks);
void mul_native(int type, const uint8_t* w, const detail::IqQ81Block* x, const Sums* sums,
                float* y, int width, int channels, int n, int first, int end);

void pack(Tile* dst, const uint8_t* w, int width, int first, int end);
void prepare(Input* dst, const uint8_t* q81, int groups);
void mul(const Tile* w, const Input* x, float* y, int width, int channels, int n, int first, int end);
} // namespace strata::poly::muse

namespace strata::poly::muse {
// Down words store the two groups of four nibbles for one octet together.
struct HotDown { uint32_t q; float scale; };
void prepare_down(Input*, const uint8_t*, const uint8_t* live, int groups, int rows);
void mul_down(const Tile*, const Input*, const uint8_t* live, float*, int width,
              int channels, int n, int first, int end);
}

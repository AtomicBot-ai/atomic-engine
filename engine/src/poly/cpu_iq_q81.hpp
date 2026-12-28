// Q8_1 activation arithmetic for the split CPU/CUDA IQ expert path.
#pragma once

#include <cstdint>

namespace strata::poly::detail {

// Private CPU layout. Each scale is rounded through binary16, then widened for AVX2.
// The IQ dots never read the sum field of CUDA's block_q8_1.
struct IqQ81Block {
    float scale[8];
    int8_t qs[256];
};

// Activate one 32-value Nano tile and write one private Q8_1 group.
void nano_activate_q81(float* tile, IqQ81Block& block, int group);

// The mask has one byte per group of 32. A set bit means the corresponding
// 8 codes are live in at least one of the activation rows. Returns skipped octets.
int nano_iq2s_mask(int n, int rows, const void* const* a, uint8_t* live);
// Process a full worker tile per dispatch. Each activation gets 32 consecutive
// outputs, with pitch in floats between activations.
constexpr int NanoIq2sTile = 32;
using NanoIq2sDot = void(int n, int rows, float* out, int pitch, const void* w,
                         const void* const* a, const uint8_t* live);
NanoIq2sDot nano_iq2s_avx2;
// Q4_K and Q6_K routed experts. One tile of 32 outputs per activation.
void nano_k_avx2(int type, int n, int rows, float* out, int pitch, const void* weights, const void* const* a);
// GGUF MXFP4 (17 bytes per group of 32) against Nano's private Q8_1 rows.
void nano_mxfp4_avx2(int n, int rows, float* out, int pitch, const void* weights, const void* const* a);
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
NanoIq2sDot nano_iq2s_vnni;
// Dense IQ matrices in GGUF order. Write count output channels for up to eight tokens.
void dense_iq_q81_vnni(int type, int width, int rows, float* out, int pitch, int count,
                       const uint8_t* weights, const IqQ81Block* x);
#endif

void quantize_iq_q81(const float* x, void* dst, int64_t n);

template <int Type>
void iq_q81_rows(int n, int rows, float* out, const void* w, const void* const* a);
template <int Type>
void iq_q81_one(int n, float* out, const void* w, const void* a);

}  // namespace strata::poly::detail

#pragma once

#include "strata/poly/kernels.hpp"

namespace strata::poly {

// CUDA greedy target verification. Like try_bitplane_picks, emits only an ID
// and a placeholder probability. The draft still needs its actual confidence.
// scratch is separate from scores and has room for 2 * kPickTiles floats per row.
inline constexpr int kPickTiles = 128;
void verify_pick_ids(const float* scores, int vocab, int rows, Likeliest* out, float* scratch, void* stream);

}  // namespace strata::poly

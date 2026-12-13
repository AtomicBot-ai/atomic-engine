#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// Contiguous prefix [0, pos + rows), 16 query heads, 2 KV heads, HD256.
// The i-th query sees keys through pos + i, inclusive.
bool q4_qsa_prompt_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                      int64_t pos, int rows, float* out, void* stream);

// Horizon provides 2052 slots per query. steps[4*i+3] counts valid
// absolute row IDs in the staged FP16 pools. Unselected rows can be stale.
bool q4_qsa_selected_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                        const int* ids, const int* steps, int rows, float* out, void* stream);

// One Qwen4 row, 16 query heads, 2 KV heads, HD256. steps[3] holds
// the live selection count on device. Scratch is measured in floats.
bool q4_qsa_verify_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                      const int* ids, const int* steps, float* out, float* scratch,
                      size_t scratch_floats, void* stream);

}  // namespace strata::poly

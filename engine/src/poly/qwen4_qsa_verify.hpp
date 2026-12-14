#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// Append Qwen4 HD256 K and V from the projected floats, using the live
// position on graph replay. Contiguous cache only.
void q4_append_nvfp4(const float* k, const float* v, uint8_t* keys, uint8_t* vals, int64_t pos,
                     int rows, const long long* live, void* stream);

// Optional reduced-precision scoring for selective prefill. False leaves scores untouched.
bool q4_qsa_prompt_score(const float* query, const float* index, float* scores, int pools,
                         int pos, int rows, void* stream);

// Select complete four-token blocks for selective prefill. The caller owns scratch.
bool q4_qsa_prompt_topk(const float* scores, int pools, int pos, int rows, int* ids, int* steps,
                        void* workspace, size_t bytes, void* stream);

// Same HD256 geometry and ID contracts as FP16 below, with two resident
// unrotated G16 heads per row (288 bytes per plane). No ring or archive.
bool q4_qsa_verify_nvfp4_tc(const float* q, const uint8_t* keys, const uint8_t* values,
                      const int* ids, const int* steps, float* out, float* scratch,
                      size_t scratch_floats, void* stream);
bool q4_qsa_prompt_nvfp4_tc(const float* q, const uint8_t* keys, const uint8_t* values,
                      int64_t pos, int rows, float* out, void* stream);
bool q4_qsa_selected_nvfp4_tc(const float* q, const uint8_t* keys, const uint8_t* values,
                        const int* ids, const int* steps, int rows, float* out, void* stream);

// Contiguous prefix [0, pos + rows), 16 query heads, 2 KV heads, HD256.
// The i-th query sees keys through pos + i, inclusive.
bool q4_qsa_prompt_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                      int64_t pos, int rows, float* out, void* stream);

// Same causal prefix in the contiguous Q8_0 hot cache, two KV heads,
// 512 signed codes and 16 FP16 scales per row. No archive or ring.
bool q4_qsa_hot_q8_tc(const float* q, const int8_t* keys, const uint16_t* ks, const int8_t* values,
                      const uint16_t* vs, int64_t pos, int rows, float* out, void* stream);

// Horizon lists for a contiguous resident Q8_0 prefix only. The first
// steps[4*i+3] entries of each 2052-element list are valid absolute IDs.
bool q4_qsa_selected_q8_tc(const float* q, const int8_t* keys, const uint16_t* ks, const int8_t* values,
                           const uint16_t* vs, const int* ids, const int* steps, int rows, float* out, void* stream);

// Horizon provides 2052 slots per query. steps[4*i+3] counts valid
// absolute row IDs in the staged FP16 pools. Unselected rows can be stale.
bool q4_qsa_selected_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                        const int* ids, const int* steps, int rows, float* out, void* stream);

// Atomic stores sealed blocks head-major as INT8, and the open tail
// row-major as Q8_0. The optional prefix mirror is valid only up to *sealed.
// These are borrowed device addresses. Consume before appending the next row.
struct QsaQ8Archive {
    const int8_t *k, *v;
    const float *ks, *vs;
    int pitch;
};
struct QsaQ8View {
    QsaQ8Archive archive, mirror;
    const int* sealed;
    const int8_t *k, *v;
    const uint16_t *ks, *vs;
    const long long* live;
    int offset, slots;
};

bool q4_qsa_verify_q8_ready(const float* q, const float* scratch, size_t scratch_floats);
void q4_qsa_verify_q8_tc(const float* q, const QsaQ8View& view, const int* ids,
                         const int* steps, float* out, float* scratch, void* stream);

// One Qwen4 row, 16 query heads, 2 KV heads, HD256. steps[3] holds
// the live selection count on device. Scratch is measured in floats.
bool q4_qsa_verify_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                      const int* ids, const int* steps, float* out, float* scratch,
                      size_t scratch_floats, void* stream);

}  // namespace strata::poly

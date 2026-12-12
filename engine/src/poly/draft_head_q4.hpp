// CUDA Qwen4 single-token MTP projection, adapted from PolyStrata 9fb8d0ce0016.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Returns true when `gguf_type` is supported by `q4_draft_head_pack()` GPU dequantization:
/// F32 (0), F16 (1), Q4_0 (2), Q5_0 (6), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_NL (20), IQ4_XS (23), BF16 (30).
inline bool q4_draft_head_type_supported(uint32_t gguf_type) noexcept {
    switch (gguf_type) {
    case 0u:
    case 1u:
    case 2u:
    case 6u:
    case 8u:
    case 12u:
    case 13u:
    case 14u:
    case 20u:
    case 23u:
    case 30u:
        return true;
    default:
        return false;
    }
}

/// Minimum block-size alignment of `n_in` required by `q4_draft_head_pack()` for `gguf_type`.
inline int q4_draft_head_type_align(uint32_t gguf_type) noexcept {
    switch (gguf_type) {
    case 12u:
    case 13u:
    case 14u:
    case 23u:
        return 256;
    default:
        return 32;
    }
}

/// Bytes required for planar Q4_0 draft head of `n_rows` rows of `n_in` elements (`n_in % 32 == 0`).
size_t q4_draft_head_bytes(int n_in, int64_t n_rows);

/// Bytes required for planar Q8_0 activation scratch of up to `max_cols` columns of `n_in` elements.
size_t q4_draft_head_act_bytes(int n_in, int max_cols);

/// Packs `out_rows` rows directly from device `head_src` (in GGUF format `src_type`, `[src_rows, n_in]`) into planar
/// ggml Q4_0 at `dst_q4`. When `vocab_dev != nullptr`, row `r` is gathered from `head_src[vocab_dev[r]]`; otherwise
/// contiguous prefix row `r` (`0 .. out_rows - 1`) is packed. Zero intermediate full-precision gather allocation.
void q4_draft_head_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                        const int32_t* vocab_dev, int64_t out_rows, void* dst_q4, void* stream);

// The embedded MTP head consumes one 2048-element hidden vector per proposal.
void q4_draft_head_step(const void* weights, const float* x, void* scratch, float* logits,
                        int rows, float scale, void* stream);

// DFlash2 processes 1..7 hidden vectors of width 2048. Output is [columns, rows]
// or [columns, groups, 16, 2] (score, compact row) when fused_groups is positive.
void q4_draft_head_columns(const void* weights, const float* x, void* scratch, float* logits,
                           int rows, int columns, float scale, void* stream, int fused_groups = 0);

/// Bytes of the 2-bit copy of n_rows rows of 2,048 (640 a row).
size_t q4_head2_bytes(int64_t n_rows);
/// Bytes of the scratch q4_head2_pick() takes.
size_t q4_head2_scratch_bytes(int64_t n_rows);
/// The copy of n_rows Q6_K rows of n_in (2,048) values: 2-bit levels, an FP16 scale a 32 values.
void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream);
/// The guess for the head's input x (2,048 floats): every row scored from the copy, the ones within 5 of the best
/// (64 at most) from the Q6_K rows, the best of those with its softmax probability, the other rows at
/// their copy's scores.  Both outputs may be mapped host memory.
void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   int32_t* token, float* prob, void* stream);

}  // namespace strata::poly

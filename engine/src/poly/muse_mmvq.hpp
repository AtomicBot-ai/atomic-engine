#pragma once

#include <cstddef>

namespace strata::poly::muse {
// Three IQ2 matrices. Two project from 6656 to hidden (19968 for
// FFN or 4096 for attention), the third projects back to 6656.
// A null down keeps a non-IQ2 attention output in its original layout.
struct Iq2Types { unsigned gate, up, down; };
void iq2_layout(void* gate, void* up, void* down, Iq2Types types, int hidden, bool pack, void* stream);
void iq2_decode(const void* gate, const void* up, const void* q81, void* scratch,
                float* y, float* y2, unsigned type, unsigned other, int hidden, void* stream, int rows = 1,
                int df_warps = 2, bool pair_rows = false);
// Short-window CUDA FFN. Prepare the existing Q8_1 codes once per
// activation. The optional second projection has the same dimensions.
inline size_t mmvq_scratch_bytes(int width, int n) { return size_t(width / 32) * n * 36; }
void ffn_mmvq(int type, const void* gate, const void* up, const void* q81, void* scratch, float* y, float* y2,
                 int width, int channels, int n, void* stream);
// Compute a prefix of host rows using the same rounding and reductions
// as the VNNI kernels. IQ4_XS weights here use the eight-row CPU layout.
void host_rows(int type, const void* weights, const void* q81, void* scratch, float* out,
               int width, int rows, int n, void* stream);
} // namespace strata::poly::muse

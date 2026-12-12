// The same shortlist and selector kernels are compiled by Metal and CUDA.
#pragma once
#include "qwen4_ops.hpp"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace strata::poly {
template<class Buffer, class Sync>
void check_df_vocab(void* stream, Sync sync) {
    // Only the last tile has a unique maximum. Compact rows 0..14 win
    // the remaining ties, although their mapped IDs run in reverse.
    constexpr int n = 7, rows = 1025, groups = 2, max_id = 2049, anchor = 7;
    std::vector<int32_t> ids(rows);
    for (int j = 0; j < rows; ++j) ids[j] = max_id - j;
    std::vector<float> logits(n * rows), codes(n * 256);
    for (int t = 0; t < n; ++t) {
        logits[t * rows + rows - 1] = 1.f;
        codes[t * 256] = 1.f;
    }
    // A selector using compact IDs would prefer row 1024. The full
    // codebooks instead choose the token corresponding to row 5 at
    // the root and again after that token becomes the parent.
    constexpr int winner = max_id - 5;
    std::vector<uint16_t> pred((max_id + 1) * 256), succ(pred.size());
    pred[anchor * 256] = pred[winner * 256] = 0x3f80;  // 1 in BF16
    succ[winner * 256] = 0x4000;                      // 2 in BF16
    Buffer map(ids.size() * 4), x(logits.size() * 4), h(codes.size() * 4);
    Buffer before(pred.size() * 2), after(succ.size() * 2);
    Buffer parts(n * groups * 32 * 4), top(n * 32 * 4), out(n * 34 * 4);
    map.put(ids.data(), ids.size() * 4);
    x.put(logits.data(), logits.size() * 4);
    h.put(codes.data(), codes.size() * 4);
    before.put(pred.data(), pred.size() * 2);
    after.put(succ.data(), succ.size() * 2);
    q4_run(stream, n * groups, {{x.ptr, parts.ptr}, Q4Op::DfTop, rows, 0, groups});
    for (bool mapped : {false, true}) {
        q4_run(stream, n, {{parts.ptr, top.ptr, mapped ? map.ptr : nullptr}, Q4Op::DfTop, groups * 16, 1, 1});
        q4_run(stream, 1, {{top.ptr, h.ptr, before.ptr, after.ptr, out.ptr}, Q4Op::DfSelect,
                           n, anchor, kDFlashBf16Codes | 1});
        sync();
        const auto result = out.read(n * 34);
        for (int t = 0; t < n; ++t) {
            if (result[t] != (mapped ? winner : rows - 1))
                throw std::runtime_error("DFlash2 selector used the wrong vocabulary");
            for (int k = 0; k < 16; ++k) {
                const int j = k ? k - 1 : rows - 1;
                const int p = 2 * n + 32 * t + 2 * k;
                const float score = k == 0 ? 1.f : (mapped && j == 5 ? 2.f : 0.f);
                if (result[p + 1] != (mapped ? ids[j] : j) || result[p] != score)
                    throw std::runtime_error("DFlash2 shortlist ID or conditional score mismatch");
            }
        }
    }
    std::puts("DFlash2 vocabulary: 2 x 7 selections and 224 conditional scores and IDs matched");
}
}  // namespace strata::poly

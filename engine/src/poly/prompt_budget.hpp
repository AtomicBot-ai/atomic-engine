#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

// PolyStrata #587. A draft can expand a short read to four rows per token.
// Keep an already bound layout stable for every sub-call of the same read.
inline int mtp_prompt_capacity(int limit, int needed, int bound) {
    if (needed <= 0 || needed >= limit) return limit;
    const auto rounded = ((int64_t(needed) * 4 + 255) / 256) * 256;
    return int(std::min<int64_t>(limit, std::max<int64_t>(bound, rounded)));
}

// The caller has already deducted staging, future KV growth and the VRAM reserve.
// Horizon gives scratch first choice. Other paths still prefer keeping experts resident.
template<class Price>
int plan_prompt_rows(int limit, std::size_t available, std::size_t experts, int divisor,
                     bool horizon, Price price) {
    int hybrid = 0;
    for (int rows = limit;;) {
        const auto bytes = price(rows);
        if (bytes <= available && (horizon || experts <= available - bytes)) return rows;
        if (!hybrid && bytes <= available / divisor) hybrid = rows;
        if (rows <= 64) return horizon ? 0 : (hybrid ? hybrid : rows);
        int smaller = 64;
        while (smaller * 2 < rows) smaller *= 2;
        rows = smaller;
    }
}

}

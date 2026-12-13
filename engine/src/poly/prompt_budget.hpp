#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

// PolyStrata #636 and #650. Count the last input token even though it
// runs separately for logits. A zero count means no request is active.
inline constexpr bool prefill_bias_eligible(int64_t unread, int limit) {
    return unread > 0 && (limit == 0 || unread <= limit);
}

// A move between two device slots does not change the routing bonus.
// Slots can be empty before a layer receives its first resident expert.
template<class Slots>
bool refresh_prefill_bias(float* row, size_t count, const Slots& slots, float bonus) {
    bool changed = false;
    for (size_t e = 0; e < count; ++e) {
        const float value = e < slots.size() && slots[e] ? bonus : 0.f;
        if (row[e] != value) {
            row[e] = value;
            changed = true;
        }
    }
    return changed;
}

// PolyStrata #587. A draft can expand a short read to four rows per token.
// Keep an already bound layout stable for every sub-call of the same read.
// Atomic Qwen4::project_draft splits the four streams into calls of at
// most n rows. A single-token fast path uses four, within the 256 floor.
inline int mtp_prompt_capacity(int limit, int needed, int bound, bool split_projection = false) {
    if (needed <= 0 || needed >= limit) return limit;
    const auto rounded = ((int64_t(needed) * (split_projection ? 1 : 4) + 255) / 256) * 256;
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

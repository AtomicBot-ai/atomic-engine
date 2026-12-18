#pragma once
#include <cstdint>
#include <optional>

namespace strata::poly {

// Solo Qwen4 only. Decide before prefill, when a long prompt has not yet
// populated the file cache. A falling reserve can only demote this request.
struct DFlash2Auto {
    int max_context = 32768;
    int min_free_mib = 6144;
    static constexpr int64_t long_prompt = 16384;
    static constexpr int64_t extra_mib = 2048;
    static constexpr int64_t decode_floor_mib = 4096;

    int64_t required_mib(int64_t prompt) const {
        return int64_t(min_free_mib) + (prompt > long_prompt ? extra_mib : 0);
    }
    const char* bypass(int64_t prompt, std::optional<uint64_t> available, bool decoding) const {
        if (prompt > max_context) return "context";
        if (!available) return "ram_unknown";
        const int64_t floor = decoding ? decode_floor_mib : required_mib(prompt);
        return int64_t(*available >> 20) < floor ? "ram" : nullptr;
    }
};

} // namespace strata::poly

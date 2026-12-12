// Metal prompt staging. Order CPU reads without changing the slots Metal consumes.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly::metal_stage {

inline bool sort_enabled(const char* raw) {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "0" || s == "false" || s == "off") return false;
    if (s == "1" || s == "true" || s == "on") return true;
    throw std::runtime_error(std::string("invalid STRATA_METAL_STAGE_SORT (expected 0/1/on/off/true/false): ") + raw);
}

inline int threads(const char* raw) {
    if (!raw || !*raw) return 4;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || v < 1 || v > 16)
        throw std::runtime_error(std::string("invalid STRATA_METAL_STAGERS (expected integer in 1..16): ") + raw);
    return (int) v;
}

// copy(3*j + phase) writes the original destination j. Keep equal ids in
// input order. The pool joins all jobs before the caller reuses order.
template<class Pool, class Copy>
void run(Pool& pool, const int32_t* experts, int count, bool sorted, std::vector<int>& order, const Copy& copy) {
    if (count <= 0) return;
    if (!sorted) {
        pool.run(3 * count, copy);
        return;
    }
    order.resize(count);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [experts](int a, int b) {
        return experts[a] == experts[b] ? a < b : experts[a] < experts[b];
    });
    pool.run(3 * count, [&](int i) {
        copy(3 * order[i % count] + i / count);
    });
}

}  // namespace strata::poly::metal_stage

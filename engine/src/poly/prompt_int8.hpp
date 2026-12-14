#pragma once
#include <string_view>

namespace strata::poly {

// PolyStrata #340. Only the CUDA loader gains new model families.
// Inkling's existing HIP preference and per-type switches are independent.
inline constexpr bool prompt_int8_model(std::string_view arch, bool cuda) {
    return arch == "inkling2_loop" || arch == "inkling2" ||
           (cuda && (arch == "gemma4" || arch == "qwen4exp"));
}

inline constexpr bool prompt_int8_tiles(int request, int major, int minor, const char* mma, const char* tiles) {
    return request == 1 && major == 7 && minor == 5 && (!mma || *mma != '0') && (!tiles || *tiles != '0');
}

}  // namespace strata::poly

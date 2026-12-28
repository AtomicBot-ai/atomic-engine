#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace strata::poly::muse {

// Process-local defaults only. A manual setting (including 0) always wins.
inline void preset(const char* key, const char* value) {
    if (std::getenv(key)) return;
#ifdef _WIN32
    if (_putenv_s(key, value))
#else
    if (setenv(key, value, 0))
#endif
        throw std::runtime_error(std::string("Muse Auto cannot set ") + key);
}

// These optional sidecars are versioned with the worker. Check for accidental
// corruption or a selector from a different experiment before enabling a path.
// Distribution checks SHA-256 separately. Never load a partial file.
inline bool asset(const std::filesystem::path& file, uintmax_t bytes, uint64_t fingerprint) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec) || std::filesystem::file_size(file, ec) != bytes)
        return false;
    std::ifstream f(file, std::ios::binary);
    uint64_t h = 14695981039346656037ull;
    for (uintmax_t i = 0; i < bytes; ++i) {
        const int c = f.get();
        if (c < 0) return false;
        h = (h ^ uint64_t(c)) * 1099511628211ull;
    }
    return f.peek() == EOF && !f.bad() && h == fingerprint;
}

inline int context_size(const GgufFile& file, int requested, uint64_t required) {
    const auto* limit = file.get("muse-glimmer.context_length");
    if (!limit || !limit->u || limit->u > INT32_MAX)
        throw std::invalid_argument("Muse Auto: missing or invalid GGUF context length");
    const uint64_t chosen = requested ? uint64_t(requested) : std::max<uint64_t>(4096, required);
    if (chosen < 2 || chosen > limit->u || chosen < required)
        throw std::invalid_argument("Muse Auto: context must fit the prompt plus output and stay within the GGUF "
                                    "limit of " + std::to_string(limit->u) + " tokens");
    return int(chosen);
}

} // namespace strata::poly::muse

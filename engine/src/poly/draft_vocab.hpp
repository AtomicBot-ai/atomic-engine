// Curated draft vocabulary validation from PolyStrata 9fb8d0ce0016.
#pragma once

#include <charconv>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

// Resolve before CUDA defaults can replace an unspecified vocabulary size.
// The explicit file wins. A zero environment switch never disables a CLI flag.
inline void resolve_draft_head(std::string& file, bool& q4, int prefix, const char* env_file,
                               const char* env_q4, bool head2) {
    if (env_q4 && *env_q4) {
        const std::string_view flag(env_q4);
        if (flag != "0" && flag != "1")
            throw std::invalid_argument("STRATA_QWEN4_DRAFT_HEAD_Q4 expects 0 or 1");
        if (flag == "1") q4 = true;
    }
    if (file.empty() && env_file) file = env_file;
    if (!file.empty() && prefix >= 0)
        throw std::invalid_argument("--draft-vocab-file and --draft-vocab are mutually exclusive");
    if (head2 && (q4 || !file.empty()))
        throw std::invalid_argument("STRATA_QWEN4_DRAFT_HEAD2 excludes --draft-head-q4 and --draft-vocab-file");
}

// The legacy DFlash2 environment prefix overrides the numeric worker option.
// A file is exclusive even on MTP, as in the upstream Qwen4 option checks.
inline int dflash_vocab_prefix(int prefix, bool dflash, const std::string& file, const char* env) {
    if (!env || !*env) return prefix;
    if (!file.empty())
        throw std::invalid_argument("--draft-vocab-file cannot be combined with STRATA_POLY_DF2_VOCAB");
    if (!dflash) return prefix;
    const std::string_view value(env);
    const char* end = env + value.size();
    unsigned n = 0;
    const auto parsed = std::from_chars(env, end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || (n && n < 16))
        throw std::invalid_argument("STRATA_POLY_DF2_VOCAB expects 0 or an integer of at least 16");
    return n >= 248320 ? 0 : int(n);
}

/// Loads and strictly validates a raw little-endian int32 draft vocabulary file (such as `terminal/data/draft_vocab.bin`).
/// Fails with a descriptive message in `err` when the file is missing, empty, misaligned, contains out-of-range IDs,
/// or contains duplicate token IDs.
inline bool load_draft_vocab_file(const std::string& path, int64_t n_vocab, std::vector<int32_t>& out,
                                  std::string& err) {
    out.clear();
    if (path.empty()) {
        err = "draft vocab file path is empty";
        return false;
    }
    if (n_vocab <= 0) {
        err = "invalid model vocabulary size " + std::to_string(n_vocab);
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open draft vocabulary file '" + path + "'";
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0) {
        err = "draft vocabulary file '" + path + "' is empty";
        return false;
    }
    if ((sz % 4) != 0) {
        err = "draft vocabulary file '" + path + "' has size " + std::to_string((long long) sz) +
              " bytes (must be a non-empty multiple of 4)";
        return false;
    }
    const int64_t count = (int64_t) (sz / 4);
    if (count > n_vocab) {
        err = "draft vocabulary file '" + path + "' has " + std::to_string(count) +
              " entries, exceeding model vocabulary size " + std::to_string(n_vocab);
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t) sz);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        err = "failed reading draft vocabulary file '" + path + "'";
        return false;
    }
    std::vector<int32_t> ids((size_t) count);
    std::vector<uint8_t> seen((size_t) n_vocab, 0u);
    for (int64_t i = 0; i < count; ++i) {
        const size_t o = (size_t) i * 4u;
        const uint32_t u = (uint32_t) raw[o] | ((uint32_t) raw[o + 1] << 8) | ((uint32_t) raw[o + 2] << 16) |
                           ((uint32_t) raw[o + 3] << 24);
        const int32_t id = static_cast<int32_t>(u);
        if (id < 0 || (int64_t) id >= n_vocab) {
            err = "draft vocabulary file '" + path + "' contains out-of-range token id " + std::to_string(id) +
                  " at index " + std::to_string(i) + " (vocab size " + std::to_string(n_vocab) + ")";
            return false;
        }
        if (seen[(size_t) id]) {
            err = "draft vocabulary file '" + path + "' contains duplicate token id " + std::to_string(id) +
                  " at index " + std::to_string(i);
            return false;
        }
        seen[(size_t) id] = 1u;
        ids[(size_t) i] = id;
    }
    out = std::move(ids);
    return true;
}

}  // namespace strata::poly

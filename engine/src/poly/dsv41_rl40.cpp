#include "dsv41_micro_predictor.hpp"
#include "sha256/sha256.h"

namespace strata::poly {
namespace {
constexpr unsigned char rl40_bytes[] = {
#include "dsv41_rl40.inc"
};
static_assert(std::equal(rl40_bytes, rl40_bytes + 8, "DS41MM01"));

// Match Core's pinned DS41MH01 data, never just the path or byte count.
constexpr unsigned char stock_sha256[] = {
    0x59,0xd1,0x82,0x99,0x46,0x7d,0x1a,0x79,0xf0,0x2b,0x4c,0x85,0x7a,0x66,0x10,0x1b,
    0xbc,0x2b,0xe8,0x16,0xa7,0xce,0xe8,0xab,0x41,0x91,0xd3,0x18,0xd0,0x19,0x69,0x34
};
}

bool Ds41MicroPredictor::select_builtin_rl40() {
    static_assert(sizeof(rl40_bytes) == 8 + sizeof(p) + sizeof(adapter));
    if (threshold(0) != cutoff("40")) return false;
    sha256_t state;
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_init(&state);
    sha256_update(&state, reinterpret_cast<const unsigned char*>("DS41MH01"), 8);
    sha256_update(&state, reinterpret_cast<const unsigned char*>(&p), sizeof(p));
    sha256_final(&state, digest);
    if (std::memcmp(digest, stock_sha256, sizeof(digest))) return false;
    std::memcpy(&p, rl40_bytes + 8, sizeof(p));
    std::memcpy(&adapter, rl40_bytes + 8 + sizeof(p), sizeof(adapter));
    rl40_ = true;
    return true;
}
} // namespace strata::poly

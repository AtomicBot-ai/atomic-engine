#pragma once

#include "dsv41_groups.hpp"
#include <cstddef>
#include <cstring>
#include "dsv41_phase.hpp"

#include <vector>

namespace strata::poly {
// 1214 L20 selects whole blocks. Later indexers score the selected keys,
// excluding the unfilled tail of the final (always retained) block.
struct Ds41IndexLayout {
    int context;
    static constexpr int limit = 1048576;
    static constexpr int blocks = 2048, block_size = 8, candidates = blocks * block_size;
    constexpr bool supported() const { return context >= 16 && context <= limit; }
    constexpr bool sparse() const { return context > candidates; }
    constexpr int maxima_stride() const { return sparse() ? (context + block_size - 1) / block_size : 0; }
    constexpr size_t list_bytes() const { return sparse() ? blocks * sizeof(int32_t) : 0; }
    constexpr size_t key_bytes(int dim) const { return sparse() ? size_t(candidates) * dim * sizeof(uint16_t) : 0; }
    static constexpr int visible_keys(int length) {
        return length <= candidates ? length : candidates - (block_size - length % block_size) % block_size;
    }
};

// The draft tape belongs only to a single in-process checkpoint. Nothing
// changes in the disk/pin format or the normal DSpark load_state guard.
struct Ds41TurnTape {
    std::vector<uint8_t> data;
    int64_t pos = -1;
    const void* owner = nullptr;
    inline static thread_local Ds41TurnTape* saving = nullptr;
    inline static thread_local const Ds41TurnTape* loading = nullptr;
    struct Scope {
        Scope(Ds41TurnTape& t, bool load) {
            if (load) loading = &t;
            else saving = &t;
        }
        ~Scope() { saving = nullptr; loading = nullptr; }
    };
};

// One prompt tile, independent of the fixed six-row verification window.
struct Ds41PrefillBatch {
    static constexpr int rows = 64, used = 6;
    static constexpr int routes = rows * used;

    // Use the same indexer and replay tape even for short persistent sessions.
    // PREFILL_RELEASE remains the separate single-prompt 384-token profile.
    static constexpr int prompt_rows(int context) { return context < rows ? context : rows; }
    static bool long_spark(int context) {
        return Ds41IndexLayout{context}.supported() && enabled() &&
               (micro_head() || Dsv41Groups::enabled("STRATA_POLY_DS41_FULL_SIX")) &&
               Dsv41Groups::enabled("STRATA_POLY_DS41_LONG") &&
               Dsv41Groups::enabled("STRATA_POLY_DS41_GPU_BATCH") &&
               Dsv41Groups::enabled("STRATA_POLY_DS41_DRAFT_CACHE") &&
               Dsv41Groups::enabled("STRATA_POLY_DS41_PERSIST") &&
               !Dsv41Groups::enabled("STRATA_POLY_DS41_PREFILL_RELEASE");
    }

    static const char* micro_head() {
#ifdef STRATA_DS41_R2_CUDA
        static const char* const path = std::getenv("STRATA_POLY_DS41_MICRO_HEAD");
        return path && *path && enabled() ? path : nullptr;
#else
        return nullptr;
#endif
    }

    static const char* phase_head(int phase) {
        static const auto mode=Ds41Phase::parse(std::getenv("STRATA_POLY_DS41_MICRO_PHASE"),
            micro_head(), std::getenv("STRATA_POLY_DS41_MICRO_CAP"),
            Dsv41Groups::enabled("STRATA_POLY_DS41_MICRO_COST"));
        return Ds41Phase::active(mode,phase) ? micro_head() : nullptr;
    }
    static bool enabled() {
#ifdef STRATA_DS41_R2_CUDA
        static const bool wide = [] {
            const char* mode = std::getenv("STRATA_POLY_DS41_PREFILL_PAGES");
            const char* draft = std::getenv("STRATA_POLY_DS41_DSPARK");
            return Dsv41Groups::enabled("STRATA_POLY_DS41_PREFILL_WIDE") &&
                   Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID") &&
                   Dsv41Groups::enabled("STRATA_POLY_DS41_EXPERT_RAM_TRACE") &&
                   mode && !std::strcmp(mode, "slices") && draft && *draft;
        }();
        return wide;
#else
        return false;
#endif
    }
};
}  // namespace strata::poly

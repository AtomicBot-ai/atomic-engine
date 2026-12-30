#pragma once

#include "dsv41_groups.hpp"
#include <cstring>
#include "dsv41_phase.hpp"

#include <vector>

namespace strata::poly {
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

    // The CUDA long indexer must run eagerly. Keep the existing short profile
    // and the independent no-draft long-context research path unchanged.
    static bool long_spark(int context) {
        return context == 8192 && enabled() &&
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

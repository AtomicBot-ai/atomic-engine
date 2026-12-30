#pragma once
#include <string_view>

namespace strata::poly::auto_prefill {

// Measured single-GPU paths. Architecture alone also matches smaller or
// differently shaped models (and other variants of qwen35moe).
inline constexpr bool family(std::string_view arch) {
    return arch == "qwen4exp" || arch == "qwen35moe" || arch == "lfm2moe";
}

inline constexpr bool shape(std::string_view arch, int layers, int width, int experts, int used, int ff, int batch) {
    if (layers != 40 || width != 2048 || !family(arch)) return false;
    if (arch == "lfm2moe")
        return experts == 64 && used == 4 && ff == 1536 && (batch == 1024 || batch == 2048);
    return experts == 256 && used == 8 && ff == 512 && batch == 1024;
}

enum class Plan { off, fixed, qwen4, qwen35, lfm };

inline constexpr Plan choose(std::string_view arch, bool deterministic, int batch) {
    if (!family(arch)) return Plan::off;
    if (deterministic) return batch == 1024 ? Plan::fixed : Plan::off;
    if (arch == "lfm2moe") return batch == 2048 ? Plan::lfm : Plan::off;
    if (batch != 1024) return Plan::off;
    return arch == "qwen4exp" ? Plan::qwen4 : Plan::qwen35;
}

// The worker sends the last token to eval() on its own.
inline constexpr int min_rows = 1023;
inline constexpr bool use(Plan plan, int rows, bool resident, bool co_read, bool tiled) {
    if (plan == Plan::off || rows < min_rows || resident || co_read || tiled) return false;
    // Adaptive Qwen4 gained only on one call. LFM improved with a full
    // 2048-row batch, but forced early copies slowed down the half batch.
    if (plan == Plan::qwen4) return rows <= 1024;
    if (plan == Plan::lfm) return rows >= 2047 && rows <= 2048;
    return true;
}

// With adaptive CPU experts, forcing every cold expert across PCIe
// hurt Qwen3.6. Keep its usual threshold and buffer growth.
inline constexpr bool early(Plan plan) {
    return plan == Plan::fixed || plan == Plan::qwen4;
}

}  // namespace strata::poly::auto_prefill

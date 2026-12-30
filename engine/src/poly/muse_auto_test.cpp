// CPU-only placement checks. Read only the GGUF header of an AtomicChat
// Muse Glimmer 1.5 30B IQ4_XS file (the IQ4 unpack slot affects the cut).
#include "muse_auto.hpp"
#include <cstdio>

using namespace strata::poly::muse;

static_assert(paired_attention_warps("NVIDIA GeForce RTX 4090") == 1);
static_assert(paired_attention_warps("NVIDIA GeForce RTX 3090") == 2);
static_assert(paired_attention_warps("NVIDIA GB10") == 2);
static_assert(paired_attention_warps("NVIDIA GeForce RTX 5060 Ti") == 8);
static_assert(paired_attention_warps("NVIDIA GeForce RTX 5090") == 8);
static_assert(paired_attention_warps("NVIDIA GeForce RTX 3060") == 0);
static_assert(paired_attention_warps("NVIDIA GeForce RTX 3070") == 0);
static_assert(paired_attention_warps("NVIDIA GeForce RTX 4090 Laptop GPU") == 0);
static_assert(graph_last_position("NVIDIA GeForce RTX 3090", "auto") == 1024);
static_assert(graph_last_position("NVIDIA GeForce RTX 3090", "1") >= 8192);
static_assert(graph_last_position("NVIDIA GeForce RTX 4090", "auto") >= 8192);
static_assert(graph_last_position("NVIDIA GeForce RTX 5060 Ti", "auto") >= 8192);
static_assert(graph_last_position("NVIDIA GB10", "auto") >= 8192);
static_assert(graph_last_position("NVIDIA GeForce RTX 5090", "auto") == 16384 - 8);
static_assert(graph_last_position("NVIDIA GeForce RTX 5090", "0") == 0);
static_assert(graph_last_position("NVIDIA GeForce RTX 3060", "auto") == 0);
static_assert(graph_last_position("NVIDIA GeForce RTX 3070", "auto") == 0);
static_assert(fast_projection_requested("auto", 512, false, true));
static_assert(fast_projection_requested("1", 512, false, true));
static_assert(!fast_projection_requested("0", 512, false, true));
static_assert(!fast_projection_requested("", 512, false, true));
static_assert(!fast_projection_requested("auto", 128, false, true));
static_assert(!fast_projection_requested("auto", 512, true, true));
static_assert(!fast_projection_requested("auto", 512, false, false));
static_assert(xxs_projection(512, 16, 6656, 19968));
static_assert(xxs_projection(512, 16, 19968, 6656));
static_assert(!xxs_projection(511, 16, 6656, 19968));
static_assert(!xxs_projection(512, 17, 6656, 19968));
static_assert(!xxs_projection(512, 16, 6656, 4096));
static_assert(!xxs_projection(512, 16, 4096, 6656));
static_assert(checked_swa("NVIDIA GeForce RTX 5090", 16384, 512, 8));
static_assert(!checked_swa("NVIDIA GeForce RTX 5090", 4096, 512, 8));
static_assert(!checked_swa("NVIDIA GeForce RTX 5090", 16384, 512, 2));
static_assert(!checked_swa("NVIDIA GeForce RTX 5060 Ti", 16384, 512, 8));
static_assert(fits_with_draft(10, 8, 2));
static_assert(!fits_with_draft(10, 8, 3));
static_assert(!fits_with_draft(10, 11, 0));

#define require(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

template<class F> void rejected(F fn) {
    try { fn(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("expected a memory guard");
}

int main(int argc, char** argv) try {
    require(argc == 2);
    constexpr uint64_t ram = 48 * 1024 * MiB;
    require(prompt_capacity(true, 4096, 0) < wide_threshold);
    require(prompt_capacity(true, 8192, 0) < wide_threshold);
    require(prompt_capacity(true, 8193, 0) == wide_threshold);
    require(prompt_capacity(false, 131072, 512) == 512);
    require(prompt_extra(128, false) == 0);
    require(prompt_extra(128, true) == 10 * MiB);
    require(prompt_extra(256, true) == 202 * MiB);
    require(prompt_extra(512, true) == 586 * MiB);
    // Measured 3070 profiles, plus the exact reserve boundary at the smaller batch.
    constexpr auto compact = 6771 * MiB + MiB / 4;
    const auto fit = resident_target(7730 * MiB, compact, -1, 0);
    require(fit.rows == 32 && fit.budget == 6772 * MiB);
    require(resident_target(7730 * MiB, compact, 768, 128).rows == 0);
    require(resident_target(7730 * MiB, compact, 1024, 0).rows == 0);
    require(resident_target(7730 * MiB, 6590 * MiB, 768, 0).rows == 128);
    require(resident_target(7730 * MiB, 6590 * MiB, 768, 32).rows == 32);
    require(resident_target(7730 * MiB, 6590 * MiB, 768, 256).rows == 0);
    require(resident_target(compact + 958 * MiB, compact, 0, 0).rows == 32);
    require(resident_target(compact + 958 * MiB - 1, compact, 0, 0).rows == 0);
    require(resident_target(768 * MiB, compact, 0, 0).rows == 0);
    const auto large = resident_target(compact + 2048 * MiB, compact, 768, 0, true);
    require(large.rows == 512 && large.budget == compact + 384 * MiB);
    require(resident_target(compact + 2048 * MiB, compact, 1153, 0, true).rows == 128);
    require(resident_target(compact + 2048 * MiB, compact, 768, 32, true).rows == 32);
    require(staged_target(7679 * MiB, compact, 768, ram).budget == 6721 * MiB);
    require(staged_target(7679 * MiB, compact, 768, 9216 * MiB - 1).rows == 0);
    require(staged_target(compact + 830 * MiB, compact, 768, ram).rows == 32);
    require(staged_target(compact + 830 * MiB - 1, compact, 768, ram).rows == 0);
    require(staged_target(compact + 958 * MiB, compact, 768, ram).rows == 0);
    // WDDM can report a smaller CUDA budget than physical memory.
    // Never override a forced batch or shorten the caller's context to fit.
    require(wddm_target(7710 * MiB, 7068 * MiB, compact, 768, 0, 4096).rows == 8);
    require(wddm_target(7710 * MiB, 7068 * MiB, compact, 768, 0, 1280).rows == 32);
    require(wddm_target(7710 * MiB, 7068 * MiB, compact, 768, 32, 4096).rows == 0);
    require(wddm_target(7710 * MiB, 7068 * MiB, compact, 768, 0, 4097).rows == 0);
    require(wddm_target(0, 7068 * MiB, compact, 768, 0, 4096).rows == 0);
    require(wddm_target(7710 * MiB, 7000 * MiB, compact, 768, 0, 4096).rows == 0);
    require(wddm_target(7710 * MiB, 7068 * MiB, compact, 1024, 0, 4096).rows == 0);
    // Test both memory readings independently and charge the full KV
    // reserve before selecting a 512-row tile. A missing WDDM reading is zero.
    constexpr auto roomy = compact + 2048 * MiB;
    require(prefill_target(roomy, std::nullopt, compact, 768, 0, 4096, 0, true).rows == 512);
    require(prefill_target(roomy, roomy, compact, 768, 0, 4096, 0, true).rows == 512);
    require(prefill_target(roomy, roomy, compact, 768, 512, 4096, 0, true).rows == 512);
    require(prefill_target(roomy, roomy, compact, 768, 128, 4096, 0, true).rows == 128);
    require(prefill_target(roomy, roomy - 1, compact, 768, 0, 4096, 0, true).rows == 128);
    require(prefill_target(roomy - 1, roomy, compact, 768, 0, 4096, 0, true).rows == 128);
    require(prefill_target(roomy, roomy, compact, 768, 0, 4097, 52 * MiB, true).rows == 128);
    require(prefill_target(roomy, 0, compact, 768, 0, 4096, 0, true).rows == 0);
    require(prefill_target(7068 * MiB, 7710 * MiB, compact, 768, 0, 4096, 0, true).rows == 8);
    if (std::string_view(argv[1]) == "--policy") {
        std::puts("Muse Auto policy OK (without GGUF placement)");
        return 0;
    }
    const strata::GgufFile model(argv[1]);
    require(context_size(model, 0, 256) == 4096);
    require(context_size(model, 0, 131072) == 131072);
    require(context_size(model, 131072, 130944) == 131072);
    for (auto size : {4095, 1048577}) {
        try {
            context_size(model, size, 4096);
            throw std::runtime_error("expected context guard");
        } catch (const std::invalid_argument&) {}
    }
    const auto short_extra = context_extra(model, 4096);
    require(short_extra == 0 && context_extra(model, 4097) == 52 * MiB);
    require(context_extra(model, 32768) == 364 * MiB);
    int gate_up = 0, down = 0;
    require(supports_prefill(model, [&](int type, int cols) {
        if (cols == 6656) ++gate_up;
        if (cols == 19968) ++down;
        return type == int(strata::quant::Type::IQ4_XS);
    }));
    require(gate_up == 104 && down == 52);
    require(!supports_prefill(model, [](int, int cols) { return cols == 6656; }));
    require(resident_target(7730 * MiB, target_bytes(model), -1, 0).rows == 0);
    const auto long_extra = context_extra(model, 131072);
    require(weight_budget(7068 * MiB, 8188 * MiB, 1024, long_extra + prompt_extra(512, true)) == 2310 * MiB);
    require(long_extra == 1612 * MiB);
    require(weight_budget(7068 * MiB, 8188 * MiB, -1, long_extra) == 3124 * MiB);
    require(weight_budget(7068 * MiB, 8188 * MiB, -1, context_extra(model, 1048576)) == 0);
    const auto budget = weight_budget(7068 * MiB, 8188 * MiB, -1, short_extra);
    require(budget == 4736 * MiB);
    require(weight_budget(1024 * MiB, 8192 * MiB, -1, short_extra) == 0);
    require(weight_budget(7068 * MiB, 8188 * MiB, 1024, short_extra) == 4508 * MiB);
    const auto p = place(model, budget, ram, true);
    require(p.resident == 6 && p.pinned > 0 && p.tiles == 0);
    require(place(model, budget, ram, true, 3).resident == 3);
    require(place(model, budget, ram, false).resident >= p.resident);
    require(place(model, 24 * 1024 * MiB, ram, true).resident == 52);
    rejected([&] { place(model, 0, ram, true); });
    rejected([&] { place(model, budget, ram, true, 7); });
    rejected([&] { place(model, budget, p.pinned + 8192 * MiB - 1, true); });
    std::puts("Muse Auto placement OK");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

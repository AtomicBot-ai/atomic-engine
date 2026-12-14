#include "prompt_budget.hpp"
#include "ranked_route.hpp"
#include <limits>
#include <vector>
#include <string>

using strata::poly::plan_prompt_rows;

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--prefill-mask") {
        using strata::poly::refresh_prefill_bias;
        float rows[] = {7.f, 0.f, 0.f, 0.f, 7.f};
        std::vector<float*> slots{nullptr, rows, nullptr};
        if (!refresh_prefill_bias(rows + 1, 3, slots, .25f) || rows[2] != .25f) return 25;
        slots[1] = rows + 1;
        if (refresh_prefill_bias(rows + 1, 3, slots, .25f)) return 26;
        slots = {rows};
        if (!refresh_prefill_bias(rows + 1, 3, slots, .25f) || rows[1] != .25f || rows[2] != 0.f) return 27;
        slots.clear();
        if (!refresh_prefill_bias(rows + 1, 3, slots, .25f) || rows[1] != 0.f) return 28;
        return rows[0] == 7.f && rows[4] == 7.f ? 0 : 29;
    }
    if (argc == 2 && std::string(argv[1]) == "--prefill-skip") {
        using strata::poly::prune_prefill_row;
        const auto cached = [](int e) { return e == 2; };
        // Top two and cached experts are protected. A tie with the
        // threshold also survives. The last choice alone is pruned.
        for (bool renorm : {false, true}) {
            int32_t ids[] = {0, 1, 2, 3, 4};
            float w[] = {10, 1, 1, 3, 1};
            if (prune_prefill_row(ids, w, 5, 5, 3.f / 16, renorm, cached) != 1) return 18;
            if (ids[4] != -1 || w[4] != 0.f) return 19;
            for (int i = 0; i < 4; ++i) if (ids[i] != i) return 20;
            const float scale = renorm ? 16.f / 15 : 1.f;
            if (w[0] != 10 * scale || w[1] != scale || w[2] != scale || w[3] != 3 * scale) return 21;
        }
        int32_t ids[] = {0, 1, 3};
        float w[] = {1, 1, 0};
        if (prune_prefill_row(ids, w, 3, 4, 0.f, true, cached)) return 22;
        w[0] = std::numeric_limits<float>::quiet_NaN();
        if (prune_prefill_row(ids, w, 3, 4, .1f, true, cached) || ids[2] != 3) return 23;
        w[0] = w[1] = 0.f;
        if (prune_prefill_row(ids, w, 3, 4, .1f, true, cached) || ids[2] != 3) return 24;
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--prefill-bias") {
        using strata::poly::prefill_bias_eligible;
        if (prefill_bias_eligible(0, 0) || prefill_bias_eligible(-1, 256)) return 14;
        if (!prefill_bias_eligible(65, 65) || prefill_bias_eligible(65, 64)) return 15;
        if (!prefill_bias_eligible(256, 256) || prefill_bias_eligible(257, 256)) return 16;
        if (!prefill_bias_eligible(INT64_MAX, 0) || prefill_bias_eligible(INT64_MAX, 1048576)) return 17;
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--expert-overlap") {
        using strata::poly::prompt_offsets;
        // A 1536-row Qwen4 batch, and smaller remaps on either side of
        // the point where layer scratch exceeds the expert product size.
        for (size_t n : {256, 512, 1536}) {
            const size_t prefix = 128 * n, product = (1024 + 512 + 2048) * 8 * n * sizeof(float);
            for (size_t layer : {product / 2, product, product + 256}) {
                std::array<size_t, 10> sizes = {1024 * 32 * n, 512 * 32 * n, 2048 * 32 * n,
                    4, 321, 256, 0, 511, prefix + layer, 3};
                std::array<size_t, 10> separate{}, shared{};
                size_t full = prompt_offsets(sizes, separate, 0);
                size_t used = prompt_offsets(sizes, shared, layer);
                if (full - used != std::min(layer, product) || shared[8] || shared[0] != prefix) return 32;
                for (size_t i = 0; i < sizes.size(); ++i) {
                    if (shared[i] % 256 || shared[i] + sizes[i] > used) return 33;
                    if (i != 8 && i >= 3 && shared[i] < sizes[8]) return 34;
                    if (i && separate[i] < separate[i-1] + sizes[i-1]) return 35;
                    if (i && i != 8 && shared[i] < shared[i-1] + sizes[i-1]) return 36;
                }
                if (shared[9] < shared[7] + sizes[7]) return 37;
                for (size_t bad : {layer + 1, sizes[8] + 256}) {
                    try { prompt_offsets(sizes, shared, bad); return 38; }
                    catch (const std::logic_error&) {}
                }
            }
        }
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--mtp-short-read") {
        using strata::poly::mtp_prompt_capacity;
        for (int n : {1, 31, 32, 63, 64}) {
            if (mtp_prompt_capacity(1536, n, 0, 4) != 64) return 39;
        }
        if (mtp_prompt_capacity(1536, 65, 0, 4) != 128 ||
            mtp_prompt_capacity(1536, 64, 192, 4) != 192 ||
            mtp_prompt_capacity(1536, 257, 0, 4) != 320) return 40;
        if (mtp_prompt_capacity(700, 699, 0, 4) != 700 ||
            mtp_prompt_capacity(1536, 0, 0, 4) != 1536 ||
            mtp_prompt_capacity(INT32_MAX, INT32_MAX - 1, 0, 4) != INT32_MAX) return 41;
        for (int mode : {1, 2, 3})
            if (mtp_prompt_capacity(1536, 64, 0, mode) != 256) return 42;
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--mtp-split-projection") {
        using strata::poly::mtp_prompt_capacity;
        for (int n : {1, 64, 65, 255, 256}) {
            if (mtp_prompt_capacity(1536, n, 0, 3) != 256) return 28;
        }
        if (mtp_prompt_capacity(1536, 257, 0, 3) != 512 ||
            mtp_prompt_capacity(1536, 65, 1024, 3) != 1024) return 29;
        if (mtp_prompt_capacity(700, 513, 0, 3) != 700 ||
            mtp_prompt_capacity(INT32_MAX, INT32_MAX - 1, 0, 3) != INT32_MAX) return 30;
        if (mtp_prompt_capacity(1536, 255, 0, 2) != 1024) return 31;
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--mtp-capacity") {
        using strata::poly::mtp_prompt_capacity;
        if (mtp_prompt_capacity(1536, 64, 0) != 256 || mtp_prompt_capacity(1536, 65, 0) != 512) return 8;
        if (mtp_prompt_capacity(1536, 16, 512) != 512 || mtp_prompt_capacity(1536, 129, 512) != 768) return 9;
        if (mtp_prompt_capacity(700, 200, 0) != 700 || mtp_prompt_capacity(32, 1, 0) != 32) return 10;
        if (mtp_prompt_capacity(1536, 0, 0) != 1536 || mtp_prompt_capacity(1536, 2063, 0) != 1536) return 11;
        if (mtp_prompt_capacity(INT32_MAX, INT32_MAX - 1, 0) != INT32_MAX) return 12;
        return 0;
    }
    // One byte per row makes the budget boundaries exact. Even with many
    // missing experts Horizon should give the largest fitting batch priority.
    auto price = [](int rows) { return std::size_t(rows); };
    auto choose = [&](int limit, int budget) { return plan_prompt_rows(limit, budget, 4096, 6, true, price); };
    if (choose(1024, 1024) != 1024 || choose(1024, 1023) != 512) return 1;
    if (choose(1024, 511) != 256 || choose(1024, 255) != 128) return 2;
    if (choose(1024, 127) != 64 || choose(1024, 63) != 0) return 3;
    if (choose(700, 700) != 700 || choose(700, 699) != 512 || choose(32, 32) != 32) return 4;
    // Other paths prefer full residency, then the original hybrid fraction.
    if (plan_prompt_rows(1024, 1024, 512, 6, false, price) != 512) return 5;
    if (plan_prompt_rows(1024, 1536, 4096, 6, false, price) != 256) return 6;
    if (plan_prompt_rows(1024, 1536, 4096, 8, false, price) != 128) return 7;
    return 0;
}

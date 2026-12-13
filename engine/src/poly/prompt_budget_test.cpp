#include "prompt_budget.hpp"
#include <string>

using strata::poly::plan_prompt_rows;

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--prefill-bias") {
        using strata::poly::prefill_bias_eligible;
        if (prefill_bias_eligible(0, 0) || prefill_bias_eligible(-1, 256)) return 14;
        if (!prefill_bias_eligible(65, 65) || prefill_bias_eligible(65, 64)) return 15;
        if (!prefill_bias_eligible(256, 256) || prefill_bias_eligible(257, 256)) return 16;
        if (!prefill_bias_eligible(INT64_MAX, 0) || prefill_bias_eligible(INT64_MAX, 1048576)) return 17;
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

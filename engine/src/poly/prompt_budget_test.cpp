#include "prompt_budget.hpp"

using strata::poly::plan_prompt_rows;

int main() {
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

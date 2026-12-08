#include "dflash_window.hpp"
#include <limits>

int main() {
    strata::poly::DFlashWindow plan;
    for (int i = 0; i < 8; ++i) plan.observe(3, 3, 9, false);
    if (plan.choose(3) != 3 || plan.choose(1) != 1) return 1;
    // Same acceptance, different relative cost. Capture and invalid
    // timings must not make a cheap wide block look expensive.
    for (int i = 0; i < 3; ++i) plan.observe(2, 2, 8, false);
    plan.observe(3, 0, 1000, true);
    plan.observe(3, 0, std::numeric_limits<double>::infinity(), false);
    if (plan.choose(3) != 3 || plan.choose(2) != 2) return 2;
    for (int i = 0; i < 5; ++i) plan.observe(3, 3, 25, false);
    if (plan.choose(3) != 2) return 3;
    for (int i = 0; i < 12; ++i) plan.observe(2, 2, 8, false);
    if (plan.choose(3) != 3) return 4;
    for (int i = 0; i < 12; ++i) plan.observe(3, 3, 6, false);
    if (plan.choose(3) != 3) return 5;

    strata::poly::DFlashWindow poor;
    for (int i = 0; i < 5; ++i) poor.observe(3, 0, 12, false);
    if (poor.choose(3) != 2) return 6;
    for (int i = 0; i < 2; ++i) poor.observe(2, 0, 10, false);
    if (poor.choose(3) != 1) return 7;
    for (int i = 0; i < 3; ++i) poor.observe(1, 0, 6, false);
    if (poor.choose(3) != 1 || poor.choose(2) != 1 || poor.choose(1) != 1) return 8;
    return 0;
}

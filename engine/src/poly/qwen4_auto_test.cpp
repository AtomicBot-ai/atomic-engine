#include "qwen4_auto.hpp"

#include <cassert>
#include <limits>

using strata::poly::qwen4_plan;

int main() {
    assert(!qwen4_plan(6655, 12.).enabled);
    assert(qwen4_plan(6656, 12.).enabled);
    assert(qwen4_plan(7068, 12.5, false, 512).enabled);
    assert(!qwen4_plan(7068, 12.5, false, 1024).enabled);
    assert(!qwen4_plan(7068, 12.5, false, 512, 1024).enabled);
    assert(qwen4_plan(7168, 12.5, false, 512, 1024).enabled);
    assert(!qwen4_plan(8192, 0.).enabled);
    assert(!qwen4_plan(8192, -1.).enabled);
    assert(!qwen4_plan(8192, std::numeric_limits<double>::quiet_NaN()).enabled);
    assert(!qwen4_plan(8192, std::numeric_limits<double>::infinity()).enabled);

    const auto slow = qwen4_plan(7168, 12.3);
    assert(slow.enabled && slow.hybrid && slow.spare);
    const auto fast = qwen4_plan(8192, 26.);
    assert(fast.enabled && !fast.hybrid && !fast.spare);
    const auto roomy = qwen4_plan(9216, 18.);
    assert(roomy.enabled && !roomy.hybrid && roomy.spare);
    const auto slow_roomy = qwen4_plan(9700, 11.);
    assert(slow_roomy.enabled && !slow_roomy.hybrid && slow_roomy.spare);
    const auto fast_direct = qwen4_plan(7700, 25., true);
    assert(fast_direct.enabled && !fast_direct.hybrid && fast_direct.spare);
    using strata::poly::qwen4_direct_ple;
    assert(qwen4_direct_ple(33, 30));
    assert(!qwen4_direct_ple(33, 33));
    assert(!qwen4_direct_ple(33, 0));
    using strata::poly::poly_auto_enabled;
    assert(poly_auto_enabled(true, nullptr, nullptr, true));
    assert(poly_auto_enabled(true, nullptr, nullptr, false));
    assert(!poly_auto_enabled(false, nullptr, nullptr, true));
    assert(poly_auto_enabled(false, "1", nullptr, true));
    assert(poly_auto_enabled(false, "1", nullptr, false));
    assert(poly_auto_enabled(false, nullptr, "1", true));
    assert(!poly_auto_enabled(false, nullptr, "1", false));
    assert(!poly_auto_enabled(true, nullptr, "0", true));
    assert(!poly_auto_enabled(false, "1", "0", true));
    assert(!poly_auto_enabled(false, "1", "", true));
    assert(!poly_auto_enabled(false, "10", nullptr, false));
    const auto large = qwen4_plan(12000, 56.5);
    assert(large.enabled && !large.hybrid && large.spare);
}

// Standalone check for Metal staging order and settings. No model or GPU required.
#include "../../src/poly/metal_stage.hpp"
#include <cassert>

namespace stage = strata::poly::metal_stage;

struct Serial {
    template<class F> void run(int n, const F& fn) {
        for (int i = 0; i < n; ++i) fn(i);
    }
};

int main() {
    assert(!stage::sort_enabled(nullptr) && !stage::sort_enabled("off") && stage::sort_enabled("True"));
    assert(stage::threads(nullptr) == 4 && stage::threads("1") == 1 && stage::threads("16") == 16);
    for (auto v : {"0", "-1", "17", "1.5", "2x"}) {
        try { stage::threads(v); return 1; } catch (const std::runtime_error&) {}
    }
    try { stage::sort_enabled("maybe"); return 1; } catch (const std::runtime_error&) {}

    Serial pool;
    const int32_t experts[] = {7, 2, 9, 2};
    std::vector<int> order, direct, sorted;
    stage::run(pool, experts, 4, false, order, [&](int i) { direct.push_back(i); });
    stage::run(pool, experts, 4, true, order, [&](int i) { sorted.push_back(i); });
    assert((sorted == std::vector<int>{3, 9, 0, 6, 4, 10, 1, 7, 5, 11, 2, 8}));
    std::sort(sorted.begin(), sorted.end());
    assert(sorted == direct && sorted.size() == 12);
    sorted.clear();
    stage::run(pool, experts + 2, 2, true, order, [&](int i) { sorted.push_back(i); });
    stage::run(pool, nullptr, 0, true, order, [&](int i) { sorted.push_back(i); });
    assert((sorted == std::vector<int>{3, 0, 4, 1, 5, 2}));
}

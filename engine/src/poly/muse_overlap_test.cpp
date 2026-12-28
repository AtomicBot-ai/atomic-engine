// Standalone CPU test of the Muse split controller. No model or CUDA required.
#include "muse_overlap.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>

using strata::poly::muse::Overlap;

#define require(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

// Feed the cost of the selected fraction of each full matrix. One outlier
// in every group should have no effect on the median or the next choice.
static void calibrate(Overlap& state, double cpu, double gpu) {
    int calls = 0;
    while (state.sampling()) {
        require(state.begin());
        const int pct = state.percent();
        require(pct >= Overlap::minimum && pct <= Overlap::maximum);
        state.observe(cpu * (100 - pct) * (calls % Overlap::batch ? 1 : 100), gpu * pct);
        require(++calls <= 4 * Overlap::batch);
    }
}

int main() try {
    for (int type : {10,12,13,14,16,17,18,21,22,23}) {
        Overlap state(type);
        require(state.initial() == (type == 23 ? 18 : type <= 14 ? 22 : 25));
        state.observe(0, 1);
        state.observe(1, std::numeric_limits<double>::quiet_NaN());
        require(state.samples() == 0);
        calibrate(state, 2, 3);
        require(std::abs(state.percent() - 40) <= 1);
        for (int i = 0; i < 256; ++i) require(!state.begin());
        calibrate(state, 1, 10);
        require(state.percent() == 12);
        Overlap high(type);
        calibrate(high, 10, 1);
        require(high.percent() >= 49); // Within the one-point dead band at the cap.
    }
    Overlap regression(16);
    for (int i = 0; i < Overlap::batch; ++i) regression.observe(3, 1);
    require(regression.percent() == 37);
    for (int i = 0; i < Overlap::batch; ++i) regression.observe(3, 5);
    require(regression.percent() == 31);
    for (int i = 0; i < Overlap::batch; ++i) regression.observe(4, 4);
    require(regression.percent() == 25 && !regression.sampling());

    for (int rows : {6656,19968}) {
        const int first = Overlap::rows(rows, 19968, Overlap::minimum);
        require(Overlap::rows(rows, 19968, 0) == 0);
        for (int pct = Overlap::minimum; pct <= Overlap::maximum; ++pct) {
            const int split = Overlap::rows(rows, 19968, pct);
            require(split >= first && split <= rows / 2 && split % 16 == 0);
            require((split-first) + (rows-split) == rows-first);
        }
    }
    require(Overlap::rows(19968, 512, 50) == 512);
    std::puts("Muse overlap controller passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

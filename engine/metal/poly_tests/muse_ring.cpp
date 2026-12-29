#include "../src/poly/muse_ring.hpp"
#include <cstdio>

using namespace strata::poly::metal_detail;

static_assert(muse_ring_shape(true, true, true, true, 17, 2048, 2055, 2048));
static_assert(muse_ring_shape(true, true, true, true, 17, 2048, 2176, 65536));
static_assert(!muse_ring_shape(true, true, true, true, 17, 2048, 2176, 65537));
static_assert(!muse_ring_shape(true, true, true, true, 17, 2048, 2176, 2168));
static_assert(muse_ring_shape(true, true, true, true, 17, 2048, 2176, 2169));
static_assert(!muse_ring_shape(true, true, true, true, 17, 2048, 2054, 2048));
static_assert(!muse_ring_shape(true, true, true, true, 17, 1024, 2055, 2048));
static_assert(!muse_ring_shape(true, true, true, true, 1, 2048, 2055, 2048));
static_assert(!muse_ring_shape(false, true, true, true, 17, 2048, 2055, 2048));
static_assert(!muse_ring_shape(true, false, true, true, 17, 2048, 2055, 2048));
static_assert(!muse_ring_shape(true, true, false, true, 17, 2048, 2055, 2048));
static_assert(!muse_ring_shape(true, true, true, false, 17, 2048, 2055, 2048));

int main() {
    MuseRingTrial sample{true, {100, 100, 100, 100}, {95, 90, 90, 101}};
    if (!sample.use_ring()) return 1;
    sample.ring[0] = 96;
    if (sample.use_ring()) return 2;
    sample.ring[0] = 0;
    if (sample.use_ring()) return 3;
    sample.ring[0] = 90;
    sample.matched = false;
    if (sample.use_ring()) return 4;

    // Test the production pipelines and all split outputs, without requiring
    // a specific device to win the timing comparison.
    const auto& trial = muse_ring_trial();
    if (!trial.matched || &trial != &muse_ring_trial()) return 5;
    for (int i = 0; i < 4; ++i)
        std::printf("tree %.2f us, ring %.2f us (3 dispatches)\n", trial.tree[i]*1e6, trial.ring[i]*1e6);
    std::puts(trial.use_ring() ? "matched, selected ring" : "matched, selected tree");
}

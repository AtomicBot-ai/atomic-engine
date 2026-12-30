#include "stage_ring.hpp"

#include <cassert>
#include <cstdio>

using strata::poly::StageRing;

int main() {
    constexpr std::size_t cap = 512u << 20, tail = 256;
    StageRing ring;
    assert(ring.capacity(cap, tail) == 0);
    // GSQ-RCO IQ2_S and Q8_0 both fit a ring. Q8_0 needs more
    // than two rounds for an entirely cold layer of 256 experts.
    ring.include(901120, 450560);
    assert(ring.capacity(cap, tail) == 198);
    ring.include(2228224, 1114112);
    assert(ring.capacity(cap, tail) == 80);
    assert(ring.stride(80, tail) * 2 <= cap + 256 + tail);
    assert(ring.stride(81, tail) * 2 > cap + 256 + tail);

    // Mixed projections can reach their maxima in different layers.
    StageRing mixed;
    mixed.include(1441792, 344064);
    mixed.include(1007616, 450560);
    assert(mixed.capacity(cap, tail) == 141);

    // The two aligned halves include separate read-ahead guards.
    StageRing odd{257, 255};
    assert(odd.capacity(1024, tail) == 0);
    assert(odd.capacity(1536, tail) == 1);
    assert(odd.stride(1, tail) == 1024);
    std::puts("stage_ring OK");
}

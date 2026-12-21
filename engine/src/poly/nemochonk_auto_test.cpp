#ifdef NDEBUG
#undef NDEBUG
#endif
#include "nemochonk_auto.hpp"
#include <cassert>

using namespace strata::poly::nano_auto;

int main() {
    Inputs hw;
    hw.available = 30106*MiB;
    hw.fixed = 3800*MiB;
    hw.largest = 816*MiB;
    hw.experts = 56*hw.largest;
    hw.cores = 15;
    hw.tc = hw.cpu_supported = hw.avx2 = hw.pin_room = true;
    Request r;
    r.local_dflash = true;
    auto p = choose(hw,r);
    assert(p.mx && p.cache && p.context == 32768 && p.batch == 2048);
    assert(p.threads == 15 && p.depth == 3 && !p.dflash);
    hw.available = 72*GiB;
    p = choose(hw,r);
    assert(p.dflash && p.threads == 0 && !p.cache);
    r.no_draft = true;
    assert(!choose(hw,r).dflash && choose(hw,r).depth == 0);

    hw.available = 30106*MiB;
    hw.pin_room = false;
    assert(!choose(hw,r).mx && choose(hw,r).batch == 256);
    hw.tc = false;
    r.force_mx = true;
    try {
        choose(hw,r);
        assert(false);
    } catch (const std::invalid_argument&) {}
    r = {};
    hw.mx = false;
    hw.avx2 = false;
    hw.available = overhead(hw,8192,256,3,false);
    p = choose(hw,r);
    // Give up speculation before reducing the available context.
    assert(p.context == 16384 && p.batch == 64 && p.depth == 0 && p.threads == 0);
    r.depth = 3;
    r.explicit_draft = true;
    p = choose(hw,r);
    assert(p.context == 8192 && p.batch == 256 && p.depth == 3);
    r.context = 32768;
    try {
        choose(hw,r);
        assert(false);
    } catch (const std::invalid_argument&) {}
    r.context = 4096;
    r.batch = 64;
    p = choose(hw,r);
    assert(p.context == 4096 && p.batch == 64);

    Rates rates;
    assert(rates.next(true,true) == Mode::plain);
    rates.add(Mode::plain,60.,6);
    assert(rates.next(false,false) == Mode::plain);
    assert(rates.next(true,true) == Mode::lookup);
    for (int i = 0; i < 4; ++i) rates.add(Mode::lookup,16.,1);
    assert(rates.next(true,false) == Mode::plain);
    assert(rates.next(true,true) == Mode::dflash);
    for (int i = 0; i < 4; ++i) rates.add(Mode::dflash,24.,3);
    assert(rates.next(true,true) == Mode::dflash);
    rates.add(Mode::dflash,60.,1);
    assert(rates.next(true,true) == Mode::plain);
}

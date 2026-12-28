#ifdef NDEBUG
#undef NDEBUG
#endif
#include "nemochonk_auto.hpp"
#include <cassert>

using namespace strata::poly::nano_auto;

static void set_streaming(const char* name, bool enabled) {
#ifdef _WIN32
    assert(_putenv_s(name, enabled ? "1" : "") == 0);
#else
    assert(setenv(name, enabled ? "1" : "0", 1) == 0);
#endif
}

int main() {
    constexpr auto mx_stream = "POLY_NANO_MX_STREAM";
    constexpr auto iq_stream = "POLY_NANO_IQ_STREAM";
    set_streaming(mx_stream, false);
    set_streaming(iq_stream, false);
    constexpr int million = 1 << 20;
    static_assert(strata::poly::NemoChonk::max_context > million);
    for (int ctx : {32768, 40961, 131072, 262144, million}) {
        for (int capacity : {1, 5, 32, 256, 2048}) {
            const int depth = std::min(capacity-1,4);
            const size_t space = scratch_floats(capacity,ctx,depth);
            for (int stride : {2049,ctx-1,ctx}) {
                int tile = score_rows(capacity,ctx,depth,stride);
                assert(tile >= depth+1);
                assert(size_t(tile)*stride <= space && size_t(tile+1)*stride > space);
            }
        }
    }
    assert(score_rows(2048,million,3,million) == 80);
    Inputs hw;
    hw.max_context = million;
    hw.available = 30106*MiB;
    hw.fixed = 3800*MiB;
    hw.largest = 816*MiB;
    hw.experts = 56*hw.largest;
    hw.cores = 15;
    hw.tc = hw.cpu_supported = hw.avx2 = hw.pin_room = true;
    Request r;
    r.local_dflash = true;
    auto p = choose(hw,r);
    assert(p.mx && p.cache && p.context == 131072 && p.batch == 2048);
    assert(p.threads == 15 && p.depth == 3 && !p.dflash);
    // A fixed long window may need the general prefill path.
    r.context = 262144;
    p = choose(hw,r);
    assert(!p.mx && p.context == r.context && p.batch == 256 && !p.dflash);
    hw.max_context = 131072;
    try {
        choose(hw,r);
        assert(false);
    } catch (const std::invalid_argument&) {}
    r.context = 0;
    hw.max_context = 32768;
    assert(choose(hw,r).context == 32768);
    hw.max_context = million;
    hw.available = 72*GiB;
    p = choose(hw,r);
    assert(!p.dflash && p.context == million && !p.cache);
    hw.max_context = 2*million;
    hw.available = 128*GiB;
    assert(choose(hw,r).context == 2*million);
    hw.max_context = million;
    hw.available = 96*GiB;
    p = choose(hw,r);
    assert(p.dflash && p.threads == 0 && !p.cache);
    r.no_draft = true;
    assert(!choose(hw,r).dflash && choose(hw,r).depth == 0);

    hw.available = 60*GiB;
    p = choose(hw,r);
    assert(!p.cache && p.context == 524288);
    hw.available = 30106*MiB;
    hw.pin_room = false;
    assert(!choose(hw,r).mx && choose(hw,r).batch == 256);
#ifndef STRATA_GPU_METAL
    // Test with the 24 GiB pin budget exceeded and no draft.
    {
        auto small = hw;
        small.available = 22*GiB;
        small.pin_room = true;
        auto req = r;
        req.context = 8192;
        assert(choose(small,req).batch == 256);
        set_streaming(mx_stream, true);
        auto stream = choose(small,req);
        assert(stream.cache && !stream.mx && stream.batch == 4096);
        assert(choose(hw,req).batch == 4096);
        req.batch = 128;
        assert(choose(small,req).batch == 128);
        req.batch = 0;
        req.no_draft = false;
        assert(choose(small,req).batch == 256);
        req.no_draft = true;
        small.available = 46*GiB;
        assert(choose(small,req).mx && choose(small,req).batch == 2048);
        small.mx = false;
        assert(choose(small,req).batch == 256);
        set_streaming(mx_stream, false);

        small.iq2s = small.iq_streamable = true;
        small.experts = 27888*MiB;
        small.available = 22*GiB;
        assert(choose(small,req).batch == 256);
        set_streaming(iq_stream, true);
        assert(choose(small,req).batch == 2048);
        small.pin_room = false;
        assert(choose(small,req).batch == 256);
        small.pin_room = true;
        small.iq_streamable = false;
        assert(choose(small,req).batch == 256);
        small.iq_streamable = true;
        req.no_draft = false;
        assert(choose(small,req).batch == 256);
        req.no_draft = true;
        small.available = 46*GiB;
        assert(choose(small,req).batch == 256);
        set_streaming(iq_stream, false);
        small.iq_large = true;
        auto resident = choose(small,req);
        assert(!resident.cache && resident.batch == 1024);
        req.batch = 128;
        assert(choose(small,req).batch == 128);
        req.batch = 0;
        req.no_draft = false;
        assert(choose(small,req).batch == 256);
        req.no_draft = true;
        small.available = overhead(small,req.context,1024,0,false) + small.experts - 1;
        assert(choose(small,req).batch == 256);
    }
#endif
    hw.tc = false;
    r.force_mx = true;
    try {
        choose(hw,r);
        assert(false);
    } catch (const std::invalid_argument&) {}
    r = {};
    hw.mx = false;
    hw.tc = true;
    for (bool iq : {true,false}) {
        hw.iq2s = iq;
        hw.experts = (iq ? 29 : 51)*GiB;
        for (int cap : {131072,262144,million}) {
            hw.max_context = cap;
            p = choose(hw,r);
            assert(p.context == cap && !p.mx && p.batch == 256 && p.cache);
        }
    }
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

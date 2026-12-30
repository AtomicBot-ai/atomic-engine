#ifdef NDEBUG
#undef NDEBUG
#endif
#include "nemochonk_auto.hpp"
#include <cassert>

using namespace strata::poly::nano_auto;

static void set_streaming(const char* name, std::optional<bool> enabled) {
    const char* value = enabled.value_or(false) ? "1" : "0";
#ifdef _WIN32
    assert(_putenv_s(name, enabled ? value : "") == 0);
#else
    assert((enabled ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

int main() {
    FixedLayout fixed;
    assert(fixed.take(18, 512) == 0);
    assert(fixed.take(256, 512) == 256);
    assert(fixed.used == 512);
    try { fixed.take(1, 512); assert(false); } catch (const std::runtime_error&) {}
    assert(fixed.used == 512);
    FixedLayout large;
    assert(large.take(4*GiB+1, 5*GiB) == 0);
    assert(large.take(1, 5*GiB) == 4*GiB+256);
    try { large.take(size_t(-1), 5*GiB); assert(false); } catch (const std::runtime_error&) {}
    assert(cache_room(100, 140, 40) == 100);
    assert(cache_room(100, 170, 40) == 100);
    assert(cache_room(100, 104, 40) == 64);
    assert(cache_room(100, 39, 40) == 0);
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
    {
        Inputs iq;
        iq.available = 22*GiB;
        iq.fixed = 3900*MiB;
        iq.experts = 27888*MiB;
        iq.largest = 512*MiB;
        iq.max_context = 4096;
        iq.mx = false;
        iq.auto_iq = iq.iq_streamable = iq.iq2s = iq.tc = iq.pin_room = true;
        Request normal;
        normal.context = 4096;
        set_streaming("POLY_NANO_IQ_PREFILL", std::nullopt);
        set_streaming(iq_stream, false);
        assert(!choose(iq,normal).auto_iq);
        set_streaming(iq_stream, std::nullopt);
        const auto plain = choose(iq,normal);
        assert(plain.auto_iq && plain.batch == 2048 && plain.depth == 3 && !plain.dflash);
        {
            auto balanced = normal;
            balanced.balance_cache = true;
            auto limited = iq;
            limited.fixed = 4380*MiB;
            limited.largest = 660*MiB;
            limited.available = 5532*MiB;
            assert(choose(limited,normal).batch == 1024);
            assert(choose(limited,balanced).batch == 512);
            limited.available = overhead(limited,4096,512,3,false);
            assert(choose(limited,balanced).batch == 256);
            assert(choose(iq,balanced).batch == 2048);
        }
        assert(upload_bytes(iq.largest) == 64*MiB);
        assert(segment_room(6*GiB,7*GiB) == 0 && segment_room(6*GiB,6*GiB) == 0);
        for (size_t room : {segment_room(10*GiB,4*GiB), 28*GiB}) {
            auto other = iq;
            other.available = room;
            assert(choose(other,normal).auto_iq && choose(other,normal).batch == 2048);
        }
        for (auto flag : {&Inputs::auto_iq, &Inputs::iq_streamable, &Inputs::tc, &Inputs::iq2s}) {
            auto other = iq;
            other.*flag = false;
            assert(!choose(other,normal).auto_iq && choose(other,normal).batch == 256);
        }
        auto tight = iq;
        tight.available = overhead(tight,4096,512,3,false);
        assert(choose(tight,normal).auto_iq && choose(tight,normal).batch == 512);
        normal.context = 499;
        tight.available = overhead(tight,499,256,3,false);
        assert(!choose(tight,normal).auto_iq && choose(tight,normal).batch == 256);
        normal.context = 4096;
        normal.no_draft = true;
        const auto fixed = choose(iq,normal);
        assert(fixed.auto_iq && fixed.batch == 2048 && fixed.depth == 0);
        normal.batch = 128;
        assert(!choose(iq,normal).auto_iq && choose(iq,normal).batch == 128);
        normal.batch = 0;
        normal.manual_offload = true;
        assert(!choose(iq,normal).auto_iq);
        normal = {};
        normal.local_dflash = true;
        assert(choose(iq,normal).auto_iq && !choose(iq,normal).dflash);
        normal.dflash = true;
        assert(!choose(iq,normal).auto_iq);
        normal = {};
        normal.explicit_draft = true;
        assert(!choose(iq,normal).auto_iq);
        normal = {};
        iq.pin_room = false;
        assert(!choose(iq,normal).auto_iq);
        iq.pin_room = true;
        iq.available = 47*GiB;
        assert(!choose(iq,normal).auto_iq);
        iq.available = 22*GiB;
        set_streaming("POLY_NANO_IQ_PREFILL", false);
        assert(!choose(iq,normal).auto_iq);
    }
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

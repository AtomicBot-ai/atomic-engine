// Standalone CPU test, no CUDA headers, weights or GPU required.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "dsv41_auto.hpp"
#include "dsv41_context.hpp"
#include "dsv41_hybrid.hpp"
#include "strata/quant/types.hpp"
#include <cassert>
#include <string_view>

using namespace strata::poly::ds41_budget;

// GGUF format IDs are shared by CPU dispatch, preload and both GPU paths.
static_assert([] {
    using H = strata::poly::Dsv41Hybrid;
    using T = strata::quant::Type;
    for (int i = -1; i <= 149; ++i) {
        const auto t = T(i);
        const bool extended = t == T::Q2_K || t == T::Q3_K || t == T::Q4_K || t == T::IQ1_S || t == T::IQ2_S;
        const bool original = t == T::IQ1_M || t == T::IQ2_XXS || t == T::IQ2_XS;
        if (H::extended_type(i) != extended || H::ordered_type(i) != (original || extended)) return false;
    }
    return true;
}());

// A Q2_K-Fast gate/up can exceed its down, and a single Q4_K down
// determines the stride for all three slots. The legacy arena packs them.
constexpr size_t blocks = strata::poly::Dsv41Hybrid::width * strata::poly::Dsv41Hybrid::hidden / 256;
constexpr size_t q2 = blocks * 84, q3 = blocks * 110, q4 = blocks * 144;
static_assert(expert_stride(q3, q3, q2, true) == q3 + 4096);
static_assert(expert_stride(q2, q2, q4, true) == q4 + 4096);
static_assert(expert_stride(q2, q2, q4, false) == 2 * q2 + q4 + 4096);
static_assert(expert_stride(66 * blocks, 66 * blocks, 74 * blocks, true) == 74 * blocks + 4096);

static_assert(compact_adds_block(5599133696ull, 1598220288 + 512 * MiB, 327745536, 325601280));
static_assert(compact_adds_block(275, 100, 100, 25));
static_assert(!compact_adds_block(275, 100, 100, 24));
static_assert(!compact_adds_block(300, 100, 100, 99));
static_assert(compact_adds_block(300, 100, 100, 100));
static_assert(!compact_adds_block(99, 100, 100, 100));
static_assert(!compact_adds_block(275, 100, 0, 25));

template<class F> void rejects(F run, std::string_view reason) {
    try {
        run();
    } catch (const std::exception& e) {
        assert(std::string_view(e.what()).find(reason) != std::string_view::npos);
        return;
    }
    throw std::runtime_error("expected rejection");
}

static void cli(const char* path, std::string size, int expected) {
    strata::poly::Ds41Auto profile;
    // configure only checks that the draft path exists.
    std::vector<std::string> flags{"worker", "--serve", "--auto", "--model", "first.gguf", "--ds41-draft", path};
    if (!size.empty()) flags.insert(flags.end(), {"--max-context", size});
    std::vector<char*> raw;
    for (auto& f : flags) raw.push_back(f.data());
    int argc = int(raw.size());
    char** argv = raw.data();
    profile.configure(argc, argv);
    assert(profile.requested_context == expected);
    auto it = std::find(profile.args.begin(), profile.args.end(), "--max-context");
    assert(expected ? it != profile.args.end() && *++it == size : it == profile.args.end());
}

int main(int, char** argv) {
    const auto flag = [](const char* name, const char* value) {
#ifdef _WIN32
        assert(_putenv_s(name, value) == 0);
#else
        assert((*value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
    };
    constexpr auto compact = "STRATA_POLY_DS41_COMPACT";
    constexpr auto fast = "STRATA_POLY_DS41_CPU_FAST";
    flag(compact, "");
    flag(fast, "");
    cli(argv[0], "", 0);
    assert(std::getenv(compact) && std::string_view(std::getenv(compact)) == "1");
    assert(std::getenv(fast) && std::string_view(std::getenv(fast)) == "auto");
    flag(compact, "0");
    flag(fast, "0");
    cli(argv[0], "32769", 32769);
    assert(std::string_view(std::getenv(compact)) == "0");
    assert(std::string_view(std::getenv(fast)) == "0");
    flag(fast, "1");
    cli(argv[0], "8192", 8192);
    assert(std::string_view(std::getenv(fast)) == "1");
    for (auto s : {"0", "-1", "15", "16x", "1048577", "999999999999999"})
        rejects([&] { cli(argv[0], s, 0); }, "--max-context");

    // Synthetic inputs, deliberately far from the capacity boundaries.
    const Weights w{5 * GiB, 128 * MiB, 300 * MiB, 128 * GiB, 7 * GiB, 3 * MiB, 0};
    Capacity cap{64 * GiB, 0, 24 * GiB};
    constexpr int limit = 1048576;
    auto choose = [&](int n, uint64_t gguf = 1048576) { return choose_context(n, gguf, w, cap); };
    for (int n : {16, 31, 63, 64, 384, 513, 8193, 16384, 16385, 32768, 32769, limit})
        assert(choose(n).tokens == n);
    assert(choose(0, 32769).tokens == 32769);
    assert(choose(0, 2 * limit).tokens == limit);
    rejects([&] { choose(0, 0); }, "deepseek41.context_length");
    rejects([&] { choose(32769, 32768); }, "32768");
    rejects([&] { choose(limit + 1, 2 * limit); }, "1048576");
    rejects([&] { choose(15); }, "16..");

    const auto odd = choose(32769);
    const auto kv = (3 * (32769 / 2) + 32769) * 1024;
    assert(odd.host == kv + 32769 * sizeof(int32_t));
    assert(odd.memory.experts + odd.memory.reserve + w.packed_host + odd.draft_pages + odd.host + 2 * GiB <= cap.ram);
    cap.device_prefix = true;
    const auto device = choose(32769);
    assert(device.host + kv == odd.host && device.device == odd.device + kv);
    cap.device_prefix = false;
    const auto edge = choose(16384), sparse = choose(16385);
    assert(!edge.candidates && sparse.candidates == 64 * (2048 * 4 + 16384 * 256));
    assert(sparse.transition - edge.transition == (64 + 6) * (1 + 2049) * sizeof(float));
    assert(sparse.device > edge.device + 256 * MiB);
    assert(choose(16).transition < choose(64).transition);

    // Locate the first byte budget that admits the sparse Auto path.
    uint64_t low = 7 * GiB, high = cap.vram;
    while (high - low > 1) {
        cap.vram = low + (high - low) / 2;
        if (choose(0).tokens > 16384) high = cap.vram;
        else low = cap.vram;
    }
    cap.vram = low;
    assert(choose(0).tokens == 16384);
    assert(choose(32768).tokens == 32768);  // explicit can use some of the elastic cache
    rejects([&] { choose(limit); }, "VRAM");
    cap.vram = high;
    assert(choose(0).tokens == 16385);
    cap.reserve += GiB;
    rejects([&] { choose(32768); }, "VRAM");

    cap = Capacity{64 * GiB, 0, 24 * GiB};
    assert(cap.clamp_local(30 * GiB, GiB) == 0 && cap.vram == 24 * GiB);
    assert(cap.clamp_local(12 * GiB, GiB + 1) == 13 * 1024 + 1 && cap.vram == 11 * GiB - MiB);
    cap.clamp_local(GiB, 2 * GiB);
    assert(!cap.vram);
    rejects([&] { choose(0); }, "VRAM");
    cap = Capacity{14 * GiB, 0, 24 * GiB};
    assert(choose(0).tokens > 32768 && choose(0).tokens < limit);
    rejects([&] { choose(limit); }, "RAM");
    cap.expert_mib = 1024;
    assert(choose(32768).memory.experts == GiB);
    cap.expert_mib = -1;
    rejects([&] { choose(16); }, "expert cache");
    cap.ram = 11 * GiB;
    rejects([&] { choose(0); }, "insufficient RAM");

    // Emulate the 1214 IQ2_XXS metadata on a busy 8 GiB card. An explicit
    // context can use more pinned pairs but must never be silently reduced.
    const Weights tight{5590 * MiB, 103 * MiB, 292 * MiB, 128 * GiB, 7 * GiB,
                        4 * MiB, 20 * MiB, 55 * MiB + 512};
    cap = Capacity{48 * GiB, 0, 7068 * MiB};
    const auto placed = [&](int n, int forced = -1) { return place_context(n, limit, tight, cap, forced); };
    const auto partial = placed(0);
    assert(partial.memory.staged_attention == 12 && partial.tokens >= 16384);
    assert(placed(32769).tokens == 32769 && placed(32769).memory.staged_attention == 12);
    assert(placed(65536).tokens == 65536 && placed(65536).memory.staged_attention == 40);
    assert(placed(32769, 40).memory.staged_attention == 40);
    rejects([&] { placed(32769, 0); }, "VRAM");
    rejects([&] { placed(limit); }, "VRAM");
    cap.vram = 24 * GiB;
    assert(placed(0).memory.staged_attention == 0);
    assert(placed(32769, 12).memory.staged_attention == 12);
    cap.ram = 12 * GiB;
    rejects([&] { placed(32769, 12); }, "RAM");
    std::puts("DS41 context planning passed");
}

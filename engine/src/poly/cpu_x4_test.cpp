// src/poly/cpu_x4_test.cpp - the four-row dot products cpu_experts() takes (cpu_dot_x4) give, bit for bit, the one-row
// products they stand in for: random weight rows with real scales against activation rows quantized by the layer's own
// quantizer, several row lengths.  Exit 0 = pass (a type this CPU has no four-row kernel for is skipped), 1 = a value
// differs or a four-row kernel has a type this test does not know how to fill.
// Also checks batched cold-expert projection against the same routes applied one at a time.
#include "cpu_experts.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;

namespace {

// a finite half in +/- [2^-7, 2): a block scale
uint16_t scale_half(std::mt19937& rng) {
    return (uint16_t) (((rng() & 1u) << 15) | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
}

// Random bytes, then each block's scale fields made finite: where they sit in each type's block.
bool fill(Q::Type t, std::vector<uint8_t>& w, int blocks, std::mt19937& rng) {
    for (auto& b : w) b = (uint8_t) rng();
    const Q::TypeInfo* ti = Q::type_info((int) t);
    for (int i = 0; i < blocks; ++i) {
        uint8_t* b = w.data() + (size_t) i * ti->bytes;
        auto put = [&](size_t at) { const uint16_t h = scale_half(rng); std::memcpy(b + at, &h, 2); };
        switch (t) {
            case Q::Type::Q4_0: case Q::Type::Q8_0: case Q::Type::IQ4_XS: case Q::Type::IQ3_XXS:
            case Q::Type::IQ3_S: case Q::Type::IQ4_NL: case Q::Type::Q2_0: put(0); break;
            case Q::Type::Q4_K: case Q::Type::Q5_K: put(0); put(2); break;
            case Q::Type::Q6_K: put(208); break;
            case Q::Type::MXFP4: b[0] = (uint8_t) (118 + rng() % 18); break;
            default: return false;
        }
    }
    return true;
}

bool cold_tiles() {
    using strata::poly::CpuExpert;
    constexpr int width = 256, hidden = 320, tokens = 10, count = 3;
    constexpr auto gate = Q::Type::IQ3_S, up = Q::Type::Q2_0, down = Q::Type::IQ4_NL;
    std::mt19937 rng(0xc01du);
    auto weights = [&](Q::Type type, int m, int k) {
        std::vector<uint8_t> w(m * Q::row_bytes((int) type, k));
        fill(type, w, m * k / Q::type_info((int) type)->blck, rng);
        return w;
    };
    std::vector<uint8_t> g[count], u[count], d[count];
    for (int j = 0; j < count; ++j) {
        g[j] = weights(gate, hidden, width);
        u[j] = weights(up, hidden, width);
        d[j] = weights(down, width, hidden);
    }
    const auto fmt = Q::tmac_format_for(up, false);
    auto pack = [&](Q::Type type, const std::vector<uint8_t>& raw, int m, int k, std::vector<uint8_t>& packed) {
        packed.resize(Q::tmac_packed_bytes(m, k, fmt));
        return Q::tmac_pack_matrix(type, raw.data(), Q::row_bytes((int) type, k), m, k, fmt, packed.data());
    };
    std::vector<uint8_t> gp, upack, dp;
    if (!pack(gate, g[1], hidden, width, gp) || !pack(up, u[1], hidden, width, upack) ||
        !pack(down, d[1], width, hidden, dp)) {
        std::fprintf(stderr, "cpu_x4_test: failed to pack LUT weights\n");
        return false;
    }

    std::vector<float> x(tokens * width), out(tokens * width), expected(tokens * width);
    for (auto& v : x) v = (int(rng() % 129u) - 64) / 64.f;
    strata::poly::Workers pool(3);
    for (bool mixed : {false, true}) {
        std::vector<CpuExpert> routes;
        // Nine uses per expert cross the eight-use tile boundary; the omitted token still has an output row.
        for (int t = 0; t < tokens; ++t) {
            if (t == 3) continue;
            for (int r = 0; r < count; ++r) {
                const int j = (t + r) % count;
                CpuExpert e{g[j].data(), u[j].data(), d[j].data(), r == 1 ? -0.5f : 0.75f, t, 0.5f, 0.25f};
                if (mixed && j == 1) {
                    e.tmac_gate = gp.data();
                    e.tmac_up = upack.data();
                    e.tmac_down = dp.data();
                    e.tmac_gu_fmt = e.tmac_u_fmt = e.tmac_d_fmt = fmt;
                }
                routes.push_back(e);
            }
        }
        for (int mode = 0; mode < 4; ++mode) {
            const auto project = [&](const CpuExpert* e, int n, int rows, const float* in, float* dst) {
                cpu_experts(pool, e, n, rows, (int) gate, (int) up, (int) down, width, hidden, in, 2.f, mode == 1,
                            dst, nullptr, nullptr, nullptr, mode >= 2 ? 1.5f : 0.f, mode == 3 ? 0.75f : 0.f);
            };
            project(routes.data(), (int) routes.size(), tokens, x.data(), out.data());
            for (float& v : expected) v = 0.f;
            for (auto e : routes) {
                const int t = e.row;
                const float weight = e.weight;
                e.row = 0;
                e.weight = 1.f;
                float one[width];
                project(&e, 1, 1, x.data() + t * width, one);
                for (int q = 0; q < width; ++q) expected[t * width + q] += weight * one[q];
            }
            if (std::memcmp(out.data(), expected.data(), out.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "cpu_x4_test: cold tile route mismatch (mixed=%d, activation=%d)\n", mixed, mode);
                return false;
            }
        }
    }
    std::puts("cpu_x4_test: cold and mixed LUT route order and activation parity passed");
    return true;
}
}  // namespace

int main() {
    const Q::Type types[] = {Q::Type::Q4_0, Q::Type::Q8_0, Q::Type::MXFP4, Q::Type::Q4_K, Q::Type::Q5_K,
                             Q::Type::Q6_K, Q::Type::IQ4_XS, Q::Type::IQ3_XXS, Q::Type::IQ4_NL, Q::Type::Q3_K,
                             Q::Type::Q2_K, Q::Type::IQ2_S, Q::Type::IQ3_S, Q::Type::NVFP4};
    int failed = !cold_tiles(), checked = 0;
    for (const Q::Type t : types) {
        const strata::poly::CpuDotX4 k = strata::poly::cpu_dot_x4((int) t);
        const Q::TypeInfo* ti = Q::type_info((int) t);
        if (k.four == nullptr) {
            std::printf("cpu_x4_test: %-8s one row at a time\n", ti->name);
            continue;
        }
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        std::mt19937 rng(0x5eedu + (uint32_t) t);
        std::normal_distribution<float> nd(0.f, 1.f);
        int differ = 0, values = 0;
        for (const int n : {256, 512, 1024, 2048, 2304, 4096}) {
            const int blocks = n / ti->blck;
            const size_t row = Q::row_bytes((int) t, n);
            std::vector<uint8_t> w(4 * row), a(Q::row_bytes((int) ti->act, n));
            std::vector<float> x((size_t) n);
            for (int trial = 0; trial < 64; ++trial) {
                if (!fill(t, w, 4 * blocks, rng)) {
                    std::printf("cpu_x4_test: %s has a four-row kernel; fill() does not know its blocks\n", ti->name);
                    return 1;
                }
                for (auto& v : x) v = nd(rng) * (trial % 4 == 0 ? 8.f : 1.f);
                act->fn(x.data(), a.data(), n);
                float four[4], one[4];
                k.four(n, four, w.data(), row, a.data());
                for (int r = 0; r < 4; ++r) k.one(n, one + r, w.data() + (size_t) r * row, a.data());
                for (int r = 0; r < 4; ++r, ++values) differ += std::memcmp(four + r, one + r, sizeof(float)) != 0;
            }
        }
        ++checked;
        failed += differ != 0;
        std::printf("cpu_x4_test: %-8s four rows a call: %d of %d values differ from the one-row kernel\n", ti->name,
                    differ, values);
    }
    std::printf("cpu_x4_test: %d types with a four-row kernel, %s\n", checked, failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

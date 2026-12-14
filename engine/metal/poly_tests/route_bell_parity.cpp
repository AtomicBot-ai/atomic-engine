// Route to pinned rows, publish one missed slot, and resume the same command buffer.
#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <cmath>

namespace m = strata::gpu::metal;
namespace p = strata::poly;

static int route(g::Stream s) {
    int32_t* ids = nullptr;
    float* weights = nullptr;
    ck(g::malloc_host(&ids, 2 * sizeof(*ids)));
    ck(g::malloc_host(&weights, 2 * sizeof(*weights)));
    Buffer logits(std::vector<float>{1, 4, 0, 3});
    Buffer scale(std::vector<float>{1, 2, 3, 4});
    const auto base = m::bell_begin_pass(s, 1);
    p::route_rows(logits.as(), 4, 2, 1, 0, 1.f, nullptr, nullptr, true, 0.f, ids, weights, s);
    ck(m::bell_record_signal(s, 1));
    ck(m::bell_record_wait(s, 2));
    p::expert_weights(weights, nullptr, ids, 2, s);
    ck(m::submit(s));
    const bool ready = m::bell_wait_host(s, base + 1, 2000);
    const bool picked = ready && ids[0] == 1 && ids[1] == 3;
    if (picked) ids[1] = -1;
    if (picked) m::bell_signal_host(s, base + 2);
    else m::bell_unwind_host(s, base + 2);
    ck(g::stream_synchronize(s));
    const float top = 1.f / (1.f + std::exp(-1.f));
    int bad = !picked || std::abs(weights[0] - top) > 1e-5f || weights[1] != 0.f;
    if (picked) {
        weights[1] = 9.f;
        p::expert_weights(weights, scale.as(), ids, 2, s);
        ck(g::stream_synchronize(s));
        bad += !std::isfinite(weights[0]) || std::abs(weights[0] - 2 * top) > 1e-5f || weights[1] != 0.f;
    }
    ck(g::free_host(ids));
    ck(g::free_host(weights));
    std::printf("pinned Metal route and missing scale: %d failures\n", bad);
    return bad;
}

static int activations(g::Stream s) {
    constexpr int n = 256, rows = 2;
    const int32_t ids[] = {-1, 0};
    const std::vector<float> gu(rows * 2 * n, 1.f);
    Buffer input(gu), output(std::vector<float>(gu.size(), -3.f)), di(sizeof(ids));
    Buffer gate(std::vector<float>{2.f}), up(std::vector<float>{3.f});
    di.put(ids, sizeof(ids));
    p::ExpertScales scales{gate.as(), up.as(), di.as<int32_t>()};
    p::scale_expert_rows(input.as(), output.as(), n, rows, &scales, s);
    ck(g::stream_synchronize(s));
    std::vector<float> expected(gu.size(), -3.f);
    std::fill_n(expected.data() + 2*n, n, 2.f);
    std::fill_n(expected.data() + 3*n, n, 3.f);
    int bad = compare(output.read(gu.size()), expected, "missing ID retains row", 0.f);
    scales.ids = nullptr;
    scales.e[0] = -1;
    p::scale_expert_rows(input.as(), output.as(), n, rows, &scales, s);
    ck(g::stream_synchronize(s));
    std::fill_n(expected.data(), 2*n, 1.f);
    bad += compare(output.read(gu.size()), expected, "inline fallback scales", 0.f);

    scales.ids = di.as<int32_t>();
    Buffer half(rows * n * sizeof(_Float16));
    p::situ_rows(input.as(), output.as(), n, rows, 1.f, 0.f, s, nullptr, &scales);
    const bool has_half = p::situ_half_rows(input.as(), half.ptr, n, rows, 1.f, 0.f, s, &scales);
    ck(g::stream_synchronize(s));
    expected.resize(rows * n);
    for (int i = 0; i < rows * n; ++i) {
        const float g = i < n ? 1.f : 2.f, u = i < n ? 1.f : 3.f;
        expected[i] = std::tanh(g) * u / (1.f + std::exp(-g));
    }
    bad += compare(output.read(expected.size()), expected, "Inkling SiTU", 1e-5f);
    if (has_half) {
        const auto h = half.read<_Float16>(expected.size());
        bad += compare(std::vector<float>(h.begin(), h.end()), expected, "Inkling SiTU half", 1e-3f);
    } else std::puts("Inkling SiTU half unavailable");
    return bad;
}

int main() {
    g::Stream stream;
    ck(g::stream_create(&stream));
    m::set_optimize(true);
    int bad = route(stream);
    bad += activations(stream);
    ck(g::stream_destroy(stream));
    return bad != 0;
}

// Compare the CUDA selector with Qwen4's chronological, stable pool rule.
#include "qwen4_ops.hpp"
#include "draft_head_q4.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Splitting the same rows into short calls exercises the serial recurrence.
static void check_ple() {
    using namespace strata::poly;
    constexpr int h = 8192, n = 32, size = h * n;
    float* x;
    check(cudaMallocManaged(&x, 6 * size * sizeof(float)));
    std::mt19937 rng(77);
    std::normal_distribution<float> sample;
    for (int i = 0; i < 6 * size; ++i) x[i] = sample(rng);
    float *y = x + size, *z = y + size, *w = z + size, *past = w + size, *serial = past + size;
    std::copy_n(x, size, serial);
    q4_run(nullptr, 32 * n, {{x, y, z, w, past}, Q4Op::PleConv, n});
    for (int r = 0; r < size; r += 8 * h)
        q4_run(nullptr, 32, {{serial + r, y + r, z + r, w, past}, Q4Op::PleConv, 8});
    check(cudaDeviceSynchronize());
    if (!std::equal(x, x + size, serial)) throw std::runtime_error("parallel PLE differs from serial");
    check(cudaFree(x));
    std::puts("Qwen4 parallel PLE matches serial CUDA");
}

static void check_index() {
    float *raw, *norm, *a, *b;
    check(cudaMallocManaged(&raw, 13 * 128 * sizeof(float)));
    check(cudaMallocManaged(&norm, 128 * sizeof(float)));
    for (auto p : {&a, &b}) check(cudaMallocManaged(p, 7 * 128 * sizeof(float)));
    for (int i = 0; i < 13 * 128; ++i) raw[i] = float(i % 37 - 18);
    std::fill_n(norm, 128, 1.f);
    using strata::poly::q4_index_append;
    q4_index_append(nullptr, raw, norm, a, 0, 13, .8f, 1e-6f);
    int pos = 0;
    for (int n : {2, 1, 6, 3, 1}) {
        q4_index_append(nullptr, raw + pos * 128, norm, b, pos, n, .8f, 1e-6f);
        pos += n;
    }
    check(cudaDeviceSynchronize());
    if (!std::equal(a + 512, a + 896, b + 512) || !std::equal(raw + 1536, raw + 1664, b))
        throw std::runtime_error("QSA summaries or open tail changed across chunks");
    for (auto p : {raw, norm, a, b}) check(cudaFree(p));
}

// Reject row one and immediately retry its position. Test all four alignments,
// including a provisional summary and a provisional start of the next group.
static void check_live_retry() {
    using namespace strata::poly;
    float *raw, *norm, *a, *b, *scores, *reference, *query;
    long long* live;
    check(cudaMallocManaged(&live, sizeof(long long)));
    check(cudaMallocManaged(&raw, 20 * 128 * sizeof(float)));
    check(cudaMallocManaged(&norm, 128 * sizeof(float)));
    for (auto p : {&a, &b}) check(cudaMallocManaged(p, 1024 * sizeof(float)));
    check(cudaMallocManaged(&query, 8 * 512 * sizeof(float)));
    for (auto p : {&scores, &reference}) check(cudaMallocManaged(p, 8 * 4 * sizeof(float)));
    for (int i = 0; i < 20 * 128; ++i) raw[i] = float(i % 37 - 18);
    for (int i = 0; i < 8 * 512; ++i) query[i] = float(i % 13 - 6);
    std::fill_n(norm, 128, 1.f);
    for (int pos = 8; pos < 12; ++pos) {
        *live = pos;
        std::fill_n(scores, 8, -1.f);
        std::fill_n(reference, 8, -1.f);
        q4_index_append(nullptr, raw, norm, a, 0, pos, .8f, 1e-6f);
        q4_index_append(nullptr, raw, norm, b, 0, pos, .8f, 1e-6f);
        q4_live_index(nullptr, raw + pos * 128, norm, a, live, 2, .8f, 1e-6f);
        q4_index_append(nullptr, raw + pos * 128, norm, b, pos, 1, .8f, 1e-6f);
        check(cudaDeviceSynchronize());
        *live = pos + 1;
        q4_live_index(nullptr, raw + 16 * 128, norm, a, live, 2, .8f, 1e-6f);
        q4_index_append(nullptr, raw + 16 * 128, norm, b, pos + 1, 2, .8f, 1e-6f);
        q4_live_score(nullptr, query, a, scores, live, 2, 4);
        q4_index_score(nullptr, query, b, reference, pos + 1, 2, 4);
        check(cudaDeviceSynchronize());
        if (!std::equal(a + 512, a + 512 + (pos + 3) / 4 * 128, b + 512) ||
            !std::equal(a, a + (pos + 3) % 4 * 128, b) ||
            !std::equal(scores, scores + 8, reference))
            throw std::runtime_error("QSA retry changed summaries, open group or scores");
    }
    // The live launch must cover the second four-query tile too.
    *live = 8;
    std::fill_n(scores, 32, -1.f);
    std::fill_n(reference, 32, -1.f);
    q4_index_append(nullptr, raw, norm, a, 0, 8, .8f, 1e-6f);
    q4_live_index(nullptr, raw + 8 * 128, norm, a, live, 8, .8f, 1e-6f);
    q4_index_append(nullptr, raw, norm, b, 0, 16, .8f, 1e-6f);
    q4_live_score(nullptr, query, a, scores, live, 8, 4);
    q4_index_score(nullptr, query, b, reference, 8, 8, 4);
    check(cudaDeviceSynchronize());
    if (!std::equal(scores, scores + 32, reference))
        throw std::runtime_error("wide QSA live scores differ from eager");
    for (auto p : {raw, norm, a, b, scores, reference, query}) check(cudaFree(p));
    check(cudaFree(live));
    std::puts("QSA live index retry matches eager");
}

// Compare a whole prefill chunk with the original 64-query calls. Tied
// scores leave holes, and every incomplete group contributes a causal tail.
static void check_prefill_union() {
    using namespace strata::poly;
    constexpr int cap = 2052, stride = 1344, limit = 4 * stride;
    float* scores;
    int *ids, *steps, *tile, *meta, *rows;
    check(cudaMallocManaged(&scores, 1024 * stride * sizeof(float)));
    check(cudaMallocManaged(&ids, 1024 * cap * sizeof(int)));
    check(cudaMallocManaged(&steps, 1024 * 4 * sizeof(int)));
    check(cudaMallocManaged(&tile, 64 * cap * sizeof(int)));
    check(cudaMallocManaged(&meta, 64 * 4 * sizeof(int)));
    check(cudaMallocManaged(&rows, limit * sizeof(int)));
    for (int n : {2, 3, 15, 16, 17, 63, 64, 65, 67, 127, 128, 255, 256, 511, 512, 513, 1023, 1024}) {
        const int pos = n == 2 ? 2050 : 4096 + n % 16;
        for (int i = 0; i < n * stride; ++i) scores[i] = n >= 256 ? float(i % 17) : 0.f;
        check(cudaMemset(rows, 0xff, limit * sizeof(int)));
        q4_cells(nullptr, scores, stride, nullptr, pos, n, ids, steps, true);
        q4_mark_selected(nullptr, ids, steps, n, rows);
        check(cudaDeviceSynchronize());
        std::vector<int> expected(limit, -1);
        for (int at = 0; at < n; at += 64) {
            const int m = std::min(n - at, 64);
            q4_cells(nullptr, scores + at * stride, stride, nullptr, pos + at, m, tile, meta, true);
            check(cudaDeviceSynchronize());
            if (!std::equal(meta, meta + 4 * m, steps + 4 * at))
                throw std::runtime_error("prefill step metadata changed");
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < meta[4 * i + 3]; ++j) {
                    const int id = tile[i * cap + j];
                    if (id < 0 || id > pos + at + i || ids[(at + i) * cap + j] != id)
                        throw std::runtime_error("prefill causal selection changed");
                    expected[id] = id;
                }
            }
        }
        if (!std::equal(expected.begin(), expected.end(), rows))
            throw std::runtime_error("wrong prefill row union");
    }
    for (auto p : {ids, steps, tile, meta, rows}) check(cudaFree(p));
    check(cudaFree(scores));
    std::puts("QSA prefill row union matches tiled selection");
}

namespace strata::poly {
void q4_g8_reference(const float*, const void*, const void*, const int*, const int*, float*, int);
void deferred_attention(void*, const float*, const void*, const void*, const int*, const int*, float*, float*, int, size_t);
}

// Compare every head against scalar FP64 attention or the general batch kernel. Odd KV rows are NaNs,
// unused IDs point to them, and each query has a different causal list.
static void check_prefill_g8(bool bits = false) {
    const int n = bits ? 40 : 17;
    constexpr int rows = 4112, cap = 2052;
    constexpr int widths[] = {1, 3, 63, 64, 65, 2048, 2049, 2050, 2051, 2052};
    float *q, *out;
    uint16_t *k, *v;
    int *ids, *steps;
    check(cudaMallocManaged(&q, n * 4096 * sizeof(float)));
    check(cudaMallocManaged(&out, n * 4096 * sizeof(float)));
    check(cudaMallocManaged(&k, rows * 512 * sizeof(uint16_t)));
    check(cudaMallocManaged(&v, rows * 512 * sizeof(uint16_t)));
    check(cudaMallocManaged(&ids, n * cap * sizeof(int)));
    check(cudaMallocManaged(&steps, n * 4 * sizeof(int)));
    std::mt19937 rng(87);
    auto sample = [&]() -> uint16_t {
        if (!bits) return rng() & 1 ? 0xbc00 : 0x3c00;
        const auto sign = rng() & 0x8000u;
        return uint16_t(sign | (0x2800u + rng() % 0x1400u));
    };
    for (int i = 0; i < rows * 512; ++i) {
        k[i] = (i / 512) % 2 ? 0x7e00 : sample();
        v[i] = (i / 512) % 2 ? 0x7e00 : sample();
    }
    std::uniform_real_distribution<float> query(-2.f, 2.f);
    for (int i = 0; i < n * 4096; ++i) q[i] = bits ? query(rng) : (int(rng() % 129) - 64) / 32.f;
    std::fill_n(ids, n * cap, 1);
    std::fill_n(steps, n * 4, 0);
    for (int i = 0; i < n; ++i) {
        int count = steps[4 * i + 3] = bits && i >= 10 ? 1 + int(rng() % cap) : widths[i % 10];
        for (int j = 0; j < count; ++j) ids[i * cap + j] = bits ? 2 * int(rng() % (rows / 2)) : 2 * (j + i % 4);
    }
    if (!bits) {
        strata::poly::q4_prefill_g8(nullptr, q, k, v, ids, steps, out, n);
    } else {
        check(cudaMemset(out, 0xff, n * 4096 * sizeof(float)));
        strata::poly::deferred_attention(nullptr, q, k, v, ids, steps, out, nullptr, n, 0);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (bits) {
        float* expected;
        const size_t bytes = n * 4096 * sizeof(float);
        check(cudaMallocManaged(&expected, bytes));
        strata::poly::q4_g8_reference(q, k, v, ids, steps, expected, n);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        int differ = 0;
        for (int j = 0; j < n * 4096; ++j) {
            if (!std::isfinite(out[j]) || std::memcmp(out + j, expected + j, sizeof(float))) {
                if (!differ) std::fprintf(stderr, "First G8 mismatch at %d: %.9g vs %.9g\n", j, out[j], expected[j]);
                ++differ;
            }
        }
        check(cudaFree(expected));
        std::printf("G8 FP16 vs general CUDA batch: %d of %d differ\n", differ, n * 4096);
        if (differ) throw std::runtime_error("G8 bit mismatch");
    }
    double worst = 0.;
    for (int i = 0; !bits && i < n; ++i) for (int h = 0; h < 16; ++h) {
        const int base = (i * 16 + h) * 256;
        double sum = 0., acc[256] = {};
        for (int j = 0; j < steps[4 * i + 3]; ++j) {
            const int off = (2 * ids[i * cap + j] + h / 8) * 256;
            double dot = 0.;
            for (int d = 0; d < 256; ++d) dot += (k[off+d] == 0xbc00 ? -1. : 1.) * q[base+d];
            const double w = std::exp(dot / 16.);
            sum += w;
            for (int d = 0; d < 256; ++d) acc[d] += v[off+d] == 0xbc00 ? -w : w;
        }
        for (int d = 0; d < 256; ++d) {
            double err = std::abs(out[base+d] - acc[d] / sum);
            if (!(err < 1e-5)) throw std::runtime_error("G8 differs from scalar attention");
            worst = std::max(worst, err);
        }
    }
    check(cudaFree(q));
    check(cudaFree(out));
    check(cudaFree(k));
    check(cudaFree(v));
    check(cudaFree(ids));
    check(cudaFree(steps));
    if (!bits) std::printf("G8 max absolute error %.9g\n", worst);
}

// Compare raw FP32 scores before top-k, including the untouched suffix.
// Repeated summaries create ties across warp and block boundaries.
static void check_grouped_scores(bool tiled = false) {
    using namespace strata::poly;
    const int nmax = tiled ? 65 : 1024, stride = tiled ? 8209 : 1027, cap = 2052;
    float *q, *index, *scores[2];
    int *ids[2], *steps[2];
    check(cudaMallocManaged(&q, nmax * 512 * sizeof(float)));
    check(cudaMallocManaged(&index, (stride + 4) * 128 * sizeof(float)));
    for (int i = 0; i < 2; ++i) {
        check(cudaMallocManaged(&scores[i], nmax * stride * sizeof(float)));
        check(cudaMallocManaged(&ids[i], nmax * cap * sizeof(int)));
        check(cudaMallocManaged(&steps[i], nmax * 4 * sizeof(int)));
    }
    std::mt19937 rng(187);
    std::uniform_real_distribution<float> sample(-3.f, 3.f);
    for (int i = 0; i < nmax * 512; ++i) q[i] = sample(rng);
    for (int i = 0; i < (stride + 4) * 128; ++i)
        index[i] = i < 41 * 128 ? sample(rng) : index[i - 37 * 128];
    struct Shape { int pos, n; };
    const Shape grouped[] = {{3072, 17}, {3074, 31}, {3072, 65}, {3071, 1024}};
    // Cross the dense cutoff, the last full 32K pool, and both tile tails.
    const Shape boundary[] = {{2047, 17}, {32736, 32}, {32767, 33}, {32768, 65}};
    for (int j = 0; j < 4; ++j) {
        const auto [pos, n] = tiled ? boundary[j] : grouped[j];
        if (tiled && j == 3) check(cudaMemset(q, 0, n * 512 * sizeof(float)));  // all scores tie
        const int pools = (pos + n + 3) / 4;
        for (auto s : scores) check(cudaMemset(s, 0xff, n * pools * sizeof(float)));
        if (tiled) {
            q4_index_score_grouped(nullptr, q, index, scores[0], pos, n, pools);
            q4_index_score_tiled(nullptr, q, index, scores[1], pos, n, pools);
            q4_cells_tiled(nullptr, scores[1], pools, pos, n, ids[1], steps[1]);
        } else {
            q4_index_score(nullptr, q, index, scores[0], pos, n, pools);
            q4_index_score_grouped(nullptr, q, index, scores[1], pos, n, pools);
            q4_cells(nullptr, scores[1], pools, nullptr, pos, n, ids[1], steps[1], true);
        }
        q4_cells(nullptr, scores[0], pools, nullptr, pos, n, ids[0], steps[0], true);
        check(cudaDeviceSynchronize());
        if (std::memcmp(scores[0], scores[1], n * pools * sizeof(float)) ||
            std::memcmp(steps[0], steps[1], n * 4 * sizeof(int)))
            throw std::runtime_error("grouped QSA scores or metadata changed");
        for (int i = 0; i < n; ++i)
            if (std::memcmp(ids[0] + i * cap, ids[1] + i * cap, steps[0][4*i+3] * sizeof(int)))
                throw std::runtime_error("grouped QSA selected different rows");
    }
    check(cudaFree(q));
    check(cudaFree(index));
    for (int i = 0; i < 2; ++i) {
        check(cudaFree(scores[i]));
        check(cudaFree(ids[i]));
        check(cudaFree(steps[i]));
    }
    std::puts(tiled ? "Tiled QSA at 32K: scores, metadata and selected rows match bytewise"
                    : "Grouped QSA scores, metadata and selected rows match bytewise");
}

static void check_wide_retry() {
    using namespace strata::poly;
    float *raw, *norm, *a, *b, *backup;
    long long* live;
    check(cudaMallocManaged(&live, sizeof(long long)));
    for (auto p : {&raw, &norm, &a, &b, &backup})
        check(cudaMallocManaged(p, 32 * 128 * sizeof(float)));
    for (int i = 0; i < 32 * 128; ++i) raw[i] = float(i % 37 - 18);
    std::fill_n(norm, 128, 1.f);
    for (int pos = 4; pos < 8; ++pos) {
        for (int n = 2; n <= 8; ++n) {
            for (int keep = 1; keep < n; ++keep) {
                *live = pos;
                q4_index_append(nullptr, raw, norm, a, 0, pos, .8f, 1e-6f);
                check(cudaMemcpyAsync(backup, a, 512 * sizeof(float), cudaMemcpyDeviceToDevice));
                check(cudaMemcpyAsync(backup + 512, raw + pos * 128, n * 128 * sizeof(float), cudaMemcpyDeviceToDevice));
                q4_live_index(nullptr, raw + pos * 128, norm, a, live, n, .8f, 1e-6f);
                const int next = pos + keep;
                q4_restore_open(next % 4, n, keep, [&](int dst, int src, int rows) {
                    check(cudaMemcpyAsync(a + dst * 128, backup + src * 128, rows * 128 * sizeof(float),
                                          cudaMemcpyDeviceToDevice));
                });
                q4_index_append(nullptr, raw, norm, b, 0, next, .8f, 1e-6f);
                for (auto index : {a, b})
                    q4_index_append(nullptr, raw + 20 * 128, norm, index, next, 4, .8f, 1e-6f);
                check(cudaDeviceSynchronize());
                if (!std::equal(a, a + next % 4 * 128, b) ||
                    !std::equal(a + 512, a + 512 + (next + 4) / 4 * 128, b + 512))
                    throw std::runtime_error("wide QSA rollback differs from accepted prefix");
            }
        }
    }
    for (auto p : {raw, norm, a, b, backup}) check(cudaFree(p));
    check(cudaFree(live));
    std::puts("Wide QSA rollback matches prefix plus replacement at every alignment");
}

// Poison unused slots. Replay one graph across partial tiles and ring wrap.
static void check_draft_ring() {
    using namespace strata::poly;
    constexpr int n = 8, heads = n * 16;
    float *scores, *values, *out, *parts;
    int* pos;
    check(cudaMallocManaged(&pos, sizeof(int)));
    check(cudaMallocManaged(&scores, heads * 2048 * sizeof(float)));
    check(cudaMallocManaged(&values, 2056 * 256 * sizeof(float)));
    check(cudaMallocManaged(&out, heads * 128 * sizeof(float)));
    check(cudaMallocManaged(&parts, heads * 32 * 130 * sizeof(float)));
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreate(&stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q4_run(stream, heads, {{scores, values, out, parts, nullptr, pos}, Q4Op::DfValues, n, -1, 2048});
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int p : {0, 57, 63, 64, 512, 2041, 2047, 2048, 4099}) {
        *pos = p;
        std::fill_n(scores, heads * 2048, NAN);
        std::fill_n(values, 2056 * 256, NAN);
        double expected[heads];
        for (int h = 0; h < heads; ++h) {
            const int end = p + h / 16, start = std::max(0, end - 2047);
            double sum = 0, den = 0;
            for (int j = start; j <= end; ++j) {
                const int slot = j < p ? j % 2048 : 2048 + j - p;
                const float v = float(j % 19 - 9);
                std::fill_n(values + slot * 256, 256, v);
                const float s = scores[h * 2048 + j - start] = float(j % 11 - 5);
                const double w = std::exp(double(s));
                sum += w * v;
                den += w;
            }
            expected[h] = sum / den;
        }
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < heads * 128; ++i)
            if (!(std::abs(out[i] - expected[i / 128]) < 2e-5))
                throw std::runtime_error("draft ring differs from causal reference");
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    for (auto p : {scores, values, out, parts}) check(cudaFree(p));
    check(cudaFree(pos));
    std::puts("Draft ring graph matches causal reference through wrap");
}

static void check_routes() {
    using namespace strata::poly;
    Q4PairPlan* plan;
    int* ids;
    void** slots;
    check(cudaMallocManaged(&plan, sizeof(*plan)));
    check(cudaMallocManaged(&ids, 64 * sizeof(int)));
    check(cudaMallocManaged(&slots, 256 * sizeof(void*)));
    for (int i = 0; i < 256; ++i) slots[i] = slots + i;
    std::mt19937 rng(5090);
    for (int n = 24; n <= 64; n += 8) {
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            for (int i = 0; i < n; ++i)
                ids[i] = mode == 0 ? 255 - i : mode == 1 ? (i % 8) * 36 : int(rng() % 256);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
            q4_plan_pair(nullptr, plan, slots, ids, n);
            check(cudaDeviceSynchronize());
            int groups = 0, run = 0;
            for (int i = 0; i < n; ++i) {
                const int dst = order[i], id = ids[dst];
                if (!i || ids[order[i - 1]] != id) run = 0;
                if (run++ % 4 == 0) {
                    if (plan->start[groups] != i || plan->ptr[groups] != reinterpret_cast<uintptr_t>(slots[id]))
                        throw std::runtime_error("expert group boundary or pointer changed");
                    ++groups;
                }
                if (plan->dst[i] != dst || plan->token[i] != dst / 8)
                    throw std::runtime_error("expert route order changed");
            }
            if (plan->count != groups || plan->start[groups] != n)
                throw std::runtime_error("expert group count or sentinel changed");
        }
    }
    check(cudaFree(slots));
    check(cudaFree(ids));
    check(cudaFree(plan));
    std::puts("Expert routes match stable CPU grouping for 3 through 8 rows");
}

// Q6_K rows with unit scale and integral weights in [-8,7] are exactly representable in Q4_0.
// Exercise a partial final warp, a non-contiguous vocabulary and the original source head.
static void check_draft_head_q4() {
    using namespace strata::poly;
    constexpr int width = 2048, full = 53, rows = 35;
    std::vector<uint8_t> src(full * 8 * 210);
    std::vector<int32_t> ids(rows);
    std::vector<float> x(width), reference(full), got(rows);
    for (int i = 0; i < width; ++i) x[i] = i % 32 ? (i * 13 % 243) - 121 : 127;
    for (int r = 0; r < full; ++r) {
        for (int i = 0; i < width; ++i) {
            uint8_t* b = src.data() + (8 * r + i / 256) * 210;
            const int w = i % 32 ? ((r * 7 + i * 11 + i / 7) % 16) - 8 : -8;
            const int q = 32 + w, h = (i / 128) % 2, t = (i / 32) % 4;
            b[64 * h + i % 64] |= uint8_t((q & 15) << (t >= 2 ? 4 : 0));
            b[128 + 32 * h + i % 32] |= uint8_t((q >> 4) << (2 * t));
            b[192 + (i % 256) / 16] = 1;
            b[209] = 0x3c;
            reference[r] += w * x[i] * 0.5f;
        }
    }
    for (int r = 0; r < rows; ++r) ids[r] = (52 - r * 7 % full);
    void *head, *packed, *scratch;
    int32_t* map;
    float *input, *out;
    check(cudaMalloc(&head, src.size()));
    check(cudaMalloc(&map, rows * sizeof(int32_t)));
    check(cudaMalloc(&packed, q4_draft_head_bytes(width, rows)));
    check(cudaMalloc(&scratch, q4_draft_head_act_bytes(width, 1)));
    check(cudaMalloc(&input, width * sizeof(float)));
    check(cudaMalloc(&out, rows * sizeof(float)));
    check(cudaMemcpy(head, src.data(), src.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(map, ids.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(input, x.data(), width * sizeof(float), cudaMemcpyHostToDevice));
    for (bool sparse : {false, true}) {
        q4_draft_head_pack(head, 14, width, full, sparse ? map : nullptr, rows, packed, nullptr);
        q4_draft_head_step(packed, input, scratch, out, rows, 0.5f, nullptr);
        check(cudaMemcpy(got.data(), out, rows * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows; ++i)
            if (got[i] != reference[sparse ? ids[i] : i])
                throw std::runtime_error("MTP Q4_0 score mismatch at row " + std::to_string(i));
    }
    std::vector<uint8_t> after(src.size());
    check(cudaMemcpy(after.data(), head, src.size(), cudaMemcpyDeviceToHost));
    if (after != src) throw std::runtime_error("MTP packing modified the verifier");
    for (void* p : {head, packed, scratch, (void*) input, (void*) out, (void*) map}) check(cudaFree(p));
    std::puts("MTP Q4_0: 70 exact scores, verifier unchanged");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--draft-head-q4") {
        check_draft_head_q4();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--routes") {
        check_routes();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--draft-ring") {
        check_draft_ring();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-rollback") {
        check_wide_retry();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-tiled") {
        check_grouped_scores(true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-grouped-scores") {
        check_grouped_scores();
        return 0;
    }
    if (argc == 2 && (std::string(argv[1]) == "--qsa-g8" || std::string(argv[1]) == "--qsa-g8-bits")) {
        try {
            check_prefill_g8(std::string(argv[1]) == "--qsa-g8-bits");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-union") {
        check_prefill_union();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-retry") {
        check_live_retry();
        return 0;
    }
    const bool only = argc == 2 && std::string(argv[1]) == "--qsa";
    if (!only) check_ple();
    check_index();
    constexpr int max_stride = 17000, cap = 2052;
    float* scores;
    int *ids, *steps;
    long long* live;
    check(cudaMallocManaged(&scores, 64 * max_stride * sizeof(float)));
    check(cudaMallocManaged(&ids, 64 * cap * sizeof(int)));
    check(cudaMallocManaged(&steps, 64 * 4 * sizeof(int)));
    check(cudaMallocManaged(&live, sizeof(long long)));
    for (bool complete : {false, true}) {
        for (int n : {1, 2, 64}) {
            for (int pos : {2051, 2055, 32767, 65535}) {
                const int stride = pos < 3000 ? 1024 : pos < 40000 ? 8448 : max_stride;
                for (int bins : {1, 13, 65521}) {
                    *live = pos;
                    for (int j = 0; j < n * stride; ++j)
                        scores[j] = float((unsigned(j) * 2654435761u) % bins);
                    strata::poly::q4_cells(nullptr, scores, stride, n <= 2 ? live : nullptr, n <= 2 ? 0 : pos,
                                           n, ids, steps, complete);
                    check(cudaDeviceSynchronize());
                    for (int r = 0; r < n; ++r) {
                        const int last = pos + r, pools = (last + int(complete)) / 4;
                        std::vector<int> chosen(pools);
                        std::iota(chosen.begin(), chosen.end(), 0);
                        const float* row = scores + r * stride;
                        std::stable_sort(chosen.begin(), chosen.end(), [row](int a, int b) { return row[a] > row[b]; });
                        chosen.resize(std::min(pools, 512));
                        std::sort(chosen.begin(), chosen.end());
                        chosen.push_back(pools);
                        int k = 0;
                        for (int p : chosen)
                            for (int j = 4 * p; j <= std::min(last, 4 * p + 3); ++j)
                                if (ids[r * cap + k++] != j) throw std::runtime_error("wrong selected cell");
                        if (steps[4 * r + 3] != k) throw std::runtime_error("wrong attention width");
                    }
                }
            }
        }
    }
    check(cudaFree(live));
    check(cudaFree(steps));
    check(cudaFree(ids));
    check(cudaFree(scores));
    std::puts("Qwen4 CUDA cell selection matches stable CPU reference");
}

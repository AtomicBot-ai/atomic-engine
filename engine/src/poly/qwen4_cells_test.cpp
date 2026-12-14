// Compare the CUDA selector with Qwen4's chronological, stable pool rule.
#include "qwen4_ops.hpp"
#include "strata/kernels/pdl.hpp"
#include "qwen4_qsa_verify.hpp"
#include "qwen4_kv_nvfp4_fixture.hpp"
#include "qwen4_df_vocab_test.hpp"
#include "draft_head_q4.hpp"
#include "strata/poly/kernels.hpp"
#include <cuda_fp16.h>
#include <cstdlib>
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

// Distinct values for uncommitted keys and output padding expose stale reads
// when a captured window crosses a four-token boundary or rolls back.
static void check_live_registers() {
    using namespace strata::poly;
    constexpr int stride = 4099, cap = 8;
    float *q, *index, *scores, *ref;
    long long* live;
    check(cudaMallocManaged(&q, cap * 512 * sizeof(float)));
    check(cudaMallocManaged(&index, (stride + 4) * 128 * sizeof(float)));
    check(cudaMallocManaged(&scores, cap * stride * sizeof(float)));
    check(cudaMallocManaged(&ref, cap * stride * sizeof(float)));
    check(cudaMallocManaged(&live, sizeof(*live)));
    std::mt19937 rng(40898);
    std::uniform_real_distribution<float> random(-2.f, 2.f);
    for (int i = 0; i < cap * 512; ++i) q[i] = random(rng);
    for (int i = 0; i < (stride + 4) * 128; ++i) index[i] = random(rng);
    for (int n : {1, 2, 3, 4, 5, 8}) {
        for (int pos : {2051, 16383, 2050}) {
            *live = pos;
            std::fill_n(scores, cap * stride, -1.f);
            std::fill_n(ref, cap * stride, -1.f);
            q4_index_score(nullptr, q, index, ref, pos, n, stride);
            q4_live_score(nullptr, q, index, scores, live, n, stride);
            check(cudaDeviceSynchronize());
            if (std::memcmp(scores, ref, cap * stride * sizeof(float)))
                throw std::runtime_error("QSA register score mismatch at " + std::to_string(pos) +
                                         " width " + std::to_string(n));
        }
    }
    for (auto p : {q, index, scores, ref}) check(cudaFree(p));
    check(cudaFree(live));
    std::puts("QSA register scores exact, including untouched suffixes");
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

// Quantized hot storage has a separate array of scales for each pool.
// Check every output, including the first partially filled tile at pos 0.
static void check_hot_q8(int pos, int n, bool selected = false) {
    using strata::poly::q4_qsa_hot_q8_tc;
    using strata::poly::q4_qsa_selected_q8_tc;
    int *ids = nullptr, *steps = nullptr;
    float *q, *out;
    int8_t *k, *v;
    uint16_t *ks, *vs;
    const int cap = pos + n + 16;
    check(cudaMallocManaged(&q, n * 4096 * sizeof(float)));
    check(cudaMallocManaged(&out, n * 4096 * sizeof(float)));
    check(cudaMallocManaged(&k, cap * 512));
    check(cudaMallocManaged(&v, cap * 512));
    check(cudaMallocManaged(&ks, cap * 16 * sizeof(uint16_t)));
    check(cudaMallocManaged(&vs, cap * 16 * sizeof(uint16_t)));
    if (selected) {
        check(cudaMallocManaged(&ids, n * 2052 * sizeof(int)));
        check(cudaMallocManaged(&steps, n * 4 * sizeof(int)));
        std::fill_n(ids, n * 2052, 1);   // Unused entries point at NaN scales.
        for (int i = 0; i < n; ++i) {
            const int count = i == n - 1 ? 2052 : i * i;
            steps[4 * i + 3] = count;
            for (int j = 0; j < count; ++j) ids[2052 * i + j] = 2 * ((j + i) % 2052);
        }
    }
    std::mt19937 rng(897);
    auto scale = [&]() { return uint16_t((rng() % 5 + 6) << 10); };
    for (int i = 0; i < cap * 16; ++i) {
        ks[i] = i / 16 < pos + n && (!selected || (i / 16) % 2 == 0) ? scale() : 0x7e00;
        vs[i] = i / 16 < pos + n && (!selected || (i / 16) % 2 == 0) ? scale() : 0x7e00;
    }
    for (int i = 0; i < cap * 512; ++i) {
        k[i] = int(rng() % 255) - 127;
        v[i] = int(rng() % 255) - 127;
    }
    for (int i = 0; i < n * 4096; ++i) q[i] = (int(rng() % 129) - 64) / 64.f;
    check(cudaMemset(out, 0xff, n * 4096 * sizeof(float)));
    if (selected) {
        if (q4_qsa_selected_q8_tc(q, k, ks, v, vs, nullptr, steps, n, out, nullptr) ||
            q4_qsa_selected_q8_tc(q, k, ks, v, vs, ids, nullptr, n, out, nullptr) ||
            q4_qsa_selected_q8_tc(q, k, ks + 1, v, vs, ids, steps, n, out, nullptr) ||
            !q4_qsa_selected_q8_tc(q, k, ks, v, vs, ids, steps, n, out, nullptr))
            throw std::runtime_error("QSA v3 selective Q8 dispatch");
    } else if (q4_qsa_hot_q8_tc(q, k, ks, v, vs, -1, n, out, nullptr) ||
        q4_qsa_hot_q8_tc(q, k, ks, v, vs, pos, 0, out, nullptr) ||
        q4_qsa_hot_q8_tc(q, k, nullptr, v, vs, pos, n, out, nullptr) ||
        q4_qsa_hot_q8_tc(q, k, ks, v, vs + 1, pos, n, out, nullptr) ||
        !q4_qsa_hot_q8_tc(q, k, ks, v, vs, pos, n, out, nullptr))
        throw std::runtime_error("QSA v3 hot Q8 dispatch");
    check(cudaDeviceSynchronize());
    double worst = 0.;
    for (int i = 0; i < n; ++i) for (int h = 0; h < 16; ++h) {
        const int base = (i * 16 + h) * 256;
        double sum = 0., acc[256] = {};
        const int count = selected ? steps[4 * i + 3] : pos + i + 1;
        for (int l = 0; l < count; ++l) {
            const int j = selected ? ids[2052 * i + l] : l;
            const int off = (2 * j + h / 8) * 256;
            double dot = 0.;
            for (int g = 0; g < 8; ++g) {
                const double sk = std::ldexp(1., (ks[off / 32 + g] >> 10) - 15);
                for (int d = g * 32; d < (g + 1) * 32; ++d)
                    dot += q[base + d] * k[off + d] * sk;
            }
            const double w = std::exp(dot / 16.);
            sum += w;
            for (int g = 0; g < 8; ++g) {
                const double sv = std::ldexp(1., (vs[off / 32 + g] >> 10) - 15);
                for (int d = g * 32; d < (g + 1) * 32; ++d)
                    acc[d] += v[off + d] * sv * w;
            }
        }
        for (int d = 0; d < 256; ++d) {
            const double err = std::abs(out[base + d] - (count ? acc[d] / sum : 0.));
            if (!(err < 5e-3)) throw std::runtime_error("Q8 attention differs from FP64");
            worst = std::max(worst, err);
        }
    }
    std::printf("QSA hot Q8 pos=%d n=%d max error %.9g\n", pos, n, worst);
    if (selected) { check(cudaFree(ids)); check(cudaFree(steps)); }
    check(cudaFree(q)); check(cudaFree(out));
    check(cudaFree(k)); check(cudaFree(v));
    check(cudaFree(ks)); check(cudaFree(vs));
}

static void check_qsa_nvfp4() {
    using namespace strata::poly;
    constexpr int pitch = 4112, cap = 2052, rows = 7, width = 4096;
    constexpr int lengths[rows] = {1, 15, 16, 17, 129, cap, 31};
    constexpr size_t floats = 17 * 16 * 258;
    auto alloc = [](auto** ptr, size_t n) { check(cudaMallocManaged(ptr, n * sizeof(**ptr))); };
    uint8_t *k, *v;
    uint16_t *kh, *vh;
    float *q, *out, *tmp;
    int *ids, *meta;
    alloc(&k, pitch * 288);
    alloc(&v, pitch * 288);
    alloc(&kh, pitch * 512);
    alloc(&vh, pitch * 512);
    alloc(&q, rows * width);
    alloc(&out, 2 * rows * width);
    alloc(&tmp, floats);
    alloc(&ids, rows * cap);
    alloc(&meta, rows * 4);
    nvfp4_fixture(k, kh, pitch * 2, 17);
    nvfp4_fixture(v, vh, pitch * 2, 91);
    for (int i = 0; i < rows * width; ++i) q[i] = float(i % 17 - 8) / 8;
    for (int i = 0; i < rows; ++i) {
        meta[4 * i + 3] = lengths[i];
        for (int j = 0; j < cap; ++j)
            ids[i * cap + j] = j < lengths[i] ? j * 2 + i : pitch - 1;
    }
    auto* got = out + rows * width;
    auto compare = [&](const char* name) {
        check(cudaDeviceSynchronize());
        for (int i = 0; i < rows * width; ++i)
            if (!std::isfinite(out[i]) || std::memcmp(out + i, got + i, sizeof(float)))
                throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
        std::printf("NVFP4 %s: %d floats exact\n", name, rows * width);
        check(cudaMemset(out, 0xff, 2 * rows * width * sizeof(float)));
    };
    check(cudaMemset(out, 0xff, 2 * rows * width * sizeof(float)));
    if (!q4_qsa_prompt_tc(q, kh, vh, 2045, rows, out, nullptr) ||
        !q4_qsa_prompt_nvfp4_tc(q, k, v, 2045, rows, got, nullptr))
        throw std::runtime_error("dense dispatch");
    compare("dense");
    if (!q4_qsa_selected_tc(q, kh, vh, ids, meta, rows, out, nullptr) ||
        !q4_qsa_selected_nvfp4_tc(q, k, v, ids, meta, rows, got, nullptr))
        throw std::runtime_error("selected dispatch");
    compare("selected");
    if (q4_qsa_verify_nvfp4_tc(q, k, v, ids, meta, out, tmp, floats - 1, nullptr))
        throw std::runtime_error("accepted undersized scratch");
    for (int i = 0; i < rows; ++i) {
        if (!q4_qsa_verify_tc(q + i * width, kh, vh, ids + i * cap, meta + i * 4, out + i * width,
                              tmp, floats, nullptr) ||
            !q4_qsa_verify_nvfp4_tc(q + i * width, k, v, ids + i * cap, meta + i * 4, got + i * width,
                                     tmp, floats, nullptr))
            throw std::runtime_error("verify dispatch");
    }
    compare("verify");
    for (void* p : std::vector<void*>{k, v, kh, vh, q, out, tmp, ids, meta}) check(cudaFree(p));
}

// Compare direct Q8 verification with the same tensor-core reduction on
// individually expanded rows. Distinct layouts, signed codes and scales
// expose accidental reads from an unsealed mirror or an evicted hot row.
static void check_direct_q8() {
    using namespace strata::poly;
    constexpr int pitch = 2080, hot = 32, mirror = 32, count = 2052, hd = 256;
    constexpr size_t floats = 17 * 16 * 258;
    auto alloc = [](auto** ptr, size_t n) { check(cudaMallocManaged(ptr, n * sizeof(**ptr))); };
    int8_t *codes;
    uint16_t *sc, *kv;
    float *scales, *q, *out, *tmp;
    int *ids, *meta;
    long long* live;
    alloc(&codes, 2 * (pitch + mirror + hot) * 512);
    alloc(&sc, 2 * hot * 16);
    alloc(&kv, 2 * pitch * 512);
    alloc(&scales, 4 * (pitch + mirror));
    alloc(&q, 4096);
    alloc(&out, 8192);
    alloc(&tmp, floats);
    alloc(&ids, count);
    alloc(&meta, 5);
    alloc(&live, 1);
    auto half_bits = [](float x) {
        const __half h = __float2half(x);
        uint16_t bits;
        std::memcpy(&bits, &h, sizeof(bits));
        return bits;
    };
    for (int i = 0; i < 2 * (pitch + mirror + hot) * 512; ++i) codes[i] = int((i * 13 + i / 31) % 253) - 126;
    for (int i = 0; i < 4 * (pitch + mirror); ++i) scales[i] = float(i % 7 + 1) / 512;
    for (int i = 0; i < 2 * hot * 16; ++i) sc[i] = half_bits(float(i % 5 + 1) / 256);
    for (int i = 0; i < 4096; ++i) q[i] = float(i % 17 - 8) / 8;
    auto* cached = codes + 2 * pitch * 512;
    auto* open = cached + 2 * mirror * 512;
    auto* ms = scales + 4 * pitch;
    QsaQ8View view{{codes, codes + pitch * 512, scales, scales + pitch * 2, pitch},
                   {cached, cached + mirror * 512, ms, ms + mirror * 2, mirror}, meta + 4,
                   open, open + hot * 512, sc, sc + hot * 16, live, 1, 2};
    if (q4_qsa_verify_q8_ready(q, tmp, floats - 1) || !q4_qsa_verify_q8_ready(q, tmp, floats))
        throw std::runtime_error("direct QSA Q8 dispatch");
    for (int end : {15, 16, 33, 129, 2051, 31}) {
        *live = end - 2;
        meta[3] = end;
        meta[4] = end == 31 ? 0 : 16;
        for (int r = 0; r < end; ++r) {
            ids[r] = end - 1 - r;
            for (int plane = 0; plane < 2; ++plane)
                for (int h = 0; h < 2; ++h)
                    for (int d = 0; d < hd; ++d) {
                        float x;
                        if (r / 16 == end / 16) {
                            const int i = (plane * hot + std::min(r, 16 + r % 16)) * 512 + h * hd + d;
                            x = open[i] * float((i / 32) % 5 + 1) / 256;
                        } else {
                            const bool use_mirror = r < meta[4];
                            const int j = (plane * 2 + h) * (use_mirror ? mirror : pitch) + r;
                            x = (use_mirror ? cached : codes)[j * hd + d] * (use_mirror ? ms : scales)[j];
                        }
                        kv[(plane * pitch + r) * 512 + h * hd + d] = half_bits(x);
                    }
        }
        check(cudaMemset(out, 0xff, 8192 * sizeof(float)));
        if (!q4_qsa_verify_tc(q, kv, kv + pitch * 512, ids, meta, out, tmp, floats, nullptr))
            throw std::runtime_error("QSA FP16 control unavailable");
        q4_qsa_verify_q8_tc(q, view, ids, meta, out + 4096, tmp, nullptr);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < 4096; ++i)
            if (!std::isfinite(out[i]) || out[i] != out[4096 + i])
                throw std::runtime_error("direct Q8 differs at length " + std::to_string(end));
        std::printf("direct Q8: %d rows exact\n", end);
    }
    for (void* p : std::vector<void*>{codes, sc, kv, scales, q, out, tmp, ids, meta, live}) check(cudaFree(p));
}

// Compare every head against scalar FP64 attention or the general batch kernel. Odd KV rows are NaNs,
// unused IDs point to them, and each query has a different causal list.
static void check_prefill_g8(bool bits = false, bool verify_tc = false, int prompt_pos = -1,
                             bool horizon_bits = false, bool selected_tc = false) {
    const bool prompt_tc = prompt_pos >= 0;
    const int n = prompt_tc ? 65 : verify_tc ? 5 : bits ? 40 : 17;
    constexpr int rows = 4112, cap = 2052;
    constexpr int verify_widths[] = {0, 1, 129, 2048, 2051};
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
        int count = steps[4 * i + 3] = verify_tc ? verify_widths[i] : bits && i >= 10 ? 1 + int(rng() % cap) : widths[i % 10];
        for (int j = 0; j < count; ++j) ids[i * cap + j] = bits ? 2 * int(rng() % (rows / 2)) : 2 * (j + i % 4);
    }
    if (selected_tc) {
        // Odd cells and unused IDs point to NaNs. Traverse non-contiguous
        // rows in reverse order, including empty and partial final tiles.
        steps[(n - 1) * 4 + 3] = 0;
        for (int i = 0; i < n; ++i)
            std::reverse(ids + i * cap, ids + i * cap + steps[4 * i + 3]);
        check(cudaMemset(out, 0xff, n * 4096 * sizeof(float)));
        using strata::poly::q4_qsa_selected_tc;
        if (q4_qsa_selected_tc(q, k, v, nullptr, steps, n, out, nullptr) ||
            q4_qsa_selected_tc(q, k, v, ids, nullptr, n, out, nullptr) ||
            q4_qsa_selected_tc(q, k, v, ids, steps, 0, out, nullptr) ||
            q4_qsa_selected_tc(q, k, v + 1, ids, steps, n, out, nullptr) ||
            !q4_qsa_selected_tc(q, k, v, ids, steps, n, out, nullptr))
            throw std::runtime_error("QSA v3 selective dispatch");
    } else if (prompt_tc) {
        // Poison the entire suffix and mask future rows via the causal limit.
        for (int i = 0; i < rows * 512; ++i) {
            k[i] = i / 512 < prompt_pos + n ? sample() : 0x7e00;
            v[i] = i / 512 < prompt_pos + n ? sample() : 0x7e00;
        }
        for (int i = 0; i < n; ++i) {
            steps[4 * i + 3] = prompt_pos + i + 1;
            std::iota(ids + i * cap, ids + i * cap + prompt_pos + i + 1, 0);
        }
        check(cudaMemset(out, 0xff, n * 4096 * sizeof(float)));
        using strata::poly::q4_qsa_prompt_tc;
        if (q4_qsa_prompt_tc(q, k, v, -1, n, out, nullptr) ||
            q4_qsa_prompt_tc(q, k, v, prompt_pos, 0, out, nullptr) ||
            q4_qsa_prompt_tc(q, k + 1, v, prompt_pos, n, out, nullptr) ||
            !q4_qsa_prompt_tc(q, k, v, prompt_pos, n, out, nullptr))
            throw std::runtime_error("QSA v3 prompt dispatch");
    } else if (verify_tc) {
        constexpr size_t floats = 17 * 16 * 258;
        float* scratch;
        check(cudaMalloc(&scratch, floats * sizeof(float)));
        for (int i = 0; i < n; ++i) {
            auto run = [&](size_t capacity) {
                return strata::poly::q4_qsa_verify_tc(q + i * 4096, k, v, ids + i * cap, steps + 4 * i,
                                                      out + i * 4096, scratch, capacity, nullptr);
            };
            if (run(floats - 1) || !run(floats)) throw std::runtime_error("QSA v3 dispatch");
        }
        check(cudaDeviceSynchronize());
        check(cudaFree(scratch));
    } else if (!bits || horizon_bits) {
        if (horizon_bits) check(cudaMemset(out, 0xff, n * 4096 * sizeof(float)));
        strata::poly::q4_prefill_g8(nullptr, q, k, v, ids, steps, out, n, horizon_bits);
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
            double err = std::abs(out[base+d] - (sum > 0 ? acc[d] / sum : 0.));
            if (!(sum == 0 ? err == 0 : err < (verify_tc || prompt_tc || selected_tc ? 5e-3 : 1e-5))) throw std::runtime_error("G8 differs from scalar attention");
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
static void check_draft_ring(bool pdl = false) {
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
    if (pdl && !strata::kernels::pdl_supported())
        throw std::runtime_error("draft PDL requires SM90+ and STRATA_DF_PDL=1");
    strata::kernels::pdl_scope() = pdl;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q4_run(stream, heads, {{scores, values, out, parts, nullptr, pos}, Q4Op::DfValues, n, -1, 2048});
    check(cudaStreamEndCapture(stream, &graph));
    strata::kernels::pdl_scope() = false;
#if CUDART_VERSION >= 12030
    if (pdl) {
        // The first kernel has no predecessor. Only the merge can
        // overlap the partial sums, and only after its dependency wait.
        size_t count = 2;
        cudaGraphNode_t from[2], to[2];
        cudaGraphEdgeData edges[2]{};
#if CUDART_VERSION >= 13000
        check(cudaGraphGetEdges(graph, from, to, edges, &count));
#else
        check(cudaGraphGetEdges_v2(graph, from, to, edges, &count));
#endif
        if (count != 1 || edges[0].type != cudaGraphDependencyTypeProgrammatic)
            throw std::runtime_error("missing draft PDL edge");
        std::puts("Draft ring graph has one programmatic dependency");
    }
#endif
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
static void check_draft_head_q4(bool dflash = false, bool fused = false, bool pdl = false) {
    using namespace strata::poly;
    constexpr int width = 2048;
    const int full = fused ? 1031 : 53, rows = fused ? 1025 : 35;
    const int columns = dflash ? 7 : 1;
    std::vector<uint8_t> src(full * 8 * 210);
    std::vector<int32_t> ids(rows);
    std::vector<float> x(columns * width), reference(columns * full), got(columns * rows);
    for (int i = 0; i < columns * width; ++i) x[i] = i % 32 ? (i * 13 % 243) - 121 : 127;
    for (int r = 0; r < full; ++r) {
        for (int i = 0; i < width; ++i) {
            uint8_t* b = src.data() + (8 * r + i / 256) * 210;
            const int w = i % 32 ? ((r * 7 + i * 11 + i / 7) % 16) - 8 : -8;
            const int q = 32 + w, h = (i / 128) % 2, t = (i / 32) % 4;
            b[64 * h + i % 64] |= uint8_t((q & 15) << (t >= 2 ? 4 : 0));
            b[128 + 32 * h + i % 32] |= uint8_t((q >> 4) << (2 * t));
            b[192 + (i % 256) / 16] = 1;
            b[209] = 0x3c;
            for (int c = 0; c < columns; ++c)
                reference[c * full + r] += w * x[c * width + i] * 0.5f;
        }
    }
    for (int r = 0; r < rows; ++r) ids[r] = full - 1 - r * 7 % full;
    void *head, *packed, *scratch;
    int32_t* map;
    float *input, *out;
    check(cudaMalloc(&head, src.size()));
    check(cudaMalloc(&map, rows * sizeof(int32_t)));
    check(cudaMalloc(&packed, q4_draft_head_bytes(width, rows)));
    check(cudaMalloc(&scratch, q4_draft_head_act_bytes(width, columns)));
    check(cudaMalloc(&input, x.size() * sizeof(float)));
    check(cudaMalloc(&out, got.size() * sizeof(float)));
    check(cudaMemcpy(head, src.data(), src.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(map, ids.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(input, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaStream_t stream = nullptr;
    if (pdl) {
        if (!strata::kernels::pdl_supported()) throw std::runtime_error("draft head PDL unavailable");
        check(cudaStreamCreate(&stream));
    }
    const auto project = [&](int size, int n, int groups, float* top, const int32_t* remap) {
        cudaGraph_t graph = nullptr;
        if (pdl) {
            check(cudaDeviceSynchronize());
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            strata::kernels::pdl_scope() = true;
        }
        q4_draft_head_columns(packed, input, scratch, out, size, n, 0.5f, stream, groups);
        if (groups) q4_run(stream, n, {{out, top, remap}, Q4Op::DfTop, groups * 16, 1, 1});
        if (!pdl) return;
        strata::kernels::pdl_scope() = false;
        check(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 12030
        size_t count = 3;
        cudaGraphNode_t from[3], to[3];
        cudaGraphEdgeData edges[3]{};
#if CUDART_VERSION >= 13000
        check(cudaGraphGetEdges(graph, from, to, edges, &count));
#else
        check(cudaGraphGetEdges_v2(graph, from, to, edges, &count));
#endif
        if (count != (groups ? 2u : 1u)) throw std::runtime_error("unexpected draft head edge count");
        for (size_t j = 0; j < count; ++j)
            if (edges[j].type != cudaGraphDependencyTypeProgrammatic)
                throw std::runtime_error("missing draft head PDL edge");
#endif
        cudaGraphExec_t exec;
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    };
    for (bool sparse : {false, true}) {
        const int size = fused && !sparse ? 16 : rows;
        q4_draft_head_pack(head, 14, width, full, sparse ? map : nullptr, size, packed, nullptr);
        for (int n = 1; n <= columns; ++n) {
            if (fused) {
                // A minimum prefix and a non-contiguous vocabulary with ties
                // across three unequal tiles. Merge with the production kernel.
                const int groups = sparse ? 3 : 1;
                float* top = out + columns * groups * 32;
                project(size, n, groups, top, sparse ? map : nullptr);
                check(cudaMemcpy(got.data(), top, n * 32 * sizeof(float), cudaMemcpyDeviceToHost));
                for (int c = 0; c < n; ++c) {
                    const auto id = [&](int r) { return sparse ? ids[r] : r; };
                    const auto score = [&](int r) { return reference[c * full + id(r)]; };
                    std::vector<int> order(size);
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score(a) > score(b); });
                    for (int k = 0; k < 16; ++k) {
                        const int pos = 32 * c + 2 * k;
                        if (got[pos] != score(order[k]) || got[pos + 1] != id(order[k]))
                            throw std::runtime_error("DFlash2 fused score or ID mismatch at " + std::to_string(pos));
                    }
                }
                continue;
            }
            if (dflash) {
                check(cudaMemset(out, 0xff, got.size() * sizeof(float)));
                project(rows, n, 0, nullptr, nullptr);
            } else {
                q4_draft_head_step(packed, input, scratch, out, rows, 0.5f, nullptr);
            }
            check(cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n * rows; ++i) {
                const int r = i % rows;
                if (got[i] != reference[i / rows * full + (sparse ? ids[r] : r)])
                    throw std::runtime_error("Q4_0 score mismatch, columns=" + std::to_string(n) +
                                             " index=" + std::to_string(i));
            }
            for (int i = n * rows; i < columns * rows; ++i)
                if (!std::isnan(got[i])) throw std::runtime_error("Q4_0 overwrote an unused column");
        }
    }
    std::vector<uint8_t> after(src.size());
    check(cudaMemcpy(after.data(), head, src.size(), cudaMemcpyDeviceToHost));
    if (after != src) throw std::runtime_error("Q4_0 packing modified the verifier");
    if (stream) check(cudaStreamDestroy(stream));
    for (void* p : {head, packed, scratch, (void*) input, (void*) out, (void*) map}) check(cudaFree(p));
    if (fused) {
        std::puts("DFlash2 Q4_0 fused: 896 exact score and token pairs, verifier unchanged");
        return;
    }
    std::puts(dflash ? "DFlash2 Q4_0: 1960 exact scores, verifier unchanged" :
                       "MTP Q4_0: 70 exact scores, verifier unchanged");
}

// q4_head2_pack + q4_head2_pick against the exact Q6_K product on the host: the pick is the best row of the exact
// scores for planted cases. The upstream random trials allow two misses.
static float h2_q6k_host(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    __half_raw hr;
    std::memcpy(&hr.x, b + 208, 2);
    const float d = __half2float(__half(hr));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

static void test_head2_pick(cudaStream_t st) {
    using namespace strata::poly;
    std::mt19937 rng(4242);   // its own: the other tests' draws do not change its inputs
    const int n_in = 2048, nb = n_in / 256;
    const int64_t n_rows = 5000;   // not a whole number of score blocks
    std::vector<uint8_t> head((size_t) n_rows * nb * 210);
    std::uniform_int_distribution<int> byte(0, 255), scale(-64, 64);
    for (int64_t r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * nb + b) * 210;
            for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) byte(rng);
            for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) scale(rng);
            const __half d = __float2half(0.0005f);
            std::memcpy(blk + 208, &d, 2);
        }
    void *d_head = nullptr, *d_copy = nullptr, *d_scr = nullptr;
    float* d_x = nullptr;
    Likeliest* d_out = nullptr;
    check(cudaMalloc(&d_head, head.size()));
    check(cudaMalloc(&d_copy, q4_head2_bytes(n_rows)));
    check(cudaMalloc(&d_scr, q4_head2_scratch_bytes(n_rows)));
    check(cudaMalloc(&d_x, n_in * sizeof(float)));
    check(cudaMalloc(&d_out, sizeof(Likeliest)));
    check(cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice));
    q4_head2_pack(d_head, n_in, n_rows, d_copy, st);
    // half the trials: x leans towards one row, as a model's output does towards its likely token (a clear best, the
    // probability checked to 0.05); the other half: x at random, uniform rows' worst case for the copy (the best
    // checked, the probability only to 0.25: rows near the best that the copy scores low count at the copy's score)
    int exact = 0;
    const int trials = 20;
    for (int t = 0; t < trials; ++t) {
        const bool lean = t % 2 == 0;
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        std::vector<float> x(n_in);
        for (auto& v : x) v = dist(rng);
        const int64_t planted = (int64_t) (rng() % (uint32_t) n_rows);
        if (lean) {
            double nn = 0.0;
            std::vector<float> w((size_t) n_in);
            for (int i = 0; i < n_in; ++i) {
                w[(size_t) i] = h2_q6k_host(head.data() + ((size_t) planted * nb + i / 256) * 210, i % 256);
                nn += (double) w[(size_t) i] * w[(size_t) i];
            }
            for (int i = 0; i < n_in; ++i) x[(size_t) i] = 0.3f * x[(size_t) i] + (float) (40.0 * w[(size_t) i] / nn);
        }
        check(cudaMemcpyAsync(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice, st));
        q4_head2_pick(d_copy, d_head, d_x, n_rows, d_scr, &d_out->token, &d_out->prob, st);
        Likeliest got{};
        check(cudaMemcpyAsync(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        std::vector<double> lg((size_t) n_rows);
        int64_t best = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            double a = 0.0;
            for (int i = 0; i < n_in; ++i)
                a += (double) h2_q6k_host(head.data() + ((size_t) r * nb + i / 256) * 210, i % 256) * x[(size_t) i];
            lg[(size_t) r] = a;
            if (a > lg[(size_t) best]) best = r;
        }
        double z = 0.0;
        for (double v : lg) z += std::exp(v - lg[(size_t) best]);
        const double p_ref = 1.0 / z, p_tol = lean ? 0.05 : 0.25;
        // leaning: the planted row, exactly; random: any row (a miss of the exact best counts below, 2 allowed)
        if (!std::isfinite(got.prob) || got.token < 0 || got.token >= n_rows || std::fabs(got.prob - p_ref) > p_tol ||
            (lean && (got.token != planted || lg[(size_t) best] - lg[(size_t) got.token] > 1e-3))) {
            std::fprintf(stderr, "FAIL q4_head2_pick trial %d (%s): token %d (%.5f) prob %.4f, best %lld (%.5f) prob %.4f\n",
                         t, lean ? "leaning" : "random", got.token,
                         got.token >= 0 && got.token < n_rows ? lg[(size_t) got.token] : 0.0, got.prob, (long long) best,
                         lg[(size_t) best], p_ref);
            std::exit(1);
        }
        exact += got.token == best;
    }
    if (exact < trials - 2) {
        std::fprintf(stderr, "FAIL q4_head2_pick: the exact best in %d of %d trials\n", exact, trials);
        std::exit(1);
    }
    check(cudaMemsetAsync(d_head, 0, head.size(), st));
    q4_head2_pack(d_head, n_in, 1, d_copy, st);
    q4_head2_pick(d_copy, d_head, d_x, 1, d_scr, &d_out->token, &d_out->prob, st);
    Likeliest one{};
    check(cudaMemcpyAsync(&one, d_out, sizeof(one), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    if (one.token != 0 || one.prob != 1.0f) throw std::runtime_error("invalid single zero row");
    cudaFree(d_head); cudaFree(d_copy); cudaFree(d_scr); cudaFree(d_x); cudaFree(d_out);
    std::printf("PASS head2_pick (%d of %d the exact best; probabilities within 0.05 leaning, 0.25 random)\n", exact,
                trials);
}

static int check_selected_ids(const float* row, const int* ids, int last, bool complete) {
    const int pools = (last + int(complete)) / 4;
    std::vector<int> chosen(pools);
    std::iota(chosen.begin(), chosen.end(), 0);
    std::stable_sort(chosen.begin(), chosen.end(), [row](int a, int b) { return row[a] > row[b]; });
    chosen.resize(std::min(pools, 512));
    std::sort(chosen.begin(), chosen.end());
    chosen.push_back(pools);
    int k = 0;
    for (int p : chosen)
        for (int j = 4 * p; j <= std::min(last, 4 * p + 3); ++j)
            if (ids[k++] != j) throw std::runtime_error("wrong selected cell");
    return k;
}

// Compare both planes, including untouched rows. Replay at a lower offset
// to model a rejected suffix without overwriting the next cached row.
static void check_kv_f16() {
    using namespace strata::poly;
    constexpr int width = 512, cap = 17, rows = 3;
    float *k, *v;
    uint16_t *keys, *vals;
    long long* live;
    check(cudaMallocManaged(&live, sizeof(long long)));
    check(cudaMallocManaged(&keys, cap * width * sizeof(uint16_t)));
    check(cudaMallocManaged(&vals, cap * width * sizeof(uint16_t)));
    check(cudaMallocManaged(&k, rows * width * sizeof(float)));
    check(cudaMallocManaged(&v, rows * width * sizeof(float)));
    std::vector<uint16_t> ref_k(cap * width, 0x7bff), ref_v(cap * width, 0xfbff);
    std::copy(ref_k.begin(), ref_k.end(), keys);
    std::copy(ref_v.begin(), ref_v.end(), vals);
    cudaStream_t st;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreate(&st));
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    q4_kv_append_f16(keys, vals, k, v, width, 0, rows, st, live);
    check(cudaStreamEndCapture(st, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int p : {1, 4, 7, 6, 14}) {
        *live = p;
        for (int i = 0; i < width * rows; ++i) {
            k[i] = float(i - 731 + p) / 137.f;
            v[i] = float(p * 41 - i) / 93.f;
            ref_k[p * width + i] = __half_as_ushort(__float2half(k[i]));
            ref_v[p * width + i] = __half_as_ushort(__float2half(v[i]));
        }
        if (p == 1) q4_kv_append_f16(keys, vals, k, v, width, p, rows, st);
        else check(cudaGraphLaunch(exec, st));
        check(cudaStreamSynchronize(st));
        if (!std::equal(ref_k.begin(), ref_k.end(), keys) || !std::equal(ref_v.begin(), ref_v.end(), vals))
            throw std::runtime_error("FP16 KV append changed cache bytes");
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(st));
    check(cudaFree(v));
    check(cudaFree(k));
    check(cudaFree(vals));
    check(cudaFree(keys));
    check(cudaFree(live));
    std::puts("FP16 KV: contiguous, replay and rollback exact");
}

static void check_live_topk() {
    constexpr int max_stride = 33799, cap = 2052;
    float* scores;
    int *ids, *steps;
    long long* live;
    check(cudaMallocManaged(&scores, 3 * max_stride * sizeof(float)));
    check(cudaMallocManaged(&ids, 3 * cap * sizeof(int)));
    check(cudaMallocManaged(&steps, 3 * 4 * sizeof(int)));
    check(cudaMallocManaged(&live, sizeof(long long)));
    {
        for (int n : {1, 3}) {
            for (int pos : {2050, 2055, 135164, 135177, 2052}) {
                const int stride = pos < 3000 ? 1024 : pos == 135164 ? 33792 : max_stride;
                for (int bins : {1, 13, 65521}) {
                    *live = pos;
                    for (int j = 0; j < n * stride; ++j)
                        scores[j] = float((unsigned(j) * 2654435761u) % bins);
                    std::fill_n(ids, n * cap, -1);
                    strata::poly::q4_cells(nullptr, scores, stride, live, 0,
                                           n, ids, steps, true);
                    check(cudaDeviceSynchronize());
                    for (int r = 0; r < n; ++r) {
                        const int last = pos + r, pools = (last + 1) / 4;
                        const int k = check_selected_ids(scores + r * stride, ids + r * cap, last, true);
                        if (steps[4*r] != last || steps[4*r + 1] != last + 1 || steps[4*r + 2] != pools ||
                            steps[4*r + 3] != k || ids[r * cap + k] != -1) throw std::runtime_error("wrong attention width");
                    }
                }
            }
        }
    }
    check(cudaFree(live));
    check(cudaFree(steps));
    check(cudaFree(ids));
    check(cudaFree(scores));
    std::puts("QSA live top-k: stable CPU order and metadata exact");
}

// Small integers are exact in both input formats and throughout the reduction.
// Odd row and column counts cover partial tiles and masked future columns.
static void check_prompt_score() {
    using namespace strata::poly;
    constexpr int n = 67, pos = 8178, stride = (pos + n) / 4 + 3;
    float *q, *index, *ref, *out;
    check(cudaMallocManaged(&q, n * 512 * sizeof(float)));
    check(cudaMallocManaged(&index, (stride + 4) * 128 * sizeof(float)));
    check(cudaMallocManaged(&ref, n * stride * sizeof(float)));
    check(cudaMallocManaged(&out, n * stride * sizeof(float)));
    unsigned state = 17;
    auto sample = [&]() { return float(int((state = state * 1664525u + 1013904223u) >> 29) - 4); };
    std::generate_n(q, n * 512, sample);
    std::generate_n(index, (stride + 4) * 128, sample);
    std::fill_n(ref, n * stride, -1.f);
    std::fill_n(out, n * stride, -1.f);
    if (q4_qsa_prompt_score(q, index, out, stride, pos, 16, nullptr) ||
        q4_qsa_prompt_score(q, index, out, stride, 0, n, nullptr))
        throw std::runtime_error("unexpected scoring for short or dense prompts");
    q4_index_score_grouped(nullptr, q, index, ref, pos, n, stride);
    if (!q4_qsa_prompt_score(q, index, out, stride, pos, n, nullptr))
        throw std::runtime_error("prompt scoring inactive");
    check(cudaDeviceSynchronize());
    for (int j = 0; j < n * stride; ++j) {
        if (out[j] != ref[j]) throw std::runtime_error("QSA prompt score mismatch at " + std::to_string(j));
    }
    std::printf("QSA prompt scores: %d+%d exact including masked suffix\n", pos, n);
    check(cudaFree(q));
    check(cudaFree(index));
    check(cudaFree(ref));
    check(cudaFree(out));
}

// Exercise dense-to-sparse and 1-, 2-, 8- and 17-part transitions.
// Two rows of scratch force multiple tiles and reuse after the final merge.
static void check_prompt_topk() {
    using namespace strata::poly;
    constexpr int n = 19, cap = 2052, max_stride = 65544;
    float* scores;
    int *ids, *steps;
    uint64_t* scratch;
    check(cudaMallocManaged(&scores, n * max_stride * sizeof(float)));
    check(cudaMallocManaged(&ids, n * cap * sizeof(int)));
    check(cudaMallocManaged(&steps, n * 4 * sizeof(int)));
    check(cudaMallocManaged(&scratch, 2 * 17 * 512 * sizeof(uint64_t)));
    for (int pos : {2044, 16376, 114680, 262136}) {
        const int stride = (pos + n + 3) / 4;
        const size_t row = size_t((stride + 4095) / 4096) * 512 * sizeof(uint64_t);
        if (stride > 4096 && q4_qsa_prompt_topk(scores, stride, pos, n, ids, steps, scratch, row - 1, nullptr))
            throw std::runtime_error("accepted undersized QSA selection scratch");
        for (int j = 0; j < n * stride; ++j) {
            const int bins = (j / stride) % 3;
            scores[j] = float((unsigned(j) * 2654435761u) % (bins == 0 ? 1 : bins == 1 ? 13 : 65521));
        }
        std::fill_n(ids, n * cap, -1);
        if (!q4_qsa_prompt_topk(scores, stride, pos, n, ids, steps, scratch, 2 * row, nullptr))
            throw std::runtime_error("partitioned selection inactive");
        check(cudaDeviceSynchronize());
        for (int r = 0; r < n; ++r) {
            const int last = pos + r;
            const int k = check_selected_ids(scores + r * stride, ids + r * cap, last, true);
            if (steps[4*r] != last || steps[4*r + 1] != last + 1 || steps[4*r + 2] != (last + 1) / 4 ||
                steps[4*r + 3] != k || ids[r * cap + k] != -1)
                throw std::runtime_error("partitioned QSA metadata or tail mismatch");
        }
        std::printf("QSA prompt top-k: %d+%d exact\n", pos, n);
    }
    check(cudaFree(scratch));
    check(cudaFree(steps));
    check(cudaFree(ids));
    check(cudaFree(scores));
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--qsa-nvfp4") {
        check_qsa_nvfp4();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--horizon-g8-bits") {
        try {
            check_prefill_g8(true, false, -1, true);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-selective-q8-tc") {
        check_hot_q8(4103, 17, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-hot-q8-tc") {
        try {
            check_hot_q8(0, 65);
            check_hot_q8(1727, 64);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-selective-tc") {
        check_prefill_g8(false, false, -1, false, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-prompt-tc") {
        check_prefill_g8(false, false, 0);
        check_prefill_g8(false, false, 1535);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-score-prompt") {
        check_prompt_score();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-topk-prompt") {
        check_prompt_topk();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--kv-f16") {
        check_kv_f16();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-topk-live") {
        const auto* flag = std::getenv("STRATA_QSA_SELECT_V2_TOPK");
        if (!flag || (std::strcmp(flag, "1") && std::strcmp(flag, "2"))) return 2;
        check_live_topk();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-score-registers") {
        const char* mode = std::getenv("STRATA_QSA_SELECT_V2_RG");
        if (!mode || std::strcmp(mode, "1")) throw std::runtime_error("enable STRATA_QSA_SELECT_V2_RG=1");
        check_live_registers();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-verify-q8") {
        check_direct_q8();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-verify-tc") {
        check_prefill_g8(false, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--df-vocab") {
        struct Buffer {
            void* ptr;
            explicit Buffer(size_t bytes) { check(cudaMalloc(&ptr, bytes)); }
            ~Buffer() { cudaFree(ptr); }
            void put(const void* src, size_t n) { check(cudaMemcpy(ptr, src, n, cudaMemcpyHostToDevice)); }
            std::vector<float> read(size_t n) {
                std::vector<float> v(n);
                check(cudaMemcpy(v.data(), ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
                return v;
            }
        };
        strata::poly::check_df_vocab<Buffer>(nullptr, [] { check(cudaDeviceSynchronize()); });
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--head2") {
        test_head2_pick(nullptr);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--df-q4-pdl") {
        check_draft_head_q4(true, false, true);
        check_draft_head_q4(true, true, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--df-fused") {
        check_draft_head_q4(true, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--df-q4") {
        check_draft_head_q4(true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--draft-head-q4") {
        check_draft_head_q4();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--routes") {
        check_routes();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--draft-ring-pdl") {
        check_draft_ring(true);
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
    if (!only && argc != 1) return 2;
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
                        const int k = check_selected_ids(scores + r * stride, ids + r * cap, pos + r, complete);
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

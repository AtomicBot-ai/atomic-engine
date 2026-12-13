// src/poly/basinkv_test.cu - Comprehensive GPU unit tests for BasinKV (CUDA & HIP).
// Exits with code 77 (CTest SKIP) when no GPU is available.
#include "basinkv.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_failures = 0;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Reference orthonormal Walsh-Hadamard transform on host (FP64) matching basinkv.cu's block-64/32 butterfly
void fwht_block_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

void wht_forward_f64(const std::vector<double>& in, const std::vector<float>& signs, std::vector<double>& out) {
    const int D = static_cast<int>(in.size());
    out.resize(D);
    for (int i = 0; i < D; ++i) out[i] = in[i] * static_cast<double>(signs[i]);
    if (D == 64 || D == 128 || D == 256 || D == 512) {
        // Matches basinkv.cu: 64-wide block WHT per tile, OR full power-of-2? Check basinkv.cu!
        // In basinkv.cu, warp WHT runs full power-of-2 for 64/128/256/512 and 64-wide tiles for 192/320.
        fwht_block_f64(out.data(), D);
    } else {
        for (int off = 0; off < D; off += 64) fwht_block_f64(out.data() + off, 64);
    }
}

// Verify strict bijection & valid ranges of page tables
void verify_page_table_invariants(BasinKvPool& pool, int32_t layer, const char* label) {
    const auto& cfg = pool.config();
    const int32_t H = cfg.n_head_kv;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();
    const int32_t sl = pool.seq_len(layer);
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(layer, g2c, c2g);

    for (int32_t h = 0; h < H; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * W;
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        for (int32_t s = 0; s < W; ++s) {
            int32_t b = g[s];
            if (b != -1) {
                if (b < 0 || b >= M || c[b] != s) {
                    std::fprintf(stderr, "FAIL [%s]: g2c[%d][%d]=%d but c2g[%d][%d]=%d\n",
                                 label, h, s, b, h, b, (b >= 0 && b < M) ? c[b] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        for (int32_t b = 0; b < M; ++b) {
            int32_t s = c[b];
            if (s != -1) {
                if (s < 0 || s >= W || g[s] != b) {
                    std::fprintf(stderr, "FAIL [%s]: c2g[%d][%d]=%d but g2c[%d][%d]=%d\n",
                                 label, h, b, s, h, s, (s >= 0 && s < W) ? g[s] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        // Zero-hole check in sparse steady state: every slot 0..W-1 must be occupied!
        if (sl > cfg.resident_tokens()) {
            for (int32_t s = 0; s < W; ++s) {
                if (g[s] < 0) {
                    std::fprintf(stderr, "FAIL [%s]: hole at head=%d slot=%d (seq_len=%d)\n", label, h, s, sl);
                    ++g_failures;
                    return;
                }
            }
            for (int32_t s = 0; s < cfg.sink_blocks; ++s) {
                if (g[s] != s) {
                    std::fprintf(stderr, "FAIL [%s]: sink slot %d corrupted (%d)\n", label, s, g[s]);
                    ++g_failures;
                    return;
                }
            }
        }
    }
}

// ---- Test 1: Quest INT8 outward rounding exactness + Shrunk-Box scoring parity ----
void test_quest_index_and_scoring() {
    std::printf("Test 1: Quest INT8 outward rounding & Shrunk-Box scoring parity...\n");
    for (int D : {128, 256}) {
        for (float alpha : {0.25f, 1.0f}) {
            BasinKvConfig cfg;
            cfg.n_layers = 1;
            cfg.n_head_q = 16;
            cfg.n_head_kv = 2;
            cfg.head_dim = D;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 10;
            cfg.local_blocks = 4;
            cfg.max_seq_len = 512;
            cfg.quest_alpha = alpha;
            cfg.index_mode = BasinIndexMode::kQuestInt8;
            cfg.host_quant = BasinHostQuant::kInt8;

            BasinKvPool pool;
            pool.init(cfg);

            std::mt19937 rng(12345 + D * 7 + (alpha < 0.5f ? 1 : 2));
            std::normal_distribution<float> nd(0.0f, 1.5f);
            const int32_t seq_len = 480;   // 30 full blocks
            const int32_t Hk = cfg.n_head_kv;
            const int32_t Hq = cfg.n_head_q;
            std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
            std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
            for (size_t i = 0; i < h_k.size(); ++i) {
                h_k[i] = nd(rng);
                h_v[i] = nd(rng);
            }
            // Inject adversarial values in block 5: near-zero, identical, large magnitude
            for (int t = 0; t < 16; ++t) {
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 0] = 1e-4f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 1] = -42.5f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 2] = (t == 7) ? 31.25f : -0.001f;
            }

            float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
            check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t1 dk");
            check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t1 dv");
            check_cuda(cudaMalloc(&d_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t1 dq");
            check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t1 ds");
            check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d k");
            check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d v");

            pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
            check_cuda(cudaDeviceSynchronize(), "t1 sync prefill");

            // Read back Quest INT8 bounds and verify STRICT outward rounding vs FP16-rounded K!
            std::vector<int8_t> qmin, qmax;
            std::vector<float> smin, smax;
            pool.read_quest_index(0, qmin, qmax, smin, smax);
            const int32_t M = cfg.max_blocks();
            const int32_t n_blks = seq_len / cfg.block_size;
            int bound_violations = 0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = 0; b < n_blks; ++b) {
                    const int64_t bidx = static_cast<int64_t>(h) * M + b;
                    const float smn = smin[bidx], smx = smax[bidx];
                    for (int32_t d = 0; d < D; ++d) {
                        float mn = std::numeric_limits<float>::infinity();
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int32_t t = 0; t < cfg.block_size; ++t) {
                            float orig = h_k[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D + d];
                            float f16 = __half2float(__float2half(orig));
                            mn = std::min(mn, f16);
                            mx = std::max(mx, f16);
                        }
                        const float rmin = static_cast<float>(qmin[bidx * D + d]) * smn;
                        const float rmax = static_cast<float>(qmax[bidx * D + d]) * smx;
                        if (rmin > mn + 1e-6f || rmax < mx - 1e-6f) ++bound_violations;
                    }
                }
            }
            expect_true(bound_violations == 0, "Quest INT8 outward rounding has zero violations");

            // Score query on GPU and compare against exact FP64 Shrunk-Box reference using the sealed bounds
            std::vector<float> h_q(static_cast<size_t>(Hq) * D);
            for (float& x : h_q) x = nd(rng);
            check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d q");
            pool.score_layer_f32(0, d_q, d_scores);
            check_cuda(cudaDeviceSynchronize(), "t1 score sync");

            std::vector<float> gpu_scores(static_cast<size_t>(Hk) * M);
            check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t1 d2h s");

            const int32_t elig_start = cfg.sink_blocks;
            const int32_t elig_end = n_blks - cfg.local_blocks;
            const int32_t G = Hq / Hk;
            double max_err = 0.0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = elig_start; b < elig_end; ++b) {
                    const int64_t bidx = static_cast<int64_t>(h) * M + b;
                    double best = -std::numeric_limits<double>::infinity();
                    for (int32_t g = 0; g < G; ++g) {
                        const float* qp = h_q.data() + static_cast<size_t>(h * G + g) * D;
                        double acc_max = 0.0, acc_min = 0.0;
                        for (int32_t d = 0; d < D; ++d) {
                            double qv = qp[d];
                            double qa = std::fabs(qv);
                            double wp = 0.5 * (qv + static_cast<double>(alpha) * qa);
                            double wm = 0.5 * (qv - static_cast<double>(alpha) * qa);
                            acc_max += wp * static_cast<double>(qmax[bidx * D + d]);
                            acc_min += wm * static_cast<double>(qmin[bidx * D + d]);
                        }
                        double sc = acc_max * static_cast<double>(smax[bidx]) + acc_min * static_cast<double>(smin[bidx]);
                        best = std::max(best, sc);
                    }
                    double err = std::fabs(static_cast<double>(gpu_scores[bidx]) - best);
                    max_err = std::max(max_err, err);
                }
            }
            expect_true(max_err < 1e-3, "Quest shrunk-box GPU score matches FP64 reference");

            cudaFree(d_scores);
            cudaFree(d_q);
            cudaFree(d_v);
            cudaFree(d_k);
        }
    }
}

// ---- Test 2: SphereIndex INT4 WHT sealing & scoring parity ----
void test_sphere_index_and_scoring() {
    std::printf("Test 2: SphereIndex INT4 WHT sealing & scoring parity (D=64, 128, 256, 512)...\n");
    for (int D : {64, 128, 256, 512}) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = D;
        cfg.rope_dim = std::min(64, D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.sphere_beta = 0.10f;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);

        std::mt19937 rng(777 + D);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int32_t seq_len = 480;
        const int32_t Hk = cfg.n_head_kv;
        const int32_t Hq = cfg.n_head_q;
        std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        // Plant an aligned needle block at block 10 so query clearly ranks it #1
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_q) x = nd(rng);
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    h_k[(static_cast<size_t>(10 * cfg.block_size + t) * Hk + h) * D + d] =
                        3.5f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t2 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t2 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t2 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t2 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d q");

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        pool.score_layer_f32(0, d_q, d_scores);
        check_cuda(cudaDeviceSynchronize(), "t2 sync");

        std::vector<uint8_t> packed;
        std::vector<float> scales;
        std::vector<uint16_t> radii_f16;
        pool.read_sphere_index(0, packed, scales, radii_f16);
        std::vector<float> gpu_scores(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h");

        // Verify planted needle block 10 is strict argmax on every KV head
        const int32_t M = cfg.max_blocks();
        const int32_t elig_start = cfg.sink_blocks;
        const int32_t elig_end = (seq_len / cfg.block_size) - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_blk = -1;
            float best_sc = -std::numeric_limits<float>::infinity();
            for (int32_t b = elig_start; b < elig_end; ++b) {
                float sc = gpu_scores[static_cast<size_t>(h) * M + b];
                if (sc > best_sc) { best_sc = sc; best_blk = b; }
            }
            expect_true(best_blk == 10, "SphereIndex ranks planted needle block #1");
        }

        // Verify SphereIndex score matches FP64 reference reconstructed from packed WHT-INT4 centroid + radii
        std::vector<float> signs;
        basinkv_generate_wht_signs(D, cfg.wht_seed, signs);
        const int32_t G = Hq / Hk;
        double max_err = 0.0;
        for (int32_t h = 0; h < Hk; ++h) {
            std::vector<std::vector<double>> q_rot(G);
            std::vector<double> qn_rope(G, 0.0), qn_nope(G, 0.0);
            for (int32_t g = 0; g < G; ++g) {
                std::vector<double> qd(D);
                for (int32_t d = 0; d < D; ++d) {
                    qd[d] = h_q[static_cast<size_t>(h * G + g) * D + d];
                    if (d < cfg.effective_rope_dim()) qn_rope[g] += qd[d] * qd[d];
                    else qn_nope[g] += qd[d] * qd[d];
                }
                qn_rope[g] = std::sqrt(qn_rope[g]);
                qn_nope[g] = std::sqrt(qn_nope[g]);
                wht_forward_f64(qd, signs, q_rot[g]);
            }
            for (int32_t b = elig_start; b < elig_end; ++b) {
                const int64_t bidx = static_cast<int64_t>(h) * M + b;
                const double sc_scale = scales[bidx];
                const double r_rope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 0]));
                const double r_nope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 1]));
                double best = -std::numeric_limits<double>::infinity();
                for (int32_t g = 0; g < G; ++g) {
                    double dot = 0.0;
                    for (int32_t p = 0; p < D / 2; ++p) {
                        uint8_t byte = packed[bidx * (D / 2) + p];
                        int lo = static_cast<int>(byte & 0x0Fu) - 8;
                        int hi = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                        dot += q_rot[g][2 * p] * static_cast<double>(lo) + q_rot[g][2 * p + 1] * static_cast<double>(hi);
                    }
                    double val = dot * sc_scale + static_cast<double>(cfg.sphere_beta) * (qn_rope[g] * r_rope + qn_nope[g] * r_nope);
                    best = std::max(best, val);
                }
                max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - best));
            }
        }
        expect_true(max_err < 1e-2, "SphereIndex GPU score matches FP64 WHT-INT4 reference");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection ----
void test_topk_successor_eviction() {
    std::printf("Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 6;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = true;

    BasinKvPool pool;
    pool.init(cfg);

    // Prefill 640 tokens (40 blocks: sink [0..1], eligible [2..35], local [36..39])
    const int32_t seq_len = 640;
    std::vector<float> zeros(static_cast<size_t>(seq_len) * cfg.n_head_kv * cfg.head_dim, 0.25f);
    float *d_k = nullptr, *d_v = nullptr, *d_scores = nullptr;
    check_cuda(cudaMalloc(&d_k, zeros.size() * sizeof(float)), "t3 dk");
    check_cuda(cudaMalloc(&d_v, zeros.size() * sizeof(float)), "t3 dv");
    check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(cfg.n_head_kv) * cfg.max_blocks() * sizeof(float)), "t3 ds");
    check_cuda(cudaMemcpy(d_k, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d k");
    check_cuda(cudaMemcpy(d_v, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d v");
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    check_cuda(cudaDeviceSynchronize(), "t3 sync");
    verify_page_table_invariants(pool, 0, "t3_after_prefill");

    // Craft scores with NaN, -Inf, ties, and a single huge spike at block 10 (whose successor 11 has low raw score!)
    const int32_t M = cfg.max_blocks();
    std::vector<float> scores(static_cast<size_t>(cfg.n_head_kv) * M, 1.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[5] = std::numeric_limits<float>::quiet_NaN();
        row[6] = -std::numeric_limits<float>::infinity();
        row[10] = 100.0f;   // needle!
        row[11] = -5.0f;    // low raw score, MUST be boosted by 1-hop successor co-fetch to nextafter(100, -inf)!
        row[20] = 50.0f;    // tie pair
        row[21] = -2.0f;    // successor of 20
        row[25] = 50.0f;    // tied with 20
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc");

    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/10, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select1");
    verify_page_table_invariants(pool, 0, "t3_after_select1");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 admitted to sparse");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "successor block 11 co-fetched to sparse");
        expect_true(c[5] == -1 && c[6] == -1, "NaN and -Inf blocks never admitted");
    }

    // Step 2: protect block 10 & 11, admit new blocks 15 & 16 -> verify 10 & 11 stay resident (LRS protected)
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[10] = 80.0f;
        row[15] = 90.0f;
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc2");
    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/20, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select2");
    verify_page_table_invariants(pool, 0, "t3_after_select2");

    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 protected");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "block 11 protected");
        expect_true(c[15] >= cfg.sink_blocks && c[15] < cfg.local_slot_start(), "block 15 admitted");
        expect_true(c[16] >= cfg.sink_blocks && c[16] < cfg.local_slot_start(), "successor block 16 admitted");
    }

    cudaFree(d_scores);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 4: Short-context (<= resident) 100% BIT-IDENTICAL hot slab & attend() vs dense FP16 ----
void test_short_context_bit_identical() {
    std::printf("Test 4: Short-context 100%% bit-identical parity vs dense FP16 store_f16 + attend()...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16, resident = 256
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 200;
    const int32_t decode_n = 56;   // total = 256 == resident
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr, *d_out_dense = nullptr, *d_out_basin = nullptr;
    uint16_t *d_dense_k = nullptr, *d_dense_v = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t4 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t4 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t4 dq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * total_n * 4 * sizeof(float)), "t4 dscore");
    check_cuda(cudaMalloc(&d_out_dense, h_q.size() * sizeof(float)), "t4 od");
    check_cuda(cudaMalloc(&d_out_basin, h_q.size() * sizeof(float)), "t4 ob");
    check_cuda(cudaMalloc(&d_dense_k, h_k.size() * sizeof(uint16_t)), "t4 ddk");
    check_cuda(cudaMalloc(&d_dense_v, h_v.size() * sizeof(uint16_t)), "t4 ddv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d q");

    // Dense FP16 path
    store_f16(d_k, d_dense_k, kv_stride, 0, total_n, nullptr);
    store_f16(d_v, d_dense_v, kv_stride, 0, total_n, nullptr);

    // BasinKV path: prefill 200 + eager single-token decode 56
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    attend(d_q, d_dense_k, d_dense_v, total_n - 1, 1, d_score, 1, d_out_dense, D, Hq, Hk, scale, nullptr);
    attend(d_q, pool.hot_k(0), pool.hot_v(0), pool.effective_pos(total_n - 1), 1, d_score, 1, d_out_basin, D, Hq, Hk,
           scale, nullptr);
    check_cuda(cudaDeviceSynchronize(), "t4 sync");

    // Bit-for-bit hot slab & output comparison
    std::vector<uint16_t> dense_k(h_k.size()), basin_k(h_k.size()), dense_v(h_v.size()), basin_v(h_v.size());
    check_cuda(cudaMemcpy(dense_k.data(), d_dense_k, dense_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dk");
    check_cuda(cudaMemcpy(basin_k.data(), pool.hot_k(0), basin_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bk");
    check_cuda(cudaMemcpy(dense_v.data(), d_dense_v, dense_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dv");
    check_cuda(cudaMemcpy(basin_v.data(), pool.hot_v(0), basin_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bv");
    expect_true(dense_k == basin_k, "short-context hot_k is 100% bit-identical to store_f16");
    expect_true(dense_v == basin_v, "short-context hot_v is 100% bit-identical to store_f16");

    std::vector<uint32_t> od(h_q.size()), ob(h_q.size());
    check_cuda(cudaMemcpy(od.data(), d_out_dense, od.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h od");
    check_cuda(cudaMemcpy(ob.data(), d_out_basin, ob.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h ob");
    expect_true(od == ob, "short-context attend() output is 100% bit-identical to dense FP16");

    cudaFree(d_dense_v);
    cudaFree(d_dense_k);
    cudaFree(d_out_basin);
    cudaFree(d_out_dense);
    cudaFree(d_score);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 5: Long-context decode + UVA & non-UVA gather (INT8 & WHT-INT4) ----
void test_long_context_gather(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 5: Long-context gather (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);
    if (disable_uva) expect_true(!pool.is_using_uva(), "disable_uva forces staged fallback");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 512;   // 32 blocks (cold eligible = [2..27])
    const int32_t decode_n = 40;     // crosses 2+ block boundaries
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(9900 + static_cast<int>(idx_mode) * 10 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant a strong needle in cold block 8 (tokens 128..143) with known distinct V values
    for (int32_t t = 0; t < cfg.block_size; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(8 * cfg.block_size + t) * Hk + h) * D + d;
                h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                h_v[idx] = (d % 2 == 0) ? 1.25f : -0.75f;
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t5 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t5 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t5 dq");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d q");

    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    pool.submit_lookahead_f32(0, d_q);

    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }
    pool.wait_layer_ready(0);
    check_cuda(cudaDeviceSynchronize(), "t5 sync");
    verify_page_table_invariants(pool, 0, "t5_after_decode");

    // Verify block 8 & successor block 9 are resident in sparse slots AND gathered V matches planted values!
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
    check_cuda(cudaMemcpy(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t5 hv");

    const float v_max_tol  = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.55f : 0.03f;
    const float v_rmse_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.18f : 0.01f;
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s8 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 8];
        const int32_t s9 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 9];
        expect_true(s8 >= cfg.sink_blocks && s8 < cfg.local_slot_start(), "cold needle block 8 gathered to GPU");
        expect_true(s9 >= cfg.sink_blocks && s9 < cfg.local_slot_start(), "needle successor block 9 co-fetched to GPU");
        if (s8 >= 0) {
            float max_v_err = 0.0f;
            double sq_err = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
            const int64_t total_v = static_cast<int64_t>(cfg.block_size) * D;
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(s8 * cfg.block_size + t) * Hk + h) * D + d;
                    float got = __half2float(*reinterpret_cast<const half*>(&hot_v[off]));
                    float ref = (d % 2 == 0) ? 1.25f : -0.75f;
                    float diff = got - ref;
                    max_v_err = std::max(max_v_err, std::fabs(diff));
                    sq_err += static_cast<double>(diff) * diff;
                    dot += static_cast<double>(got) * ref;
                    n_got += static_cast<double>(got) * got;
                    n_ref += static_cast<double>(ref) * ref;
                }
            }
            const float rmse = static_cast<float>(std::sqrt(sq_err / static_cast<double>(total_v)));
            const float cos_sim = static_cast<float>(dot / (std::sqrt(n_got) * std::sqrt(n_ref)));
            expect_true(max_v_err < v_max_tol && rmse < v_rmse_tol && cos_sim > 0.985f,
                        "gathered needle V matches original within quant tolerance");
        }
    }

    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 6: CUDA Graph Capture & Multi-Step Replay Across Linear->Sparse & Block Boundaries ----
void test_cuda_graph_replay() {
    std::printf("Test 6: CUDA Graph capture & replay across resident + block boundaries...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    if (!graph_pool.is_using_uva()) {
        std::printf("  (UVA unavailable on this device; skipping graph capture check)\n");
        return;
    }

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 240;   // starts BEFORE resident=256!
    const int32_t steps = 64;        // runs pos=240..303: crosses 256 (linear->sparse!) + 272 + 288!

    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(steps) * Hq * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t6 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    float *d_score = nullptr, *d_out_e = nullptr, *d_out_g = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t6 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t6 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t6 dq");
    check_cuda(cudaMalloc(&d_cur_k, kv_stride * sizeof(float)), "t6 dck");
    check_cuda(cudaMalloc(&d_cur_v, kv_stride * sizeof(float)), "t6 dcv");
    check_cuda(cudaMalloc(&d_cur_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 dcq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t6 dscore");
    check_cuda(cudaMalloc(&d_out_e, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 oe");
    check_cuda(cudaMalloc(&d_out_g, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 og");
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t6 dpos");

    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d q");

    eager_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_cuda(cudaStreamSynchronize(st), "t6 prefill sync");

    // Capture ONE fixed graph for single-token BasinKV decode + attend + lookahead!
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t6 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_cur_k, d_cur_v, d_pos, st);
    attend(d_cur_q, graph_pool.hot_k(0), graph_pool.hot_v(0), 0, 1, d_score, 1, d_out_g, D, Hq, Hk, scale, st,
           0, 0, false, graph_pool.d_eff_pos(0), cfg.resident_tokens());
    graph_pool.submit_lookahead_graph_f32(0, d_cur_q, st);
    graph_pool.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t6 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t6 instantiate");
    cudaGraphDestroy(graph);

    float max_diff = 0.0f;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    for (int32_t s = 0; s < steps; ++s) {
        const long long pos = prefill_n + s;
        const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
        const size_t q_off = static_cast<size_t>(s) * Hq * D;

        // Eager step
        eager_pool.append_decode_token_f32(0, d_k + kv_off, d_v + kv_off, static_cast<int32_t>(pos), st);
        attend(d_q + q_off, eager_pool.hot_k(0), eager_pool.hot_v(0), eager_pool.effective_pos(pos), 1,
               d_score, 1, d_out_e, D, Hq, Hk, scale, st);
        eager_pool.submit_lookahead_f32(0, d_q + q_off, st);

        // Graph replay step (same graph across all 64 steps, zero re-recording!)
        check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t6 pos");
        check_cuda(cudaMemcpyAsync(d_cur_k, d_k + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 ck");
        check_cuda(cudaMemcpyAsync(d_cur_v, d_v + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cv");
        check_cuda(cudaMemcpyAsync(d_cur_q, d_q + q_off, static_cast<size_t>(Hq) * D * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cq");
        graph_pool.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, st), "t6 launch");

        check_cuda(cudaMemcpyAsync(oe.data(), d_out_e, oe.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h oe");
        check_cuda(cudaMemcpyAsync(og.data(), d_out_g, og.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h og");
        check_cuda(cudaStreamSynchronize(st), "t6 step sync");
        for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
    }
    expect_true(max_diff < 1e-4f, "CUDA graph replay matches eager decode across linear->sparse & block boundaries");

    graph_pool.sync_host_state(st);
    expect_true(graph_pool.seq_len(0) == prefill_n + steps, "graph_pool seq_len synced accurately");
    verify_page_table_invariants(graph_pool, 0, "t6_graph_final");
    verify_page_table_invariants(eager_pool, 0, "t6_eager_final");

    std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
    eager_pool.read_page_tables(0, eg2c, ec2g, st);
    graph_pool.read_page_tables(0, gg2c, gc2g, st);
    expect_true(eg2c == gg2c && ec2g == gc2g, "graph replay page tables match eager page tables exactly");

    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos);
    cudaFree(d_out_g);
    cudaFree(d_out_e);
    cudaFree(d_score);
    cudaFree(d_cur_q);
    cudaFree(d_cur_v);
    cudaFree(d_cur_k);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// Adapted from PolyStrata #648. The caller marks only the pool in the graph.
// Compare the packed state (including step counters) across off/on runs.
int test_replay_sync() {
    BasinKvConfig cfg;
    cfg.n_layers = 4;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = cfg.rope_dim = 64;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = cfg.local_blocks = 4;
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 2;
    BasinKvPool active, idle, clone;
    active.init(cfg);
    if (!active.is_using_uva()) return 77;
    idle.init(cfg);
    clone.init(cfg);
    const auto pinned = active.footprint().host_pinned_bytes;
    const int width = cfg.n_head_kv * cfg.head_dim;
    constexpr int first = 155, steps = 34, untouched = 137;
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "replay stream");
    float* data;
    long long* pos;
    std::vector<float> rows(size_t(first + cfg.n_layers + 8) * width);
    for (size_t j = 0; j < rows.size(); ++j) rows[j] = float(int((13*j + j/width) % 97) - 48) / 32;
    check_cuda(cudaMalloc(&data, rows.size() * sizeof(float)), "replay rows");
    check_cuda(cudaMalloc(&pos, sizeof(long long)), "replay position");
    check_cuda(cudaMemcpy(data, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice), "replay upload");
    for (int l = 0; l < cfg.n_layers; ++l) {
        const float* k = data + l * width;
        active.append_prefill_chunk_f32(l, k, k + width, 0, first, stream);
        idle.append_prefill_chunk_f32(l, k + width, k, 0, untouched, stream);
    }
    const auto save = [&](BasinKvPool& pool) {
        std::vector<uint8_t> bytes;
        expect_true(pool.save_packed([&](const void* src, size_t n) {
            const auto* p = static_cast<const uint8_t*>(src);
            bytes.insert(bytes.end(), p, p + n);
            return true;
        }, stream), "committed pool can be saved");
        return bytes;
    };
    const auto before = save(idle);
    active.join_all_pending(stream);
    check_cuda(cudaStreamSynchronize(stream), "before replay capture");
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "replay capture");
    for (int l = 0; l < cfg.n_layers; ++l) {
        const float* k = data + l * width;
        active.append_decode_token_graph_f32(l, k, k + width, pos, stream);
        active.submit_lookahead_graph_f32(l, k + 2 * width, stream);
    }
    active.join_bg_in_capture(stream);
    check_cuda(cudaStreamEndCapture(stream, &graph), "end replay capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "replay instantiate");
    double micros = 0;
    for (int i = 0; i < steps; ++i) {
        const long long at = first + i;
        check_cuda(cudaMemcpyAsync(pos, &at, sizeof(at), cudaMemcpyHostToDevice, stream), "replay position");
        active.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, stream), "replay launch");
        expect_true(!active.packed_bytes(int(at)), "dirty counters block snapshots");
        if (i == steps - 1) {
            clone.copy_from(active, stream);
        } else {
            check_cuda(cudaStreamSynchronize(stream), "isolate counter readback");
            const auto start = std::chrono::steady_clock::now();
            active.sync_host_state(stream);
            if (i) micros += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
        expect_true(active.packed_bytes(int(at + 1)) != 0, "all graph layers committed");
        expect_true(idle.packed_bytes(untouched) == before.size(), "idle pool stays clean");
    }
    const auto after = save(active);
    expect_true(save(idle) == before, "idle open tail and counters unchanged");
    expect_true(save(clone) == after, "dirty-source clone preserves KV, maps and counters");
    const auto extra = active.footprint().host_pinned_bytes - pinned;
    const char* mode = std::getenv("STRATA_BASINKV_BATCH_SYNC");
    const bool batch = mode && std::strcmp(mode, "1") == 0;
    expect_true(batch ? extra > 0 : extra == 0, "staging only for batched readback");
    expect_true(idle.footprint().host_pinned_bytes == pinned, "no staging for idle pool");
    uint64_t hash = 0;
    if (after.size() >= sizeof(hash)) std::memcpy(&hash, after.data() + after.size() - sizeof(hash), sizeof(hash));
    std::printf("replay sync batch=%d steps=%d pinned=%zu mean_us=%.2f snapshot=%016llx\n",
                int(batch), steps, extra, micros / (steps - 2), static_cast<unsigned long long>(hash));
    check_cuda(cudaGraphExecDestroy(exec), "replay destroy exec");
    check_cuda(cudaGraphDestroy(graph), "replay destroy graph");
    check_cuda(cudaFree(data), "replay free data");
    check_cuda(cudaFree(pos), "replay free position");
    check_cuda(cudaStreamDestroy(stream), "replay destroy stream");
    return g_failures ? 1 : 0;
}

// ---- Test 7: Materialize, Truncate, Reset, and Export/Import FP16 rows ----
// Exactly representable FP16 inputs make both sealing paths comparable.
// The largest element fixes the initial scale at 1. The other 127
// components round to code 63 and move the least-squares scale above 1.
void test_int8_scale(bool fit) {
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.max_seq_len = 4096;
    cfg.fit_int8_scale = fit;
    BasinKvPool pool;
    pool.init(cfg);
    const int width = cfg.head_dim * cfg.n_head_kv;
    const int n = 2 * cfg.block_size;
    std::vector<float> x(n * width, 0.0f);
    for (int t = 0; t < n; ++t) {
        x[t * width] = -127.0f;
        std::fill_n(x.data() + t * width + 1, 127, 63.375f);
    }
    float *input = nullptr, *opposite = nullptr;
    uint16_t *k = nullptr, *v = nullptr;
    const size_t bytes = x.size() * sizeof(uint16_t);
    check_cuda(cudaMalloc(&input, x.size() * sizeof(float)), "scale input");
    check_cuda(cudaMalloc(&k, bytes), "scale K");
    check_cuda(cudaMalloc(&v, bytes), "scale V");
    check_cuda(cudaMemcpy(input, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "scale upload");
    std::vector<float> y(x);
    for (float& value : y) value = -value;
    check_cuda(cudaMalloc(&opposite, y.size() * sizeof(float)), "scale V input");
    check_cuda(cudaMemcpy(opposite, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "scale V upload");
    pool.append_prefill_chunk_f32(0, input, opposite, 0, cfg.block_size + 1);
    const int pos = cfg.block_size + 1;
    pool.append_prefill_chunk_f32(0, input + pos * width, opposite + pos * width, pos, n - pos);
    pool.materialize_range_f16(0, 0, n, k, v);
    std::vector<half> keys(x.size()), values(x.size());
    check_cuda(cudaMemcpy(keys.data(), k, bytes, cudaMemcpyDeviceToHost), "scale read K");
    check_cuda(cudaMemcpy(values.data(), v, bytes, cudaMemcpyDeviceToHost), "scale read V");
    const float scale = fit ? (127.f + 63.375f * 63.f) / (127.f + 63.f * 63.f) : 1.f;
    bool ok = true;
    for (size_t i = 0; i < x.size(); ++i) {
        const float expected = __half2float(__float2half(std::round(x[i]) * scale));
        ok = ok && __half2float(keys[i]) == expected && __half2float(values[i]) == -expected;
    }
    expect_true(ok, fit ? "fitted INT8 bulk, split and zero vectors" : "original INT8 scale");
    cudaFree(input);
    cudaFree(opposite);
    cudaFree(k);
    cudaFree(v);
}

// Compare each query's selected rows across overlapping causal windows.
void test_qsa_window() {
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.max_seq_len = 4096;
    cfg.fit_int8_scale = true;
    BasinKvPool ref, batch;
    ref.init(cfg);
    batch.init(cfg);
    constexpr int width = 512, n = 8, start = 2056, size = 2080 * width;
    float* src;
    int *ids, *steps, *owner;
    long long* pos;
    uint16_t* out[4];
    check_cuda(cudaMalloc(&src, (size + width) * sizeof(float)), "window input");
    check_cuda(cudaMalloc(&owner, 1024 * sizeof(int)), "owners");
    check_cuda(cudaMallocManaged(&ids, n * 2052 * sizeof(int)), "ids");
    check_cuda(cudaMallocManaged(&steps, n * 4 * sizeof(int)), "steps");
    check_cuda(cudaMallocManaged(&pos, sizeof(long long)), "position");
    for (auto& p : out) check_cuda(cudaMallocManaged(&p, size * sizeof(uint16_t)), "window output");
    std::vector<float> data(size + width);
    std::mt19937 rng(37);
    for (auto& x : data) x = std::uniform_real_distribution<float>(-2, 2)(rng);
    check_cuda(cudaMemcpy(src, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    for (auto p : {&ref, &batch}) p->append_prefill_chunk_f32(0, src, src + width, 0, start, nullptr);
    check_cuda(cudaDeviceSynchronize(), "window prompt");
    for (int base : {start, start + n, start + 2 * n}) {
        *pos = base;
        for (int j = 0; j < n; ++j) {
            const int end = base + j + 1, count = 2048 + end % 4;
            steps[4 * j + 3] = count;
            // Rotate the omitted historical groups. Every row still includes the tail.
            for (int i = 0; i < count; ++i)
                ids[2052 * j + i] = i < 4 * j ? i : i + end - count;
        }
        float* k = src + base * width;
        batch.qsa_window(0, pos, ids, steps, owner, 1024, n, k, k + width, out[0], out[1], nullptr);
        for (int j = 0; j < n; ++j) {
            if (j == n - 1)
                batch.qsa_finish_window(0, pos, n, ids + j * 2052, out[0], out[1], nullptr);
            ref.qsa_row(0, k + j * width, k + (j + 1) * width, j, pos, ids + j * 2052, out[2], out[3], nullptr);
            check_cuda(cudaDeviceSynchronize(), "window compare");
            for (int i = 0; i < steps[4 * j + 3]; ++i) {
                const int offset = ids[j * 2052 + i] * width;
                for (int v = 0; v < 2; ++v)
                    if (std::memcmp(out[v] + offset, out[v + 2] + offset, width * sizeof(uint16_t)))
                        throw std::runtime_error("shared QSA gather differs from serial rows");
            }
        }
    }
    for (auto p : out) cudaFree(p);
    cudaFree(src);
    cudaFree(owner);
    cudaFree(ids);
    cudaFree(steps);
    cudaFree(pos);
    std::puts("QSA union matches serial K/V before, at and after sealing");
}

// Save one token before a seal. Overwrite the saved tail on the live pool,
// restore it, then finish the block and compare against an uninterrupted run.
void test_qsa_q8_resume() {
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.max_seq_len = 4096;
    cfg.fit_int8_scale = true;
    cfg.hot_quant = BasinHotQuant::kQ8_0;
    BasinKvPool ref, live;
    ref.init(cfg);
    live.init(cfg);
    constexpr int width = 512;
    const int limit = cfg.resident_tokens() + 32;
    const size_t elements = size_t(limit + 1) * width;
    std::vector<float> data(elements);
    std::mt19937 rng(653);
    for (float& x : data) x = std::uniform_real_distribution<float>(-3.f, 3.f)(rng);
    float* src = nullptr;
    check_cuda(cudaMalloc(&src, elements * sizeof(float)), "QSA source");
    check_cuda(cudaMemcpy(src, data.data(), elements * sizeof(float), cudaMemcpyHostToDevice), "upload QSA source");
    expect_true(live.qsa_state_bytes() == size_t(cfg.resident_tokens()) * width * 2 * 17 / 16, "QSA Q8 state size");
    auto save = [&](BasinKvPool& pool, int pos) {
        std::vector<uint8_t> state(pool.qsa_state_bytes());
        pool.save_qsa_state(0, pos, state.data(), nullptr);
        check_cuda(cudaDeviceSynchronize(), "QSA state ready");
        return state;
    };
    auto archive = [&](BasinKvPool& pool, int pos) {
        std::vector<uint8_t> rows(size_t(pos) * 2 * cfg.n_head_kv * (cfg.head_dim + sizeof(float)));
        pool.qsa_session_rows(0, 0, pos, 0, pos, rows.data(), nullptr);
        return rows;
    };
    for (int pos : {31, limit - 17}) {
        for (auto* pool : {&ref, &live}) {
            pool->reset_all();
            pool->append_prefill_chunk_f32(0, src, src + width, 0, pos, nullptr);
        }
        const auto checkpoint = save(live, pos);
        const auto prefix = archive(live, pos);
        live.append_qsa_token(0, src, src, pos, nullptr);
        live.reset_all();
        check_cuda(cudaDeviceSynchronize(), "QSA abandoned seal");
        live.qsa_session_rows(0, 0, pos, 0, pos, nullptr, prefix.data());
        live.load_qsa_state(0, checkpoint.data(), nullptr);
        live.resume_qsa(pos, nullptr);
        expect_true(save(live, pos) == checkpoint, "QSA Q8 codes and scales round trip");
        for (int i = pos; i < pos + 3; ++i) {
            const float* k = src + i * width;
            ref.append_qsa_token(0, k, k + width, i, nullptr);
            if (i == pos && i < cfg.resident_tokens()) {
                // In the dense window attention reads Q8 directly, without staging.
                live.qsa_row(0, k, k + width, i, nullptr, nullptr, nullptr, nullptr, nullptr);
                live.resume_qsa(i + 1, nullptr);
            } else {
                live.append_qsa_token(0, k, k + width, i, nullptr);
            }
            expect_true(save(ref, i + 1) == save(live, i + 1), "QSA Q8 active tail after seal");
            expect_true(archive(ref, i + 1) == archive(live, i + 1), "QSA Q8 fitted archive after seal");
        }
    }
    check_cuda(cudaFree(src), "free QSA source");
    if (!g_failures) std::puts("QSA Q8_0: saved codes, scales and INT8 archive matched after resuming at 31 and 2063");
}

// Compare compact output at nonzero offsets against the authoritative
// archive. The reference uses an identity selection and absolute offsets.
void test_q8_prefix_read() {
    const char* mode = std::getenv("STRATA_BASINKV_Q8_PREFIX_READ");
    if (!mode || std::strcmp(mode, "1")) throw std::runtime_error("enable Q8 prefix reads for this test");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.max_seq_len = 4096;
    cfg.hot_quant = BasinHotQuant::kQ8_0;
    cfg.fit_int8_scale = true;
    BasinKvPool pool;
    pool.init(cfg);
    pool.enable_prefill_prefix(1024);
    constexpr int width = 512, limit = 2067;
    const size_t size = size_t(limit + 1) * width;
    float* src = nullptr;
    int32_t* ids = nullptr;
    uint16_t* out[4]{};
    check_cuda(cudaMalloc(&src, size * sizeof(float)), "prefix source");
    check_cuda(cudaMalloc(&ids, limit * sizeof(int32_t)), "prefix list");
    for (auto& p : out) check_cuda(cudaMalloc(&p, size * sizeof(uint16_t)), "prefix output");
    std::vector<int32_t> list(limit);
    for (int i = 0; i < limit; ++i) list[i] = i;
    check_cuda(cudaMemcpy(ids, list.data(), limit * sizeof(int32_t), cudaMemcpyHostToDevice), "identity");
    std::vector<float> data(size);
    std::vector<uint16_t> ref(size), got(size);
    std::mt19937 rng(653);
    auto compare = [&](int start, int count) {
        const size_t elems = size_t(count) * width;
        for (int j : {0, 1}) check_cuda(cudaMemset(out[j], 0xff, (elems + width) * 2), "canary");
        pool.materialize_range_f16(0, start, count, out[0], out[1], nullptr);
        for (int j : {0, 1}) {
            check_cuda(cudaMemcpy(got.data(), out[j], (elems + width) * 2, cudaMemcpyDeviceToHost), "actual");
            check_cuda(cudaMemcpy(ref.data(), out[j + 2] + size_t(start) * width, elems * 2,
                                  cudaMemcpyDeviceToHost), "reference");
            expect_true(std::equal(got.begin(), got.begin() + elems, ref.begin()), "dense Q8 prefix mismatch");
            expect_true(std::all_of(got.begin() + elems, got.begin() + elems + width,
                                    [](uint16_t x) { return x == 0xffff; }), "dense Q8 prefix overrun");
        }
    };
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) pool.reset_all();
        for (auto& x : data) x = std::uniform_real_distribution<float>(-3.f, 3.f)(rng);
        check_cuda(cudaMemcpy(src, data.data(), size * sizeof(float), cudaMemcpyHostToDevice), "upload");
        int pos = 0;
        for (int n : {35, limit}) {
            pool.append_prefill_chunk_f32(0, src + pos * width, src + (pos + 1) * width, pos, n - pos, nullptr);
            pool.stage_selected_f16(0, ids, n, out[2], out[3], nullptr);
            compare(0, n);
            compare(7, 16);
            if (n == limit) {
                compare(999, 44);
                compare(1024, n - 1024);
            }
            pos = n;
        }
    }
    for (auto p : out) check_cuda(cudaFree(p), "free output");
    check_cuda(cudaFree(ids), "free IDs");
    check_cuda(cudaFree(src), "free source");
    if (!g_failures) std::puts("Dense Q8 mirror matches archive, tail and reset, 12 ranges");
}

// Both the compact selection and the Horizon mask write to logical offsets.
// Check an archived block and an open Q8_0 tail on either side of the hot window.
void test_q8_selected() {
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.max_seq_len = 4096;
    cfg.hot_quant = BasinHotQuant::kQ8_0;
    BasinKvPool pool;
    pool.init(cfg);
    expect_true(pool.is_using_uva(), "Q8 selection needs UVA");
    constexpr int width = 512;
    const int limit = cfg.resident_tokens() + 19;
    const size_t elems = size_t(limit) * width, bytes = elems * sizeof(uint16_t);
    std::vector<float> host(elems + width);
    std::mt19937 rng(653);
    for (float& x : host) x = std::uniform_real_distribution<float>(-2.f, 2.f)(rng);
    float* src = nullptr;
    int32_t* ids = nullptr;
    uint16_t* out[4]{};
    check_cuda(cudaMalloc(&src, host.size() * sizeof(float)), "source");
    check_cuda(cudaMalloc(&ids, limit * sizeof(int32_t)), "map");
    for (auto& p : out) check_cuda(cudaMalloc(&p, bytes), "output");
    check_cuda(cudaMemcpy(src, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    int pos = 0;
    for (int n : {35, limit}) {
        pool.append_prefill_chunk_f32(0, src + pos * width, src + (pos + 1) * width, pos, n - pos, nullptr);
        pos = n;
        pool.materialize_range_f16(0, 0, n, out[0], out[1], nullptr);
        std::vector<int32_t> list{n - 1, 0, 17, n - 3, 15, -1, n};
        std::vector<int32_t> map(n, -1);
        for (auto r : list) if (r >= 0 && r < n) map[r] = r;
        for (bool mask : {false, true}) {
            const auto& input = mask ? map : list;
            check_cuda(cudaMemcpy(ids, input.data(), input.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
            for (int j : {2, 3}) check_cuda(cudaMemset(out[j], 0xff, bytes), "canary");
            if (mask) pool.stage_prefill_map_f16(0, ids, n, out[2], out[3], nullptr);
            else pool.stage_selected_f16(0, ids, int(list.size()), out[2], out[3], nullptr);
            std::vector<uint16_t> ref(elems), got(elems);
            for (int j : {0, 1}) {
                check_cuda(cudaMemcpy(ref.data(), out[j], size_t(n) * width * 2, cudaMemcpyDeviceToHost), "ref");
                check_cuda(cudaMemcpy(got.data(), out[j + 2], bytes, cudaMemcpyDeviceToHost), "selected");
                for (size_t i = 0; i < elems; ++i) {
                    const size_t r = i / width;
                    const uint16_t expected = r < map.size() && map[r] >= 0 ? ref[i] : 0xffff;
                    if (got[i] != expected) throw std::runtime_error("Q8 selected row mismatch at " + std::to_string(r));
                }
            }
        }
    }
    for (auto p : out) check_cuda(cudaFree(p), "free output");
    check_cuda(cudaFree(ids), "free map");
    check_cuda(cudaFree(src), "free input");
    if (!g_failures) std::puts("Q8 selected rows: compact IDs and masks matched dense K/V, unselected rows untouched");
}

// Replay the same graph with a changing position. Reject the row that seals
// a block, then the first row of the next block. Neither may leak into K/V.
void test_qsa_retry(bool mirror = false, bool q8 = false, bool pair = false) {
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.max_seq_len = 4096;
    cfg.fit_int8_scale = true;
    if (q8) cfg.hot_quant = BasinHotQuant::kQ8_0;
    BasinKvPool ref, live;
    ref.init(cfg);
    live.init(cfg);
    if (!live.is_using_uva()) throw std::runtime_error("QSA retry test requires UVA");
    if (mirror) live.enable_prefill_prefix(1024);
    constexpr int first = 2062, end = 2082, width = 512;
    const size_t size = size_t(end + (pair ? 2 : 1)) * width;
    std::vector<float> data(size);
    std::mt19937 rng(37);
    for (auto& x : data) x = std::uniform_real_distribution<float>(-2, 2)(rng);
    float* src = nullptr;
    int* ids = nullptr;
    long long* pos = nullptr;
    uint16_t* out[4]{};
    check_cuda(cudaMalloc(&src, size * sizeof(float)), "source");
    check_cuda(cudaMalloc(&ids, (pair ? 4104 : 2052) * sizeof(int)), "ids");
    check_cuda(cudaMalloc(&pos, sizeof(long long)), "position");
    for (auto& p : out) check_cuda(cudaMalloc(&p, size * 2), "output");
    check_cuda(cudaMemcpy(src, data.data(), size * sizeof(float), cudaMemcpyHostToDevice), "upload");
    uint16_t* second[2]{};
    if (pair) for (auto& v : second) check_cuda(cudaMalloc(&v, size * 2), "second row");
    cudaStream_t stream;
    check_cuda(cudaStreamCreate(&stream), "stream");
    for (auto p : {&ref, &live})
        p->append_prefill_chunk_f32(0, src, src + width, 0, first, stream);
    check_cuda(cudaStreamSynchronize(stream), "prompt");
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    live.qsa_row(0, src, src + width, 0, pos, ids, out[0], out[1], stream);
    if (pair) live.qsa_row(0, src + width, src + 2 * width, 1, pos, ids + 2052, second[0], second[1], stream);
    check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    std::vector<uint16_t> got(size), expected(size);
    // Capture before publishing the prefix. Replay must see the new bound,
    // with selected rows on both sides of the shorter device pitch.
    if (mirror) {
        std::vector<int> map(1024);
        for (int i = 0; i < 1024; ++i) map[i] = i;
        check_cuda(cudaMemcpy(ids, map.data(), map.size() * sizeof(int), cudaMemcpyHostToDevice), "prefix map");
        live.stage_prefill_map_f16(0, ids, 1024, out[0], out[1], stream);
        check_cuda(cudaStreamSynchronize(stream), "publish prefix");
    }
    bool ok = true;
    // A rejected second row is overwritten as the next first row. Include
    // rejection at the seal (2063), just after it (2064), and acceptance at 2079.
    for (long long p = first; p < end; ) {
        const bool accept = pair && p >= 2064 && p + 1 < end;
        std::vector<int> rows(pair ? 4104 : 2052, -1);
        for (int j = 0; j < (pair ? 2 : 1); ++j) {
            const int count = 2048 + (p + j + 1) % 4;
            for (int i = 0; i < count; ++i) rows[j * 2052 + i] = int(p + j + 1) - count + i;
        }
        check_cuda(cudaMemcpy(ids, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice), "rows");
        check_cuda(cudaMemcpy(pos, &p, sizeof(p), cudaMemcpyHostToDevice), "position");
        if (!pair && (p % 16 == 15 || p % 16 == 0)) {
            check_cuda(cudaMemsetAsync(src, 0, 2 * width * sizeof(float), stream), "wrong proposal");
            check_cuda(cudaGraphLaunch(exec, stream), "propose");
        }
        check_cuda(cudaMemcpyAsync(src, data.data() + p * width, (pair ? 3 : 2) * width * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "accepted rows");
        if (pair && !accept)
            check_cuda(cudaMemsetAsync(src + 2 * width, 0, width * sizeof(float), stream), "wrong second V");
        check_cuda(cudaGraphLaunch(exec, stream), "accept");
        for (int j = 0; j < (accept ? 2 : 1); ++j) {
            const int count = 2048 + (p + j + 1) % 4;
            if (q8) ref.append_qsa_token(0, src + j * width, src + (j + 1) * width, int(p + j), stream);
            else ref.append_decode_token_f32(0, src, src + width, int(p), stream);
            ref.stage_selected_f16(0, ids + j * 2052, count, out[2], out[3], stream);
            check_cuda(cudaStreamSynchronize(stream), "compare");
            for (int i = 0; i < 2; ++i) {
                const size_t at = size_t(rows[j * 2052]) * width, bytes = size_t(count) * width * 2;
                check_cuda(cudaMemcpy(got.data(), (j ? second[i] : out[i]) + at, bytes, cudaMemcpyDeviceToHost), "actual");
                check_cuda(cudaMemcpy(expected.data(), out[i+2] + at, bytes, cudaMemcpyDeviceToHost), "expected");
                ok &= std::memcmp(got.data(), expected.data(), bytes) == 0;
            }
        }
        p += accept ? 2 : 1;
    }
    if (mirror) {
        // Reuse the captured graph after replacing the prompt without
        // repopulating the mirror. No row from the old prompt may survive.
        for (auto pool : {&ref, &live}) {
            pool->reset_all(stream);
            pool->append_prefill_chunk_f32(0, src + width, src, 0, first, stream);
        }
        const long long p = first;
        std::vector<int> rows(2048 + (first + 1) % 4);
        for (int i = 0; i < int(rows.size()); ++i) rows[i] = i;
        check_cuda(cudaMemcpyAsync(ids, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice, stream), "reset rows");
        check_cuda(cudaMemcpyAsync(pos, &p, sizeof(p), cudaMemcpyHostToDevice, stream), "reset position");
        check_cuda(cudaGraphLaunch(exec, stream), "replay after reset");
        if (q8) ref.append_qsa_token(0, src, src + width, first, stream);
        else ref.append_decode_token_f32(0, src, src + width, first, stream);
        ref.stage_selected_f16(0, ids, int(rows.size()), out[2], out[3], stream);
        check_cuda(cudaStreamSynchronize(stream), "reset compare");
        const size_t bytes = rows.size() * width * sizeof(uint16_t);
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaMemcpy(got.data(), out[i], bytes, cudaMemcpyDeviceToHost), "reset actual");
            check_cuda(cudaMemcpy(expected.data(), out[i+2], bytes, cudaMemcpyDeviceToHost), "reset expected");
            expect_true(std::memcmp(got.data(), expected.data(), bytes) == 0, "reset invalidates mirrored rows");
        }
    }
    expect_true(ok, "QSA replay and rejected rows match eager K and V bit for bit");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    for (auto p : out) cudaFree(p);
    if (pair) for (auto v : second) cudaFree(v);
    cudaFree(src);
    cudaFree(ids);
    cudaFree(pos);
}

void test_deferred_prompt() {
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.max_seq_len = 4096;
    cfg.fit_int8_scale = true;
    BasinKvPool pool, control;
    pool.init(cfg);
    control.init(cfg);
    pool.defer_prompt();
    const int width = cfg.n_head_kv * cfg.head_dim, rows = 3075, batch = 128;
    const size_t count = size_t(rows) * width, bytes = count * sizeof(uint16_t);
    std::vector<uint16_t> a(count), b(count), got(count + width), other(got.size());
    for (size_t i = 0; i < count; ++i) {
        a[i] = uint16_t(0x3400 + i % 3071);
        b[i] = uint16_t(0xb800 + i % 2039);
    }
    uint16_t *k = nullptr, *v = nullptr;
    float *fk = nullptr, *fv = nullptr;
    check_cuda(cudaMalloc(&k, bytes), "prompt K");
    check_cuda(cudaMalloc(&v, bytes), "prompt V");
    check_cuda(cudaMalloc(&fk, batch * width * sizeof(float)), "prompt scratch K");
    check_cuda(cudaMalloc(&fv, batch * width * sizeof(float)), "prompt scratch V");
    for (int first = 0; first < rows;) {
        const int n = first == rows - 1 ? 1 : std::min(257, rows - 1 - first);
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            const auto& keys = layer ? b : a;
            const auto& vals = layer ? a : b;
            check_cuda(cudaMemcpy(k + first * width, keys.data() + first * width, n * width * 2,
                                  cudaMemcpyHostToDevice), "upload K");
            check_cuda(cudaMemcpy(v + first * width, vals.data() + first * width, n * width * 2,
                                  cudaMemcpyHostToDevice), "upload V");
            pool.stage_prompt(layer, first, n, k, v, nullptr);
            if (first == rows - 1) {
                check_cuda(cudaMemcpy(got.data(), k, bytes, cudaMemcpyDeviceToHost), "read K");
                check_cuda(cudaMemcpy(other.data(), v, bytes, cudaMemcpyDeviceToHost), "read V");
                expect_true(std::equal(keys.begin(), keys.end(), got.begin()) &&
                            std::equal(vals.begin(), vals.end(), other.begin()), "exact prompt through last row");
            }
        }
        first += n;
    }
    pool.finish_prompt(k, v, fk, fv, batch, nullptr);
    expect_true(pool.deferred() && !pool.collecting(), "compressed decode state");
    check_cuda(cudaMemset(fk, 0, width * sizeof(float)), "decode K");
    check_cuda(cudaMemset(fv, 0, width * sizeof(float)), "decode V");
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        control.import_rows_f16(layer, (layer ? b : a).data(), (layer ? a : b).data(), 0, rows);
        for (auto* p : {&pool, &control}) p->append_decode_token_f32(layer, fk, fv, rows);
        std::vector<uint16_t> ref_k(got.size()), ref_v(got.size());
        control.export_rows_f16(layer, 0, rows + 1, ref_k.data(), ref_v.data());
        pool.export_rows_f16(layer, 0, rows + 1, got.data(), other.data());
        expect_true(got == ref_k && other == ref_v, "deferred archive and decode match ordinary import");
    }
    cudaFree(k);
    cudaFree(v);
    cudaFree(fk);
    cudaFree(fv);
}

void test_truncate_materialize_export_import(bool selected_only = false, bool prefix_only = false) {
    std::printf("Test 7: Materialize, truncate, reset, and export/import FP16 rows...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t total_n = 407;   // 25 full blocks + 7 open-tail rows

    std::mt19937 rng(55511);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = ud(rng);
        h_v[i] = ud(rng);
    }

    float *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t7 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t7 dv");
    check_cuda(cudaMalloc(&d_mk, h_k.size() * sizeof(uint16_t)), "t7 dmk");
    check_cuda(cudaMalloc(&d_mv, h_v.size() * sizeof(uint16_t)), "t7 dmv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d v");

    for (int32_t l = 0; l < cfg.n_layers; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, total_n);
    if (prefix_only) {
        const auto before = pool.footprint().gpu_total_bytes;
        const size_t bytes = pool.enable_prefill_prefix(320);
        expect_true(bytes == size_t(320) * 2 * Hk * 2 * (D + sizeof(float)) + 2 * sizeof(int) &&
                    pool.footprint().gpu_total_bytes == before + bytes, "prefix allocation");
        int* map = nullptr;
        check_cuda(cudaMalloc(&map, total_n * sizeof(int)), "map");
        auto compare = [&](int layer, int n, int phase) {
            std::vector<int> rows(n);
            for (int i = 0; i < n; ++i) rows[i] = (i + phase) % 3 ? i : -1;
            check_cuda(cudaMemcpy(map, rows.data(), n * sizeof(int), cudaMemcpyHostToDevice), "copy map");
            const size_t len = size_t(n) * kv_stride;
            const size_t size = len * sizeof(uint16_t);
            std::vector<uint16_t> k(len), v(len), got_k(len), got_v(len);
            pool.materialize_range_f16(layer, 0, n, d_mk, d_mv);
            check_cuda(cudaMemcpy(k.data(), d_mk, size, cudaMemcpyDeviceToHost), "reference K");
            check_cuda(cudaMemcpy(v.data(), d_mv, size, cudaMemcpyDeviceToHost), "reference V");
            check_cuda(cudaMemset(d_mk, 0xff, size), "poison K");
            check_cuda(cudaMemset(d_mv, 0xff, size), "poison V");
            pool.stage_prefill_map_f16(layer, map, n, d_mk, d_mv, nullptr);
            check_cuda(cudaMemcpy(got_k.data(), d_mk, size, cudaMemcpyDeviceToHost), "prefix K");
            check_cuda(cudaMemcpy(got_v.data(), d_mv, size, cudaMemcpyDeviceToHost), "prefix V");
            for (size_t i = 0; i < len; ++i)
                if (rows[i / kv_stride] < 0) k[i] = v[i] = 0xffff;
            for (size_t i = 0; i < len; ++i) {
                if (k[i] == got_k[i] && v[i] == got_v[i]) continue;
                std::fprintf(stderr, "layer=%d n=%d phase=%d row=%zu expected=%04x/%04x got=%04x/%04x\n",
                             layer, n, phase, i / kv_stride, k[i], v[i], got_k[i], got_v[i]);
                break;
            }
            expect_true(k == got_k && v == got_v, "prefix, suffix, open tail and holes match bytewise");
        };
        compare(0, total_n, 0);
        compare(0, total_n, 1);
        pool.truncate_layer(0, 157);
        compare(0, 157, 2);
        pool.append_prefill_chunk_f32(0, d_v, d_k, 157, total_n - 157);
        compare(0, total_n, 2);
        compare(1, total_n, 1);
        pool.reset_layer(0);
        pool.append_prefill_chunk_f32(0, d_v, d_k, 0, 256);
        compare(0, 256, 2);
        pool.mark_device_state_dirty();
        compare(0, 256, 0);
        pool.append_prefill_chunk_f32(0, d_k, d_v, 256, total_n - 256);
        compare(0, total_n, 1);
        cudaFree(map);
        cudaFree(d_k); cudaFree(d_v); cudaFree(d_mk); cudaFree(d_mv);
        return;
    }
    pool.materialize_range_f16(0, 0, total_n, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat sync");

    std::vector<uint16_t> mk(h_k.size()), mv(h_v.size());
    check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk");
    check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mv");
    if (pool.is_using_uva()) {
        const int rows[] = {0, 17, 399, 400, 406};
        int* ids = nullptr;
        const size_t bytes = mk.size() * sizeof(uint16_t);
        check_cuda(cudaMalloc(&ids, sizeof(rows)), "selected ids");
        check_cuda(cudaMemcpy(ids, rows, sizeof(rows), cudaMemcpyHostToDevice), "copy ids");
        check_cuda(cudaMemset(d_mk, 0xff, bytes), "poison K");
        check_cuda(cudaMemset(d_mv, 0xff, bytes), "poison V");
        pool.stage_selected_f16(0, ids, 5, d_mk, d_mv, nullptr);
        std::vector<uint16_t> k(mk.size()), v(mv.size());
        check_cuda(cudaMemcpy(k.data(), d_mk, bytes, cudaMemcpyDeviceToHost), "selected K");
        check_cuda(cudaMemcpy(v.data(), d_mv, bytes, cudaMemcpyDeviceToHost), "selected V");
        bool ok = true;
        for (size_t i = 0; i < k.size(); ++i) {
            const bool hit = std::find(rows, rows + 5, int(i / kv_stride)) != rows + 5;
            ok = ok && k[i] == (hit ? mk[i] : 0xffff) && v[i] == (hit ? mv[i] : 0xffff);
        }
        expect_true(ok, "selected archived and open rows match full reconstruction, holes untouched");
        cudaFree(ids);
    } else if (selected_only) {
        throw std::runtime_error("selected staging test needs UVA");
    }
    if (selected_only) {
        cudaFree(d_k); cudaFree(d_v); cudaFree(d_mk); cudaFree(d_mv);
        return;
    }
    float max_err = 0.0f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mv[i])) - h_v[i]));
    }
    expect_true(max_err < 0.03f, "materialize_range_f16 reconstructs flushed + open-tail rows accurately");

    // Truncate back across multiple flushed blocks to 305 (19 full + 1 open), then decode 25 more tokens
    pool.truncate_all(305);
    expect_true(pool.seq_len(0) == 305 && pool.seq_len(1) == 305, "truncate_all sets seq_len=305");
    verify_page_table_invariants(pool, 0, "t7_after_truncate");
    for (int32_t t = 305; t < 330; ++t) {
        for (int32_t l = 0; l < cfg.n_layers; ++l)
            pool.append_decode_token_f32(l, d_k + static_cast<size_t>(t) * kv_stride,
                                         d_v + static_cast<size_t>(t) * kv_stride, t);
    }
    verify_page_table_invariants(pool, 0, "t7_after_reappend");

    // Export 330 rows -> reset -> import 330 rows -> verify materialized parity!
    std::vector<uint16_t> exp_k(static_cast<size_t>(330) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(330) * kv_stride);
    pool.export_rows_f16(0, 0, 330, exp_k.data(), exp_v.data());
    pool.reset_all();
    expect_true(pool.seq_len(0) == 0, "reset_all clears seq_len");
    pool.import_rows_f16(0, exp_k.data(), exp_v.data(), 0, 330);
    expect_true(pool.seq_len(0) == 330, "import_rows_f16 restores seq_len");
    verify_page_table_invariants(pool, 0, "t7_after_import");

    pool.materialize_range_f16(0, 0, 330, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat2 sync");
    check_cuda(cudaMemcpy(mk.data(), d_mk, static_cast<size_t>(330) * kv_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk2");
    float imp_err = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(330) * kv_stride; ++i) {
        imp_err = std::max(imp_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
    }
    expect_true(imp_err < 0.05f, "export -> reset -> import preserves K values accurately");

    cudaFree(d_mv);
    cudaFree(d_mk);
    cudaFree(d_v);
    cudaFree(d_k);
}

// Keep a scored layer beside a QSA-style layer. Summary elision must not change its KV,
// including block sealing on prefill, a rollback into the tail, and one-token decode.
void test_summary_elision(BasinIndexMode mode) {
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 4;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 4;
    cfg.local_blocks = 2;
    cfg.max_seq_len = 512;
    cfg.index_mode = mode;
    cfg.summary_first_layer = 1;
    BasinKvPool pool;
    pool.init(cfg);

    constexpr int prefill = 203, rollback = 175, end = 196;
    const int stride = cfg.n_head_kv * cfg.head_dim;
    std::vector<float> rows(prefill * stride);
    for (size_t i = 0; i < rows.size(); ++i)
        rows[i] = (float(int(i % 134) - 67)) / 64.0f;
    float* src = nullptr;
    check_cuda(cudaMalloc(&src, rows.size() * sizeof(float)), "summary test alloc");
    check_cuda(cudaMemcpy(src, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice), "summary test upload");
    for (int l = 0; l < 2; ++l) pool.append_prefill_chunk_f32(l, src, src, 0, prefill);
    pool.truncate_all(rollback);
    for (int p = rollback; p < end; ++p)
        for (int l = 0; l < 2; ++l)
            pool.append_decode_token_f32(l, src + p * stride, src + p * stride, p);
    pool.submit_lookahead_f32(0, src);
    std::vector<uint16_t> k0(end * stride), k1(k0.size()), v0(k0.size()), v1(k0.size());
    pool.export_rows_f16(0, 0, end, k0.data(), v0.data());
    pool.export_rows_f16(1, 0, end, k1.data(), v1.data());
    expect_true(k0 == k1 && v0 == v1, "summary-free KV equals KV with summary after truncate and resume");

    const auto read_summary = [&](int layer) {
        std::vector<float> scales, max_scales;
        if (mode == BasinIndexMode::kSphereInt4) {
            std::vector<uint8_t> packed;
            std::vector<uint16_t> radii;
            pool.read_sphere_index(layer, packed, scales, radii);
        } else {
            std::vector<int8_t> min, max;
            pool.read_quest_index(layer, min, max, scales, max_scales);
        }
        return scales;
    };
    bool rejected = false;
    try { (void) read_summary(0); }
    catch (const std::logic_error&) { rejected = true; }
    expect_true(rejected, "diagnostics reject reads from summary-free layer");
    const auto kept = read_summary(1);
    expect_true(!kept.empty() && std::isfinite(kept[0]) && kept[0] > 0.f, "final layer still seals its summary");
    check_cuda(cudaFree(src), "summary test free");
}

void test_async_rebuild_io(BasinHostQuant quant) {
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 4;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 1;
    cfg.sparse_blocks = 3;
    cfg.local_blocks = 3;
    cfg.max_seq_len = 8192; // inverse map exceeds the rebuild CTA width
    cfg.host_quant = quant;
    const int width = cfg.n_head_kv * cfg.head_dim;
    const int resident = cfg.resident_tokens();
    const int total = resident + 4 * cfg.block_size + 3;
    BasinKvPool uva, staged;
    uva.init(cfg);
    if (!uva.is_using_uva()) {
        std::printf("Async rebuild parity skipped: mapped host memory unavailable\n");
        return;
    }
    cfg.disable_uva = true;
    staged.init(cfg);

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "rebuild stream");
    float *dk = nullptr, *dv = nullptr;
    std::vector<float> k(size_t(total + 2 * cfg.block_size) * width), v(k.size());
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float(int((i * 13 + i / width) % 69) - 34) / 32;
        v[i] = float(int((i * 17 + 3 * (i / width)) % 59) - 29) / 16;
    }
    check_cuda(cudaMalloc(&dk, k.size() * sizeof(float)), "rebuild dk");
    check_cuda(cudaMalloc(&dv, v.size() * sizeof(float)), "rebuild dv");
    check_cuda(cudaMemcpyAsync(dk, k.data(), k.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "rebuild k");
    check_cuda(cudaMemcpyAsync(dv, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "rebuild v");

    auto compare = [&](int layer, int len) {
        std::vector<int32_t> g, c, ref_g, ref_c;
        uva.read_page_tables(layer, g, c, stream);
        staged.read_page_tables(layer, ref_g, ref_c, stream);
        expect_true(g == ref_g && c == ref_c, "UVA rebuild matches staged canonical mappings");
        std::vector<uint16_t> uk(size_t(len) * width), uv(uk.size()), sk(uk.size()), sv(uk.size());
        uva.export_rows_f16(layer, 0, len, uk.data(), uv.data(), stream);
        staged.export_rows_f16(layer, 0, len, sk.data(), sv.data(), stream);
        expect_true(uk == sk && uv == sv, "UVA rebuild preserves archive and open-tail K/V");
        const int hot_elems = std::min(len, resident) * width;
        std::vector<uint16_t> hot_u(hot_elems), hot_s(hot_elems);
        for (auto side : {false, true}) {
            check_cuda(cudaMemcpyAsync(hot_u.data(), side ? uva.hot_v(layer) : uva.hot_k(layer),
                                       hot_u.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "rebuild hot UVA");
            check_cuda(cudaMemcpyAsync(hot_s.data(), side ? staged.hot_v(layer) : staged.hot_k(layer),
                                       hot_s.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "rebuild hot staged");
            check_cuda(cudaStreamSynchronize(stream), "rebuild hot sync");
            expect_true(hot_u == hot_s, "UVA reseed matches staged resident K/V");
        }
        return std::make_pair(std::move(uk), std::move(uv));
    };
    const int short_len = resident - 3;
    for (auto* pool : {&uva, &staged}) {
        pool->append_prefill_chunk_f32(0, dk, dv, 0, resident, stream);
        pool->truncate_layer(0, short_len, stream);
    }
    compare(0, short_len);
    for (auto* pool : {&uva, &staged}) {
        pool->append_prefill_chunk_f32(0, dk + size_t(short_len) * width, dv + size_t(short_len) * width,
                                      short_len, total - short_len, stream);
    }
    compare(0, total);
    // Repeated append preserves only archive-backed prefix blocks; the open
    // block and all ring slots still follow the full-reseed reference.
    const int extended = total + cfg.block_size;
    for (auto* pool : {&uva, &staged})
        pool->append_prefill_chunk_f32(0, dk + size_t(total) * width, dv + size_t(total) * width,
                                      total, cfg.block_size, stream);
    compare(0, extended);
    for (auto* pool : {&uva, &staged}) {
        pool->submit_lookahead_f32(0, dk, stream);
        pool->append_prefill_chunk_f32(0, dk + size_t(extended) * width, dv + size_t(extended) * width,
                                      extended, 1, stream);
    }
    compare(0, extended + 1);
    for (auto* pool : {&uva, &staged}) {
        pool->append_decode_token_f32(0, dk + size_t(extended + 1) * width, dv + size_t(extended + 1) * width,
                                      extended + 1, stream);
        pool->mark_device_state_dirty();
        pool->append_prefill_chunk_f32(0, dk + size_t(extended + 2) * width, dv + size_t(extended + 2) * width,
                                      extended + 2, 2, stream);
    }
    compare(0, extended + 4);
    for (auto* pool : {&uva, &staged}) {
        pool->truncate_layer(0, extended + 3, stream); // same open block
        pool->truncate_layer(0, total - cfg.block_size - 1, stream); // reopen sealed block
    }
    compare(0, total - cfg.block_size - 1);
    for (auto* pool : {&uva, &staged}) pool->truncate_layer(0, short_len, stream);
    auto rows = compare(0, short_len);
    cudaStream_t other = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), "I/O reuse stream");
    for (auto* pool : {&uva, &staged})
        pool->import_rows_f16(1, rows.first.data(), rows.second.data(), 0, short_len, other);
    check_cuda(cudaStreamDestroy(other), "I/O reuse stream destroy");
    // Export again after growing scratch for import to exercise both layouts.
    compare(1, short_len);
    cudaFree(dv);
    cudaFree(dk);
    check_cuda(cudaStreamDestroy(stream), "rebuild stream destroy");
    std::printf("Async rebuild parity exercised: host quant=%d\n", static_cast<int>(quant));
}

void test_clone_padding(BasinHostQuant quant, bool qsa, bool staged) {
    BasinKvConfig c;
    c.n_layers = 2;
    c.n_head_q = 4;
    c.n_head_kv = 2;
    c.head_dim = qsa ? 256 : 64;
    c.block_size = 16;
    c.sink_blocks = 1;
    c.sparse_blocks = 3;
    c.local_blocks = 3;
    c.max_seq_len = 4096;
    c.summary_first_layer = 1;
    c.host_quant = quant;
    c.index_mode = quant == BasinHostQuant::kWhtInt4 ? BasinIndexMode::kSphereInt4 : BasinIndexMode::kQuestInt8;
    c.fit_int8_scale = qsa;
    c.disable_uva = staged;
    BasinKvPool a, b;
    a.init(c);
    b.init(c);
    if (qsa && !a.is_using_uva()) {
        std::puts("BasinKV clone QSA coverage skipped: no UVA");
        return;
    }
    if (qsa) {
        expect_true(a.enable_prefill_prefix(256) != 0, "source prefix mirror allocated");
        expect_true(b.enable_prefill_prefix(256) != 0, "destination prefix mirror allocated");
    }
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "clone test stream");
    const int width = c.n_head_kv * c.head_dim;
    const int aligned = c.resident_tokens() + 2 * c.block_size;
    const int open = aligned + 3;
    std::vector<float> x(size_t(open) * width), y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = float(int((i * 13 + i / width) % 69) - 34) / 32;
        y[i] = float(int((i * 17 + 3 * (i / width)) % 59) - 29) / 16;
    }
    float *dk = nullptr, *dv = nullptr;
    const size_t bytes = x.size() * sizeof(float);
    check_cuda(cudaMalloc(&dk, bytes), "clone input K");
    check_cuda(cudaMalloc(&dv, bytes), "clone input V");
    check_cuda(cudaMemcpyAsync(dk, x.data(), bytes, cudaMemcpyHostToDevice, stream), "clone input K");
    check_cuda(cudaMemcpyAsync(dv, y.data(), bytes, cudaMemcpyHostToDevice, stream), "clone input V");
    a.append_prefill_chunk_f32(0, dk, dv, 0, open, stream);
    a.append_prefill_chunk_f32(1, dv, dk, 0, aligned, stream);
    b.append_prefill_chunk_f32(0, dv, dk, 0, aligned, stream);
    const auto mirror_head = [&](BasinKvPool& pool) {
        int32_t* map = nullptr;
        uint16_t *keys = nullptr, *values = nullptr;
        const size_t row = size_t(width) * sizeof(uint16_t);
        std::vector<uint16_t> result(size_t(2) * width);
        check_cuda(cudaMalloc(&map, sizeof(int32_t)), "clone prefix map");
        check_cuda(cudaMemsetAsync(map, 0, sizeof(int32_t), stream), "clone prefix map");
        check_cuda(cudaMalloc(&keys, row), "clone prefix keys");
        check_cuda(cudaMalloc(&values, row), "clone prefix values");
        pool.stage_prefill_map_f16(0, map, 1, keys, values, stream);
        check_cuda(cudaMemcpyAsync(result.data(), keys, row, cudaMemcpyDeviceToHost, stream), "clone prefix K");
        check_cuda(cudaMemcpyAsync(result.data() + width, values, row, cudaMemcpyDeviceToHost, stream), "clone prefix V");
        check_cuda(cudaStreamSynchronize(stream), "clone prefix sync");
        cudaFree(map);
        cudaFree(keys);
        cudaFree(values);
        return result;
    };
    const auto expected_mirror = qsa ? mirror_head(a) : std::vector<uint16_t>{};
    if (qsa) expect_true(mirror_head(b) != expected_mirror, "destination has stale mirror data before cloning");
    if (!qsa) a.submit_lookahead_f32(1, dk, stream);
    b.copy_from(a, stream);

    auto read = [&](BasinKvPool& pool, int layer, int first, int count) {
        std::vector<uint16_t> k(size_t(count) * width), v(k.size());
        pool.export_rows_f16(layer, first, count, k.data(), v.data(), stream);
        return std::make_pair(std::move(k), std::move(v));
    };
    const auto exact_open = read(a, 0, 0, open);
    const auto exact_aligned = read(a, 1, 0, aligned);
    expect_true(b.seq_len(0) == open && b.seq_len(1) == aligned, "clone preserves both sequence lengths");
    expect_true(read(b, 0, 0, open) == exact_open, "clone preserves summaryless packed rows and exact open tail");
    expect_true(read(b, 1, 0, aligned) == exact_aligned, "clone preserves aligned archive K/V");
    if (qsa) expect_true(mirror_head(b) == expected_mirror, "clone invalidates and refreshes the destination mirror");
    std::vector<int32_t> g, cg, bg, bcg;
    a.read_page_tables(1, g, cg, stream);
    b.read_page_tables(1, bg, bcg, stream);
    expect_true(g == bg && cg == bcg, "clone waits for lookahead and keeps its page mapping");

    auto different = c;
    --different.sparse_blocks;
    ++different.sink_blocks; // same total resident rows; different slot semantics
    BasinKvPool wrong;
    wrong.init(different);
    bool rejected = false;
    try { b.copy_from(wrong, stream); }
    catch (const std::invalid_argument&) { rejected = true; }
    expect_true(rejected && read(b, 0, 0, open) == exact_open, "incompatible clone leaves destination data intact");

    const int end = open + 2048 + 5;
    b.pad_zeros_to(0, end, stream);
    b.pad_zeros_to(0, end - 16, stream);
    const auto pad = read(b, 0, open, end - open);
    const auto zeros = [](const auto& rows) {
        return std::all_of(rows.begin(), rows.end(), [](uint16_t h) { return (h & 0x7fff) == 0; });
    };
    expect_true(b.seq_len(0) == end && zeros(pad.first) && zeros(pad.second), "zero padding covers archive and open tail");
    expect_true(read(a, 0, 0, open) == exact_open && read(b, 1, 0, aligned) == exact_aligned,
                "padding one layer cannot change the other pool or layer");
    b.reset_layer(0, stream);
    b.copy_from(b, stream);
    expect_true(b.seq_len(0) == 0 && read(a, 0, 0, open) == exact_open,
                "reset of a cloned sequence cannot erase the source");
    check_cuda(cudaFree(dk), "clone free K");
    check_cuda(cudaFree(dv), "clone free V");
    check_cuda(cudaStreamDestroy(stream), "clone stream destroy");
    std::printf("BasinKV clone coverage exercised: quant=%d qsa=%d uva=%d\n", int(quant), int(qsa), int(a.is_using_uva()));
}

void test_clone_padding_cases() {
    test_clone_padding(BasinHostQuant::kInt8, false, false);
    test_clone_padding(BasinHostQuant::kWhtInt4, false, true);
    test_clone_padding(BasinHostQuant::kInt8, true, false);
}

void test_packed_snapshot(BasinHostQuant quant, bool staged) {
    BasinKvConfig c;
    c.n_layers = 2;
    c.n_head_q = 4;
    c.n_head_kv = 2;
    c.head_dim = 256;
    c.sink_blocks = 1;
    c.sparse_blocks = 3;
    c.local_blocks = 3;
    c.max_seq_len = 2048;
    c.summary_first_layer = 1;
    c.host_quant = quant;
    c.index_mode = quant == BasinHostQuant::kWhtInt4 ? BasinIndexMode::kSphereInt4 : BasinIndexMode::kQuestInt8;
    c.disable_uva = staged;

    BasinKvPool a, b;
    a.init(c);
    b.init(c);
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "snapshot stream");
    const int width = c.n_head_kv * c.head_dim;
    const int aligned = 1024, steps = c.block_size + 3;
    const int dense = c.block_size + 3;
    std::vector<float> x(size_t(aligned + steps) * width), y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = float(int((13 * i + i / width) % 103) - 51) / 37;
        y[i] = float(int((19 * i + i / width) % 83) - 41) / 29;
    }
    float *dk = nullptr, *dv = nullptr;
    const size_t bytes = x.size() * sizeof(float);
    check_cuda(cudaMalloc(&dk, bytes), "snapshot K");
    check_cuda(cudaMalloc(&dv, bytes), "snapshot V");
    check_cuda(cudaMemcpyAsync(dk, x.data(), bytes, cudaMemcpyHostToDevice, stream), "snapshot K input");
    check_cuda(cudaMemcpyAsync(dv, y.data(), bytes, cudaMemcpyHostToDevice, stream), "snapshot V input");
    a.append_prefill_chunk_f32(0, dk, dv, 0, dense, stream);
    a.append_prefill_chunk_f32(1, dv, dk, 0, aligned - 1, stream);
    a.append_decode_token_f32(1, dv + size_t(aligned - 1) * width, dk + size_t(aligned - 1) * width,
                              aligned - 1, stream);  // full tail, not yet sealed
    a.submit_lookahead_f32(1, dk, stream);
    b.append_prefill_chunk_f32(0, dv, dk, 0, dense + 5, stream);

    const auto save = [&](BasinKvPool& pool) {
        std::vector<uint8_t> image;
        const auto put = [&](const void* src, size_t n) {
            const auto* p = static_cast<const uint8_t*>(src);
            image.insert(image.end(), p, p + n);
            return true;
        };
        if (!pool.save_packed(put, stream)) throw std::runtime_error("native packed snapshot was refused");
        return image;
    };
    const auto load = [&](BasinKvPool& pool, const std::vector<uint8_t>& image, size_t declared, int pos = -1) {
        size_t at = 0;
        return pool.restore_packed(declared, [&](void* dst, size_t n) {
            if (n > image.size() - at) return false;
            std::memcpy(dst, image.data() + at, n);
            at += n;
            return true;
        }, stream, pos);
    };
    const auto original = save(a);
    const auto before = save(b);
    auto invalid = original;
    invalid.back() ^= 1;
    expect_true(!load(b, invalid, invalid.size()) && save(b) == before,
                "checksum refusal preserves live archive after reading a staged replacement");
    expect_true(!load(b, original, original.size() - 3) && save(b) == before,
                "truncated snapshot leaves live archive untouched");
    expect_true(!load(b, original, original.size(), dense) && save(b) == before,
                "mismatched KV and recurrent positions leave the active pool untouched");
    auto other = c;
    ++other.wht_seed;
    BasinKvPool incompatible;
    incompatible.init(other);
    expect_true(!load(incompatible, original, original.size()) && incompatible.seq_len(0) == 0,
                "snapshot identity binds the WHT seed");
    incompatible.destroy();
    expect_true(load(b, original, original.size()) && save(b) == original,
                "snapshot round trip preserves packed bytes, resident planes and exact lazy tail");
    std::vector<int32_t> g, cg, bg, bcg;
    a.read_page_tables(1, g, cg, stream);
    b.read_page_tables(1, bg, bcg, stream);
    expect_true(g == bg && cg == bcg, "restore reconstructs the exact sparse inverse mappings");
    expect_true(original.size() < size_t(aligned + dense) * width * 2 * sizeof(half),
                "packed archive plus live state is smaller than the full FP16 record on this fixture");

    for (int i = 0; i < steps; ++i) {
        for (auto* pool : {&a, &b}) {
            pool->append_decode_token_f32(1, dv + size_t(aligned + i) * width, dk + size_t(aligned + i) * width,
                                          aligned + i, stream);
            pool->submit_lookahead_f32(1, dk + size_t(i) * width, stream);
        }
    }
    const auto export_last = [&](BasinKvPool& pool) {
        std::vector<uint16_t> tail(size_t(steps) * width * 2);
        pool.export_rows_f16(1, aligned, steps, tail.data(), tail.data() + size_t(steps) * width, stream);
        return tail;
    };
    expect_true(export_last(a) == export_last(b) && save(a) == save(b),
                "restored prefix advances identically through two seals, lookahead and an open tail");
    a.mark_device_state_dirty();
    expect_true(!a.save_packed([](const void*, size_t) { return true; }, stream),
                "uncommitted device state cannot be snapshotted");
    check_cuda(cudaFree(dk), "snapshot free K");
    check_cuda(cudaFree(dv), "snapshot free V");
    check_cuda(cudaStreamDestroy(stream), "snapshot stream destroy");
    std::printf("Packed snapshot coverage exercised: quant=%d uva=%d bytes=%zu fp16_rows=%zu\n",
                int(quant), int(b.is_using_uva()), original.size(), size_t(aligned + dense) * width * 2 * sizeof(half));
}

void test_packed_snapshot_cases() {
    test_packed_snapshot(BasinHostQuant::kInt8, false);
    test_packed_snapshot(BasinHostQuant::kWhtInt4, true);
}

// ---- Test 8: Regression test for #444 (cap_override = 64 > cfg.transfer_cap = 8) ----
// Qwen4 / Qwen3.5 prime sparse blocks after long-context prefill chunks via submit_lookahead_f32(..., 64)
// while BasinKvConfig::transfer_cap defaults to 8. Verify zero OOB writes, valid page tables, and exact gather
// for BOTH UVA and non-UVA paths.
void test_cap_override_exceeds_transfer_cap() {
    std::printf("Test 8: Regression #444 cap_override=64 with transfer_cap=8 (UVA & non-UVA)...\n");
    for (bool disable_uva : {false, true}) {
        BasinKvConfig cfg;
        cfg.n_layers = 2;
        cfg.n_head_q = 16;
        cfg.n_head_kv = 2;
        cfg.head_dim = 256;
        cfg.rope_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 4;
        cfg.sparse_blocks = 112;
        cfg.local_blocks = 12;   // W = 128 (2048 hot tokens, exact Qwen4 defaults)
        cfg.max_seq_len = 8192;  // 512 blocks
        cfg.transfer_cap = 8;    // default cap, strictly smaller than cap_override = 64
        cfg.successor_cofetch = false;
        cfg.index_mode = BasinIndexMode::kQuestInt8;
        cfg.host_quant = BasinHostQuant::kInt8;
        cfg.disable_uva = disable_uva;

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, Hq = cfg.n_head_q, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D;
        const int32_t seq_len = 4096;   // 256 blocks > 128 resident blocks -> > 120 eligible misses!

        std::mt19937 rng(44400 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D, 0.0f);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        // Plant strong positive signal in 64 cold blocks [10..73] (all evicted after linear backfill)
        // so topk_evict_rebind_kernel admits a full 64 misses per KV head!
        for (int32_t h = 0; h < Hq; ++h) h_q[static_cast<size_t>(h) * D + 0] = 8.0f;
        for (int32_t b = 10; b < 74; ++b) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t idx = (static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D;
                    h_k[idx + 0] = 6.0f + 0.01f * static_cast<float>(b);
                    h_v[idx + 0] = static_cast<float>(b);
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t8 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t8 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t8 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t8 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d q");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len);
            pool.submit_lookahead_f32(l, d_q, nullptr, 64);
            pool.wait_layer_ready(l, nullptr);
        }
        check_cuda(cudaDeviceSynchronize(), "t8 lookahead sync");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            verify_page_table_invariants(pool, l, disable_uva ? "t8_non_uva_prime64" : "t8_uva_prime64");
            const uint64_t admitted = pool.read_admitted_count(l);
            expect_true(admitted == static_cast<uint64_t>(Hk * 64),
                        "cap_override=64 admits full 64 blocks per KV head without corruption");

            // Verify gathered V values in hot slab match planted block IDs!
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(l, g2c, c2g);
            const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
            std::vector<uint16_t> h_hot_v(hot_elems);
            check_cuda(cudaMemcpy(h_hot_v.data(), pool.hot_v(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                       "t8 d2h hot_v");
            int bad_vals = 0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = 10; b < 74; ++b) {
                    const int32_t slot = c2g[static_cast<size_t>(h) * cfg.max_blocks() + b];
                    if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) {
                        ++bad_vals;
                        continue;
                    }
                    const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + h) * D;
                    const float got = __half2float(*reinterpret_cast<const half*>(&h_hot_v[hot_idx]));
                    if (std::fabs(got - static_cast<float>(b)) > 1.0f) ++bad_vals;
                }
            }
            expect_true(bad_vals == 0, "all 64 primed cold blocks gathered exact V data into hot slab");
        }

        // Also exercise run_select_from_scores(..., cap_override = 64) directly
        pool.score_layer_f32(0, d_q, d_scores);
        pool.run_select_from_scores(0, d_scores, cfg.sink_blocks, seq_len / cfg.block_size - cfg.local_blocks, 99, 64);
        check_cuda(cudaDeviceSynchronize(), "t8 select sync");
        verify_page_table_invariants(pool, 0, disable_uva ? "t8_non_uva_select64" : "t8_uva_select64");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 21: Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend ----
void test_q8_hot_short_context_parity() {
    std::printf("Test 21: Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend...\n");
    for (int32_t D : {128, 256}) {
        BasinKvConfig f16_cfg;
        f16_cfg.n_layers = 1;
        f16_cfg.n_head_q = 16;
        f16_cfg.n_head_kv = 2;
        f16_cfg.head_dim = D;
        f16_cfg.rope_dim = 64;
        f16_cfg.block_size = 16;
        f16_cfg.sink_blocks = 2;
        f16_cfg.sparse_blocks = 10;
        f16_cfg.local_blocks = 4;
        f16_cfg.max_seq_len = 512;
        f16_cfg.index_mode = BasinIndexMode::kSphereInt4;
        f16_cfg.host_quant = BasinHostQuant::kWhtInt4;
        f16_cfg.hot_quant = BasinHotQuant::kF16;

        BasinKvConfig q8_cfg = f16_cfg;
        q8_cfg.hot_quant = BasinHotQuant::kQ8_0;

        BasinKvPool pool;
        pool.init(q8_cfg);

        expect_true(pool.hot_quant() == BasinHotQuant::kQ8_0, "t21 hot_quant() == kQ8_0");
        expect_true(pool.hot_k(0) == nullptr && pool.hot_v(0) == nullptr, "t21 FP16 hot_k/hot_v null in Q8_0 mode");
        expect_true(pool.hot_k_q8(0) != nullptr && pool.hot_v_q8(0) != nullptr &&
                        pool.hot_k_scale(0) != nullptr && pool.hot_v_scale(0) != nullptr,
                    "t21 Q8_0 hot codes/scales non-null");
        const BasinKvFootprint fp_f16 = basinkv_estimate_footprint(f16_cfg);
        const BasinKvFootprint fp_q8  = pool.footprint();
        expect_true(fp_q8.gpu_hot_kv_bytes * 32ULL == fp_f16.gpu_hot_kv_bytes * 17ULL,
                    "t21 Q8_0 hot slab VRAM is exact 17/32 (-46.875%) of FP16");

        const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv;
        const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
        const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
        const size_t sc_stride = kv_stride / 32u;
        const int32_t n_prefill = 160;
        const int32_t n_decode = 32;
        const int32_t total = n_prefill + n_decode;

        std::mt19937 rng(2600 + D);
        std::normal_distribution<float> nd(0.0f, 0.9f);
        std::vector<float> h_k(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(total) * hq_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr;
        float *d_odb = nullptr, *d_odr = nullptr;
        int8_t *d_rk = nullptr, *d_rv = nullptr;
        uint16_t *d_rks = nullptr, *d_rvs = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t21 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t21 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t21 dq");
        check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * static_cast<size_t>(q8_cfg.max_seq_len) * sizeof(float)), "t21 score");
        check_cuda(cudaMalloc(&d_odb, hq_stride * sizeof(float)), "t21 odb");
        check_cuda(cudaMalloc(&d_odr, hq_stride * sizeof(float)), "t21 odr");
        check_cuda(cudaMalloc(&d_rk, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rk");
        check_cuda(cudaMalloc(&d_rv, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rv");
        check_cuda(cudaMalloc(&d_rks, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rks");
        check_cuda(cudaMalloc(&d_rvs, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rvs");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t21 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t21 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t21 h2d q");

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const Kvq8 bkv_k{pool.hot_k_q8(0), pool.hot_k_scale(0), kv_stride};
        const Kvq8 bkv_v{pool.hot_v_q8(0), pool.hot_v_scale(0), kv_stride};
        const Kvq8 ref_k{d_rk, d_rks, kv_stride};
        const Kvq8 ref_v{d_rv, d_rvs, kv_stride};

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, n_prefill);
        store_q8(d_k, d_rk, d_rks, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        store_q8(d_v, d_rv, d_rvs, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        for (int32_t pos = n_prefill; pos < total; ++pos) {
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            pool.append_decode_token_f32(0, d_k + off, d_v + off, pos);
            store_q8(d_k + off, d_rk, d_rks, static_cast<int>(kv_stride), pos, 1, nullptr);
            store_q8(d_v + off, d_rv, d_rvs, static_cast<int>(kv_stride), pos, 1, nullptr);
        }
        const float* dq_last = d_q + static_cast<size_t>(total - 1) * hq_stride;
        attend(dq_last, nullptr, nullptr, total - 1, 1, d_score, 1, d_odb, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, bkv_k, bkv_v);
        attend(dq_last, nullptr, nullptr, total - 1, 1, d_score, 1, d_odr, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, ref_k, ref_v);
        check_cuda(cudaDeviceSynchronize(), "t21 sync");

        std::vector<int8_t> bk(static_cast<size_t>(total) * kv_stride), rk(static_cast<size_t>(total) * kv_stride);
        std::vector<int8_t> bv(static_cast<size_t>(total) * kv_stride), rv(static_cast<size_t>(total) * kv_stride);
        std::vector<uint16_t> bks(static_cast<size_t>(total) * sc_stride), rks(static_cast<size_t>(total) * sc_stride);
        std::vector<uint16_t> bvs(static_cast<size_t>(total) * sc_stride), rvs(static_cast<size_t>(total) * sc_stride);
        check_cuda(cudaMemcpy(bk.data(), pool.hot_k_q8(0), bk.size(), cudaMemcpyDeviceToHost), "t21 d2h bk");
        check_cuda(cudaMemcpy(rk.data(), d_rk, rk.size(), cudaMemcpyDeviceToHost), "t21 d2h rk");
        check_cuda(cudaMemcpy(bv.data(), pool.hot_v_q8(0), bv.size(), cudaMemcpyDeviceToHost), "t21 d2h bv");
        check_cuda(cudaMemcpy(rv.data(), d_rv, rv.size(), cudaMemcpyDeviceToHost), "t21 d2h rv");
        check_cuda(cudaMemcpy(bks.data(), pool.hot_k_scale(0), bks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h bks");
        check_cuda(cudaMemcpy(rks.data(), d_rks, rks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h rks");
        check_cuda(cudaMemcpy(bvs.data(), pool.hot_v_scale(0), bvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h bvs");
        check_cuda(cudaMemcpy(rvs.data(), d_rvs, rvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h rvs");
        expect_true(bks == rks && bvs == rvs && bk == rk && bv == rv,
                    "t21 Q8_0 hot codes & scales bit-identical to dense store_q8");

        std::vector<float> odb(hq_stride), odr(hq_stride);
        check_cuda(cudaMemcpy(odb.data(), d_odb, odb.size() * sizeof(float), cudaMemcpyDeviceToHost), "t21 d2h odb");
        check_cuda(cudaMemcpy(odr.data(), d_odr, odr.size() * sizeof(float), cudaMemcpyDeviceToHost), "t21 d2h odr");
        float max_dec_diff = 0.0f;
        for (size_t i = 0; i < odb.size(); ++i) max_dec_diff = std::max(max_dec_diff, std::fabs(odb[i] - odr[i]));
        expect_true(max_dec_diff < 1e-5f, "t21 decode attend(Kvq8) matches dense store_q8");

        cudaFree(d_rvs);
        cudaFree(d_rks);
        cudaFree(d_rv);
        cudaFree(d_rk);
        cudaFree(d_odr);
        cudaFree(d_odb);
        cudaFree(d_score);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 22: Q8_0 hot slab long-context, copy_from, pad_zeros_to, truncate, graph replay & native snapshot ----
void test_q8_hot_long_graph_copy_and_snapshot(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool force_staged) {
    std::printf("Test 22: Q8_0 hot slab long-context + copy/pad/truncate + graph + native snapshot (idx=%s, host=%s, staged=%d)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), force_staged ? 1 : 0);
    BasinKvConfig q8_cfg;
    q8_cfg.n_layers = 2;
    q8_cfg.n_head_q = 8;
    q8_cfg.n_head_kv = 2;
    q8_cfg.head_dim = 256;
    q8_cfg.rope_dim = 64;
    q8_cfg.block_size = 16;
    q8_cfg.sink_blocks = 2;
    q8_cfg.sparse_blocks = 10;
    q8_cfg.local_blocks = 4; // 256 resident tokens
    q8_cfg.max_seq_len = 1024;
    q8_cfg.transfer_cap = 4;
    q8_cfg.index_mode = idx_mode;
    q8_cfg.host_quant = hq_mode;
    q8_cfg.hot_quant = BasinHotQuant::kQ8_0;
    q8_cfg.disable_uva = force_staged;

    BasinKvConfig f16_cfg = q8_cfg;
    f16_cfg.hot_quant = BasinHotQuant::kF16;

    BasinKvPool q8_pool, q8_eager, q8_copy, f16_pool;
    q8_pool.init(q8_cfg);
    q8_eager.init(q8_cfg);
    q8_copy.init(q8_cfg);
    f16_pool.init(f16_cfg);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t22 stream");

    const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv, D = q8_cfg.head_dim, B = q8_cfg.block_size;
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
    const int32_t prefill_len = 400;   // 25 full blocks
    const int32_t prefill_open = 407;  // 25 full blocks + 7 open tail rows
    const int32_t dec_steps = 32;
    const int32_t total_len = prefill_open + dec_steps;
    const int32_t needle_blk = 6;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(2707 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + (force_staged ? 3 : 0));
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> h_k[2], h_v[2], h_q[2];
    for (int32_t l = 0; l < 2; ++l) {
        h_q[l].resize(static_cast<size_t>(dec_steps + 1) * hq_stride);
        for (float& x : h_q[l]) x = nd(rng);
        h_k[l].resize(static_cast<size_t>(total_len) * kv_stride);
        h_v[l].resize(static_cast<size_t>(total_len) * kv_stride);
        for (float& x : h_k[l]) x = nd(rng);
        for (float& x : h_v[l]) x = nd(rng);
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                    h_k[l][idx] = 4.0f * h_q[l][static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v[l][idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }
    }

    float *d_k[2]{}, *d_v[2]{}, *d_q[2]{};
    float *d_ck[2]{}, *d_cv[2]{}, *d_cq[2]{};
    float *d_og[2]{}, *d_oe[2]{}, *d_of16 = nullptr, *d_sc = nullptr, *d_score = nullptr;
    uint16_t *d_mk0 = nullptr, *d_mv0 = nullptr, *d_mk1 = nullptr, *d_mv1 = nullptr;
    long long* d_pos = nullptr;
    for (int32_t l = 0; l < 2; ++l) {
        check_cuda(cudaMalloc(&d_q[l], h_q[l].size() * sizeof(float)), "t22 dq");
        check_cuda(cudaMemcpy(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t22 h2d q");
        check_cuda(cudaMalloc(&d_cq[l], hq_stride * sizeof(float)), "t22 dcq");
        check_cuda(cudaMalloc(&d_k[l], h_k[l].size() * sizeof(float)), "t22 dk");
        check_cuda(cudaMalloc(&d_v[l], h_v[l].size() * sizeof(float)), "t22 dv");
        check_cuda(cudaMemcpy(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t22 h2d k");
        check_cuda(cudaMemcpy(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t22 h2d v");
        check_cuda(cudaMalloc(&d_ck[l], kv_stride * sizeof(float)), "t22 dck");
        check_cuda(cudaMalloc(&d_cv[l], kv_stride * sizeof(float)), "t22 dcv");
        check_cuda(cudaMalloc(&d_og[l], hq_stride * sizeof(float)), "t22 dog");
        check_cuda(cudaMalloc(&d_oe[l], hq_stride * sizeof(float)), "t22 doe");
    }
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t22 dpos");
    check_cuda(cudaMalloc(&d_of16, hq_stride * sizeof(float)), "t22 dof16");
    check_cuda(cudaMalloc(&d_sc, static_cast<size_t>(Hk) * q8_cfg.max_blocks() * sizeof(float)), "t22 dsc");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * static_cast<size_t>(q8_cfg.max_seq_len) * sizeof(float)), "t22 score");
    check_cuda(cudaMalloc(&d_mk0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk0");
    check_cuda(cudaMalloc(&d_mv0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv0");
    check_cuda(cudaMalloc(&d_mk1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk1");
    check_cuda(cudaMalloc(&d_mv1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv1");

    // 1) Two-chunk prefill (199 + 208 = 407) across partial-block seal + resident boundary
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t22 prefill sync");
    verify_page_table_invariants(q8_pool, 0, "t22_q8_prefill_l0");
    verify_page_table_invariants(q8_pool, 1, "t22_q8_prefill_l1");

    q8_pool.score_layer_f32(0, d_q[0], d_sc, st);
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.submit_lookahead_f32(l, d_q[l], st);
        q8_eager.submit_lookahead_f32(l, d_q[l], st);
        f16_pool.submit_lookahead_f32(l, d_q[l], st);
        q8_pool.wait_layer_ready(l, st);
        q8_eager.wait_layer_ready(l, st);
        f16_pool.wait_layer_ready(l, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t22 prefill+lookahead sync");

    std::vector<float> sc_h(static_cast<size_t>(Hk) * q8_cfg.max_blocks());
    check_cuda(cudaMemcpy(sc_h.data(), d_sc, sc_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h sc");
    std::vector<int32_t> g2c, c2g;
    q8_pool.read_page_tables(0, g2c, c2g, st);
    const int32_t M = q8_cfg.max_blocks();
    const int32_t elig_end = ((prefill_open + B - 1) / B) - q8_cfg.local_blocks;
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = q8_cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t22 Q8_0 hot slab ranks planted needle block #1");
        const int32_t s6 = c2g[static_cast<size_t>(h) * M + needle_blk];
        const int32_t s7 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
        expect_true(s6 >= q8_cfg.sink_blocks && s6 < q8_cfg.local_slot_start(), "t22 Q8_0 lookahead admits needle block 6");
        expect_true(s7 >= q8_cfg.sink_blocks && s7 < q8_cfg.local_slot_start(), "t22 Q8_0 lookahead co-fetches block 7");
    }

    // Compare long-context sparse attention Q8_0 hot slab vs FP16 hot slab -> cosine similarity > 0.999
    {
        const Kvq8 kq{q8_pool.hot_k_q8(0), q8_pool.hot_k_scale(0), kv_stride};
        const Kvq8 vq{q8_pool.hot_v_q8(0), q8_pool.hot_v_scale(0), kv_stride};
        const int64_t epos = q8_pool.effective_pos(prefill_open - 1);
        attend(d_q[0], nullptr, nullptr, epos, 1, d_score, 1, d_oe[0], D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
        attend(d_q[0], f16_pool.hot_k(0), f16_pool.hot_v(0), epos, 1, d_score, 1, d_of16, D, Hq, Hk, scale, st);
        check_cuda(cudaStreamSynchronize(st), "t22 q8 vs f16 attn sync");
        std::vector<float> oq(hq_stride), of(hq_stride);
        check_cuda(cudaMemcpy(oq.data(), d_oe[0], oq.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h oq");
        check_cuda(cudaMemcpy(of.data(), d_of16, of.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h of");
        double dot = 0.0, nq = 0.0, nf = 0.0;
        for (size_t i = 0; i < oq.size(); ++i) {
            dot += static_cast<double>(oq[i]) * static_cast<double>(of[i]);
            nq  += static_cast<double>(oq[i]) * static_cast<double>(oq[i]);
            nf  += static_cast<double>(of[i]) * static_cast<double>(of[i]);
        }
        const double cos_sim = dot / (std::sqrt(nq) * std::sqrt(nf));
        expect_true(cos_sim > 0.999, "t22 long-context sparse Q8_0 hot attention cosine similarity vs FP16 > 0.999");
    }

    // 2) copy_from (same hot_quant succeeds bit-identically; mismatched hot_quant throws), truncate_all, pad_zeros_to, reset_all
    q8_copy.copy_from(q8_pool, st);
    check_cuda(cudaStreamSynchronize(st), "t22 copy sync");
    expect_true(q8_copy.seq_len(0) == prefill_open && q8_copy.seq_len(1) == prefill_open,
                "t22 Q8_0 copy_from preserves seq_len across layers");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_copy_l0");
    q8_pool.materialize_range_f16(0, 0, prefill_open, d_mk0, d_mv0, st);
    q8_copy.materialize_range_f16(0, 0, prefill_open, d_mk1, d_mv1, st);
    check_cuda(cudaStreamSynchronize(st), "t22 copy mat sync");
    std::vector<uint16_t> mk0(static_cast<size_t>(prefill_open) * kv_stride), mk1(static_cast<size_t>(prefill_open) * kv_stride);
    std::vector<uint16_t> mv0(static_cast<size_t>(prefill_open) * kv_stride), mv1(static_cast<size_t>(prefill_open) * kv_stride);
    check_cuda(cudaMemcpy(mk0.data(), d_mk0, mk0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mk0");
    check_cuda(cudaMemcpy(mk1.data(), d_mk1, mk1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mk1");
    check_cuda(cudaMemcpy(mv0.data(), d_mv0, mv0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mv0");
    check_cuda(cudaMemcpy(mv1.data(), d_mv1, mv1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mv1");
    expect_true(mk0 == mk1 && mv0 == mv1, "t22 Q8_0 copy_from reproduces bit-identical materialized KV");
    bool rejected = false;
    try { f16_pool.copy_from(q8_pool, st); } catch (const std::invalid_argument&) { rejected = true; }
    expect_true(rejected, "t22 copy_from rejects mismatched hot_quant");

    // Truncate long -> mid-block (263) -> short (100), then pad_zeros_to across resident boundary (280), then reset_all
    q8_copy.truncate_all(263, st);
    check_cuda(cudaStreamSynchronize(st), "t22 trunc263 sync");
    expect_true(q8_copy.seq_len(0) == 263, "t22 Q8_0 truncate_all(263)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc263");
    q8_copy.truncate_all(100, st);
    check_cuda(cudaStreamSynchronize(st), "t22 trunc100 sync");
    expect_true(q8_copy.seq_len(0) == 100, "t22 Q8_0 truncate_all(100)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc100");
    q8_copy.pad_zeros_to(0, 280, st);
    check_cuda(cudaStreamSynchronize(st), "t22 pad280 sync");
    expect_true(q8_copy.seq_len(0) == 280, "t22 Q8_0 pad_zeros_to(280) across resident + block boundaries");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_pad280");
    q8_copy.materialize_range_f16(0, 100, 180, d_mk1, d_mv1, st);
    check_cuda(cudaStreamSynchronize(st), "t22 pad mat sync");
    std::vector<uint16_t> pad_k(static_cast<size_t>(180) * kv_stride), pad_v(static_cast<size_t>(180) * kv_stride);
    check_cuda(cudaMemcpy(pad_k.data(), d_mk1, pad_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 padk");
    check_cuda(cudaMemcpy(pad_v.data(), d_mv1, pad_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 padv");
    bool pad_zero_ok = true;
    for (uint16_t h : pad_k) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    for (uint16_t h : pad_v) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    expect_true(pad_zero_ok, "t22 Q8_0 pad_zeros_to produces exact zero materialized rows");
    q8_copy.reset_all(st);
    expect_true(q8_copy.seq_len(0) == 0 && q8_copy.seq_len(1) == 0, "t22 Q8_0 reset_all clears seq_len");

    // 3) 32-step decode across 2 block boundaries (UVA graph replay vs eager; staged eager vs UVA eager)
    float max_step_diff = 0.0f;
    std::vector<float> og(hq_stride), oe(hq_stride);
    if (!force_staged && q8_pool.is_using_uva()) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        q8_pool.join_all_pending(st);
        check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t22 begin capture");
        for (int32_t l = 0; l < 2; ++l) {
            q8_pool.append_decode_token_graph_f32(l, d_ck[l], d_cv[l], d_pos, st);
            const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
            const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
            attend(d_cq[l], nullptr, nullptr, 0, 1, d_score, 1, d_og[l], D, Hq, Hk, scale, st, 0, 0, false,
                   q8_pool.d_eff_pos(l), q8_cfg.resident_tokens(), 0, kq, vq);
            q8_pool.submit_lookahead_graph_f32(l, d_cq[l], st);
        }
        q8_pool.join_bg_in_capture(st);
        check_cuda(cudaStreamEndCapture(st, &graph), "t22 end capture");
        check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t22 instantiate");
        cudaGraphDestroy(graph);

        for (int32_t step = 0; step < dec_steps; ++step) {
            const long long pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t22 pos");
            for (int32_t l = 0; l < 2; ++l) {
                check_cuda(cudaMemcpyAsync(d_ck[l], d_k[l] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 ck");
                check_cuda(cudaMemcpyAsync(d_cv[l], d_v[l] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 cv");
                check_cuda(cudaMemcpyAsync(d_cq[l], d_q[l] + q_off, hq_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 cq");
            }
            q8_pool.mark_device_state_dirty();
            check_cuda(cudaGraphLaunch(exec, st), "t22 graph launch");

            for (int32_t l = 0; l < 2; ++l) {
                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, d_score, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_cuda(cudaStreamSynchronize(st), "t22 step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_cuda(cudaMemcpy(og.data(), d_og[l], og.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h og");
                check_cuda(cudaMemcpy(oe.data(), d_oe[l], oe.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        cudaGraphExecDestroy(exec);
        q8_pool.sync_host_state(st);
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 graph 32-step decode matches eager Q8_0");
        expect_true(q8_pool.seq_len(0) == total_len && q8_pool.seq_len(1) == total_len,
                    "t22 Q8_0 graph seq_len synced accurately");
        verify_page_table_invariants(q8_pool, 0, "t22_q8_graph_final_l0");

        // 3b) Also verify single captured graph crossing resident boundary (pos=240..287)
        BasinKvPool q8_cross_g, q8_cross_e;
        q8_cross_g.init(q8_cfg);
        q8_cross_e.init(q8_cfg);
        const int32_t pre240 = 240;
        const int32_t cross_steps = 48;
        q8_cross_g.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        q8_cross_e.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        check_cuda(cudaStreamSynchronize(st), "t22 cross pre240 sync");
        q8_cross_g.join_all_pending(st);
        cudaGraph_t cg = nullptr;
        cudaGraphExec_t cexec = nullptr;
        check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t22 cross begin");
        q8_cross_g.append_decode_token_graph_f32(0, d_ck[0], d_cv[0], d_pos, st);
        const Kvq8 ckq{q8_cross_g.hot_k_q8(0), q8_cross_g.hot_k_scale(0), kv_stride};
        const Kvq8 cvq{q8_cross_g.hot_v_q8(0), q8_cross_g.hot_v_scale(0), kv_stride};
        attend(d_cq[0], nullptr, nullptr, 0, 1, d_score, 1, d_og[0], D, Hq, Hk, scale, st, 0, 0, false,
               q8_cross_g.d_eff_pos(0), q8_cfg.resident_tokens(), 0, ckq, cvq);
        q8_cross_g.submit_lookahead_graph_f32(0, d_cq[0], st);
        q8_cross_g.join_bg_in_capture(st);
        check_cuda(cudaStreamEndCapture(st, &cg), "t22 cross end");
        check_cuda(cudaGraphInstantiateWithFlags(&cexec, cg, 0), "t22 cross inst");
        cudaGraphDestroy(cg);
        float max_cross_diff = 0.0f;
        for (int32_t step = 0; step < cross_steps; ++step) {
            const long long pos = pre240 + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step % dec_steps) * hq_stride;
            check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t22 cpos");
            check_cuda(cudaMemcpyAsync(d_ck[0], d_k[0] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 cck");
            check_cuda(cudaMemcpyAsync(d_cv[0], d_v[0] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 ccv");
            check_cuda(cudaMemcpyAsync(d_cq[0], d_q[0] + q_off, hq_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 ccq");
            q8_cross_g.mark_device_state_dirty();
            check_cuda(cudaGraphLaunch(cexec, st), "t22 claunch");

            q8_cross_e.append_decode_token_f32(0, d_k[0] + kv_off, d_v[0] + kv_off, static_cast<int32_t>(pos), st);
            const Kvq8 ekq{q8_cross_e.hot_k_q8(0), q8_cross_e.hot_k_scale(0), kv_stride};
            const Kvq8 evq{q8_cross_e.hot_v_q8(0), q8_cross_e.hot_v_scale(0), kv_stride};
            attend(d_q[0] + q_off, nullptr, nullptr, q8_cross_e.effective_pos(pos), 1, d_score, 1, d_oe[0],
                   D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
            q8_cross_e.submit_lookahead_f32(0, d_q[0] + q_off, st);
            check_cuda(cudaStreamSynchronize(st), "t22 cross step sync");
            check_cuda(cudaMemcpy(og.data(), d_og[0], og.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h cog");
            check_cuda(cudaMemcpy(oe.data(), d_oe[0], oe.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h coe");
            for (size_t i = 0; i < og.size(); ++i) max_cross_diff = std::max(max_cross_diff, std::fabs(og[i] - oe[i]));
        }
        cudaGraphExecDestroy(cexec);
        q8_cross_g.sync_host_state(st);
        expect_true(max_cross_diff < 1e-4f, "t22 Q8_0 graph replay across resident (240->288) + block boundaries matches eager");
        verify_page_table_invariants(q8_cross_g, 0, "t22_q8_cross_final");
    } else if (force_staged) {
        expect_true(!q8_pool.is_using_uva(), "t22 force_staged disables UVA");
        for (int32_t step = 0; step < dec_steps; ++step) {
            const int64_t pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            for (int32_t l = 0; l < 2; ++l) {
                q8_pool.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_pool.effective_pos(pos), 1, d_score, 1, d_og[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_pool.submit_lookahead_f32(l, d_q[l] + q_off, st);

                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 ekq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 evq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, d_score, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_cuda(cudaStreamSynchronize(st), "t22 staged step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_cuda(cudaMemcpy(og.data(), d_og[l], og.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h og");
                check_cuda(cudaMemcpy(oe.data(), d_oe[l], oe.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 staged-gather 32-step decode matches reference Q8_0");
    }

    // Atomic snapshots preserve the native format. A different hot layout must be rejected.
    q8_pool.sync_host_state(st);
    const auto save = [&](BasinKvPool& pool) {
        std::vector<uint8_t> image;
        const auto put = [&](const void* src, size_t n) {
            const auto* p = static_cast<const uint8_t*>(src);
            image.insert(image.end(), p, p + n);
            return true;
        };
        if (!pool.save_packed(put, st)) throw std::runtime_error("native packed snapshot was refused");
        return image;
    };
    const auto load = [&](BasinKvPool& pool, const std::vector<uint8_t>& image, size_t declared, int pos = -1) {
        size_t at = 0;
        return pool.restore_packed(declared, [&](void* dst, size_t n) {
            if (n > image.size() - at) return false;
            std::memcpy(dst, image.data() + at, n);
            at += n;
            return true;
        }, st, pos);
    };
    const auto image = save(q8_pool);
    expect_true(load(q8_copy, image, image.size()), "t22 restore native Q8 snapshot");
    expect_true(save(q8_copy) == image, "t22 Q8 snapshot round trip");
    expect_true(!load(f16_pool, image, image.size()), "t22 FP16 rejects Q8 snapshot");
    const auto fp16_image = save(f16_pool);
    expect_true(!load(q8_copy, fp16_image, fp16_image.size()), "t22 Q8 rejects FP16 snapshot");
    cudaStreamDestroy(st);
    cudaFree(d_mv1);
    cudaFree(d_mk1);
    cudaFree(d_mv0);
    cudaFree(d_mk0);
    cudaFree(d_score);
    cudaFree(d_sc);
    cudaFree(d_of16);
    cudaFree(d_pos);
    for (int32_t l = 0; l < 2; ++l) {
        cudaFree(d_oe[l]);
        cudaFree(d_og[l]);
        cudaFree(d_cv[l]);
        cudaFree(d_ck[l]);
        cudaFree(d_v[l]);
        cudaFree(d_k[l]);
        cudaFree(d_cq[l]);
        cudaFree(d_q[l]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("poly_basinkv_test: no GPU available (skipping)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("poly_basinkv_test: running on GPU 0 (%s, CC %d.%d)\n", prop.name, prop.major, prop.minor);

    if (argc == 2 && std::string(argv[1]) == "--replay-sync") return test_replay_sync();
    if (argc == 2 && std::string(argv[1]) == "--qsa-q8-resume") {
        test_qsa_q8_resume();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--hot-q8-selected") {
        test_q8_selected();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--hot-q8-short") {
        test_q8_hot_short_context_parity();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--hot-q8-quest") {
        test_q8_hot_long_graph_copy_and_snapshot(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--hot-q8-sphere-staged") {
        test_q8_hot_long_graph_copy_and_snapshot(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--transfer-cap") {
        test_cap_override_exceeds_transfer_cap();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-window") {
        test_qsa_window();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-mirror") {
        test_qsa_retry(true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-q8-prefix-read") {
        test_q8_prefix_read();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-q8-pair-mirror") {
        test_qsa_retry(true, true, true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-q8-pair") {
        test_qsa_retry(false, true, true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-q8-retry") {
        test_qsa_retry(false, true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qsa-retry") {
        test_qsa_retry();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--deferred-prompt") {
        test_deferred_prompt();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--fit-scale") {
        test_int8_scale(false);
        test_int8_scale(true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--prefill-prefix") {
        test_truncate_materialize_export_import(false, true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--selected") {
        test_truncate_materialize_export_import(true);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--summary-elision") {
        test_summary_elision(BasinIndexMode::kQuestInt8);
        test_summary_elision(BasinIndexMode::kSphereInt4);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--async-rebuild-io") {
        test_async_rebuild_io(BasinHostQuant::kInt8);
        test_async_rebuild_io(BasinHostQuant::kWhtInt4);
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--clone-padding") {
        test_clone_padding_cases();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--packed-snapshot") {
        test_packed_snapshot_cases();
        return g_failures ? 1 : 0;
    }
    test_int8_scale(false);
    test_int8_scale(true);
    test_quest_index_and_scoring();
    test_sphere_index_and_scoring();
    test_topk_successor_eviction();
    test_short_context_bit_identical();
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_cuda_graph_replay();
    test_truncate_materialize_export_import();
    test_async_rebuild_io(BasinHostQuant::kInt8);
    test_async_rebuild_io(BasinHostQuant::kWhtInt4);
    test_cap_override_exceeds_transfer_cap();
    test_summary_elision(BasinIndexMode::kQuestInt8);
    test_summary_elision(BasinIndexMode::kSphereInt4);
    test_clone_padding_cases();
    test_packed_snapshot_cases();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_test: ALL PASSED\n");
    return 0;
}

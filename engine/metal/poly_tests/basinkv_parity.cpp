// Targeted Metal pool checks from PolyStrata #626 (8ceff9b605a0).
#include "basinkv.hpp"
#include "inkling2_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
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
namespace gpu = strata::gpu;

namespace {

int g_failures = 0;

void check_gpu(gpu::Error err, const char* what) {
    if (err != gpu::kSuccess) {
        std::fprintf(stderr, "METAL ERROR (%s): %s\n", what, gpu::error_string(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    _Float16 f16;
    std::memcpy(&f16, &h, sizeof(uint16_t));
    return static_cast<float>(f16);
}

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

void test_truncate_materialize_export_import() {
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
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t7 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t7 dv");
    check_gpu(gpu::malloc_device(&d_mk, h_k.size() * sizeof(uint16_t)), "t7 dmk");
    check_gpu(gpu::malloc_device(&d_mv, h_v.size() * sizeof(uint16_t)), "t7 dmv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t7 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t7 h2d v");

    // 7a: Short-context lossless truncate_layer check
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 120);
    pool.truncate_layer(0, 75);
    expect_true(pool.seq_len(0) == 75, "short-context truncate_layer sets seq_len=75");
    pool.reset_layer(0);
    expect_true(pool.seq_len(0) == 0, "reset_layer clears seq_len");

    // 7b: Long-context prefill + materialize + intra-tail truncate + cross-block truncate
    for (int32_t l = 0; l < cfg.n_layers; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, total_n);
    pool.materialize_range_f16(0, 0, total_n, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t7 mat sync");

    std::vector<uint16_t> mk(h_k.size()), mv(h_v.size());
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mk");
    check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mv");
    float max_err = 0.0f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        max_err = std::max(max_err, std::fabs(f16_bits_to_f32(mk[i]) - h_k[i]));
        max_err = std::max(max_err, std::fabs(f16_bits_to_f32(mv[i]) - h_v[i]));
    }
    expect_true(max_err < 0.03f, "materialize_range_f16 reconstructs flushed + open-tail rows accurately");

    // Intra-tail rollback (407 -> 403, same block 25)
    pool.truncate_layer(0, 403);
    expect_true(pool.seq_len(0) == 403, "intra-tail truncate sets seq_len=403");
    verify_page_table_invariants(pool, 0, "t7_after_intra_tail_truncate");

    // Cross-block rollback (403 -> 305)
    pool.truncate_all(305);
    expect_true(pool.seq_len(0) == 305 && pool.seq_len(1) == 305, "truncate_all sets seq_len=305");
    verify_page_table_invariants(pool, 0, "t7_after_truncate");
    for (int32_t t = 305; t < 330; ++t) {
        for (int32_t l = 0; l < cfg.n_layers; ++l)
            pool.append_decode_token_f32(l, d_k + static_cast<size_t>(t) * kv_stride,
                                         d_v + static_cast<size_t>(t) * kv_stride, t);
    }
    verify_page_table_invariants(pool, 0, "t7_after_reappend");

    // Export 330 rows -> reset -> import 330 rows -> verify materialized parity
    std::vector<uint16_t> exp_k(static_cast<size_t>(330) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(330) * kv_stride);
    pool.export_rows_f16(0, 0, 330, exp_k.data(), exp_v.data());
    pool.reset_all();
    expect_true(pool.seq_len(0) == 0, "reset_all clears seq_len");
    pool.import_rows_f16(0, exp_k.data(), exp_v.data(), 0, 330);
    expect_true(pool.seq_len(0) == 330, "import_rows_f16 restores seq_len");
    verify_page_table_invariants(pool, 0, "t7_after_import");

    pool.materialize_range_f16(0, 0, 330, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t7 mat2 sync");
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, static_cast<size_t>(330) * kv_stride * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mk2");
    float imp_err = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(330) * kv_stride; ++i) {
        imp_err = std::max(imp_err, std::fabs(f16_bits_to_f32(mk[i]) - h_k[i]));
    }
    expect_true(imp_err < 0.05f, "export -> reset -> import preserves K values accurately");

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

void test_inkling2_basinkv_metal() {
    std::printf("Test 10: Inkling 2 BasinKV Metal (d_gpu_to_cpu, ink_qkv null cache, ink_attend hot_cap)...\n");
    const int Hq = 6, Hk = 2, D = 128, n_rel = 16, extent = 64;
    const int hot_cap = 256;  // W = 16 blocks, B = 16
    const int W = hot_cap / 16;

    // 10a. ink_qkv and ink_qkv_win with keys=nullptr, vals=nullptr match non-null cache call on Q/K/V/R/conv-state.
    {
        const int taps = 4, rows = 3;
        std::mt19937 rng(1001);
        std::normal_distribution<float> nd(0.f, 0.5f);
        auto make_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = nd(rng);
            return v;
        };
        const auto h_q0 = make_vec(size_t(rows) * Hq * D);
        const auto h_r0 = make_vec(size_t(rows) * Hq * n_rel);
        const auto h_kr = make_vec(size_t(rows) * Hk * D);
        const auto h_vr = make_vec(size_t(rows) * Hk * D);
        const auto h_ks0 = make_vec(size_t(taps - 1) * Hk * D);
        const auto h_vs0 = make_vec(size_t(taps - 1) * Hk * D);
        const auto h_kw = make_vec(size_t(Hk) * D * taps);
        const auto h_vw = make_vec(size_t(Hk) * D * taps);

        auto run_qkv = [&](bool win, bool null_cache, std::vector<float>& out_q, std::vector<float>& out_k,
                           std::vector<float>& out_v, std::vector<float>& out_r, std::vector<float>& out_ks) {
            const int nr = win ? rows : 1;
            float *dq = nullptr, *dr = nullptr, *dkr = nullptr, *dvr = nullptr;
            float *dks = nullptr, *dvs = nullptr, *dkw = nullptr, *dvw = nullptr;
            float *dk = nullptr, *dv = nullptr;
            uint16_t *dkeys = nullptr, *dvals = nullptr;
            check_gpu(gpu::malloc_device(&dq, size_t(nr) * Hq * D * sizeof(float)), "t10 q");
            check_gpu(gpu::malloc_device(&dr, size_t(nr) * Hq * n_rel * sizeof(float)), "t10 r");
            check_gpu(gpu::malloc_device(&dkr, size_t(nr) * Hk * D * sizeof(float)), "t10 kr");
            check_gpu(gpu::malloc_device(&dvr, size_t(nr) * Hk * D * sizeof(float)), "t10 vr");
            check_gpu(gpu::malloc_device(&dks, h_ks0.size() * sizeof(float)), "t10 ks");
            check_gpu(gpu::malloc_device(&dvs, h_vs0.size() * sizeof(float)), "t10 vs");
            check_gpu(gpu::malloc_device(&dkw, h_kw.size() * sizeof(float)), "t10 kw");
            check_gpu(gpu::malloc_device(&dvw, h_vw.size() * sizeof(float)), "t10 vw");
            check_gpu(gpu::malloc_device(&dk, size_t(nr) * Hk * D * sizeof(float)), "t10 k");
            check_gpu(gpu::malloc_device(&dv, size_t(nr) * Hk * D * sizeof(float)), "t10 v");
            if (!null_cache) {
                check_gpu(gpu::malloc_device(&dkeys, size_t(32) * Hk * D * sizeof(uint16_t)), "t10 keys");
                check_gpu(gpu::malloc_device(&dvals, size_t(32) * Hk * D * sizeof(uint16_t)), "t10 vals");
            }
            check_gpu(gpu::memcpy_sync(dq, h_q0.data(), size_t(nr) * Hq * D * sizeof(float), gpu::kHostToDevice), "t10 h2d q");
            check_gpu(gpu::memcpy_sync(dr, h_r0.data(), size_t(nr) * Hq * n_rel * sizeof(float), gpu::kHostToDevice), "t10 h2d r");
            check_gpu(gpu::memcpy_sync(dkr, h_kr.data(), size_t(nr) * Hk * D * sizeof(float), gpu::kHostToDevice), "t10 h2d kr");
            check_gpu(gpu::memcpy_sync(dvr, h_vr.data(), size_t(nr) * Hk * D * sizeof(float), gpu::kHostToDevice), "t10 h2d vr");
            check_gpu(gpu::memcpy_sync(dks, h_ks0.data(), h_ks0.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d ks");
            check_gpu(gpu::memcpy_sync(dvs, h_vs0.data(), h_vs0.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d vs");
            check_gpu(gpu::memcpy_sync(dkw, h_kw.data(), h_kw.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d kw");
            check_gpu(gpu::memcpy_sync(dvw, h_vw.data(), h_vw.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d vw");

            InkQkv q{};
            q.q = dq; q.r = dr; q.kraw = dkr; q.vraw = dvr;
            q.kstate = dks; q.vstate = dvs; q.kw = dkw; q.vw = dvw;
            q.k = dk; q.v = dv; q.keys = dkeys; q.vals = dvals;
            q.n_head = Hq; q.n_kv = Hk; q.dim = D; q.n_rel = n_rel; q.taps = taps;
            q.pos = 5; q.qk_thr = 4.0f; q.rel_thr = 4.0f; q.alpha = 0.0f; q.floor = 1.0f; q.eps = 1e-6f;
            if (win) ink_qkv_win(q, nr, nullptr, nullptr, 0, 0, nullptr);
            else ink_qkv(q, nullptr);
            check_gpu(gpu::device_synchronize(), "t10 qkv sync");

            out_q.resize(size_t(nr) * Hq * D);
            out_k.resize(size_t(nr) * Hk * D);
            out_v.resize(size_t(nr) * Hk * D);
            out_r.resize(size_t(nr) * Hq * n_rel);
            out_ks.resize(h_ks0.size());
            check_gpu(gpu::memcpy_sync(out_q.data(), dq, out_q.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h q");
            check_gpu(gpu::memcpy_sync(out_k.data(), dk, out_k.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h k");
            check_gpu(gpu::memcpy_sync(out_v.data(), dv, out_v.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h v");
            check_gpu(gpu::memcpy_sync(out_r.data(), dr, out_r.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h r");
            check_gpu(gpu::memcpy_sync(out_ks.data(), dks, out_ks.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h ks");

            if (dvals) gpu::free_device(dvals);
            if (dkeys) gpu::free_device(dkeys);
            gpu::free_device(dv); gpu::free_device(dk);
            gpu::free_device(dvw); gpu::free_device(dkw);
            gpu::free_device(dvs); gpu::free_device(dks);
            gpu::free_device(dvr); gpu::free_device(dkr);
            gpu::free_device(dr); gpu::free_device(dq);
        };
        for (bool win : {false, true}) {
            std::vector<float> q1, k1, v1, r1, ks1, q2, k2, v2, r2, ks2;
            run_qkv(win, false, q1, k1, v1, r1, ks1);
            run_qkv(win, true, q2, k2, v2, r2, ks2);
            expect_true(q1 == q2 && k1 == k2 && v1 == v2 && r1 == r2 && ks1 == ks2,
                        win ? "ink_qkv_win(keys=null, vals=null) matches non-null cache bit-identically"
                            : "ink_qkv(keys=null, vals=null) matches non-null cache bit-identically");
        }
    }

    // 10b. End-to-end BasinKvPool (rope_dim=0, D=128) + ink_attend(hot_cap, hot_eff_pos, hot_slot_blk)
    //      verified against exact CPU FP32 reference in BOTH short-context (empty splits) AND sparse steady-state!
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 0;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 6;  // W = 16 -> resident_tokens = 256
        cfg.max_seq_len = 1024;
        cfg.transfer_cap = 4;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);
        expect_true(pool.d_gpu_to_cpu(0) != nullptr, "BasinKvPool::d_gpu_to_cpu(0) is non-null");

        std::mt19937 rng(1002);
        std::normal_distribution<float> nd(0.f, 0.35f);
        auto make_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = nd(rng);
            return v;
        };

        const int total_prefill = 512;
        const auto h_k_all = make_vec(size_t(total_prefill + 4) * Hk * D);
        const auto h_v_all = make_vec(size_t(total_prefill + 4) * Hk * D);
        const auto h_q = make_vec(size_t(Hq) * D);
        const auto h_r = make_vec(size_t(Hq) * n_rel);
        const auto h_sink = make_vec(size_t(Hq));
        const auto h_rel = make_vec(size_t(extent) * n_rel);
        const auto h_gate = make_vec(size_t(Hq) * D);

        float *dk = nullptr, *dv = nullptr, *dq = nullptr, *dr = nullptr, *dsink = nullptr, *drel = nullptr, *dgate = nullptr, *dout = nullptr;
        check_gpu(gpu::malloc_device(&dk, h_k_all.size() * sizeof(float)), "t10b dk");
        check_gpu(gpu::malloc_device(&dv, h_v_all.size() * sizeof(float)), "t10b dv");
        check_gpu(gpu::malloc_device(&dq, h_q.size() * sizeof(float)), "t10b dq");
        check_gpu(gpu::malloc_device(&dr, h_r.size() * sizeof(float)), "t10b dr");
        check_gpu(gpu::malloc_device(&dsink, h_sink.size() * sizeof(float)), "t10b dsink");
        check_gpu(gpu::malloc_device(&drel, h_rel.size() * sizeof(float)), "t10b drel");
        check_gpu(gpu::malloc_device(&dgate, h_gate.size() * sizeof(float)), "t10b dgate");
        check_gpu(gpu::malloc_device(&dout, size_t(Hq) * D * sizeof(float)), "t10b dout");
        check_gpu(gpu::memcpy_sync(dk, h_k_all.data(), h_k_all.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d k");
        check_gpu(gpu::memcpy_sync(dv, h_v_all.data(), h_v_all.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d v");
        check_gpu(gpu::memcpy_sync(dq, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d q");
        check_gpu(gpu::memcpy_sync(dr, h_r.data(), h_r.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d r");
        check_gpu(gpu::memcpy_sync(dsink, h_sink.data(), h_sink.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d sink");
        check_gpu(gpu::memcpy_sync(drel, h_rel.data(), h_rel.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d rel");
        check_gpu(gpu::memcpy_sync(dgate, h_gate.data(), h_gate.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d gate");

        auto check_ink_hot_parity = [&](int64_t logical_pos, const char* label) {
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(0, g2c, c2g);
            std::vector<int32_t> g2c_dev(size_t(Hk) * W);
            check_gpu(gpu::memcpy_sync(g2c_dev.data(), pool.d_gpu_to_cpu(0), g2c_dev.size() * sizeof(int32_t), gpu::kDeviceToHost), "t10b g2c");
            expect_true(g2c_dev == g2c, "d_gpu_to_cpu() device table matches read_page_tables()");

            long long eff_pos = -1;
            check_gpu(gpu::memcpy_sync(&eff_pos, pool.d_eff_pos(0), sizeof(long long), gpu::kDeviceToHost), "t10b eff_pos");
            expect_true(eff_pos == pool.effective_pos(logical_pos), "d_eff_pos matches effective_pos");

            InkAttn a{};
            a.q = dq; a.r = dr; a.sink = dsink;
            a.keys = pool.hot_k(0); a.vals = pool.hot_v(0);
            a.rel_bias = drel; a.gate = dgate; a.out = dout;
            a.pos = logical_pos; a.rows = 1;
            a.n_head = Hq; a.n_kv = Hk; a.dim = D; a.n_rel = n_rel; a.extent = extent;
            a.scale = 1.0f / std::sqrt(float(D));
            a.hot_cap = hot_cap;
            a.hot_eff_pos = pool.d_eff_pos(0);
            a.hot_slot_blk = pool.d_gpu_to_cpu(0);
            ink_attend(a, nullptr);
            check_gpu(gpu::device_synchronize(), "t10b ink_attend sync");

            std::vector<float> gpu_out(size_t(Hq) * D);
            check_gpu(gpu::memcpy_sync(gpu_out.data(), dout, gpu_out.size() * sizeof(float), gpu::kDeviceToHost), "t10b d2h out");
            std::vector<uint16_t> hot_k(size_t(hot_cap) * Hk * D), hot_v(size_t(hot_cap) * Hk * D);
            check_gpu(gpu::memcpy_sync(hot_k.data(), pool.hot_k(0), hot_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10b hk");
            check_gpu(gpu::memcpy_sync(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10b hv");

            const int per = Hq / Hk;
            const int nk = int(eff_pos + 1);
            double max_err = 0.0;
            for (int h = 0; h < Hq; ++h) {
                const int g = h / per;
                std::vector<double> scores(nk);
                double m = 0.0;  // extra sink term of score 0
                for (int j = 0; j < nk; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const float kv = f16_bits_to_f32(hot_k[(size_t(j) * Hk + g) * D + d]);
                        dot += double(h_q[size_t(h) * D + d]) * double(a.scale) * double(kv);
                    }
                    const int blk = g2c[size_t(g) * W + size_t(j >> 4)];
                    const int64_t dist = blk >= 0 ? (logical_pos - (int64_t(blk) * 16 + (j & 15))) : int64_t(extent);
                    if (dist >= 0 && dist < extent) {
                        for (int k = 0; k < n_rel; ++k) {
                            dot += double(h_r[size_t(h) * n_rel + k]) * double(h_rel[size_t(dist) * n_rel + k]);
                        }
                    }
                    dot -= double(h_sink[h]);
                    scores[j] = dot;
                    m = std::max(m, dot);
                }
                double denom = std::exp(-m);
                std::vector<double> acc(D, 0.0);
                for (int j = 0; j < nk; ++j) {
                    const double w = std::exp(scores[j] - m);
                    denom += w;
                    for (int d = 0; d < D; ++d) {
                        const float vv = f16_bits_to_f32(hot_v[(size_t(j) * Hk + g) * D + d]);
                        acc[d] += w * double(vv);
                    }
                }
                for (int d = 0; d < D; ++d) {
                    const double gval = 1.0 / (1.0 + std::exp(-double(h_gate[size_t(h) * D + d])));
                    const double ref = (acc[d] / denom) * gval;
                    const double delta = std::abs(ref - double(gpu_out[size_t(h) * D + d]));
                    max_err = std::isfinite(delta) ? std::max(max_err, delta) : INFINITY;
                }
            }
            std::printf("%s max error %.6e\n", label, max_err);
            if (!std::isfinite(max_err) || max_err > 1e-4) {
                std::fprintf(stderr, "FAIL [%s]: ink_attend hot_cap max_err=%.6e\n", label, max_err);
                ++g_failures;
            }
        };

        // Short context (pos=37 < hot_cap=256): exercises empty splits when keys=256 -> splits > 1
        pool.append_prefill_chunk_f32(0, dk, dv, 0, 37, nullptr);
        pool.append_decode_token_f32(0, dk + size_t(37) * Hk * D, dv + size_t(37) * Hk * D, 37, nullptr);
        check_ink_hot_parity(37, "t10b_short_37");

        // Sparse steady-state (pos=513 > hot_cap=256): exercises lookahead + non-monotonic gpu_to_cpu distances
        pool.reset_all(nullptr);
        pool.append_prefill_chunk_f32(0, dk, dv, 0, total_prefill, nullptr);
        pool.submit_lookahead_f32(0, dq, nullptr, 8);
        for (int p = total_prefill; p < total_prefill + 3; ++p) {
            pool.append_decode_token_f32(0, dk + size_t(p) * Hk * D, dv + size_t(p) * Hk * D, p, nullptr);
            check_ink_hot_parity(p, p == total_prefill ? "t10b_sparse_512" : "t10b_sparse_next");
            pool.submit_lookahead_f32(0, dq, nullptr);
        }

        gpu::free_device(dout); gpu::free_device(dgate); gpu::free_device(drel);
        gpu::free_device(dsink); gpu::free_device(dr); gpu::free_device(dq);
        gpu::free_device(dv); gpu::free_device(dk);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (gpu::device_count(&count) != gpu::kSuccess || count < 1) {
        std::printf("poly_basinkv_parity: no Metal GPU available (skipping)\n");
        return 77;
    }
    gpu::DeviceProp prop{};
    check_gpu(gpu::get_device_properties(&prop, 0), "get_device_properties");
    std::printf("poly_basinkv_parity: running on Metal GPU (%s)\n", prop.name);

    // Enable strict scoped residency to verify every dispatch registers all accessed buffers!
    gpu::metal::set_scoped_residency(true);

    if (argc == 2 && !std::strcmp(argv[1], "inkling")) test_inkling2_basinkv_metal();
    else if (argc == 2 && !std::strcmp(argv[1], "archive")) test_truncate_materialize_export_import();
    else {
        std::fprintf(stderr, "usage: poly_basinkv_parity inkling|archive\n");
        return 2;
    }
    return g_failures ? 1 : 0;
}

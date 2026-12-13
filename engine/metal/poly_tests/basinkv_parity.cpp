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

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
        ++g_failures;
    } catch (const std::exception&) {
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

void test_chunked_attention_ml_out() {
    std::printf("Test 8: Chunked attend() & attend_batch() with ml_out + merge_attn_piece() (FP16 & Q8_0, D=128 & D=256)...\n");
    struct Shape { int Hq, Hk, D; };
    const Shape shapes[] = {
        {8,  2, 128},
        {16, 2, 256},
    };
    constexpr int kTotalRows = 768;
    constexpr int kCuts[] = {0, 256, 512, kTotalRows};

    for (const Shape& sh : shapes) {
        const int Hq = sh.Hq, Hk = sh.Hk, D = sh.D;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t kv_row = static_cast<size_t>(Hk) * D;
        const size_t q_row  = static_cast<size_t>(Hq) * D;
        const size_t s_row  = kv_row / 32;
        const int max_n = 128;

        std::mt19937 rng(8800u + static_cast<unsigned>(D));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_k(static_cast<size_t>(kTotalRows) * kv_row);
        std::vector<float> h_v(static_cast<size_t>(kTotalRows) * kv_row);
        std::vector<float> h_q(static_cast<size_t>(max_n) * q_row);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = 2.0f * nd(rng);

        float *d_kf = nullptr, *d_vf = nullptr, *d_q = nullptr;
        uint16_t *d_k16 = nullptr, *d_v16 = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        float *d_ref = nullptr, *d_acc = nullptr, *d_piece = nullptr;
        float *d_acc_ml = nullptr, *d_piece_ml = nullptr;

        check_gpu(gpu::malloc_device(&d_kf, h_k.size() * sizeof(float)), "t8 dkf");
        check_gpu(gpu::malloc_device(&d_vf, h_v.size() * sizeof(float)), "t8 dvf");
        check_gpu(gpu::malloc_device(&d_q,  h_q.size() * sizeof(float)), "t8 dq");
        check_gpu(gpu::malloc_device(&d_k16, h_k.size() * sizeof(uint16_t)), "t8 dk16");
        check_gpu(gpu::malloc_device(&d_v16, h_v.size() * sizeof(uint16_t)), "t8 dv16");
        check_gpu(gpu::malloc_device(&d_kc, h_k.size() * sizeof(int8_t)), "t8 dkc");
        check_gpu(gpu::malloc_device(&d_vc, h_v.size() * sizeof(int8_t)), "t8 dvc");
        check_gpu(gpu::malloc_device(&d_ks, static_cast<size_t>(kTotalRows) * s_row * sizeof(uint16_t)), "t8 dks");
        check_gpu(gpu::malloc_device(&d_vs, static_cast<size_t>(kTotalRows) * s_row * sizeof(uint16_t)), "t8 dvs");
        check_gpu(gpu::malloc_device(&d_ref,      static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 ref");
        check_gpu(gpu::malloc_device(&d_acc,      static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 acc");
        check_gpu(gpu::malloc_device(&d_piece,    static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 piece");
        check_gpu(gpu::malloc_device(&d_acc_ml,   static_cast<size_t>(max_n) * Hq * 2 * sizeof(float)), "t8 acc_ml");
        check_gpu(gpu::malloc_device(&d_piece_ml, static_cast<size_t>(max_n) * Hq * 2 * sizeof(float)), "t8 piece_ml");

        check_gpu(gpu::memcpy_sync(d_kf, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d k");
        check_gpu(gpu::memcpy_sync(d_vf, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d v");
        check_gpu(gpu::memcpy_sync(d_q,  h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d q");

        store_f16(d_kf, d_k16, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_f16(d_vf, d_v16, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_q8(d_kf, d_kc, d_ks, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_q8(d_vf, d_vc, d_vs, static_cast<int>(kv_row), 0, kTotalRows, nullptr);

        for (bool use_q8 : {false, true}) {
            auto run_one = [&](bool use_batch, const float* q_ptr, int r0, int64_t pos, int n, bool whole,
                               float* out_ptr, float* ml_ptr) {
                const uint16_t* k16 = use_q8 ? nullptr : (d_k16 + static_cast<size_t>(r0) * kv_row);
                const uint16_t* v16 = use_q8 ? nullptr : (d_v16 + static_cast<size_t>(r0) * kv_row);
                const Kvq8 kq = use_q8 ? Kvq8{d_kc + static_cast<size_t>(r0) * kv_row,
                                              d_ks + static_cast<size_t>(r0) * s_row} : Kvq8{};
                const Kvq8 vq = use_q8 ? Kvq8{d_vc + static_cast<size_t>(r0) * kv_row,
                                              d_vs + static_cast<size_t>(r0) * s_row} : Kvq8{};
                if (use_batch) {
                    attend_batch(nullptr, q_ptr, k16, v16, pos, n, nullptr, 0, nullptr, out_ptr,
                                 D, Hq, Hk, scale, nullptr, 0, 0, whole, kq, vq,
                                 nullptr, nullptr, 0, nullptr, ml_ptr);
                } else {
                    attend(q_ptr, k16, v16, pos, n, nullptr, n, out_ptr,
                           D, Hq, Hk, scale, nullptr, 0, 0, whole, nullptr, 0, 0,
                           kq, vq, nullptr, 0, ml_ptr);
                }
            };

            // (a) Split attend() (n=8 < 32 -> poly_attention + poly_attention_join)
            // (b) Non-split attend() (n=40 >= 32 -> poly_attention)
            // (c) Flash attend_batch() (n=40, optimize=true -> poly_flash_g_*)
            // (d) Flash attend_batch() spanning chunk boundary (n=128 at pos=448 -> [448..576), optimize=true)
            // (e) Non-flash attend_batch() fallback (n=40, optimize=false -> attend(..., ml_out))
            struct Case { bool batch; bool opt; int n; int64_t pos; const char* tag; };
            const Case cases[] = {
                {false, false, 8,   kTotalRows - 8,  "attend_split"},
                {false, false, 40,  kTotalRows - 40, "attend_nonsplit"},
                {true,  true,  40,  kTotalRows - 40, "attend_batch_flash"},
                {true,  true,  128, 448,             "attend_batch_flash_span"},
                {true,  false, 40,  kTotalRows - 40, "attend_batch_fallback"},
            };

            const bool prev_opt = gpu::metal::optimize();
            for (const Case& c : cases) {
                gpu::metal::set_optimize(c.opt);
                const size_t n_vals = static_cast<size_t>(c.n) * q_row;
                run_one(c.batch, d_q, 0, c.pos, c.n, false, d_ref, nullptr);

                const int64_t total = c.pos + c.n;
                for (int p = 0; p < 3; ++p) {
                    const int r0 = kCuts[p];
                    if (r0 >= total) break;
                    const int m = static_cast<int>(std::min<int64_t>(total - r0, kCuts[p + 1] - r0));
                    const bool first_piece = (p == 0);
                    const int t0 = static_cast<int>(std::clamp<int64_t>(r0 - c.pos, 0, c.n));
                    const int t1 = static_cast<int>(std::clamp<int64_t>(r0 + m - c.pos, 0, c.n));
                    const int n_causal = t1 - t0;
                    const int n_full = c.n - t1;
                    if (n_causal > 0) {
                        float* dst_o  = first_piece ? (d_acc + static_cast<size_t>(t0) * q_row) : d_piece;
                        float* dst_ml = first_piece ? (d_acc_ml + 2 * static_cast<size_t>(t0) * Hq) : d_piece_ml;
                        run_one(c.batch, d_q + static_cast<size_t>(t0) * q_row, r0, (c.pos + t0) - r0,
                                n_causal, false, dst_o, dst_ml);
                        if (!first_piece) {
                            merge_attn_piece(d_acc + static_cast<size_t>(t0) * q_row,
                                             d_acc_ml + 2 * static_cast<size_t>(t0) * Hq,
                                             d_piece, d_piece_ml, n_causal, Hq, D, nullptr);
                        }
                    }
                    if (n_full > 0) {
                        float* dst_o  = first_piece ? (d_acc + static_cast<size_t>(t1) * q_row) : d_piece;
                        float* dst_ml = first_piece ? (d_acc_ml + 2 * static_cast<size_t>(t1) * Hq) : d_piece_ml;
                        run_one(c.batch, d_q + static_cast<size_t>(t1) * q_row, r0,
                                static_cast<int64_t>(m) - n_full, n_full, true, dst_o, dst_ml);
                        if (!first_piece) {
                            merge_attn_piece(d_acc + static_cast<size_t>(t1) * q_row,
                                             d_acc_ml + 2 * static_cast<size_t>(t1) * Hq,
                                             d_piece, d_piece_ml, n_full, Hq, D, nullptr);
                        }
                    }
                }
                check_gpu(gpu::device_synchronize(), "t8 sync");
                std::vector<float> h_ref(n_vals), h_acc(n_vals);
                check_gpu(gpu::memcpy_sync(h_ref.data(), d_ref, n_vals * sizeof(float), gpu::kDeviceToHost), "t8 d2h ref");
                check_gpu(gpu::memcpy_sync(h_acc.data(), d_acc, n_vals * sizeof(float), gpu::kDeviceToHost), "t8 d2h acc");

                float max_diff = 0.0f;
                bool any_nan = false;
                for (size_t i = 0; i < n_vals; ++i) {
                    if (!std::isfinite(h_acc[i])) any_nan = true;
                    max_diff = std::max(max_diff, std::fabs(h_acc[i] - h_ref[i]));
                }
                if (any_nan || max_diff >= 1e-3f) {
                    std::fprintf(stderr, "  t8 mismatch D=%d q8=%d case=%s max_diff=%.6e nan=%d\n",
                                 D, use_q8 ? 1 : 0, c.tag, max_diff, any_nan ? 1 : 0);
                }
                expect_true(!any_nan && max_diff < 1e-3f, "chunked ml_out + merge_attn_piece matches full attention (< 1e-3)");
            }

            // Empty-key piece sentinel check: whole=true with pos=-n -> hi = -1 < lo = 0 -> [-INFINITY, 0.0f], out=0.0f
            gpu::metal::set_optimize(true);
            for (bool use_batch : {false, true}) {
                const int n_emp = 8;
                run_one(use_batch, d_q, 0, -n_emp, n_emp, true, d_piece, d_piece_ml);
                check_gpu(gpu::device_synchronize(), "t8 empty sync");
                std::vector<float> emp_o(static_cast<size_t>(n_emp) * q_row);
                std::vector<float> emp_ml(static_cast<size_t>(n_emp) * Hq * 2);
                check_gpu(gpu::memcpy_sync(emp_o.data(), d_piece, emp_o.size() * sizeof(float), gpu::kDeviceToHost), "t8 emp o");
                check_gpu(gpu::memcpy_sync(emp_ml.data(), d_piece_ml, emp_ml.size() * sizeof(float), gpu::kDeviceToHost), "t8 emp ml");
                bool emp_ok = true;
                for (float v : emp_o) if (v != 0.0f) emp_ok = false;
                for (size_t i = 0; i < emp_ml.size(); i += 2) {
                    if (!(std::isinf(emp_ml[i]) && emp_ml[i] < 0.0f) || emp_ml[i + 1] != 0.0f) emp_ok = false;
                }
                expect_true(emp_ok, "empty-key attention piece emits out=0 and ml=[-INFINITY, 0]");
            }
            gpu::metal::set_optimize(prev_opt);
        }

        gpu::free_device(d_piece_ml);
        gpu::free_device(d_acc_ml);
        gpu::free_device(d_piece);
        gpu::free_device(d_acc);
        gpu::free_device(d_ref);
        gpu::free_device(d_vs);
        gpu::free_device(d_ks);
        gpu::free_device(d_vc);
        gpu::free_device(d_kc);
        gpu::free_device(d_v16);
        gpu::free_device(d_k16);
        gpu::free_device(d_q);
        gpu::free_device(d_vf);
        gpu::free_device(d_kf);
    }
}

void test_qsa_external_scores_and_summary_first_layer() {
    std::printf("[T11] basinkv_qsa_reduce_blocks + submit_select_from_scores + summary_first_layer\n");
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t11 stream_create");

    // (a) basinkv_qsa_reduce_blocks parity (ratio=4 with partial tail + stride padding, and ratio=1)
    {
        const int32_t Hk = 2, n_qsa = 27, n_out = 7, out_stride = 10;
        std::vector<float> h_qsa(n_qsa);
        for (int i = 0; i < n_qsa; ++i) h_qsa[i] = std::sin(0.73f * i) * 5.0f - 0.5f;
        float *d_qsa = nullptr, *d_out = nullptr;
        check_gpu(gpu::malloc_device(&d_qsa, size_t(n_qsa) * sizeof(float)), "t11 d_qsa");
        check_gpu(gpu::malloc_device(&d_out, size_t(Hk) * out_stride * sizeof(float)), "t11 d_out");
        check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), size_t(n_qsa) * sizeof(float), gpu::kHostToDevice), "t11 h2d qsa");

        basinkv_qsa_reduce_blocks(d_qsa, n_qsa, d_out, n_out, out_stride, 4, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t11 sync r4");
        std::vector<float> got(size_t(Hk) * out_stride);
        check_gpu(gpu::memcpy_sync(got.data(), d_out, got.size() * sizeof(float), gpu::kDeviceToHost), "t11 d2h r4");
        for (int b = 0; b < n_out; ++b) {
            float ref = -std::numeric_limits<float>::infinity();
            for (int i = b * 4; i < std::min(n_qsa, b * 4 + 4); ++i) ref = std::max(ref, h_qsa[i]);
            for (int h = 0; h < Hk; ++h) {
                expect_true(got[size_t(h) * out_stride + b] == ref, "qsa_reduce ratio=4 exact match");
            }
        }

        basinkv_qsa_reduce_blocks(d_qsa, n_out, d_out, n_out, out_stride, 1, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t11 sync r1");
        check_gpu(gpu::memcpy_sync(got.data(), d_out, got.size() * sizeof(float), gpu::kDeviceToHost), "t11 d2h r1");
        for (int b = 0; b < n_out; ++b) {
            for (int h = 0; h < Hk; ++h) {
                expect_true(got[size_t(h) * out_stride + b] == h_qsa[b], "qsa_reduce ratio=1 exact match");
            }
        }
        gpu::free_device(d_out);
        gpu::free_device(d_qsa);
    }

    // (b) submit_select_from_scores + summary_first_layer across both Quest INT8 and SphereIndex INT4
    for (BasinIndexMode imode : {BasinIndexMode::kQuestInt8, BasinIndexMode::kSphereInt4}) {
        BasinKvConfig cfg;
        cfg.n_layers = 3;
        cfg.n_head_q = 4;
        cfg.n_head_kv = 2;
        cfg.head_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 4;
        cfg.local_blocks = 4;   // W = 10 -> 160 resident tokens
        cfg.max_seq_len = 512;  // M = 32 blocks
        cfg.transfer_cap = 2;
        cfg.index_mode = imode;
        cfg.host_quant = (imode == BasinIndexMode::kSphereInt4) ? BasinHostQuant::kWhtInt4 : BasinHostQuant::kInt8;
        cfg.summary_first_layer = 2;  // layers 0 & 1 skip summary; layer 2 owns summary

        BasinKvConfig cfg_full = cfg;
        cfg_full.summary_first_layer = 0;
        const auto fp_full = basinkv_estimate_footprint(cfg_full);
        const auto fp_part = basinkv_estimate_footprint(cfg);
        const size_t shared_signs = (imode == BasinIndexMode::kSphereInt4) ? size_t(cfg.head_dim) * sizeof(float) : 0u;
        expect_true((fp_part.gpu_index_bytes - shared_signs) * 3 == (fp_full.gpu_index_bytes - shared_signs),
                    "summary_first_layer=2 of 3 charges exactly 1/3 per-layer gpu_index_bytes");

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
        const int32_t M = cfg.max_blocks();
        const int32_t prefill_n = 320;  // 20 blocks (> 10 resident blocks -> cold blocks [2..15])
        const int32_t decode_n = 18;    // crosses a block boundary (320 -> 338)
        std::mt19937 rng(imode == BasinIndexMode::kQuestInt8 ? 111 : 222);
        std::normal_distribution<float> nd(0.0f, 0.4f);
        std::vector<float> h_k(size_t(prefill_n + decode_n) * Hk * D);
        std::vector<float> h_v(size_t(prefill_n + decode_n) * Hk * D);
        std::vector<float> h_q(size_t(Hq) * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *dk = nullptr, *dv = nullptr, *dq = nullptr, *d_caller_scores = nullptr, *d_qsa = nullptr;
        check_gpu(gpu::malloc_device(&dk, h_k.size() * sizeof(float)), "t11 dk");
        check_gpu(gpu::malloc_device(&dv, h_v.size() * sizeof(float)), "t11 dv");
        check_gpu(gpu::malloc_device(&dq, h_q.size() * sizeof(float)), "t11 dq");
        check_gpu(gpu::malloc_device(&d_caller_scores, size_t(Hk) * M * sizeof(float)), "t11 caller_scores");
        const int32_t n_qsa_blks = M * 4;
        check_gpu(gpu::malloc_device(&d_qsa, size_t(n_qsa_blks) * sizeof(float)), "t11 d_qsa_pool");
        check_gpu(gpu::memcpy_sync(dk, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t11 h2d k");
        check_gpu(gpu::memcpy_sync(dv, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t11 h2d v");
        check_gpu(gpu::memcpy_sync(dq, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t11 h2d q");

        for (int l = 0; l < cfg.n_layers; ++l) {
            pool.append_prefill_chunk_f32(l, dk, dv, 0, prefill_n, st);
            for (int p = prefill_n; p < prefill_n + decode_n; ++p) {
                pool.append_decode_token_f32(l, dk + size_t(p) * Hk * D, dv + size_t(p) * Hk * D, p, st);
            }
        }
        check_gpu(gpu::stream_synchronize(st), "t11 prefill+decode sync");

        // Layers 0 & 1 have no summary: submit_lookahead_f32 is a safe no-op, score/read_* throw.
        pool.submit_lookahead_f32(0, dq, st);
        check_gpu(gpu::stream_synchronize(st), "t11 noop lookahead sync");
        expect_true(pool.read_admitted_count(0, st) == 0, "summaryless layer submit_lookahead_f32 admits 0");
        expect_throws([&] { pool.score_layer_f32(0, dq, d_caller_scores, st); },
                      "score_layer_f32 throws on layer < summary_first_layer");
        if (imode == BasinIndexMode::kQuestInt8) {
            std::vector<int8_t> kmn, kmx; std::vector<float> smn, smx;
            expect_throws([&] { pool.read_quest_index(0, kmn, kmx, smn, smx, st); },
                          "read_quest_index throws on layer < summary_first_layer");
            pool.read_quest_index(2, kmn, kmx, smn, smx, st);
            expect_true(kmn.size() == size_t(Hk) * M * D, "layer >= summary_first_layer keeps Quest index");
        } else {
            std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rad;
            expect_throws([&] { pool.read_sphere_index(1, pk, sc, rad, st); },
                          "read_sphere_index throws on layer < summary_first_layer");
            pool.read_sphere_index(2, pk, sc, rad, st);
            expect_true(pk.size() == size_t(Hk) * M * (D / 2), "layer >= summary_first_layer keeps Sphere index");
        }
        // Layer 2 owns a summary and still scores normally.
        pool.score_layer_f32(2, dq, d_caller_scores, st);
        check_gpu(gpu::stream_synchronize(st), "t11 layer2 score sync");

        // Drive layer 0 via basinkv_qsa_reduce_blocks + submit_select_from_scores, boosting cold block 5.
        std::vector<float> h_qsa(n_qsa_blks, -10.0f);
        h_qsa[5 * 4 + 2] = 100.0f;  // block 5 highest score
        check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), gpu::kHostToDevice), "t11 qsa h2d");
        float* scores_dst = d_caller_scores;
        basinkv_qsa_reduce_blocks(d_qsa, n_qsa_blks, scores_dst, M, M, 4, Hk, st);
        pool.submit_select_from_scores(0, scores_dst, st, 2);
        check_gpu(gpu::stream_synchronize(st), "t11 select sync");

        expect_true(pool.read_admitted_count(0, st) >= uint64_t(Hk), "submit_select_from_scores admitted block 5");
        std::vector<int32_t> g2c, c2g;
        pool.read_page_tables(0, g2c, c2g, st);
        for (int h = 0; h < Hk; ++h) {
            const int32_t slot = c2g[size_t(h) * M + 5];
            expect_true(slot >= cfg.sink_blocks && slot < cfg.local_slot_start(),
                        "cold block 5 admitted into sparse slot");
        }
        verify_page_table_invariants(pool, 0, "t11_after_qsa_select");

        // A rebind alone updates both page tables. Check the actual gathered K and V too.
        const size_t block = size_t(cfg.block_size) * Hk * D;
        uint16_t *mk = nullptr, *mv = nullptr;
        check_gpu(gpu::malloc_device(&mk, block * sizeof(uint16_t)), "t11 mk");
        check_gpu(gpu::malloc_device(&mv, block * sizeof(uint16_t)), "t11 mv");
        pool.materialize_range_f16(0, 5 * cfg.block_size, cfg.block_size, mk, mv, st);
        check_gpu(gpu::stream_synchronize(st), "t11 materialize sync");
        for (bool key : {true, false}) {
            std::vector<uint16_t> ref(block), hot(block);
            check_gpu(gpu::memcpy_sync(ref.data(), key ? mk : mv, block * sizeof(uint16_t),
                                       gpu::kDeviceToHost), "t11 reference block");
            for (int h = 0; h < Hk; ++h) {
                const int slot = c2g[size_t(h) * M + 5];
                if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) continue;
                auto* base = key ? pool.hot_k(0) : pool.hot_v(0);
                check_gpu(gpu::memcpy_sync(hot.data(), base + slot * block, block * sizeof(uint16_t),
                                           gpu::kDeviceToHost), "t11 hot block");
                for (int r = 0; r < cfg.block_size; ++r) {
                    const size_t off = size_t(r * Hk + h) * D;
                    expect_true(std::equal(ref.begin() + off, ref.begin() + off + D, hot.begin() + off),
                                "t11 external select fetches the requested archive rows");
                }
            }
        }
        gpu::free_device(mk);
        gpu::free_device(mv);

        // Truncation & reset on summaryless layer must also succeed cleanly.
        pool.truncate_layer(0, 200, st);
        verify_page_table_invariants(pool, 0, "t11_after_truncate");
        pool.reset_all(st);
        check_gpu(gpu::stream_synchronize(st), "t11 reset sync");

        gpu::free_device(d_qsa);
        gpu::free_device(d_caller_scores);
        gpu::free_device(dq);
        gpu::free_device(dv);
        gpu::free_device(dk);
    }
    check_gpu(gpu::stream_destroy(st), "t11 stream_destroy");
}

// Native archive fork cases from #657 (e90b5f94c325). QSA uses a separate Atomic interface.
void test_pad_zeros_and_copy_from() {
    std::printf("[T12] pad_zeros_to() & copy_from() (Quest INT8 + SphereIndex INT4)...\n");
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t12 stream_create");

    for (int mode_i = 0; mode_i < 2; ++mode_i) {
        BasinKvConfig cfg;
        cfg.n_layers = 2;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;    // W = 16 -> 256 resident tokens
        cfg.max_seq_len = 1024;
        cfg.transfer_cap = 4;
        cfg.index_mode = (mode_i == 0) ? BasinIndexMode::kQuestInt8 : BasinIndexMode::kSphereInt4;
        cfg.host_quant = (mode_i == 0) ? BasinHostQuant::kInt8 : BasinHostQuant::kWhtInt4;

        BasinKvPool src_pool, dst_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);

        const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D, q_stride = Hq * D;
        const int32_t prefill_n = 300;   // > 256 (sparse steady state, open tail = 12)
        const int32_t pre_fork_dec = 6;  // crosses block 19 boundary at 304 -> 306
        const int32_t post_fork_dec = 20;
        const int32_t fork_len = prefill_n + pre_fork_dec;
        const int32_t total_n = fork_len + post_fork_dec;

        std::mt19937 rng(90901u + static_cast<unsigned>(mode_i * 2));
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(pre_fork_dec + post_fork_dec) * q_stride);
        for (float& x : h_k) x = ud(rng);
        for (float& x : h_v) x = ud(rng);
        for (float& x : h_q) x = ud(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out_s = nullptr, *d_out_d = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t12 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t12 dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t12 dq");
        check_gpu(gpu::malloc_device(&d_out_s, static_cast<size_t>(q_stride) * sizeof(float)), "t12 douts");
        check_gpu(gpu::malloc_device(&d_out_d, static_cast<size_t>(q_stride) * sizeof(float)), "t12 doutd");
        check_gpu(gpu::malloc_device(&d_mk_s, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mks");
        check_gpu(gpu::malloc_device(&d_mv_s, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mvs");
        check_gpu(gpu::malloc_device(&d_mk_d, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mkd");
        check_gpu(gpu::malloc_device(&d_mv_d, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mvd");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t12 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t12 h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t12 h2d q");

        // (a) pad_zeros_to(): partial block -> full/open short context -> long sparse steady state
        const int32_t seed_n = 20;
        src_pool.append_prefill_chunk_f32(1, d_k, d_v, 0, seed_n, st);
        src_pool.pad_zeros_to(1, 50, st);
        expect_true(src_pool.seq_len(1) == 50, "t12 pad_zeros_to advances seq_len to 50");
        verify_page_table_invariants(src_pool, 1, "t12_pad_short");
        src_pool.pad_zeros_to(1, prefill_n, st);
        expect_true(src_pool.seq_len(1) == prefill_n, "t12 pad_zeros_to advances seq_len to 300 (sparse)");
        verify_page_table_invariants(src_pool, 1, "t12_pad_long");
        // No-op when already >= target
        src_pool.pad_zeros_to(1, 100, st);
        expect_true(src_pool.seq_len(1) == prefill_n, "t12 pad_zeros_to <= seq_len is a no-op");
        // Out-of-range throws
        expect_throws([&] { src_pool.pad_zeros_to(1, -1, st); }, "t12 pad_zeros_to negative throws");
        expect_throws([&] { src_pool.pad_zeros_to(1, cfg.max_seq_len + 1, st); },
                      "t12 pad_zeros_to > max_seq_len throws");

        // Verify padded rows [seed_n .. prefill_n) materialize as exact FP16 zero
        src_pool.materialize_range_f16(1, 0, prefill_n, d_mk_s, d_mv_s, st);
        check_gpu(gpu::stream_synchronize(st), "t12 pad mat sync");
        std::vector<uint16_t> h_pad_k(static_cast<size_t>(prefill_n) * kv_stride);
        std::vector<uint16_t> h_pad_v(h_pad_k.size());
        check_gpu(gpu::memcpy_sync(h_pad_k.data(), d_mk_s, h_pad_k.size() * sizeof(uint16_t), gpu::kDeviceToHost),
                  "t12 pad mat k");
        check_gpu(gpu::memcpy_sync(h_pad_v.data(), d_mv_s, h_pad_v.size() * sizeof(uint16_t), gpu::kDeviceToHost),
                  "t12 pad mat v");
        bool pad_all_zero = true;
        for (size_t idx = static_cast<size_t>(seed_n) * kv_stride; idx < h_pad_k.size(); ++idx) {
            if (f16_bits_to_f32(h_pad_k[idx]) != 0.0f || f16_bits_to_f32(h_pad_v[idx]) != 0.0f) {
                pad_all_zero = false;
                break;
            }
        }
        expect_true(pad_all_zero, "t12 pad_zeros_to rows materialize as exact zero");

        // Also exercise pad_zeros_to on layer 0, then reset & prefill
        src_pool.pad_zeros_to(0, 35, st);
        expect_true(src_pool.seq_len(0) == 35, "t12 pad_zeros_to works on layer 0");
        // copy_from with empty layer check: reset layer 0 before copying into populated dst_pool
        dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 24, st);
        src_pool.reset_layer(0, st);
        dst_pool.copy_from(src_pool, st);
        expect_true(dst_pool.seq_len(0) == 0 && dst_pool.seq_len(1) == prefill_n,
                    "t12 copy_from resets empty layers and clones non-empty layers");

        // (b) Full multi-sequence fork & decode parity
        src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
        for (int32_t s = 0; s < pre_fork_dec; ++s) {
            const int32_t pos = prefill_n + s;
            const float* k_row = d_k + static_cast<size_t>(pos) * kv_stride;
            const float* v_row = d_v + static_cast<size_t>(pos) * kv_stride;
            const float* q_row = d_q + static_cast<size_t>(s) * q_stride;
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                src_pool.append_decode_token_f32(l, k_row, v_row, pos, st);
                src_pool.submit_lookahead_f32(l, q_row, st);
            }
        }
        check_gpu(gpu::stream_synchronize(st), "t12 pre-fork sync");

        // Self-copy must be a no-op
        src_pool.copy_from(src_pool, st);
        expect_true(src_pool.seq_len(0) == fork_len && src_pool.seq_len(1) == fork_len,
                    "t12 self copy_from preserves seq_len");

        // Clone src_pool -> dst_pool mid-stream
        dst_pool.copy_from(src_pool, st);
        expect_true(dst_pool.seq_len(0) == fork_len && dst_pool.seq_len(1) == fork_len,
                    "t12 copy_from preserves exact seq_len across layers");
        verify_page_table_invariants(dst_pool, 0, "t12_dst_after_copy_l0");
        verify_page_table_invariants(dst_pool, 1, "t12_dst_after_copy_l1");

        // Bit-exact materialized FP16 KV across both layers
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            src_pool.materialize_range_f16(l, 0, fork_len, d_mk_s, d_mv_s, st);
            dst_pool.materialize_range_f16(l, 0, fork_len, d_mk_d, d_mv_d, st);
            check_gpu(gpu::stream_synchronize(st), "t12 mat sync");
            std::vector<uint16_t> h_mks(static_cast<size_t>(fork_len) * kv_stride), h_mkd(h_mks.size());
            std::vector<uint16_t> h_mvs(h_mks.size()), h_mvd(h_mks.size());
            check_gpu(gpu::memcpy_sync(h_mks.data(), d_mk_s, h_mks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mks");
            check_gpu(gpu::memcpy_sync(h_mkd.data(), d_mk_d, h_mkd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mkd");
            check_gpu(gpu::memcpy_sync(h_mvs.data(), d_mv_s, h_mvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mvs");
            check_gpu(gpu::memcpy_sync(h_mvd.data(), d_mv_d, h_mvd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mvd");
            expect_true(h_mks == h_mkd && h_mvs == h_mvd,
                        "t12 copy_from reproduces bit-exact materialized FP16 KV across flushed + open tail");
        }

        // Verify summary index exact parity on summary-bearing layer 1
        if (cfg.index_mode == BasinIndexMode::kQuestInt8) {
            std::vector<int8_t> smn, smx, dmn, dmx;
            std::vector<float> ssmn, ssmx, dsmn, dsmx;
            src_pool.read_quest_index(1, smn, smx, ssmn, ssmx, st);
            dst_pool.read_quest_index(1, dmn, dmx, dsmn, dsmx, st);
            expect_true(smn == dmn && smx == dmx && ssmn == dsmn && ssmx == dsmx,
                        "t12 copy_from preserves exact Quest INT8 index");
        } else {
            std::vector<uint8_t> spk, dpk;
            std::vector<float> ssc, dsc;
            std::vector<uint16_t> srad, drad;
            src_pool.read_sphere_index(1, spk, ssc, srad, st);
            dst_pool.read_sphere_index(1, dpk, dsc, drad, st);
            expect_true(spk == dpk && ssc == dsc && srad == drad,
                        "t12 copy_from preserves exact SphereIndex INT4 index");
        }

        // Advance both pools with identical decode tokens across another block boundary -> bit-exact attention
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> os(q_stride), od(q_stride);
        for (int32_t s = 0; s < post_fork_dec; ++s) {
            const int32_t pos = fork_len + s;
            const float* k_row = d_k + static_cast<size_t>(pos) * kv_stride;
            const float* v_row = d_v + static_cast<size_t>(pos) * kv_stride;
            const float* q_row = d_q + static_cast<size_t>(pre_fork_dec + s) * q_stride;

            src_pool.append_decode_token_f32(1, k_row, v_row, pos, st);
            attend(q_row, src_pool.hot_k(1), src_pool.hot_v(1), src_pool.effective_pos(pos), 1,
                   nullptr, 1, d_out_s, D, Hq, Hk, scale, st);
            src_pool.submit_lookahead_f32(1, q_row, st);

            dst_pool.append_decode_token_f32(1, k_row, v_row, pos, st);
            attend(q_row, dst_pool.hot_k(1), dst_pool.hot_v(1), dst_pool.effective_pos(pos), 1,
                   nullptr, 1, d_out_d, D, Hq, Hk, scale, st);
            dst_pool.submit_lookahead_f32(1, q_row, st);

            check_gpu(gpu::stream_synchronize(st), "t12 step sync");
            check_gpu(gpu::memcpy_sync(os.data(), d_out_s, os.size() * sizeof(float), gpu::kDeviceToHost), "t12 os");
            check_gpu(gpu::memcpy_sync(od.data(), d_out_d, od.size() * sizeof(float), gpu::kDeviceToHost), "t12 od");
            expect_true(std::equal(os.begin(), os.end(), od.begin(), [](float a, float b) {
                return std::isfinite(a) && std::isfinite(b) && a == b;
            }), "t12 finite matching attention outputs");
            expect_true(std::memcmp(os.data(), od.data(), os.size() * sizeof(float)) == 0,
                        "t12 cloned pool produces bit-exact decode outputs across block boundaries");
        }

        // Equal slab sizes can still have incompatible logical slots or transforms.
        BasinKvConfig bad = cfg;
        --bad.sparse_blocks;
        ++bad.local_blocks;
        BasinKvPool incompatible;
        incompatible.init(bad);
        expect_throws([&] { incompatible.copy_from(src_pool, st); }, "t12 mismatched local window");
        if (mode_i == 1) {
            bad = cfg;
            ++bad.wht_seed;
            incompatible.init(bad);
            expect_throws([&] { incompatible.copy_from(src_pool, st); }, "t12 mismatched WHT seed");
        }
        BasinKvPool uninit_pool;
        expect_throws([&] { uninit_pool.copy_from(src_pool, st); },
                      "t12 copy_from rejects uninitialized destination pool");

        // Mutating dst_pool (reset) must not affect src_pool
        dst_pool.reset_all(st);
        check_gpu(gpu::stream_synchronize(st), "t12 dst reset sync");
        expect_true(dst_pool.seq_len(1) == 0 && src_pool.seq_len(1) == total_n,
                    "t12 resetting dst_pool leaves src_pool intact");

        gpu::free_device(d_mv_d);
        gpu::free_device(d_mk_d);
        gpu::free_device(d_mv_s);
        gpu::free_device(d_mk_s);
        gpu::free_device(d_out_d);
        gpu::free_device(d_out_s);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
    check_gpu(gpu::stream_destroy(st), "t12 stream_destroy");
}

// #653 verification for Metal Q8_0 hot rows.
void test_q8_hot_short_context_parity() {
    std::printf("[T21] Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend/attend_batch...\n");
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
        f16_cfg.local_blocks = 4; // 256 resident tokens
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
        const int32_t total = n_prefill + n_decode; // 192 <= 256 resident

        std::mt19937 rng(2600 + D);
        std::normal_distribution<float> nd(0.0f, 0.9f);
        std::vector<float> h_k(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(total) * hq_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        float *d_ob = nullptr, *d_or = nullptr, *d_odb = nullptr, *d_odr = nullptr;
        int8_t *d_rk = nullptr, *d_rv = nullptr;
        uint16_t *d_rks = nullptr, *d_rvs = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t21 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t21 dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t21 dq");
        check_gpu(gpu::malloc_device(&d_ob, static_cast<size_t>(n_prefill) * hq_stride * sizeof(float)), "t21 ob");
        check_gpu(gpu::malloc_device(&d_or, static_cast<size_t>(n_prefill) * hq_stride * sizeof(float)), "t21 or");
        check_gpu(gpu::malloc_device(&d_odb, hq_stride * sizeof(float)), "t21 odb");
        check_gpu(gpu::malloc_device(&d_odr, hq_stride * sizeof(float)), "t21 odr");
        check_gpu(gpu::malloc_device(&d_rk, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rk");
        check_gpu(gpu::malloc_device(&d_rv, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rv");
        check_gpu(gpu::malloc_device(&d_rks, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rks");
        check_gpu(gpu::malloc_device(&d_rvs, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rvs");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d q");

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const Kvq8 bkv_k{pool.hot_k_q8(0), pool.hot_k_scale(0), kv_stride};
        const Kvq8 bkv_v{pool.hot_v_q8(0), pool.hot_v_scale(0), kv_stride};
        const Kvq8 ref_k{d_rk, d_rks, kv_stride};
        const Kvq8 ref_v{d_rv, d_rvs, kv_stride};

        // 1) Prefill chunk [0..160) + attend_batch(Kvq8)
        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, n_prefill);
        store_q8(d_k, d_rk, d_rks, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        store_q8(d_v, d_rv, d_rvs, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        attend_batch(nullptr, d_q, nullptr, nullptr, 0, n_prefill, nullptr, 0, nullptr, d_ob, D, Hq, Hk, scale,
                     nullptr, 0, 0, false, bkv_k, bkv_v);
        attend_batch(nullptr, d_q, nullptr, nullptr, 0, n_prefill, nullptr, 0, nullptr, d_or, D, Hq, Hk, scale,
                     nullptr, 0, 0, false, ref_k, ref_v);

        // 2) Single-token decode [160..192) + attend(Kvq8)
        for (int32_t pos = n_prefill; pos < total; ++pos) {
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            pool.append_decode_token_f32(0, d_k + off, d_v + off, pos);
            store_q8(d_k + off, d_rk, d_rks, static_cast<int>(kv_stride), pos, 1, nullptr);
            store_q8(d_v + off, d_rv, d_rvs, static_cast<int>(kv_stride), pos, 1, nullptr);
        }
        const float* dq_last = d_q + static_cast<size_t>(total - 1) * hq_stride;
        attend(dq_last, nullptr, nullptr, total - 1, 1, nullptr, 1, d_odb, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, bkv_k, bkv_v);
        attend(dq_last, nullptr, nullptr, total - 1, 1, nullptr, 1, d_odr, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, ref_k, ref_v);
        check_gpu(gpu::device_synchronize(), "t21 sync");

        std::vector<int8_t> bk(static_cast<size_t>(total) * kv_stride), rk(static_cast<size_t>(total) * kv_stride);
        std::vector<int8_t> bv(static_cast<size_t>(total) * kv_stride), rv(static_cast<size_t>(total) * kv_stride);
        std::vector<uint16_t> bks(static_cast<size_t>(total) * sc_stride), rks(static_cast<size_t>(total) * sc_stride);
        std::vector<uint16_t> bvs(static_cast<size_t>(total) * sc_stride), rvs(static_cast<size_t>(total) * sc_stride);
        check_gpu(gpu::memcpy_sync(bk.data(), pool.hot_k_q8(0), bk.size(), gpu::kDeviceToHost), "t21 d2h bk");
        check_gpu(gpu::memcpy_sync(rk.data(), d_rk, rk.size(), gpu::kDeviceToHost), "t21 d2h rk");
        check_gpu(gpu::memcpy_sync(bv.data(), pool.hot_v_q8(0), bv.size(), gpu::kDeviceToHost), "t21 d2h bv");
        check_gpu(gpu::memcpy_sync(rv.data(), d_rv, rv.size(), gpu::kDeviceToHost), "t21 d2h rv");
        check_gpu(gpu::memcpy_sync(bks.data(), pool.hot_k_scale(0), bks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h bks");
        check_gpu(gpu::memcpy_sync(rks.data(), d_rks, rks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h rks");
        check_gpu(gpu::memcpy_sync(bvs.data(), pool.hot_v_scale(0), bvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h bvs");
        check_gpu(gpu::memcpy_sync(rvs.data(), d_rvs, rvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h rvs");
        expect_true(bks == rks && bvs == rvs, "t21 Q8_0 hot scales bit-identical to dense store_q8");
        int max_cd = 0;
        for (size_t i = 0; i < bk.size(); ++i) {
            max_cd = std::max(max_cd, std::abs(static_cast<int>(bk[i]) - static_cast<int>(rk[i])));
            max_cd = std::max(max_cd, std::abs(static_cast<int>(bv[i]) - static_cast<int>(rv[i])));
        }
        expect_true(max_cd <= 1, "t21 Q8_0 hot codes match dense store_q8 within <= 1 LSB");

        std::vector<float> ob(static_cast<size_t>(n_prefill) * hq_stride), or_(static_cast<size_t>(n_prefill) * hq_stride);
        std::vector<float> odb(hq_stride), odr(hq_stride);
        check_gpu(gpu::memcpy_sync(ob.data(), d_ob, ob.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h ob");
        check_gpu(gpu::memcpy_sync(or_.data(), d_or, or_.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h or");
        check_gpu(gpu::memcpy_sync(odb.data(), d_odb, odb.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h odb");
        check_gpu(gpu::memcpy_sync(odr.data(), d_odr, odr.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h odr");
        float max_batch_diff = 0.0f, max_dec_diff = 0.0f;
        for (size_t i = 0; i < ob.size(); ++i) max_batch_diff = std::max(max_batch_diff, std::fabs(ob[i] - or_[i]));
        for (size_t i = 0; i < odb.size(); ++i) max_dec_diff = std::max(max_dec_diff, std::fabs(odb[i] - odr[i]));
        expect_true(max_batch_diff < 5e-3f, "t21 attend_batch(Kvq8) matches dense store_q8");
        expect_true(max_dec_diff < 5e-3f, "t21 decode attend(Kvq8) matches dense store_q8");

        gpu::free_device(d_rvs);
        gpu::free_device(d_rks);
        gpu::free_device(d_rv);
        gpu::free_device(d_rk);
        gpu::free_device(d_odr);
        gpu::free_device(d_odb);
        gpu::free_device(d_or);
        gpu::free_device(d_ob);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- [T22] Q8_0 hot slab long-context, copy_from, pad_zeros_to, truncate, Metal graph replay & native snapshots ----
void test_q8_hot_long_graph_copy_and_snapshot(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool force_staged) {
    std::printf("[T22] Q8_0 hot slab long-context + copy/pad/truncate + Metal graph + native snapshots (idx=%s, host=%s, staged=%d)...\n",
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
    // Keep the control on UMA even when exercising staged transfers in the candidate.
    BasinKvConfig control = q8_cfg;
    control.disable_uva = false;
    q8_eager.init(control);
    q8_copy.init(q8_cfg);
    f16_pool.init(f16_cfg);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t22 stream");

    const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv, D = q8_cfg.head_dim, B = q8_cfg.block_size;
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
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
    float *d_og[2]{}, *d_oe[2]{}, *d_of16 = nullptr, *d_sc = nullptr;
    uint16_t *d_mk0 = nullptr, *d_mv0 = nullptr, *d_mk1 = nullptr, *d_mv1 = nullptr;
    long long* d_pos = nullptr;
    for (int32_t l = 0; l < 2; ++l) {
        check_gpu(gpu::malloc_device(&d_q[l], h_q[l].size() * sizeof(float)), "t22 dq");
        check_gpu(gpu::memcpy_sync(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), gpu::kHostToDevice), "t22 h2d q");
        check_gpu(gpu::malloc_device(&d_cq[l], hq_stride * sizeof(float)), "t22 dcq");
        check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t22 dk");
        check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t22 dv");
        check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t22 h2d k");
        check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t22 h2d v");
        check_gpu(gpu::malloc_device(&d_ck[l], kv_stride * sizeof(float)), "t22 dck");
        check_gpu(gpu::malloc_device(&d_cv[l], kv_stride * sizeof(float)), "t22 dcv");
        check_gpu(gpu::malloc_device(&d_og[l], hq_stride * sizeof(float)), "t22 dog");
        check_gpu(gpu::malloc_device(&d_oe[l], hq_stride * sizeof(float)), "t22 doe");
    }
    check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "t22 dpos");
    check_gpu(gpu::malloc_device(&d_of16, hq_stride * sizeof(float)), "t22 dof16");
    check_gpu(gpu::malloc_device(&d_sc, static_cast<size_t>(Hk) * q8_cfg.max_blocks() * sizeof(float)), "t22 dsc");
    check_gpu(gpu::malloc_device(&d_mk0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk0");
    check_gpu(gpu::malloc_device(&d_mv0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv0");
    check_gpu(gpu::malloc_device(&d_mk1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk1");
    check_gpu(gpu::malloc_device(&d_mv1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv1");

    // 1) Two-chunk prefill (199 + 208 = 407) across partial-block seal + resident boundary
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t22 prefill sync");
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
    check_gpu(gpu::stream_synchronize(st), "t22 prefill+lookahead sync");

    std::vector<float> sc_h(static_cast<size_t>(Hk) * q8_cfg.max_blocks());
    check_gpu(gpu::memcpy_sync(sc_h.data(), d_sc, sc_h.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h sc");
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
        attend(d_q[0], nullptr, nullptr, epos, 1, nullptr, 1, d_oe[0], D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
        attend(d_q[0], f16_pool.hot_k(0), f16_pool.hot_v(0), epos, 1, nullptr, 1, d_of16, D, Hq, Hk, scale, st);
        check_gpu(gpu::stream_synchronize(st), "t22 q8 vs f16 attn sync");
        std::vector<float> oq(hq_stride), of(hq_stride);
        check_gpu(gpu::memcpy_sync(oq.data(), d_oe[0], oq.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h oq");
        check_gpu(gpu::memcpy_sync(of.data(), d_of16, of.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h of");
        double dot = 0.0, nq = 0.0, nf = 0.0;
        for (size_t i = 0; i < oq.size(); ++i) {
            dot += static_cast<double>(oq[i]) * static_cast<double>(of[i]);
            nq  += static_cast<double>(oq[i]) * static_cast<double>(oq[i]);
            nf  += static_cast<double>(of[i]) * static_cast<double>(of[i]);
        }
        const double cos_sim = dot / (std::sqrt(nq) * std::sqrt(nf));
        expect_true(cos_sim > 0.999, "t22 long-context sparse Q8_0 hot attention cosine similarity vs FP16 > 0.999");
    }

    // 2) copy_from, truncate_all, pad_zeros_to, reset_all
    q8_copy.copy_from(q8_pool, st);
    check_gpu(gpu::stream_synchronize(st), "t22 copy sync");
    expect_true(q8_copy.seq_len(0) == prefill_open && q8_copy.seq_len(1) == prefill_open,
                "t22 Q8_0 copy_from preserves seq_len across layers");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_copy_l0");
    q8_pool.materialize_range_f16(0, 0, prefill_open, d_mk0, d_mv0, st);
    q8_copy.materialize_range_f16(0, 0, prefill_open, d_mk1, d_mv1, st);
    check_gpu(gpu::stream_synchronize(st), "t22 copy mat sync");
    std::vector<uint16_t> mk0(static_cast<size_t>(prefill_open) * kv_stride), mk1(static_cast<size_t>(prefill_open) * kv_stride);
    std::vector<uint16_t> mv0(static_cast<size_t>(prefill_open) * kv_stride), mv1(static_cast<size_t>(prefill_open) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk0.data(), d_mk0, mk0.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mk0");
    check_gpu(gpu::memcpy_sync(mk1.data(), d_mk1, mk1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mk1");
    check_gpu(gpu::memcpy_sync(mv0.data(), d_mv0, mv0.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mv0");
    check_gpu(gpu::memcpy_sync(mv1.data(), d_mv1, mv1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mv1");
    expect_true(mk0 == mk1 && mv0 == mv1, "t22 Q8_0 copy_from reproduces bit-identical materialized KV");
    expect_throws([&] { f16_pool.copy_from(q8_pool, st); }, "t22 copy_from rejects mismatched hot_quant");

    q8_copy.truncate_all(263, st);
    check_gpu(gpu::stream_synchronize(st), "t22 trunc263 sync");
    expect_true(q8_copy.seq_len(0) == 263, "t22 Q8_0 truncate_all(263)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc263");
    q8_copy.truncate_all(100, st);
    check_gpu(gpu::stream_synchronize(st), "t22 trunc100 sync");
    expect_true(q8_copy.seq_len(0) == 100, "t22 Q8_0 truncate_all(100)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc100");
    q8_copy.pad_zeros_to(0, 280, st);
    check_gpu(gpu::stream_synchronize(st), "t22 pad280 sync");
    expect_true(q8_copy.seq_len(0) == 280, "t22 Q8_0 pad_zeros_to(280) across resident + block boundaries");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_pad280");
    q8_copy.materialize_range_f16(0, 100, 180, d_mk1, d_mv1, st);
    check_gpu(gpu::stream_synchronize(st), "t22 pad mat sync");
    std::vector<uint16_t> pad_k(static_cast<size_t>(180) * kv_stride), pad_v(static_cast<size_t>(180) * kv_stride);
    check_gpu(gpu::memcpy_sync(pad_k.data(), d_mk1, pad_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 padk");
    check_gpu(gpu::memcpy_sync(pad_v.data(), d_mv1, pad_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 padv");
    bool pad_zero_ok = true;
    for (uint16_t h : pad_k) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    for (uint16_t h : pad_v) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    expect_true(pad_zero_ok, "t22 Q8_0 pad_zeros_to produces exact zero materialized rows");
    q8_copy.reset_all(st);
    expect_true(q8_copy.seq_len(0) == 0 && q8_copy.seq_len(1) == 0, "t22 Q8_0 reset_all clears seq_len");

    // 3) 32-step decode across 2 block boundaries (UVA Metal graph replay vs eager; staged eager vs UVA eager)
    float max_step_diff = 0.0f;
    std::vector<float> og(hq_stride), oe(hq_stride);
    if (!force_staged && q8_pool.is_using_uva()) {
        gpu::Graph graph = nullptr;
        gpu::GraphExec exec = nullptr;
        q8_pool.join_all_pending(st);
        check_gpu(gpu::begin_capture(st), "t22 begin capture");
        for (int32_t l = 0; l < 2; ++l) {
            q8_pool.append_decode_token_graph_f32(l, d_ck[l], d_cv[l], d_pos, st);
            const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
            const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
            attend(d_cq[l], nullptr, nullptr, 0, 1, nullptr, 1, d_og[l], D, Hq, Hk, scale, st, 0, 0, false,
                   q8_pool.d_eff_pos(l), q8_cfg.resident_tokens(), 0, kq, vq);
            q8_pool.submit_lookahead_graph_f32(l, d_cq[l], st);
        }
        q8_pool.join_bg_in_capture(st);
        check_gpu(gpu::end_capture(st, &graph), "t22 end capture");
        check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t22 instantiate");
        gpu::graph_destroy(graph);

        for (int32_t step = 0; step < dec_steps; ++step) {
            const long long pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t22 pos");
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_async(d_ck[l], d_k[l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 ck");
                check_gpu(gpu::memcpy_async(d_cv[l], d_v[l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 cv");
                check_gpu(gpu::memcpy_async(d_cq[l], d_q[l] + q_off, hq_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 cq");
            }
            q8_pool.mark_device_state_dirty();
            check_gpu(gpu::graph_launch(exec, st), "t22 graph launch");

            for (int32_t l = 0; l < 2; ++l) {
                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, nullptr, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_gpu(gpu::stream_synchronize(st), "t22 step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_sync(og.data(), d_og[l], og.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h og");
                check_gpu(gpu::memcpy_sync(oe.data(), d_oe[l], oe.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        gpu::graph_exec_destroy(exec);
        q8_pool.sync_host_state(st);
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 Metal graph 32-step decode matches eager Q8_0");
        expect_true(q8_pool.seq_len(0) == total_len && q8_pool.seq_len(1) == total_len,
                    "t22 Q8_0 Metal graph seq_len synced accurately");
        verify_page_table_invariants(q8_pool, 0, "t22_q8_graph_final_l0");

        // 3b) Also verify single captured Metal graph crossing resident boundary (pos=240..287)
        BasinKvPool q8_cross_g, q8_cross_e;
        q8_cross_g.init(q8_cfg);
        q8_cross_e.init(q8_cfg);
        const int32_t pre240 = 240;
        const int32_t cross_steps = 48;
        q8_cross_g.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        q8_cross_e.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        check_gpu(gpu::stream_synchronize(st), "t22 cross pre240 sync");
        q8_cross_g.join_all_pending(st);
        gpu::Graph cg = nullptr;
        gpu::GraphExec cexec = nullptr;
        check_gpu(gpu::begin_capture(st), "t22 cross begin");
        q8_cross_g.append_decode_token_graph_f32(0, d_ck[0], d_cv[0], d_pos, st);
        const Kvq8 ckq{q8_cross_g.hot_k_q8(0), q8_cross_g.hot_k_scale(0), kv_stride};
        const Kvq8 cvq{q8_cross_g.hot_v_q8(0), q8_cross_g.hot_v_scale(0), kv_stride};
        attend(d_cq[0], nullptr, nullptr, 0, 1, nullptr, 1, d_og[0], D, Hq, Hk, scale, st, 0, 0, false,
               q8_cross_g.d_eff_pos(0), q8_cfg.resident_tokens(), 0, ckq, cvq);
        q8_cross_g.submit_lookahead_graph_f32(0, d_cq[0], st);
        q8_cross_g.join_bg_in_capture(st);
        check_gpu(gpu::end_capture(st, &cg), "t22 cross end");
        check_gpu(gpu::graph_instantiate(&cexec, cg, 0), "t22 cross inst");
        gpu::graph_destroy(cg);
        float max_cross_diff = 0.0f;
        for (int32_t step = 0; step < cross_steps; ++step) {
            const long long pos = pre240 + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step % dec_steps) * hq_stride;
            check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t22 cpos");
            check_gpu(gpu::memcpy_async(d_ck[0], d_k[0] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 cck");
            check_gpu(gpu::memcpy_async(d_cv[0], d_v[0] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 ccv");
            check_gpu(gpu::memcpy_async(d_cq[0], d_q[0] + q_off, hq_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 ccq");
            q8_cross_g.mark_device_state_dirty();
            check_gpu(gpu::graph_launch(cexec, st), "t22 claunch");

            q8_cross_e.append_decode_token_f32(0, d_k[0] + kv_off, d_v[0] + kv_off, static_cast<int32_t>(pos), st);
            const Kvq8 ekq{q8_cross_e.hot_k_q8(0), q8_cross_e.hot_k_scale(0), kv_stride};
            const Kvq8 evq{q8_cross_e.hot_v_q8(0), q8_cross_e.hot_v_scale(0), kv_stride};
            attend(d_q[0] + q_off, nullptr, nullptr, q8_cross_e.effective_pos(pos), 1, nullptr, 1, d_oe[0],
                   D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
            q8_cross_e.submit_lookahead_f32(0, d_q[0] + q_off, st);
            check_gpu(gpu::stream_synchronize(st), "t22 cross step sync");
            check_gpu(gpu::memcpy_sync(og.data(), d_og[0], og.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h cog");
            check_gpu(gpu::memcpy_sync(oe.data(), d_oe[0], oe.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h coe");
            for (size_t i = 0; i < og.size(); ++i) max_cross_diff = std::max(max_cross_diff, std::fabs(og[i] - oe[i]));
        }
        gpu::graph_exec_destroy(cexec);
        q8_cross_g.sync_host_state(st);
        expect_true(max_cross_diff < 1e-4f, "t22 Q8_0 Metal graph replay across resident (240->288) + block boundaries matches eager");
        verify_page_table_invariants(q8_cross_g, 0, "t22_q8_cross_final");
    } else if (force_staged) {
        expect_true(!q8_pool.is_using_uva() && q8_eager.is_using_uva(), "t22 staged candidate versus UVA control");
        for (int32_t step = 0; step < dec_steps; ++step) {
            const int64_t pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            for (int32_t l = 0; l < 2; ++l) {
                q8_pool.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_pool.effective_pos(pos), 1, nullptr, 1, d_og[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_pool.submit_lookahead_f32(l, d_q[l] + q_off, st);

                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 ekq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 evq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, nullptr, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_gpu(gpu::stream_synchronize(st), "t22 staged step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_sync(og.data(), d_og[l], og.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h og");
                check_gpu(gpu::memcpy_sync(oe.data(), d_oe[l], oe.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 staged-gather 32-step decode matches reference Q8_0");
    }

    // Atomic snapshots preserve live codes and scales. Only matching hot formats can restore.
    std::vector<uint8_t> archive;
    expect_true(q8_pool.save_packed([&](const void* src, size_t n) {
        const auto* p = static_cast<const uint8_t*>(src);
        archive.insert(archive.end(), p, p + n);
        return true;
    }, st), "t22 save native Q8_0 snapshot");
    expect_true(archive.size() == q8_pool.packed_bytes(total_len), "t22 exact archive size");
    size_t cursor = 0;
    const auto get = [&](void* dst, size_t n) {
        if (n > archive.size() - cursor) return false;
        std::memcpy(dst, archive.data() + cursor, n);
        cursor += n;
        return true;
    };
    expect_true(!f16_pool.restore_packed(archive.size(), get, st, total_len), "t22 FP16 rejects Q8_0 snapshot");
    expect_true(f16_pool.seq_len(0) == prefill_open, "t22 mismatch preserves live FP16 history");
    cursor = 0;
    expect_true(q8_copy.restore_packed(archive.size(), get, st, total_len), "t22 restore native Q8_0 snapshot");
    cursor = 0;
    expect_true(q8_copy.save_packed([&](const void* src, size_t n) {
        if (n > archive.size() - cursor || std::memcmp(src, archive.data() + cursor, n)) return false;
        cursor += n;
        return true;
    }, st) && cursor == archive.size(), "t22 Q8_0 snapshot byte-exact round trip");

    gpu::stream_destroy(st);
    gpu::free_device(d_mv1);
    gpu::free_device(d_mk1);
    gpu::free_device(d_mv0);
    gpu::free_device(d_mk0);
    gpu::free_device(d_sc);
    gpu::free_device(d_of16);
    gpu::free_device(d_pos);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_oe[l]);
        gpu::free_device(d_og[l]);
        gpu::free_device(d_cv[l]);
        gpu::free_device(d_ck[l]);
        gpu::free_device(d_v[l]);
        gpu::free_device(d_k[l]);
        gpu::free_device(d_cq[l]);
        gpu::free_device(d_q[l]);
    }
}

// Metal sparse pool checks adapted from PolyStrata #657 (e90b5f94c325).
// [T24] basinkv_qsa_reduce_blocks: NaN-safe max, partial tail, empty tail blocks (ratio 4 and 1)
// ============================================================================
void test_qsa_reduce_nan_and_empty_tail() {
    std::printf("[T24] basinkv_qsa_reduce_blocks NaN-safe max + partial / empty tail...\n");
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t24 stream_create");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const int32_t Hk = 2, out_stride = 8;
    float *d_qsa = nullptr, *d_out = nullptr;
    check_gpu(gpu::malloc_device(&d_qsa, 16 * sizeof(float)), "t24 dqsa");
    check_gpu(gpu::malloc_device(&d_out, size_t(Hk) * out_stride * sizeof(float)), "t24 dout");
    auto run = [&](const std::vector<float>& h_qsa, int32_t n_out, int32_t ratio) {
        check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), gpu::kHostToDevice), "t24 h2d");
        basinkv_qsa_reduce_blocks(d_qsa, int32_t(h_qsa.size()), d_out, n_out, out_stride, ratio, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t24 sync");
        std::vector<float> out(size_t(Hk) * out_stride);
        check_gpu(gpu::memcpy_sync(out.data(), d_out, out.size() * sizeof(float), gpu::kDeviceToHost), "t24 d2h");
        return out;
    };
    auto is_neg_inf = [](float x) { return std::isinf(x) && x < 0.0f; };
    // ratio 4: b0 = {-3, NaN, 2.5, 1} -> 2.5; b1 all NaN -> -inf; b2 partial {-5, -1.25} -> -1.25; b3, b4 empty -> -inf
    {
        const std::vector<float> h = {-3.0f, qnan, 2.5f, 1.0f, qnan, qnan, qnan, qnan, -5.0f, -1.25f};
        const auto out = run(h, 5, 4);
        int bad = 0;
        for (int32_t hh = 0; hh < Hk; ++hh) {
            const float* r = out.data() + size_t(hh) * out_stride;
            if (r[0] != 2.5f) ++bad;
            if (!is_neg_inf(r[1])) ++bad;
            if (r[2] != -1.25f) ++bad;
            if (!is_neg_inf(r[3]) || !is_neg_inf(r[4])) ++bad;
        }
        expect_true(bad == 0, "t24 ratio=4 ignores NaN, keeps partial tail max, pads empty blocks with -inf");
    }
    // ratio 1: values copied, NaN -> -inf, blocks past n_qsa -> -inf
    {
        const std::vector<float> h = {0.5f, qnan, -7.0f};
        const auto out = run(h, 5, 1);
        int bad = 0;
        for (int32_t hh = 0; hh < Hk; ++hh) {
            const float* r = out.data() + size_t(hh) * out_stride;
            if (r[0] != 0.5f || !is_neg_inf(r[1]) || r[2] != -7.0f || !is_neg_inf(r[3]) || !is_neg_inf(r[4])) ++bad;
        }
        expect_true(bad == 0, "t24 ratio=1 copies values, masks NaN, pads tail -inf");
    }
    gpu::free_device(d_out);
    gpu::free_device(d_qsa);
    check_gpu(gpu::stream_destroy(st), "t24 stream_destroy");
}

// Plants value `base + b` into every V element of block b (all heads), so a gathered hot slot names its block.
void fill_block_tagged_kv(std::vector<float>& h_k, std::vector<float>& h_v, int32_t n_tok, int32_t Hk, int32_t D,
                          int32_t B, float base, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    h_k.resize(size_t(n_tok) * Hk * D);
    h_v.resize(h_k.size());
    for (float& x : h_k) x = nd(rng);
    for (int32_t t = 0; t < n_tok; ++t)
        for (int32_t i = 0; i < Hk * D; ++i) h_v[size_t(t) * Hk * D + i] = base + float(t / B);
}

// Counts planted blocks [first, first + n) that sit in a sparse slot whose FP16 V row carries the block tag.
int32_t count_gathered_tagged(BasinKvPool& pool, int32_t layer, int32_t first, int32_t n, float base, void* st) {
    const auto& cfg = pool.config();
    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks();
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(layer, g2c, c2g, st);
    std::vector<uint16_t> hv(size_t(cfg.resident_tokens()) * Hk * D);
    check_gpu(gpu::memcpy_sync(hv.data(), pool.hot_v(layer), hv.size() * sizeof(uint16_t), gpu::kDeviceToHost),
              "gathered hot_v d2h");
    int32_t ok = 0;
    for (int32_t b = first; b < first + n; ++b) {
        bool all = true;
        for (int32_t h = 0; h < Hk; ++h) {
            const int32_t slot = c2g[size_t(h) * M + b];
            if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) { all = false; break; }
            const float got = f16_bits_to_f32(hv[(size_t(slot) * cfg.block_size * Hk + h) * D]);
            if (got != base + float(b)) { all = false; break; }
        }
        ok += all ? 1 : 0;
    }
    return ok;
}

// ============================================================================
// [T25] QSA select across layers and across per-sequence pools (F16 + Q8_0 hot slab)
// ============================================================================
void test_qsa_multilayer_and_per_seq_pools(BasinHotQuant hot) {
    std::printf("[T25] QSA select multi-layer + per-sequence pool isolation (hot=%s)...\n", basinkv_hot_quant_name(hot));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t25 stream_create");
    BasinKvConfig cfg;
    cfg.n_layers = 3;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;    // W = 14 (224 hot tokens)
    cfg.max_seq_len = 1024;  // 64 blocks
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = false;
    cfg.summary_first_layer = 2;  // layers 0, 1 externally scored; layer 2 keeps Quest
    cfg.hot_quant = hot;
    const bool f16 = hot == BasinHotQuant::kF16;

    BasinKvPool seq0, seq1;  // one pool per sequence
    seq0.init(cfg);
    seq1.init(cfg);
    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks(), B = cfg.block_size;
    // In Atomic the caller owns the score planes until selection finishes.
    float* planes[2]{};
    for (auto& plane : planes)
        check_gpu(gpu::malloc_device(&plane, size_t(Hk) * M * sizeof(float)), "t25 score plane");
    const int32_t n_tok = 640;  // 40 blocks > 14 resident -> cold eligible blocks [2, 36)
    std::vector<float> hk0, hv0, hk1, hv1;
    fill_block_tagged_kv(hk0, hv0, n_tok, Hk, D, B, 100.0f, 2501u);
    fill_block_tagged_kv(hk1, hv1, n_tok, Hk, D, B, 300.0f, 2502u);
    float *dk0 = nullptr, *dv0 = nullptr, *dk1 = nullptr, *dv1 = nullptr;
    for (auto [p, h] : {std::pair{&dk0, &hk0}, {&dv0, &hv0}, {&dk1, &hk1}, {&dv1, &hv1}}) {
        check_gpu(gpu::malloc_device(p, h->size() * sizeof(float)), "t25 malloc kv");
        check_gpu(gpu::memcpy_sync(*p, h->data(), h->size() * sizeof(float), gpu::kHostToDevice), "t25 h2d kv");
    }
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        seq0.append_prefill_chunk_f32(l, dk0, dv0, 0, n_tok, st);
        seq1.append_prefill_chunk_f32(l, dk1, dv1, 0, n_tok, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t25 prefill sync");

    // Snapshot seq1 before touching seq0
    std::vector<int32_t> s1g_before[2], s1c_before[2];
    for (int32_t l = 0; l < 2; ++l) seq1.read_page_tables(l, s1g_before[l], s1c_before[l], st);

    // seq0: layer l boosts blocks [6 + 4l, 10 + 4l) through its own score plane
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<float> sc(size_t(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6 + 4 * l; b < 10 + 4 * l; ++b) sc[size_t(h) * M + b] = 50.0f + float(b);
        seq0.wait_layer_ready(l, st);
        check_gpu(gpu::memcpy_sync(planes[l], sc.data(), sc.size() * sizeof(float),
                                   gpu::kHostToDevice), "t25 ext h2d");
        seq0.submit_select_from_scores(l, planes[l], st, 4);
    }
    for (int32_t l = 0; l < 2; ++l) seq0.wait_layer_ready(l, st);
    check_gpu(gpu::stream_synchronize(st), "t25 seq0 select sync");
    for (int32_t l = 0; l < 2; ++l) {
        verify_page_table_invariants(seq0, l, "t25_seq0");
        std::vector<int32_t> g2c, c2g;
        seq0.read_page_tables(l, g2c, c2g, st);
        int32_t in_sparse = 0;
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6 + 4 * l; b < 10 + 4 * l; ++b) {
                const int32_t s = c2g[size_t(h) * M + b];
                in_sparse += (s >= cfg.sink_blocks && s < cfg.local_slot_start()) ? 1 : 0;
            }
        expect_true(in_sparse == 4 * Hk, "t25 seq0 layer selects its own planted blocks");
        if (f16) expect_true(count_gathered_tagged(seq0, l, 6 + 4 * l, 4, 100.0f, st) == 4,
                             "t25 seq0 gathered hot rows carry the planted blocks' values");
    }
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<int32_t> g, c;
        seq1.read_page_tables(l, g, c, st);
        expect_true(g == s1g_before[l] && c == s1c_before[l], "t25 selecting on seq0 leaves seq1 page tables untouched");
    }

    // seq1 through a shared caller buffer (staged copy into its private plane), different blocks
    float* d_shared = nullptr;
    check_gpu(gpu::malloc_device(&d_shared, size_t(Hk) * M * sizeof(float)), "t25 shared scores");
    {
        std::vector<float> sc(size_t(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 20; b < 24; ++b) sc[size_t(h) * M + b] = 80.0f;
        check_gpu(gpu::memcpy_sync(d_shared, sc.data(), sc.size() * sizeof(float), gpu::kHostToDevice), "t25 sh h2d");
        seq1.submit_select_from_scores(0, d_shared, st, 4);
        seq1.wait_layer_ready(0, st);
        check_gpu(gpu::stream_synchronize(st), "t25 seq1 select sync");
        verify_page_table_invariants(seq1, 0, "t25_seq1");
        if (f16) expect_true(count_gathered_tagged(seq1, 0, 20, 4, 300.0f, st) == 4,
                             "t25 seq1 gathers its own blocks from a shared caller buffer");
        if (f16) expect_true(count_gathered_tagged(seq0, 0, 6, 4, 100.0f, st) == 4,
                             "t25 selecting on seq1 leaves seq0's gathered rows intact");
    }
    // Layers below summary_first_layer never score from a summary; layer 2 still does
    expect_throws([&] { seq1.score_layer_f32(1, dk1, d_shared, st); }, "t25 score_layer_f32 throws below summary_first_layer");
    seq1.score_layer_f32(2, dk1, d_shared, st);  // dk1 head rows double as a [H_q, D] query (H_q * D <= n_tok * Hk * D)
    check_gpu(gpu::stream_synchronize(st), "t25 layer2 score sync");

    // Decode across a block boundary on both pools with QSA selection each step: still isolated and consistent
    for (int32_t pos = n_tok; pos < n_tok + 20; ++pos) {
        const size_t off = size_t(pos % n_tok) * Hk * D;
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            seq0.append_decode_token_f32(l, dk0 + off, dv0 + off, pos, st);
            seq1.append_decode_token_f32(l, dk1 + off, dv1 + off, pos, st);
        }
        seq0.submit_select_from_scores(0, d_shared, st, 2);
        seq1.submit_select_from_scores(1, d_shared, st, 2);
    }
    for (int32_t l = 0; l < cfg.n_layers; ++l) { seq0.wait_layer_ready(l, st); seq1.wait_layer_ready(l, st); }
    check_gpu(gpu::stream_synchronize(st), "t25 decode sync");
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        expect_true(seq0.seq_len(l) == n_tok + 20 && seq1.seq_len(l) == n_tok + 20, "t25 decode seq_len per pool");
        verify_page_table_invariants(seq0, l, "t25_seq0_decode");
        verify_page_table_invariants(seq1, l, "t25_seq1_decode");
    }

    for (auto plane : planes) gpu::free_device(plane);
    gpu::free_device(d_shared);
    for (float* p : {dk0, dv0, dk1, dv1}) gpu::free_device(p);
    check_gpu(gpu::stream_destroy(st), "t25 stream_destroy");
}

// ============================================================================
// [T26] Per-sequence pool isolation: reset / truncate one sequence, copy_from into fresh and non-empty pools,
//       and the draft-layer gap a batched step leaves (pad_zeros_to), for F16 and Q8_0 hot slabs
// ============================================================================
void test_per_seq_isolation_copy_and_gap(BasinIndexMode idx_mode, BasinHostQuant hq_mode, BasinHotQuant hot) {
    std::printf("[T26] per-sequence isolation, copy_from, draft-gap pad (idx=%s, host=%s, hot=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), basinkv_hot_quant_name(hot));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t26 stream_create");
    BasinKvConfig cfg;
    cfg.n_layers = 2;  // layer 0 = trunk, layer 1 = draft
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;  // 256 resident tokens
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.hot_quant = hot;
    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, kv_stride = Hk * D;
    const int32_t total_n = 400;

    std::vector<float> h_k[2], h_v[2];
    float *d_k[2]{}, *d_v[2]{};
    std::mt19937 rng(2600u + uint32_t(idx_mode) * 7u + uint32_t(hq_mode) * 3u + uint32_t(hot));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    for (int32_t l = 0; l < 2; ++l) {
        h_k[l].resize(size_t(total_n) * kv_stride);
        h_v[l].resize(h_k[l].size());
        for (float& x : h_k[l]) x = nd(rng);
        for (float& x : h_v[l]) x = nd(rng);
        check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t26 dk");
        check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t26 dv");
        check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t26 k");
        check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t26 v");
    }
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_mk, size_t(total_n) * kv_stride * sizeof(uint16_t)), "t26 dmk");
    check_gpu(gpu::malloc_device(&d_mv, size_t(total_n) * kv_stride * sizeof(uint16_t)), "t26 dmv");
    auto mat = [&](BasinKvPool& p, int32_t layer, int32_t n, std::vector<uint16_t>& mk, std::vector<uint16_t>& mv) {
        p.materialize_range_f16(layer, 0, n, d_mk, d_mv, st);
        check_gpu(gpu::stream_synchronize(st), "t26 mat sync");
        mk.resize(size_t(n) * kv_stride);
        mv.resize(mk.size());
        check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 mk");
        check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 mv");
    };
    const bool int4 = hq_mode == BasinHostQuant::kWhtInt4;
    const float rel_l2_tol = int4 ? 0.25f : 0.03f;
    auto rows_close = [&](const std::vector<uint16_t>& mk, const std::vector<uint16_t>& mv, int32_t r0, int32_t r1,
                          int32_t ref_layer) {
        double ek = 0, nk = 0, ev = 0, nv = 0;
        for (size_t i = size_t(r0) * kv_stride; i < size_t(r1) * kv_stride; ++i) {
            const float gk = f16_bits_to_f32(mk[i]), gv = f16_bits_to_f32(mv[i]);
            if (!std::isfinite(gk) || !std::isfinite(gv)) return false;
            const double rk = h_k[ref_layer][i], rv = h_v[ref_layer][i];
            ek += (gk - rk) * (gk - rk); nk += rk * rk;
            ev += (gv - rv) * (gv - rv); nv += rv * rv;
        }
        return std::sqrt(ek / (nk + 1e-12)) < rel_l2_tol && std::sqrt(ev / (nv + 1e-12)) < rel_l2_tol;
    };
    auto rows_zero = [&](const std::vector<uint16_t>& mk, const std::vector<uint16_t>& mv, int32_t r0, int32_t r1) {
        for (size_t i = size_t(r0) * kv_stride; i < size_t(r1) * kv_stride; ++i)
            if ((mk[i] & 0x7FFFu) != 0u || (mv[i] & 0x7FFFu) != 0u) return false;  // -0.0 from WHT sign flips is zero
        return true;
    };

    // (a) Isolation: two sequences' pools, reset / truncate one, the other's KV and tables stay bit-identical
    {
        BasinKvPool a, b;
        a.init(cfg);
        b.init(cfg);
        for (int32_t l = 0; l < 2; ++l) {
            a.append_prefill_chunk_f32(l, d_k[0], d_v[0], 0, 330, st);
            b.append_prefill_chunk_f32(l, d_k[1], d_v[1], 0, 300, st);
        }
        std::vector<uint16_t> bk0, bv0, bk1, bv1;
        std::vector<int32_t> bg0, bc0, bg1, bc1;
        mat(b, 0, 300, bk0, bv0);
        b.read_page_tables(0, bg0, bc0, st);
        a.truncate_layer(0, 120, st);
        a.truncate_all(200, st);
        a.reset_layer(1, st);
        mat(b, 0, 300, bk1, bv1);
        b.read_page_tables(0, bg1, bc1, st);
        expect_true(a.seq_len(0) == 120 && a.seq_len(1) == 0 && b.seq_len(0) == 300 && b.seq_len(1) == 300,
                    "t26a truncate/reset change only the pool they are called on");
        expect_true(bk0 == bk1 && bv0 == bv1 && bg0 == bg1 && bc0 == bc1,
                    "t26a other sequence's KV and page tables are bit-identical after truncate/reset");
        verify_page_table_invariants(a, 0, "t26a_trunc");
        a.reset_all(st);
        mat(b, 0, 300, bk1, bv1);
        expect_true(bk0 == bk1 && bv0 == bv1 && a.seq_len(0) == 0, "t26a reset_all on one pool leaves the other intact");
        // Truncated pool decodes again from the cut point
        a.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, 260, st);
        for (int32_t pos = 260; pos < 280; ++pos)
            a.append_decode_token_f32(0, d_k[0] + size_t(pos) * kv_stride, d_v[0] + size_t(pos) * kv_stride, pos, st);
        std::vector<uint16_t> ak, av;
        mat(a, 0, 280, ak, av);
        expect_true(rows_close(ak, av, 0, 280, 0), "t26a reset pool re-prefills and decodes accurately");
    }

    // (b) Draft gap: trunk advanced past the draft layer (batched step without the draft layer), then
    //     copy_from both ways (fresh and non-empty destination) and pad_zeros_to the draft layer.
    {
        const int32_t P = 192, target = 312;  // gap crosses resident_tokens = 256
        BasinKvPool s0, s1;
        s0.init(cfg);
        s1.init(cfg);
        s0.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, P, st);
        s0.append_prefill_chunk_f32(1, d_k[1], d_v[1], 0, P, st);
        s1.copy_from(s0, st);  // fresh destination
        expect_true(s1.seq_len(0) == P && s1.seq_len(1) == P, "t26b copy_from into a fresh pool");
        for (int32_t pos = P; pos < target; ++pos)
            s1.append_decode_token_f32(0, d_k[0] + size_t(pos) * kv_stride, d_v[0] + size_t(pos) * kv_stride, pos, st);
        // s0 gets unrelated content first so copy_from overwrites a non-empty pool
        s0.append_prefill_chunk_f32(0, d_k[1], d_v[1], 0, 350, st);
        s0.copy_from(s1, st);
        expect_true(s0.seq_len(0) == target && s0.seq_len(1) == P, "t26b copy_from into a non-empty pool");
        verify_page_table_invariants(s0, 0, "t26b_copy_nonempty");
        std::vector<uint16_t> k0, v0, k1, v1;
        mat(s0, 0, target, k0, v0);
        mat(s1, 0, target, k1, v1);
        expect_true(k0 == k1 && v0 == v1, "t26b copy_from over non-empty pool reproduces source KV bit-exactly");
        expect_true(rows_close(k0, v0, 0, target, 0), "t26b copied trunk KV matches the reference");

        expect_throws([&] {
            s0.append_decode_token_f32(1, d_k[1] + size_t(target) * kv_stride, d_v[1] + size_t(target) * kv_stride,
                                       target, st);
        }, "t26b decode append past the draft layer's end without pad throws");
        s0.pad_zeros_to(1, target, st);
        s0.pad_zeros_to(1, target, st);
        s0.pad_zeros_to(1, 200, st);
        expect_true(s0.seq_len(1) == target, "t26b pad_zeros_to is idempotent and never truncates");
        verify_page_table_invariants(s0, 1, "t26b_pad");
        s0.append_prefill_chunk_f32(1, d_k[1] + size_t(target) * kv_stride, d_v[1] + size_t(target) * kv_stride,
                                    target, 40, st);
        s0.append_decode_token_f32(1, d_k[1] + size_t(352) * kv_stride, d_v[1] + size_t(352) * kv_stride, 352, st);
        expect_true(s0.seq_len(1) == 353, "t26b draft layer continues after the pad");
        std::vector<uint16_t> mk, mv;
        mat(s0, 1, 353, mk, mv);
        expect_true(rows_close(mk, mv, 0, P, 1), "t26b draft rows before the gap intact");
        expect_true(rows_zero(mk, mv, P, target), "t26b draft gap rows are exact zero");
        expect_true(rows_close(mk, mv, target, 353, 1), "t26b draft rows after the gap accurate");
        // s1 was the copy source and must be unaffected by s0's pad / append
        expect_true(s1.seq_len(1) == P, "t26b copy source untouched by destination's pad");

        // Lazy-flush boundary: decode to exactly 64 then pad to 90
        s1.reset_all(st);
        s1.append_prefill_chunk_f32(1, d_k[1], d_v[1], 0, 60, st);
        for (int32_t pos = 60; pos < 64; ++pos)
            s1.append_decode_token_f32(1, d_k[1] + size_t(pos) * kv_stride, d_v[1] + size_t(pos) * kv_stride, pos, st);
        s1.pad_zeros_to(1, 90, st);
        mat(s1, 1, 90, mk, mv);
        expect_true(s1.seq_len(1) == 90 && rows_close(mk, mv, 0, 64, 1) && rows_zero(mk, mv, 64, 90),
                    "t26b block-boundary pad keeps [0, 64) and zero-pads [64, 90)");
    }

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    for (int32_t l = 0; l < 2; ++l) { gpu::free_device(d_v[l]); gpu::free_device(d_k[l]); }
    check_gpu(gpu::stream_destroy(st), "t26 stream_destroy");
}

// ============================================================================
// [T27] Summary-index skip: summaryless layers seal KV, lookahead is a no-op, copy_from keeps the skip,
//       and Q8_0 hot slab + QSA select on the skipped layer (Quest + Sphere)
// ============================================================================
void test_summary_skip_copy_and_q8(BasinIndexMode idx_mode, BasinHotQuant hot) {
    std::printf("[T27] summary skip x copy_from x QSA (idx=%s, hot=%s)...\n", basinkv_index_mode_name(idx_mode),
                basinkv_hot_quant_name(hot));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t27 stream_create");
    BasinKvConfig cfg;
    cfg.n_layers = 3;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;  // 224 resident
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = false;
    cfg.index_mode = idx_mode;
    // INT8 host KV for both index modes: the block-tag rows are constant per token, which INT8 stores exactly while
    // WHT-INT4 smears one tag value across a whole row (WHT-INT4 x skip is covered by T11 / T12 / T23).
    cfg.host_quant = BasinHostQuant::kInt8;
    cfg.hot_quant = hot;
    cfg.summary_first_layer = 2;
    const bool f16 = hot == BasinHotQuant::kF16;
    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks(), B = cfg.block_size;

    BasinKvConfig cfg_all = cfg;
    cfg_all.summary_first_layer = 0;
    const auto fp_all = basinkv_estimate_footprint(cfg_all), fp_skip = basinkv_estimate_footprint(cfg);
    expect_true(fp_all.gpu_hot_kv_bytes == fp_skip.gpu_hot_kv_bytes && fp_skip.gpu_index_bytes < fp_all.gpu_index_bytes,
                "t27 summary skip saves index bytes only");

    const int32_t prefill_n = 340, dec_n = 20, total_n = prefill_n + dec_n;  // decode crosses block 21 -> 22
    std::vector<float> h_k, h_v;
    fill_block_tagged_kv(h_k, h_v, total_n, Hk, D, B, 100.0f, 2700u + uint32_t(idx_mode) * 5u + uint32_t(hot));
    std::vector<float> h_q(size_t(Hq) * D);
    std::mt19937 rng(2799u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& x : h_q) x = nd(rng);
    float *dk = nullptr, *dv = nullptr, *dq = nullptr, *dsc = nullptr;
    check_gpu(gpu::malloc_device(&dk, h_k.size() * sizeof(float)), "t27 dk");
    check_gpu(gpu::malloc_device(&dv, h_v.size() * sizeof(float)), "t27 dv");
    check_gpu(gpu::malloc_device(&dq, h_q.size() * sizeof(float)), "t27 dq");
    check_gpu(gpu::malloc_device(&dsc, size_t(Hk) * M * sizeof(float)), "t27 dsc");
    check_gpu(gpu::memcpy_sync(dk, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t27 k");
    check_gpu(gpu::memcpy_sync(dv, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t27 v");
    check_gpu(gpu::memcpy_sync(dq, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t27 q");

    BasinKvPool s0, s1;
    s0.init(cfg);
    s1.init(cfg);
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        s0.append_prefill_chunk_f32(l, dk, dv, 0, prefill_n, st);
        for (int32_t p = prefill_n; p < total_n; ++p)
            s0.append_decode_token_f32(l, dk + size_t(p) * Hk * D, dv + size_t(p) * Hk * D, p, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t27 fill sync");

    // Summaryless layer 0 still sealed its KV (open tail + flushed blocks) accurately
    {
        uint16_t *mk = nullptr, *mv = nullptr;
        check_gpu(gpu::malloc_device(&mk, size_t(total_n) * Hk * D * sizeof(uint16_t)), "t27 mk");
        check_gpu(gpu::malloc_device(&mv, size_t(total_n) * Hk * D * sizeof(uint16_t)), "t27 mv");
        s0.materialize_range_f16(0, 0, total_n, mk, mv, st);
        check_gpu(gpu::stream_synchronize(st), "t27 mat sync");
        std::vector<uint16_t> hv(size_t(total_n) * Hk * D);
        check_gpu(gpu::memcpy_sync(hv.data(), mv, hv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t27 hv");
        int32_t bad = 0;
        for (int32_t t = 0; t < total_n; ++t) {
            const float ref = 100.0f + float(t / B), got = f16_bits_to_f32(hv[size_t(t) * Hk * D]);
            if (std::fabs(got - ref) > 0.02f * ref) ++bad;
        }
        expect_true(bad == 0, "t27 summaryless layer seals and materializes its KV accurately");
        gpu::free_device(mv);
        gpu::free_device(mk);
    }

    // Lookahead on a summaryless layer is a no-op; score / read index throw there
    std::vector<int32_t> g_b, c_b, g_a, c_a;
    s0.read_page_tables(0, g_b, c_b, st);
    s0.submit_lookahead_f32(0, dq, st);
    s0.wait_layer_ready(0, st);
    check_gpu(gpu::stream_synchronize(st), "t27 lookahead sync");
    s0.read_page_tables(0, g_a, c_a, st);
    expect_true(g_b == g_a && c_b == c_a && s0.read_admitted_count(0, st) == 0,
                "t27 lookahead on a summaryless layer leaves page tables unchanged");
    expect_throws([&] { s0.score_layer_f32(1, dq, dsc, st); }, "t27 score_layer_f32 throws below summary_first_layer");

    // copy_from keeps the skip: destination layer 1 still has no summary, layer 2 summary bit-identical
    s1.copy_from(s0, st);
    expect_throws([&] { s1.score_layer_f32(0, dq, dsc, st); }, "t27 copied pool layer 0 still summaryless");
    if (idx_mode == BasinIndexMode::kSphereInt4) {
        std::vector<uint8_t> p0, p1; std::vector<float> c0, c1; std::vector<uint16_t> r0, r1;
        s0.read_sphere_index(2, p0, c0, r0, st);
        s1.read_sphere_index(2, p1, c1, r1, st);
        bool finite = !c0.empty();
        for (float x : c0) finite = finite && std::isfinite(x);
        expect_true(finite && p0 == p1 && c0 == c1 && r0 == r1, "t27 copy_from keeps layer 2 Sphere summary bit-identical");
        std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rd;
        expect_throws([&] { s1.read_sphere_index(1, pk, sc, rd, st); }, "t27 read_sphere_index throws on copied skip layer");
    } else {
        std::vector<int8_t> a0, b0, a1, b1; std::vector<float> c0, d0, c1, d1;
        s0.read_quest_index(2, a0, b0, c0, d0, st);
        s1.read_quest_index(2, a1, b1, c1, d1, st);
        bool finite = !c0.empty();
        for (float x : c0) finite = finite && std::isfinite(x);
        expect_true(finite && a0 == a1 && b0 == b1 && c0 == c1 && d0 == d1,
                    "t27 copy_from keeps layer 2 Quest summary bit-identical");
        std::vector<int8_t> x0, x1; std::vector<float> y0, y1;
        expect_throws([&] { s1.read_quest_index(1, x0, x1, y0, y1, st); }, "t27 read_quest_index throws on copied skip layer");
    }

    // QSA select on the copied pool's skipped layer gathers planted blocks; source pool unaffected
    std::vector<int32_t> g_src, c_src;
    s0.read_page_tables(0, g_src, c_src, st);
    {
        std::vector<float> sc(size_t(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6; b < 10; ++b) sc[size_t(h) * M + b] = 90.0f;
        s1.wait_layer_ready(0, st);
        check_gpu(gpu::memcpy_sync(dsc, sc.data(), sc.size() * sizeof(float),
                                   gpu::kHostToDevice), "t27 ext h2d");
        s1.submit_select_from_scores(0, dsc, st, 4);
        s1.wait_layer_ready(0, st);
        check_gpu(gpu::stream_synchronize(st), "t27 select sync");
        std::vector<int32_t> g2c, c2g;
        s1.read_page_tables(0, g2c, c2g, st);
        int32_t in_sparse = 0;
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6; b < 10; ++b) {
                const int32_t s = c2g[size_t(h) * M + b];
                in_sparse += (s >= cfg.sink_blocks && s < cfg.local_slot_start()) ? 1 : 0;
            }
        expect_true(in_sparse == 4 * Hk, "t27 QSA select on the copied skip layer admits planted blocks");
        if (f16) expect_true(count_gathered_tagged(s1, 0, 6, 4, 100.0f, st) == 4,
                             "t27 gathered rows carry the planted blocks' values");
        verify_page_table_invariants(s1, 0, "t27_select");
        std::vector<int32_t> g_src2, c_src2;
        s0.read_page_tables(0, g_src2, c_src2, st);
        expect_true(g_src == g_src2 && c_src == c_src2, "t27 selecting on the copy leaves the source pool untouched");
    }

    gpu::free_device(dsc);
    gpu::free_device(dq);
    gpu::free_device(dv);
    gpu::free_device(dk);
    check_gpu(gpu::stream_destroy(st), "t27 stream_destroy");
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
    else if (argc == 2 && !std::strcmp(argv[1], "pieces")) test_chunked_attention_ml_out();
    else if (argc == 2 && !std::strcmp(argv[1], "fork")) test_pad_zeros_and_copy_from();
    else if (argc == 2 && !std::strcmp(argv[1], "scores")) test_qsa_external_scores_and_summary_first_layer();
    else if (argc == 2 && !std::strcmp(argv[1], "scores-tail")) test_qsa_reduce_nan_and_empty_tail();
    else if (argc == 2 && !std::strcmp(argv[1], "scores-pools")) {
        for (auto hot : {BasinHotQuant::kF16, BasinHotQuant::kQ8_0}) test_qsa_multilayer_and_per_seq_pools(hot);
    } else if (argc == 2 && !std::strcmp(argv[1], "scores-copy")) {
        for (auto hot : {BasinHotQuant::kF16, BasinHotQuant::kQ8_0})
            for (auto index : {BasinIndexMode::kQuestInt8, BasinIndexMode::kSphereInt4})
                test_summary_skip_copy_and_q8(index, hot);
    } else if (argc == 2 && !std::strcmp(argv[1], "fork-gap")) {
        for (auto hot : {BasinHotQuant::kF16, BasinHotQuant::kQ8_0}) {
            test_per_seq_isolation_copy_and_gap(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, hot);
            test_per_seq_isolation_copy_and_gap(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, hot);
        }
    } else if (argc == 2 && !std::strcmp(argv[1], "q8-short")) test_q8_hot_short_context_parity();
    else if (argc == 2 && !std::strcmp(argv[1], "q8-quest"))
        test_q8_hot_long_graph_copy_and_snapshot(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    else if (argc == 2 && !std::strcmp(argv[1], "q8-sphere"))
        test_q8_hot_long_graph_copy_and_snapshot(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    else {
        std::fprintf(stderr, "usage: poly_basinkv_parity inkling|archive|pieces|fork|scores|scores-tail|scores-pools|scores-copy|fork-gap|q8-short|q8-quest|q8-sphere\n");
        return 2;
    }
    return g_failures ? 1 : 0;
}

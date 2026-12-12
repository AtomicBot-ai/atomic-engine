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
    else {
        std::fprintf(stderr, "usage: poly_basinkv_parity inkling|archive|pieces|fork|scores\n");
        return 2;
    }
    return g_failures ? 1 : 0;
}

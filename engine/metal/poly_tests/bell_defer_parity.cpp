// Metal miss partitioning and weight restoration from upstream #628 and #645.
#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
using namespace strata::poly;

int metal_doorbell_defer() {
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    // Refuse oversized jobs before touching any buffer or multiplying signed dimensions.
    auto reject = [&](int rows, int used, int width) {
        try {
            metal_bell_ring(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            0, rows, used, width, 0, 0, 0, stream);
            ++bad;
        } catch (const std::invalid_argument&) {}
    };
    reject(17, 1, 64);
    reject(16, 9, 64);
    reject(16, 8, INT32_MAX);

    auto run_ring_check = [&](const char* label, int n, int n_used, int n_embd,
                              const std::vector<const void*>& tab,
                              const std::vector<int32_t>& ids,
                              const std::vector<float>& wts,
                              int tail_skip, float skip_weight, int route_top, int defer_from,
                              int want_n_jobs = -1, int want_defer_n_jobs = -1, int want_tail_skipped = -1) {
        const int rr = n * n_used;
        auto xn = values(n * n_embd, 0.31f);
        std::vector<float> sentinel_x(n * n_embd, -777.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_ids(ids.size() * 4), d_wts(wts), d_xn(xn);
        d_ids.put(ids.data(), ids.size() * 4);
        Buffer d_bell_ids(kMetalBellMaxJobs * 4), d_slot(sizeof(MetalBellSlot)), d_bell_x(sentinel_x);
        auto* h_slot = static_cast<MetalBellSlot*>(g::host_view(d_slot.ptr));
        std::memset(h_slot, 0x5A, sizeof(MetalBellSlot));

        metal_bell_ring(d_tab.as<const void*>(), d_ids.as<int32_t>(), d_wts.as(), d_xn.as(),
                        d_bell_ids.as<int32_t>(), static_cast<MetalBellSlot*>(d_slot.ptr), d_bell_x.as(),
                        /*il=*/7, n, n_used, n_embd, tail_skip, skip_weight, route_top, stream, defer_from);
        ck(g::stream_synchronize(stream));

        // Build host reference following exact CUDA/host rules.
        struct Job { int row, e, k; float w, rel; };
        std::vector<int32_t> ref_all(rr, -1), ref_bell(rr, -1);
        std::vector<Job> misses;
        int ref_tail = 0;
        for (int row = 0; row < n; ++row) {
            float w_all = 0.0f;
            for (int k = 0; k < n_used; ++k) w_all += wts[row * n_used + k];
            for (int k = 0; k < n_used; ++k) {
                const int r = row * n_used + k;
                if (route_top > 0 && k >= route_top) {
                    ref_all[r] = -1;
                    ref_bell[r] = -1;
                    ++ref_tail;
                    continue;
                }
                const int e = ids[r];
                ref_all[r] = e;
                if (e >= 0 && tab[e] != nullptr) {
                    ref_bell[r] = e;
                } else {
                    ref_bell[r] = -1;
                    if (e >= 0) misses.push_back({row, e, k, wts[r], w_all > 0.0f ? wts[r] / w_all : 1.0f});
                }
            }
        }
        std::vector<Job> kept;
        if (skip_weight > 0.0f) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].rel < skip_weight);
                if (low) ++ref_tail;
                else kept.push_back(misses[i]);
            }
        } else if (tail_skip > 0) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].k >= tail_skip);
                if (low) ++ref_tail;
                else kept.push_back(misses[i]);
            }
        } else {
            kept = misses;
        }
        std::vector<Job> ref_imm, ref_def;
        if (defer_from >= 0 && defer_from < n_used) {
            for (size_t i = 0; i < kept.size(); ++i) {
                bool d = true;
                for (size_t j = 0; j < kept.size() && d; ++j)
                    if (kept[j].e == kept[i].e && kept[j].k < defer_from) d = false;
                if (d) ref_def.push_back(kept[i]);
                else ref_imm.push_back(kept[i]);
            }
        } else {
            ref_imm = kept;
        }

        int err = 0;
        if (h_slot->il != 7 || h_slot->n != n || h_slot->n_used != n_used) ++err;
        if (h_slot->n_jobs != int(ref_imm.size()) || h_slot->defer_n_jobs != int(ref_def.size()) ||
            h_slot->tail_skipped != ref_tail || h_slot->has_cpu != 0 || h_slot->has_def_cpu != 0) ++err;
        if (want_n_jobs >= 0 && h_slot->n_jobs != want_n_jobs) ++err;
        if (want_defer_n_jobs >= 0 && h_slot->defer_n_jobs != want_defer_n_jobs) ++err;
        if (want_tail_skipped >= 0 && h_slot->tail_skipped != want_tail_skipped) ++err;
        auto got_bell = d_bell_ids.read<int32_t>(rr);
        for (int r = 0; r < rr; ++r) {
            if (h_slot->all_ids[r] != ref_all[r] || got_bell[r] != ref_bell[r]) ++err;
        }
        for (size_t i = 0; i < ref_imm.size(); ++i) {
            if (h_slot->job_row[i] != ref_imm[i].row || h_slot->job_e[i] != ref_imm[i].e ||
                h_slot->job_k[i] != ref_imm[i].k || h_slot->job_w[i] != ref_imm[i].w) ++err;
            if (i > 0 && h_slot->job_row[i] < h_slot->job_row[i - 1]) ++err;
        }
        for (size_t i = 0; i < ref_def.size(); ++i) {
            const size_t p = ref_imm.size() + i;
            if (h_slot->job_row[p] != ref_def[i].row || h_slot->job_e[p] != ref_def[i].e ||
                h_slot->job_k[p] != ref_def[i].k || h_slot->job_w[p] != ref_def[i].w) ++err;
            if (i > 0 && h_slot->job_row[p] < h_slot->job_row[p - 1]) ++err;
        }
        auto got_x = d_bell_x.read(n * n_embd);
        const auto& exp_x = (ref_imm.empty() && ref_def.empty()) ? sentinel_x : xn;
        for (int i = 0; i < n * n_embd; ++i) {
            if (got_x[i] != exp_x[i]) { ++err; break; }
        }
        if (err) std::printf("FAIL %s: %d mismatches (n_jobs=%d/%zu defer=%d/%zu tail=%d/%d)\n",
                             label, err, h_slot->n_jobs, ref_imm.size(),
                             h_slot->defer_n_jobs, ref_def.size(), h_slot->tail_skipped, ref_tail);
        bad += err;
    };

    Buffer dummy_w(64);
    constexpr int n_exp = 32;
    std::vector<const void*> tab(n_exp, nullptr);
    // Cached experts: even numbers 0, 2, 4, ..., 30 are hits; odd numbers 1, 3, ..., 31 are misses.
    for (int e = 0; e < n_exp; e += 2) tab[e] = dummy_w.ptr;

    // 1. Multi-row n=4, n_used=8 with defer_from = 0, 4, 8.
    {
        constexpr int n = 4, n_used = 8, n_embd = 64;
        std::vector<int32_t> ids = {
            0,  2, 11,  4,  6, 13,  8, 10,  // row 0: misses (k=2,e=11), (k=5,e=13)
            0,  2,  4,  6, 19,  8, 11, 10,  // row 1: misses (k=4,e=19), (k=6,e=11)
            0,  2,  4, 17,  6,  8, 10, 13,  // row 2: misses (k=3,e=17), (k=7,e=13)
            0,  2,  4,  6, 15,  8, 19, 10,  // row 3: misses (k=4,e=15), (k=6,e=19)
        };
        std::vector<float> wts(n * n_used, 0.125f);
        run_ring_check("n=4 defer_from=0", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 0, 0, 8, 0);
        run_ring_check("n=4 defer_from=4", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 4, 3, 5, 0);
        run_ring_check("n=4 defer_from=8", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 8, 8, 0, 0);

        std::vector<int32_t> all_hits(n * n_used, 0);
        run_ring_check("n=4 all hits", n, n_used, n_embd, tab, all_hits, wts, 0, 0.0f, 0, 0, 0, 0, 0);
    }

    // 2. Full 16-row DFlash2 batch (n=16, n_used=8, 128 == kMetalBellMaxJobs) with defer_from = 0, 4, 8.
    {
        constexpr int n = 16, n_used = 8, n_embd = 64;
        std::vector<int32_t> ids(n * n_used, 0);
        std::vector<float> wts(n * n_used, 0.125f);
        for (int row = 0; row < n; ++row) {
            for (int k = 0; k < n_used; ++k) ids[row * n_used + k] = (2 * (k % 8)) % n_exp;
        }
        ids[0 * n_used + 2] = 21;
        ids[1 * n_used + 6] = 21;
        ids[15 * n_used + 7] = 21;
        ids[3 * n_used + 5] = 23;
        ids[10 * n_used + 4] = 23;
        ids[14 * n_used + 7] = 23;
        ids[7 * n_used + 0] = 25;
        ids[15 * n_used + 5] = 27;

        run_ring_check("n=16 defer_from=0", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 0, 0, 8, 0);
        run_ring_check("n=16 defer_from=4", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 4, 4, 4, 0);
        run_ring_check("n=16 defer_from=8", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 8, 8, 0, 0);
    }

    // 3. Combined skip_weight + defer_from, tail_skip + defer_from, and route_top + defer_from.
    {
        constexpr int n = 2, n_used = 8, n_embd = 64;
        std::vector<int32_t> ids = {
            0, 2, 1, 3, 5, 4, 7, 6,
            0, 2, 4, 6, 1, 3, 5, 7,
        };
        std::vector<float> wts = {
            0.30f, 0.25f, 0.04f, 0.04f, 0.20f, 0.10f, 0.02f, 0.05f,
            0.29f, 0.20f, 0.10f, 0.08f, 0.03f, 0.25f, 0.02f, 0.03f,
        };
        run_ring_check("skip_weight+defer", n, n_used, n_embd, tab, ids, wts,
                       /*tail_skip=*/0, /*skip_weight=*/0.10f, /*route_top=*/0, /*defer_from=*/4, 2, 2, 4);
        run_ring_check("tail_skip+defer", n, n_used, n_embd, tab, ids, wts,
                       /*tail_skip=*/6, /*skip_weight=*/0.0f, /*route_top=*/0, /*defer_from=*/4, 4, 2, 2);
        run_ring_check("route_top+defer", n, n_used, n_embd, tab, ids, wts,
                       /*tail_skip=*/0, /*skip_weight=*/0.0f, /*route_top=*/6, /*defer_from=*/4, 4, 1, 4);
    }

    // 4. poly_metal_bell_add: all 4 combinations of (has_cpu, has_def_cpu) plus prev_slot == nullptr.
    {
        constexpr int total = 320;
        auto fo_init = values(total, 1.0f);
        auto cur_cpu = values(total, 0.25f);
        auto def_cpu = values(total, -0.40f);
        std::vector<float> poison(total, 99999.0f);

        Buffer d_slots(2 * sizeof(MetalBellSlot));
        auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
        auto* dev_slots = static_cast<MetalBellSlot*>(d_slots.ptr);
        Buffer d_cur(total * 4), d_def(total * 4), d_fo(total * 4);

        for (int has_cpu = 0; has_cpu <= 1; ++has_cpu) {
            for (int has_def = 0; has_def <= 1; ++has_def) {
                std::memset(h_slots, 0, 2 * sizeof(MetalBellSlot));
                h_slots[1].has_cpu = has_cpu;
                h_slots[0].has_def_cpu = has_def;
                d_fo.put(fo_init.data(), total * 4);
                d_cur.put(has_cpu ? cur_cpu.data() : poison.data(), total * 4);
                d_def.put(has_def ? def_cpu.data() : poison.data(), total * 4);

                metal_bell_add(dev_slots + 1, d_cur.as(), d_fo.as(), total, stream, dev_slots + 0, d_def.as());
                ck(g::stream_synchronize(stream));

                std::vector<float> ref(total);
                for (int i = 0; i < total; ++i) {
                    ref[i] = fo_init[i] + (has_cpu ? cur_cpu[i] : 0.0f) + (has_def ? def_cpu[i] : 0.0f);
                }
                bad += compare(d_fo.read(total), ref, "Metal bell_add (cur,def)", 1e-6f);
            }
            std::memset(h_slots, 0, 2 * sizeof(MetalBellSlot));
            h_slots[1].has_cpu = has_cpu;
            h_slots[0].has_def_cpu = 1;
            d_fo.put(fo_init.data(), total * 4);
            d_cur.put(has_cpu ? cur_cpu.data() : poison.data(), total * 4);
            metal_bell_add(dev_slots + 1, d_cur.as(), d_fo.as(), total, stream, nullptr, nullptr);
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(total);
            for (int i = 0; i < total; ++i) ref[i] = fo_init[i] + (has_cpu ? cur_cpu[i] : 0.0f);
            bad += compare(d_fo.read(total), ref, "Metal bell_add (prev=null)", 1e-6f);
        }
    }

    // 5. Captured 3-slot ping-pong deferred Metal graph replay.

    {
        constexpr int n = 2, n_used = 8, n_embd = 64, total = n * n_embd;
        std::vector<int32_t> ids0 = {0, 1, 2, 4, 6, 3, 8, 10, 0, 2, 4, 6, 8, 10, 12, 14};
        std::vector<int32_t> ids1 = {5, 0, 2, 4, 6, 8, 10, 12, 0, 2, 4, 7, 6, 8, 10, 12};
        std::vector<int32_t> ids2 = {0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 9, 12};
        std::vector<float> wts(n * n_used, 0.125f);

        auto xn0 = values(total, 0.2f), xn1 = values(total, 0.4f), xn2 = values(total, 0.6f);
        auto fo_init = values(total, 1.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_ids0(ids0.size() * 4), d_ids1(ids1.size() * 4), d_ids2(ids2.size() * 4), d_wts(wts);
        d_ids0.put(ids0.data(), ids0.size() * 4);
        d_ids1.put(ids1.data(), ids1.size() * 4);
        d_ids2.put(ids2.data(), ids2.size() * 4);
        Buffer d_xn0(xn0), d_xn1(xn1), d_xn2(xn2), d_bell_ids(kMetalBellMaxJobs * 4);
        Buffer d_slots(3 * sizeof(MetalBellSlot));
        Buffer d_bx0(total * 4), d_bx1(total * 4), d_bcpu(total * 4), d_bdef0(total * 4), d_bdef1(total * 4);
        Buffer d_fo(fo_init);

        auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
        auto* dev_slots = static_cast<MetalBellSlot*>(d_slots.ptr);
        float* h_bx[2] = {static_cast<float*>(g::host_view(d_bx0.ptr)), static_cast<float*>(g::host_view(d_bx1.ptr))};
        auto* h_bcpu = static_cast<float*>(g::host_view(d_bcpu.ptr));
        float* h_bdef[2] = {static_cast<float*>(g::host_view(d_bdef0.ptr)), static_cast<float*>(g::host_view(d_bdef1.ptr))};
        float* d_bx[2] = {d_bx0.as(), d_bx1.as()};
        float* d_bdef[2] = {d_bdef0.as(), d_bdef1.as()};

        ck(g::begin_capture(stream));
        metal_bell_ring(d_tab.as<const void*>(), d_ids0.as<int32_t>(), d_wts.as(), d_xn0.as(),
                        d_bell_ids.as<int32_t>(), dev_slots + 0, d_bx[0], 0, n, n_used, n_embd, 0, 0.0f, 0, stream, 4);
        ck(g::metal::bell_record_signal(stream, 1));
        ck(g::metal::bell_record_wait(stream, 2));
        metal_bell_add(dev_slots + 0, d_bcpu.as(), d_fo.as(), total, stream, nullptr, nullptr);

        metal_bell_ring(d_tab.as<const void*>(), d_ids1.as<int32_t>(), d_wts.as(), d_xn1.as(),
                        d_bell_ids.as<int32_t>(), dev_slots + 1, d_bx[1], 1, n, n_used, n_embd, 0, 0.0f, 0, stream, 0);
        ck(g::metal::bell_record_signal(stream, 3));
        ck(g::metal::bell_record_wait(stream, 4));
        metal_bell_add(dev_slots + 1, d_bcpu.as(), d_fo.as(), total, stream, dev_slots + 0, d_bdef[0]);

        metal_bell_ring(d_tab.as<const void*>(), d_ids2.as<int32_t>(), d_wts.as(), d_xn2.as(),
                        d_bell_ids.as<int32_t>(), dev_slots + 2, d_bx[0], 2, n, n_used, n_embd, 0, 0.0f, 0, stream, 8);
        ck(g::metal::bell_record_signal(stream, 5));
        ck(g::metal::bell_record_wait(stream, 6));
        metal_bell_add(dev_slots + 2, d_bcpu.as(), d_fo.as(), total, stream, dev_slots + 1, d_bdef[1]);

        g::Graph gr = nullptr;
        ck(g::end_capture(stream, &gr));
        g::GraphExec ex = nullptr;
        ck(g::graph_instantiate(&ex, gr));
        ck(g::graph_destroy(gr));

        for (int rep = 0; rep < 2; ++rep) {
            const float scale = float(rep + 1);
            d_fo.put(fo_init.data(), total * 4);
            const uint64_t base = g::metal::bell_begin_pass(stream, 3);
            ck(g::graph_launch(ex, stream));
            ck(g::metal::submit(stream));

            if (!g::metal::bell_wait_host(stream, base + 1, 5000)) { g::metal::bell_unwind_host(stream, base + 6); ++bad; break; }
            if (h_slots[0].n_jobs != 1 || h_slots[0].defer_n_jobs != 1) ++bad;
            for (int i = 0; i < total; ++i) {
                if (h_bx[0][i] != xn0[i]) { ++bad; break; }
                h_bcpu[i] = scale * 0.10f * float(i % 5);
            }
            h_slots[0].has_cpu = 1;
            g::metal::bell_signal_host(stream, base + 2);
            for (int i = 0; i < total; ++i) h_bdef[0][i] = scale * 0.20f * float(i % 7);
            h_slots[0].has_def_cpu = 1;

            if (!g::metal::bell_wait_host(stream, base + 3, 5000)) { g::metal::bell_unwind_host(stream, base + 6); ++bad; break; }
            if (h_slots[1].n_jobs != 0 || h_slots[1].defer_n_jobs != 2) ++bad;
            for (int i = 0; i < total; ++i) {
                if (h_bx[1][i] != xn1[i]) { ++bad; break; }
                h_bcpu[i] = 99999.0f;
            }
            h_slots[1].has_cpu = 0;
            g::metal::bell_signal_host(stream, base + 4);
            for (int i = 0; i < total; ++i) h_bdef[1][i] = scale * 0.30f * float(i % 11);
            h_slots[1].has_def_cpu = 1;

            if (!g::metal::bell_wait_host(stream, base + 5, 5000)) { g::metal::bell_unwind_host(stream, base + 6); ++bad; break; }
            if (h_slots[2].n_jobs != 1 || h_slots[2].defer_n_jobs != 0) ++bad;
            for (int i = 0; i < total; ++i) {
                if (h_bx[0][i] != xn2[i]) { ++bad; break; }
                h_bcpu[i] = scale * 0.40f * float(i % 13);
            }
            h_slots[2].has_cpu = 1;
            g::metal::bell_signal_host(stream, base + 6);
            h_slots[2].has_def_cpu = 0;

            ck(g::stream_synchronize(stream));
            std::vector<float> ref(total);
            for (int i = 0; i < total; ++i) {
                ref[i] = fo_init[i]
                       + scale * 0.10f * float(i % 5)
                       + scale * 0.20f * float(i % 7)
                       + scale * 0.30f * float(i % 11)
                       + scale * 0.40f * float(i % 13);
            }
            bad += compare(d_fo.read(total), ref, "Metal doorbell deferred 3-slot graph", 1e-5f);
        }
        ck(g::graph_exec_destroy(ex));
    }

    // 6. Multi-chunk Metal Doorbell CBs (10 slots split into 3 chunks [0,4), [4,8), [8,10)) with cross-chunk
    //    --defer-rank ping-pong deferral + mid-pass bell_unwind_host recovery.
    {
        constexpr int kSlots = 10, n = 2, n_used = 8, n_embd = 64, total = n * n_embd;
        const std::pair<int, int> chunks[3] = {{0, 4}, {4, 8}, {8, 10}};
        std::vector<float> wts(n * n_used, 0.125f);
        auto fo_init = values(total, 1.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_wts(wts), d_bell_ids(kMetalBellMaxJobs * 4), d_slots(kSlots * sizeof(MetalBellSlot));
        Buffer d_bx0(total * 4), d_bx1(total * 4), d_bcpu(total * 4), d_bdef0(total * 4), d_bdef1(total * 4);
        Buffer d_fo(fo_init);

        auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
        auto* dev_slots = static_cast<MetalBellSlot*>(d_slots.ptr);
        float* h_bx[2] = {static_cast<float*>(g::host_view(d_bx0.ptr)), static_cast<float*>(g::host_view(d_bx1.ptr))};
        auto* h_bcpu = static_cast<float*>(g::host_view(d_bcpu.ptr));
        float* h_bdef[2] = {static_cast<float*>(g::host_view(d_bdef0.ptr)), static_cast<float*>(g::host_view(d_bdef1.ptr))};
        float* d_bx[2] = {d_bx0.as(), d_bx1.as()};
        float* d_bdef[2] = {d_bdef0.as(), d_bdef1.as()};

        std::deque<Buffer> d_ids, d_xns;
        std::vector<std::vector<float>> xns;
        xns.reserve(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            std::vector<int32_t> ids(n * n_used, 0);
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < n_used; ++k) ids[r * n_used + k] = (2 * k) % n_exp;
            ids[0 * n_used + 1] = (2 * s + 1) % n_exp;
            ids[1 * n_used + 5] = (2 * s + 3) % n_exp;
            d_ids.emplace_back(ids.size() * 4);
            d_ids.back().put(ids.data(), ids.size() * 4);
            xns.push_back(values(total, 0.1f * float(s + 1)));
            d_xns.emplace_back(xns.back());
        }

        g::GraphExec chunk_ex[3] = {};
        for (int c = 0; c < 3; ++c) {
            ck(g::begin_capture(stream));
            for (int s = chunks[c].first; s < chunks[c].second; ++s) {
                const int defer_from = (s + 1 < kSlots) ? 4 : n_used;
                metal_bell_ring(d_tab.as<const void*>(), d_ids[s].as<int32_t>(), d_wts.as(), d_xns[s].as(),
                                d_bell_ids.as<int32_t>(), dev_slots + s, d_bx[s & 1], s, n, n_used, n_embd,
                                0, 0.0f, 0, stream, defer_from);
                ck(g::metal::bell_record_signal(stream, uint64_t(2 * s + 1)));
                ck(g::metal::bell_record_wait(stream, uint64_t(2 * s + 2)));
                const MetalBellSlot* prev_slot = s > 0 ? dev_slots + (s - 1) : nullptr;
                const float* prev_def = s > 0 ? d_bdef[(s - 1) & 1] : nullptr;
                metal_bell_add(dev_slots + s, d_bcpu.as(), d_fo.as(), total, stream, prev_slot, prev_def);
            }
            g::Graph gr = nullptr;
            ck(g::end_capture(stream, &gr));
            ck(g::graph_instantiate(&chunk_ex[c], gr));
            ck(g::graph_destroy(gr));
        }

        auto run_chunked_pass = [&](float scale) {
            d_fo.put(fo_init.data(), total * 4);
            const uint64_t base = g::metal::bell_begin_pass(stream, kSlots);
            for (int c = 0; c < 3; ++c) {
                ck(g::graph_launch(chunk_ex[c], stream));
                ck(g::metal::submit(stream));
                for (int s = chunks[c].first; s < chunks[c].second; ++s) {
                    if (!g::metal::bell_wait_host(stream, base + uint64_t(2 * s + 1), 5000)) {
                        g::metal::bell_unwind_host(stream, base + uint64_t(2 * kSlots));
                        ++bad;
                        return;
                    }
                    const int want_imm = (s + 1 < kSlots) ? 1 : 2;
                    const int want_def = (s + 1 < kSlots) ? 1 : 0;
                    if (h_slots[s].il != s || h_slots[s].n_jobs != want_imm || h_slots[s].defer_n_jobs != want_def) ++bad;
                    for (int i = 0; i < total; ++i) {
                        if (h_bx[s & 1][i] != xns[s][i]) { ++bad; break; }
                        h_bcpu[i] = scale * 0.05f * float(s + 1) * float((i % 7) + 1);
                    }
                    h_slots[s].has_cpu = 1;
                    g::metal::bell_signal_host(stream, base + uint64_t(2 * s + 2));
                    if (want_def > 0) {
                        for (int i = 0; i < total; ++i)
                            h_bdef[s & 1][i] = scale * 0.03f * float(s + 1) * float((i % 5) + 1);
                        h_slots[s].has_def_cpu = 1;
                    } else {
                        h_slots[s].has_def_cpu = 0;
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                }
            }
            ck(g::stream_synchronize(stream));
            std::vector<float> ref = fo_init;
            for (int s = 0; s < kSlots; ++s) {
                for (int i = 0; i < total; ++i) {
                    ref[i] += scale * 0.05f * float(s + 1) * float((i % 7) + 1);
                    if (s + 1 < kSlots) ref[i] += scale * 0.03f * float(s + 1) * float((i % 5) + 1);
                }
            }
            bad += compare(d_fo.read(total), ref, "Metal doorbell chunked 10-slot deferred pass", 1e-4f);
        };

        run_chunked_pass(1.0f);
        run_chunked_pass(2.0f);

        {
            const uint64_t abase = g::metal::bell_begin_pass(stream, kSlots);
            ck(g::graph_launch(chunk_ex[0], stream));
            ck(g::metal::submit(stream));
            if (!g::metal::bell_wait_host(stream, abase + 1, 5000)) ++bad;
            else h_slots[0].has_cpu = 0;
            g::metal::bell_unwind_host(stream, abase + uint64_t(2 * kSlots));
            ck(g::stream_synchronize(stream));
            run_chunked_pass(3.0f);
        }

        for (int c = 0; c < 3; ++c) ck(g::graph_exec_destroy(chunk_ex[c]));
    }

    ck(g::stream_destroy(stream));
    std::printf("Metal doorbell defer: %d errors\n", bad);
    return bad;
}

int metal_doorbell_tail_renorm() {
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    auto run_renorm_case = [&](const char* label, int n, int n_used,
                               const std::vector<const void*>& tab,
                               const std::vector<int32_t>& ids,
                               const std::vector<float>& wts,
                               int tail_skip, float skip_weight, int route_top, int defer_from,
                               bool tail_renorm, const std::vector<float>* escale = nullptr) {
        const int rr = n * n_used;
        const int n_embd = 64;
        auto xn = values(n * n_embd, 0.23f);
        std::vector<float> sentinel_x(n * n_embd, -555.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_ids(ids.size() * 4), d_wts(wts), d_xn(xn);
        d_ids.put(ids.data(), ids.size() * 4);
        Buffer d_bell_ids(kMetalBellMaxJobs * 4), d_slot(sizeof(MetalBellSlot)), d_bell_x(sentinel_x);
        Buffer d_esc(escale ? escale->size() * 4 : 4);
        if (escale) d_esc.put(escale->data(), escale->size() * 4);
        auto* h_slot = static_cast<MetalBellSlot*>(g::host_view(d_slot.ptr));
        std::memset(h_slot, 0x5A, sizeof(MetalBellSlot));

        metal_bell_ring(d_tab.as<const void*>(), d_ids.as<int32_t>(), d_wts.as(), d_xn.as(),
                        d_bell_ids.as<int32_t>(), static_cast<MetalBellSlot*>(d_slot.ptr), d_bell_x.as(),
                        /*il=*/9, n, n_used, n_embd, tail_skip, skip_weight, route_top, stream, defer_from,
                        tail_renorm, escale ? d_esc.as() : nullptr);
        ck(g::stream_synchronize(stream));

        // Build exact host reference matching Engine::moe()/moe_defer() + poly_metal_bell_ring.
        auto raw_prob = [&](int e, float wk) -> float {
            if (escale && e >= 0 && e < (int) escale->size()) {
                const float s = (*escale)[(size_t) e];
                return (s != 0.0f && std::isfinite(s)) ? (wk / s) : 0.0f;
            }
            return wk;
        };
        struct Job { int row, e, k; float w, raw, rel; };
        std::vector<int32_t> ref_bell(rr, -1);
        std::vector<float> ref_wts = wts;
        std::vector<float> w_orig(n, 0.0f), w_kept(n, 0.0f);
        std::vector<bool> pruned(n, false);
        std::vector<Job> misses;
        int ref_tail = 0;
        for (int row = 0; row < n; ++row) {
            float w_all = 0.0f;
            for (int k = 0; k < n_used; ++k) w_all += raw_prob(ids[row * n_used + k], wts[row * n_used + k]);
            w_orig[row] = w_all;
            for (int k = 0; k < n_used; ++k) {
                const int r = row * n_used + k;
                if (route_top > 0 && k >= route_top) {
                    ref_bell[r] = -1;
                    ++ref_tail;
                    pruned[row] = true;
                    continue;
                }
                const int e = ids[r];
                const float rk = raw_prob(e, wts[r]);
                if (e >= 0 && tab[e] != nullptr) {
                    ref_bell[r] = e;
                    w_kept[row] += rk;
                } else {
                    ref_bell[r] = -1;
                    if (e >= 0) misses.push_back({row, e, k, wts[r], rk, w_all > 0.0f ? rk / w_all : 1.0f});
                }
            }
        }
        std::vector<Job> kept;
        if (skip_weight > 0.0f) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].rel < skip_weight);
                if (low) { ++ref_tail; pruned[misses[i].row] = true; }
                else kept.push_back(misses[i]);
            }
        } else if (tail_skip > 0) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].k >= tail_skip);
                if (low) { ++ref_tail; pruned[misses[i].row] = true; }
                else kept.push_back(misses[i]);
            }
        } else {
            kept = misses;
        }
        if (tail_renorm) {
            for (const auto& jb : kept) w_kept[jb.row] += jb.raw;
            std::vector<float> scale(n, 1.0f);
            bool any_scale = false;
            for (int row = 0; row < n; ++row) {
                if (pruned[row] && std::isfinite(w_orig[row]) && std::isfinite(w_kept[row]) &&
                    w_orig[row] > 0.0f && w_kept[row] > 0.0f) {
                    const float denom = std::max(w_kept[row], 6.103515625e-5f * w_orig[row]);
                    const float ratio = w_orig[row] / denom;
                    if (std::isfinite(ratio) && ratio > 0.0f) {
                        scale[row] = ratio;
                        any_scale = true;
                    }
                }
            }
            if (any_scale) {
                for (int row = 0; row < n; ++row) {
                    if (scale[row] == 1.0f) continue;
                    for (int k = 0; k < n_used; ++k) {
                        const int r = row * n_used + k;
                        if (ref_bell[r] >= 0) ref_wts[r] *= scale[row];
                    }
                }
                for (auto& jb : kept) {
                    if (scale[jb.row] != 1.0f) jb.w *= scale[jb.row];
                }
            }
        }
        std::vector<Job> ref_imm, ref_def;
        if (defer_from >= 0 && defer_from < n_used) {
            for (size_t i = 0; i < kept.size(); ++i) {
                bool d = true;
                for (size_t j = 0; j < kept.size() && d; ++j)
                    if (kept[j].e == kept[i].e && kept[j].k < defer_from) d = false;
                if (d) ref_def.push_back(kept[i]);
                else ref_imm.push_back(kept[i]);
            }
        } else {
            ref_imm = kept;
        }

        int err = 0;
        if (h_slot->n_jobs != int(ref_imm.size()) || h_slot->defer_n_jobs != int(ref_def.size()) ||
            h_slot->tail_skipped != ref_tail) ++err;
        auto got_wts = d_wts.read(rr);
        if (!tail_renorm) {
            // Default off MUST leave d_wts bit-for-bit identical.
            if (std::memcmp(got_wts.data(), wts.data(), (size_t) rr * sizeof(float)) != 0) ++err;
        } else {
            for (int r = 0; r < rr; ++r) {
                if (std::isnan(ref_wts[r])) {
                    if (!std::isnan(got_wts[r])) ++err;
                } else if (std::fabs(got_wts[r] - ref_wts[r]) > 1e-5f * std::max(1.0f, std::fabs(ref_wts[r]))) {
                    ++err;
                }
            }
        }
        for (size_t i = 0; i < ref_imm.size(); ++i) {
            const float got = h_slot->job_w[i], want = ref_imm[i].w;
            if (std::isnan(want)) {
                if (!std::isnan(got)) ++err;
            } else if (std::fabs(got - want) > 1e-5f * std::max(1.0f, std::fabs(want))) {
                ++err;
            }
        }
        for (size_t i = 0; i < ref_def.size(); ++i) {
            const float got = h_slot->job_w[ref_imm.size() + i], want = ref_def[i].w;
            if (std::isnan(want)) {
                if (!std::isnan(got)) ++err;
            } else if (std::fabs(got - want) > 1e-5f * std::max(1.0f, std::fabs(want))) {
                ++err;
            }
        }
        auto got_x = d_bell_x.read(n * n_embd);
        const auto& exp_x = (ref_imm.empty() && ref_def.empty()) ? sentinel_x : xn;
        for (int i = 0; i < n * n_embd; ++i) {
            if (got_x[i] != exp_x[i]) { ++err; break; }
        }
        if (err) std::printf("FAIL renorm %s: %d mismatches\n", label, err);
        bad += err;
    };

    Buffer dummy_w(64);
    constexpr int n_exp = 32;
    std::vector<const void*> tab(n_exp, nullptr);
    for (int e = 0; e < n_exp; e += 2) tab[e] = dummy_w.ptr;

    // 1. skip_weight + defer_from with tail_renorm off (bit-identical) vs on (scales GPU hits + imm + def CPU jobs)
    {
        std::vector<int32_t> ids = {
            0, 2, 1, 3, 5, 4, 7, 6,
            0, 2, 4, 6, 1, 3, 5, 7,
        };
        std::vector<float> wts = {
            0.30f, 0.25f, 0.04f, 0.04f, 0.20f, 0.10f, 0.02f, 0.05f,
            0.29f, 0.20f, 0.10f, 0.08f, 0.03f, 0.25f, 0.02f, 0.03f,
        };
        run_renorm_case("skip_weight+defer off", 2, 8, tab, ids, wts, 0, 0.10f, 0, 4, false);
        run_renorm_case("skip_weight+defer on", 2, 8, tab, ids, wts, 0, 0.10f, 0, 4, true);
        run_renorm_case("tail_skip+defer on", 2, 8, tab, ids, wts, 6, 0.0f, 0, 4, true);
        run_renorm_case("route_top+defer on", 2, 8, tab, ids, wts, 0, 0.0f, 6, 4, true);
    }

    // 2. All misses skipped (n_jobs=0, defer_n_jobs=0): GPU hit weights MUST still be renormalized & bell_x untouched!
    {
        std::vector<int32_t> ids = {0, 2, 4, 6, 1, 3, 5, 7};
        std::vector<float> wts = {0.35f, 0.25f, 0.15f, 0.15f, 0.03f, 0.03f, 0.02f, 0.02f};
        run_renorm_case("all misses skipped, hits renormed", 1, 8, tab, ids, wts, 0, 0.05f, 0, 0, true);
    }

    // 3. Adversarial safety: all-experts-skipped (w_kept=0), zero weight sum, NaN, and subnormal w_kept
    {
        std::vector<const void*> all_miss(n_exp, nullptr);
        std::vector<int32_t> ids = {
            1, 3, 5, 7,   // row 0: all cold & rel=0.25 < 0.50 -> all skipped (w_kept == 0)
            1, 3, 5, 7,   // row 1: all zero weights (w_orig == 0)
            0, 1, 3, 5,   // row 2: NaN weight
            0, 1, 3, 5,   // row 3: tiny surviving weight (1e-38) vs 1.0 skipped -> bounded finite renorm
        };
        std::vector<const void*> tab_mix(n_exp, nullptr);
        tab_mix[0] = dummy_w.ptr;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> wts = {
            0.25f, 0.25f, 0.25f, 0.25f,
            0.0f,  0.0f,  0.0f,  0.0f,
            0.5f,  qnan,  0.2f,  0.3f,
            1e-38f, 0.4f, 0.3f,  0.3f,
        };
        run_renorm_case("adversarial all-skip/zero/NaN/subnormal", 4, 4, tab_mix, ids, wts, 1, 0.0f, 0, 4, true);
        // Also all-miss with skip_weight > 0.25 -> every expert skipped -> w_kept == 0, zero NaNs.
        std::vector<int32_t> ids_allskip = {1, 3, 5, 7};
        std::vector<float> wts_allskip = {0.25f, 0.25f, 0.25f, 0.25f};
        run_renorm_case("all-skipped skip_weight", 1, 4, all_miss, ids_allskip, wts_allskip, 0, 0.50f, 0, 4, true);
    }

    // 4. Gemma 4 non-uniform + negative escale parity: weak cold expert with huge escale=100 is still pruned,
    //    and surviving negative/tiny escale experts preserve sign & exact pre-scale renorm factor.
    {
        std::vector<float> escale(n_exp, 1.0f);
        escale[0] = 3.7f;    // hit, positive
        escale[2] = -2.5f;   // hit, negative
        escale[1] = 100.0f;  // weak cold miss with huge scale -> MUST be pruned!
        escale[3] = -0.05f;  // strong cold miss with tiny negative scale -> MUST be kept!
        std::vector<int32_t> ids = {0, 2, 3, 1};
        // Pre-scale probs: [0.45, 0.30, 0.20, 0.05] -> post-scale wts = prob * escale
        std::vector<float> wts = {0.45f * escale[0], 0.30f * escale[2], 0.20f * escale[3], 0.05f * escale[1]};
        run_renorm_case("gemma4 escale skip_weight+renorm", 1, 4, tab, ids, wts, 0, 0.10f, 0, 2, true, &escale);
    }

    ck(g::stream_destroy(stream));
    std::printf("Metal doorbell tail_renorm: %d errors\n", bad);
    return bad;
}

int main() {
    int bad = metal_doorbell_defer();
    bad += metal_doorbell_tail_renorm();
    return bad != 0;
}

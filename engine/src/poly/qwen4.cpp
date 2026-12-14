#include "qwen4.hpp"
#include "q35_scratch_arena.hpp"
#include "dflash_budget.hpp"
#include "dflash_rank.hpp"
#include "draft_vocab.hpp"
#include "draft_head_q4.hpp"
#include <fstream>
#ifdef STRATA_ARV_CUDA
#include "mmq.hpp"
#include "fattn.hpp"
#include "qwen4_qsa_verify.hpp"
#endif
#include "strata/poly/cold_budget.hpp"
#include "runtime.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/poly/kernels.hpp"
#include "qwen4_ops.hpp"
#ifdef STRATA_GPU_METAL
#include "../../metal/src/poly/quantized.hpp"
#endif
#include "strata/artifact/dequant.hpp"
#include "strata/quant/types.hpp"
#include "strata/kernels/native_mmvq.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#include "strata/core/layout.hpp"
#include "strata/kernels/qwen4_cuda.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/iq_kernels.hpp"
#ifdef STRATA_POLY_USE_MAIN_QWEN4_KERNELS
namespace q4_cuda = strata::kernels;
#else
namespace q4_cuda = strata::kernels::qwen4;
#endif
#endif
#include <cstring>
#include <cstdlib>
#include <tuple>
#include <cmath>

namespace strata::poly {
namespace {
constexpr auto q8 = uint32_t(quant::Type::Q8_0);
#ifdef STRATA_ARV_CUDA
// PolyStrata 316008cc / #557. These projections consume the same
// normalized Q8_1 rows and write disjoint parts of the attention arena.
template<int N>
bool q4_mixed_decode(const Dev* const (&weights)[N], float* const (&outputs)[N],
                     const void* xq, int n, void* stream) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_POLY_QWEN4_LIN_MIXED");
        return v && !std::strcmp(v, "1");
    }();
    if (!enabled || !xq || n < 1 || n > 2) return false;
    static_assert(N >= 2 && N <= 8);
    const int width = weights[0]->n_in;
    const bool b6 = n > 1 && kernels::native_mmvq_b6_rows() > 0;
    kernels::NativeMmvqMany m{};
    int types[N];
    bool same = true;
    for (int i = 0; i < N; ++i) {
        const auto& w = *weights[i];
        if (!w.p || w.scale != 1.f || w.n_in != width || !outputs[i]) return false;
        // Keep the large B6 products on their dedicated multi-row kernel.
        const int t = int(w.type);
        using T = quant::Type;
        if (b6 && w.n_out >= 1024 && (t == int(T::Q4_K) || t == int(T::Q5_K) ||
                                     t == int(T::Q6_K) || t == int(T::IQ4_XS))) return false;
        types[i] = t;
        same = same && t == types[0];
        m.w[i] = w.p;
        m.x_q8_1[i] = xq;
        m.y[i] = outputs[i];
        m.n_out[i] = w.n_out;
    }
    m.count = N;
    if (n == 1 && same && kernels::native_mmvq_many_fits(types[0], m, width)) {
        kernels::native_mmvq_many(types[0], m, width, stream);
    } else if (n == 1) {
        if (!kernels::native_mmvq_mixed(types, m, width, stream)) return false;
    } else {
        if (!kernels::native_mmvq_mixed_rows(types, m, width, n, stream)) return false;
    }
    static thread_local bool logged[3]{};
    if (!logged[n]) {
        std::fprintf(stderr, "Qwen4 CUDA: mixed projections=%d rows=%d\n", N, n);
        logged[n] = true;
    }
    return true;
}

constexpr int horizon_capacity = 1024;
bool device_qsa_default(const Options& o) {
    if (!o.basinkv || o.basin_index != "qsa") return false;
    const char* defer = std::getenv("STRATA_BASINKV_DEFER");
    return !defer || !std::strcmp(defer, "0");
}

bool horizon_enabled() {
    const char* mode = std::getenv("STRATA_BASINKV_PREFILL_MODE");
    return !mode || !std::strcmp(mode, "selective");
}
#endif
constexpr int E = 2048, H = 4 * E;
constexpr size_t history = 9 * H + 2; // convolution and two previous token IDs
} // namespace

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
bool Qwen4::cuda_defaults(const Shards& file, Options& o) {
    const char* enabled = std::getenv("STRATA_POLY_QWEN4_AUTO");
    if (!o.cli_kernel_defaults || o.dump || o.freeze_experts || o.lock_experts ||
        o.defer_rank >= 0 || !o.layer_split.empty() ||
        (!o.qwen4_cuda_fast && (std::getenv("STRATA_GPU_EXPERTS") || std::getenv("STRATA_FREEZE_EXPERTS"))) ||
        (enabled && std::strcmp(enabled, "0") == 0)) return false;

#ifdef STRATA_ARV_CUDA
    // An explicit host override also disables automatic drafting, which needs device QSA.
    const char* device = std::getenv("STRATA_BASINKV_DEVICE");
    if (o.basinkv && (!device_qsa_default(o) || (device && std::strcmp(device, "1")))) return true;
#endif
    // Placement also works for ordinary decode. Only drafting needs the extra block.
    const auto* draft = file.get("qwen4exp.nextn_predict_layers");
    if (!o.draft || o.window == 1 || o.prompt_batch == 1 || !draft || draft->u != 1) return true;
    // The architecture probe hides draft tensors. Some exports keep the
    // metadata but omit the block. Only an explicit MTP request should fail.
    if (!o.qwen4_mtp) {
        // Match both the architecture probe and load() when the last
        // PLE-only shard was replaced by an external table.
        const Shards with_draft(o.model, true, o.model_shards, !o.ple_gguf.empty());
        if (!with_draft.find("blk.40.nextn.eh_proj.weight") ||
            with_draft.find("blk.40.nextn.embed_tokens.weight") ||
            with_draft.find("blk.40.nextn.shared_head_head.weight")) return true;
        o.qwen4_mtp = true;
        std::fprintf(stderr, "Qwen4 CUDA: automatic embedded MTP\n");
    }
    return true;
}

void Qwen4::seed_profile(std::vector<int64_t>& counts, size_t layers) {
    static constexpr uint16_t seed[] = {
#include "qwen4_iq2.inc"
    };
    static_assert(sizeof(seed) / sizeof(seed[0]) == 41 * 256);
    counts.assign(seed, seed + layers * 256);
    std::fprintf(stderr, "Qwen4 CUDA: built-in Qwen4 expert profile (IQ2 calibration)\n");
}
#endif

#ifdef STRATA_ARV_CUDA
void deferred_run(void*, unsigned, Q4Args);
void deferred_q4_index_append(void*, const float*, const float*, float*, int, int, float, float);
void deferred_q4_index_score(void*, float*, float*, float*, int, int, int);
void deferred_q4_cells(void*, const float*, int, const long long*, int, int, int*, int*, bool);
void deferred_attention(void*, const float*, const void*, const void*, const int*, const int*, float*, float*, int, size_t);

void Qwen4::q4_run(void* stream, unsigned groups, Q4Args args) {
    if (basin_ && basin_->deferred()) deferred_run(stream, groups, args);
    else strata::poly::q4_run(stream, groups, args);
}

void Qwen4::stage_exact_prompt(int layer, int pos, int n) {
    if (q4_batch_kv_f16_enabled()) {
        q4_kv_append_f16(basin_stage_k_, basin_stage_v_, k_, v_, n_kv_ * head_dim_, pos, n, st_);
    } else {
        store_f16(k_, basin_stage_k_, n_kv_ * head_dim_, pos, n, st_);
        store_f16(v_, basin_stage_v_, n_kv_ * head_dim_, pos, n, st_);
    }
    basin_->stage_prompt(layer, pos, n, basin_stage_k_, basin_stage_v_, st_);
}
#endif

#ifdef STRATA_ARV_CUDA
// Adapt PolyStrata 316008cc and the cold expert budget fix d72af680.
// Keep the mmap target charged until unload, just like mapped experts.
// The worker only reads the mapping and never locks its pages.
void Qwen4::start_ple_warmer() {
    const char* enable = std::getenv("STRATA_POLY_QWEN4_PLE_WARM");
    if (!enable || std::strcmp(enable, "1") || opt_.ple_io != "mmap" || !table_ ||
        !locked_.empty() || ple_reader_ || !host_budget_ || ple_warmer_.joinable()) return;
    const auto v = host_budget_->view();
    // The host planner already knows the mapped expert target. A private
    // slot pool can still fault in later unless it was pinned at load.
    const size_t pending = saturating_add_sz(v.bytes(HostUse::mapped_target),
                                             opt_.lock_experts ? 0 : pool_bytes_);
    if (v.admission_error() ||
        !should_warm_ple_table(v.os.physical.value_or(0), ple_bytes_, pending, v.physical_floor) ||
        !host_budget_->acquire(HostUse::mapped_target, ple_bytes_)) {
        std::fprintf(stderr, "Qwen4 CUDA: PLE warm skipped by host budget\n");
        return;
    }
    try {
        ple_warmer_ = std::thread([this, pending, total = ple_bytes_, base = table_] {
            constexpr size_t chunk = size_t(4) << 20;
            volatile uint8_t sink = 0;
            size_t at = 0;
            while (at < total && !map_quit_.load(std::memory_order_relaxed)) {
                if (at % (size_t(64) << 20) == 0) {
                    const auto now = host_budget_->view();
                    if (now.admission_error() ||
                        !should_warm_ple_table(*now.os.physical, total - at, pending, now.physical_floor)) break;
                }
                const size_t end = at + std::min(chunk, total - at);
                for (size_t i = at; i < end; i += 4096) sink = base[i];
                sink = base[end - 1];
                at = end;
            }
            (void) sink;
            // Keep only pages actually visited in the mapped target.
            ple_warm_charge_ = at;
            host_budget_->release(HostUse::mapped_target, total - at);
            std::fprintf(stderr, "Qwen4 CUDA: PLE warm bytes=%llu total=%llu\n",
                         (unsigned long long) at, (unsigned long long) total);
        });
    } catch (const std::exception& e) {
        host_budget_->release(HostUse::mapped_target, ple_bytes_);
        std::fprintf(stderr, "Qwen4 CUDA: PLE warm skipped (%s)\n", e.what());
    }
}
#endif

Qwen4::~Qwen4() {
#ifdef STRATA_ARV_CUDA
    if (ple_warmer_.joinable()) {
        map_quit_.store(true, std::memory_order_relaxed);
        ple_warmer_.join();
        host_budget_->release(HostUse::mapped_target, ple_warm_charge_);
    }
#endif
    drain_model_stream();
#ifdef STRATA_ARV_CUDA
    q4_lm_head_sm120_destroy(lm_head_sm120_);
#endif
#ifdef STRATA_GPU_METAL
    if (draft_bell_steps_)
        std::fprintf(stderr, "strata-poly: Metal draft steps=%llu CPU picks=%llu\n",
                     (unsigned long long) draft_bell_steps_, (unsigned long long) draft_bell_misses_);
    if (metal_bell_layers_)
        std::fprintf(stderr, "strata-poly: Metal single-slot layers=%llu CPU picks=%llu\n",
                     (unsigned long long) metal_bell_layers_, (unsigned long long) metal_bell_misses_);
    // Release the no-copy view before the GGUF (possibly ple_gg_) is unmapped.
    if (metal_ple_base_) gpu::host_unregister(metal_ple_base_);
    if (metal_token_base_) gpu::host_unregister(metal_token_base_);
#endif
#if defined(STRATA_ARV_CUDA) || defined(STRATA_GPU_METAL)
    read_ends();
    if (ple_reader_ && ple_reader_->is_open() && !ple_pending_count_) {
        if (ple_draft_rows_)
            std::fprintf(stderr, "strata-poly: Qwen4 PLE draft rows=%llu\n", (unsigned long long) ple_draft_rows_);
        if (ple_prefetched_)
            std::fprintf(stderr, "strata-poly: Qwen4 PLE ahead rows=%llu\n", (unsigned long long) ple_prefetched_);
        const auto& s = ple_reader_->stats();  // synchronous collect, no background keep-alive
        std::fprintf(stderr, "strata-poly: Qwen4 direct PLE requests=%llu hits=%llu reads=%llu bytes=%llu wait_ms=%.1f\n",
                     (unsigned long long) s.requests, (unsigned long long) s.cache_hits, (unsigned long long) s.reads,
                     (unsigned long long) s.bytes, s.wait_us / 1000.0);
    }
#endif
#ifdef STRATA_ARV_CUDA
    if (basin_ && basin_calls_) {
        try {
            uint64_t admitted = 0;
            const auto count = [&](BasinSequence& seq) {
                for (int i = 0; i < seq.pool->config().n_layers; ++i)
                    admitted += seq.pool->read_admitted_count(i, st_);
            };
            count(primary_basin_);
            for (auto& seq : batch_basins_) count(seq);
            std::fprintf(stderr, "ARV BasinKV attention calls=%zu admitted_blocks=%llu (includes priming)\n",
                         basin_calls_, static_cast<unsigned long long>(admitted));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ARV BasinKV counters unavailable: %s\n", e.what());
        }
    }
#endif
    for (auto [p, bytes] : locked_)
        platform::unlock_resident(p, bytes);
}

void Qwen4::load_geometry() {
    check_tu_abi(this, opt_, &dg_, &split_, "qwen4");
#ifdef STRATA_ARV_CUDA
    // Keep the upload engine available to stage experts during multi-call reads.
    const char* tables = std::getenv("STRATA_QWEN4_KERNEL_TABLES");
    if (tables && !std::strcmp(tables, "2")) kernel_tables_ = 2;
    else kernel_tables_ = tables && !std::strcmp(tables, "1");
#endif
    if (!opt_.layer_split.empty() || !opt_.draft_model.empty())
        throw std::runtime_error("Qwen4 supports one GPU and the embedded draft only");
#ifndef STRATA_ARV_CUDA
    if (opt_.batch_mtp) throw std::invalid_argument("Qwen4 --batch-mtp requires CUDA");
#endif
    if (opt_.batch_mtp && (!opt_.batch || !opt_.draft || !opt_.qwen4_mtp || (opt_.window && opt_.window != 2)))
        throw std::invalid_argument("Qwen4 --batch-mtp requires --batch, --qwen4-mtp and --window 2 or omitted");
    if (opt_.batch && (!opt_.basinkv || opt_.basin_index != "qsa" || opt_.basin_quant != "int8" ||
                       opt_.graphs || (!opt_.batch_mtp && (opt_.draft || opt_.qwen4_mtp)) ||
                       !opt_.qwen4_dflash.empty() || opt_.qwen4_probe || opt_.dump))
        throw std::runtime_error("Qwen4 --batch needs eager BasinKV QSA INT8 with --no-graphs and either --no-draft or --batch-mtp");
    if (const char* path = std::getenv("STRATA_POLY_QWEN4_TAPS"); path && *path) {
        if (opt_.qwen4_mtp) throw std::invalid_argument("DFlash2 tap capture excludes MTP");
        if (opt_.batch) throw std::invalid_argument("Qwen4 --batch excludes DFlash2 taps");
        taps_ = std::make_unique<Qwen4Taps>(path);
        opt_.graphs = false; // Host capture must run on each pass.
        std::fprintf(stderr, "Qwen4 DFlash2 diagnostic taps active, graphs disabled, limit 256 rows\n");
    }
    if (!opt_.qwen4_dflash.empty()) {
        if (taps_ || opt_.qwen4_probe || opt_.qwen4_mtp || opt_.dump)
            throw std::invalid_argument("native DFlash2 excludes taps, probe, MTP and dump");
    }
    if (opt_.qwen4_mtp && (!opt_.draft || opt_.window == 1))
        throw std::runtime_error("--qwen4-mtp needs drafting and a window of at least two tokens");
#if !defined(STRATA_USE_HIP)
    adaptive_prompt_ = opt_.auto_prompt && !opt_.dump;
    if (adaptive_prompt_) opt_.prompt_batch = 2048;
#endif
#ifdef STRATA_ARV_CUDA
    // Keep auto batches inside the selective staging limit. Explicit sizes
    // retain the original fallback for oversized chunks.
    if (adaptive_prompt_ && opt_.basinkv && opt_.basin_index == "qsa" && horizon_enabled()) {
        const char* deferred = std::getenv("STRATA_BASINKV_DEFER");
        horizon_auto_ = !deferred || std::strcmp(deferred, "1") != 0;
        opt_.prompt_batch = horizon_capacity;
    }
    const char* device = std::getenv("STRATA_BASINKV_DEVICE");
    const bool q8_qsa = qsa_hot_q8();
    // Four-row MTP diverged on continuation. Native DFlash2 is a separate
    // one-shot mode. Above four rows the existing index rollback restores
    // the partial group. verification_limit() still protects the KV seal.
    const bool q8_mtp = q8_qsa && opt_.draft && opt_.qwen4_mtp && opt_.window >= 2 && opt_.window <= 3 &&
                        opt_.draft_model.empty() && !opt_.qwen4_tree;
    const bool q8_df = q8_qsa && !opt_.qwen4_dflash.empty() && opt_.window >= 2 && opt_.window <= 8 &&
                       (!opt_.qwen4_tree || opt_.window == 8) && !opt_.draft && opt_.draft_model.empty();
    if (q8_qsa && (((opt_.draft || opt_.qwen4_mtp) && !q8_mtp) || opt_.batch ||
                   (!opt_.qwen4_dflash.empty() && !q8_df) || opt_.qwen4_probe))
        throw std::invalid_argument("Q8_0 QSA requires one sequence with no draft, MTP window 2 or 3 or DFlash2 window 2 to 8");
    if (q8_df && opt_.qwen4_tree) {
        const char* direct = std::getenv("STRATA_QSA_V3_VERIFY_Q8");
        if (!opt_.graphs || (direct && !std::strcmp(direct, "1")))
            throw std::invalid_argument("Q8_0 tree8 requires CUDA graphs and staged QSA verification");
    }
    if (q8_df && opt_.window >= 3) {
        // Keep the ordered qsa_row writer. Union writes and the fast
        // proposal path have separate assumptions about the FP16 tail.
        for (const char* key : {"STRATA_DF2_UNION", "STRATA_DF2_FAST"}) {
            const char* v = std::getenv(key);
            if (v && !std::strcmp(v, "1"))
                throw std::invalid_argument("Q8_0 DFlash2 window " + std::to_string(opt_.window) + " excludes " + key);
        }
    }
    if (q8_qsa && opt_.graphs && (!device || std::strcmp(device, "1")))
        throw std::invalid_argument("Q8_0 QSA graphs require STRATA_BASINKV_DEVICE=1");
    const bool use_device = opt_.qwen4_mtp || (!opt_.qwen4_dflash.empty() && opt_.basin_index == "qsa") ||
                            (!q8_qsa && opt_.cli_kernel_defaults && device_qsa_default(opt_));
    if (opt_.batch && device && !std::strcmp(device, "1"))
        throw std::invalid_argument("Qwen4 --batch requires eager host QSA");
    basin_device_ = !opt_.batch && opt_.basinkv && (device ? !std::strcmp(device, "1") : use_device);
    if (q8_df && !basin_device_)
        throw std::invalid_argument("Q8_0 DFlash2 requires device QSA");
    if (basin_device_ && opt_.basin_index != "qsa")
        throw std::invalid_argument("STRATA_BASINKV_DEVICE requires QSA");
    if (opt_.basinkv && opt_.qwen4_mtp && !basin_device_ && !opt_.batch_mtp)
        throw std::invalid_argument("BasinKV MTP requires STRATA_BASINKV_DEVICE=1");
    if (opt_.batch && !opt_.batch_mtp) {
        const char* batch_gdn = std::getenv("STRATA_POLY_QWEN4_BATCH_GDN");
        batch_gdn_ = batch_gdn && std::strcmp(batch_gdn, "1") == 0;
        batch_gdn_trace_ = batch_gdn_ && std::getenv("STRATA_POLY_QWEN4_TRACE");
    }
#endif
    const char* fast_df = std::getenv("STRATA_DF2_FAST");
    df_fast_ = basin_device_ && !opt_.qwen4_dflash.empty() && fast_df && !std::strcmp(fast_df, "1");
    if (opt_.qwen4_probe || !opt_.qwen4_dflash.empty())
        opt_.window = dflash_window_limit(opt_.window, !opt_.qwen4_dflash.empty(), basin_device_, opt_.prompt_batch);
    df_open_groups_ = basin_device_ && !opt_.qwen4_dflash.empty() && (opt_.window > 4 || df_fast_);
    opt_.draft = opt_.qwen4_mtp;
    const bool default_window = opt_.cli_kernel_defaults && basin_device_ && opt_.draft && !opt_.window;
    if (opt_.draft && opt_.window > 2 && basin_device_) {
        if (opt_.window > 4) throw std::invalid_argument("Qwen4 BasinKV MTP supports windows 2 to 4");
        std::fprintf(stderr, "Qwen4 experimental chained MTP window=%d\n", opt_.window);
    } else if (opt_.qwen4_probe || !opt_.qwen4_dflash.empty()) {
        if ((opt_.qwen4_probe && !taps_) || opt_.prompt_batch < 2 || opt_.dump)
            throw std::invalid_argument("Qwen4 probe needs STRATA_POLY_QWEN4_TAPS and batch capacity >= 2");
        if (opt_.window < 2 || opt_.window > 8 || opt_.window > opt_.prompt_batch)
            throw std::invalid_argument("Qwen4 DFlash2 requires a window of 2 to 8 within prompt capacity");
        if (opt_.window > 4 && (opt_.qwen4_dflash.empty() || !basin_device_))
            throw std::invalid_argument("windows above 4 require native DFlash2 with CUDA device BasinKV QSA");
    } else opt_.window = opt_.draft ? 2 : 1;
    // Only the proposal head may use a vocabulary subset. The verifier
    // always scores the full vocabulary, including tokens outside it.
    if (!opt_.qwen4_dflash.empty()) {
        if (opt_.draft_vocab < 0) opt_.draft_vocab = 131072;
        if (opt_.draft_vocab && opt_.draft_vocab < 16)
            throw std::invalid_argument("DFlash2 --draft-vocab needs at least 16 candidates or 0 for all");
    } else if (!basin_device_) opt_.draft_vocab = 0;
    else if (opt_.cli_kernel_defaults && opt_.draft_vocab < 0) opt_.draft_vocab = 131072;
#if defined(STRATA_GPU_METAL)
    if (adaptive_prompt_ && opt_.metal_optimize) prompt_boundary_ = 2052;
    trace_draft_ = std::getenv("STRATA_POLY_QWEN4_TRACE") != nullptr;
    const char* mixed = std::getenv("STRATA_METAL_LIN_MIXED");
    metal_lin_mixed_ = opt_.metal_optimize && mixed && !std::strcmp(mixed, "1");
    const char* pieces = std::getenv("STRATA_POLY_QWEN4_METAL_PIECES");
    metal_piecewise_ = opt_.qwen4_metal_fast || (opt_.metal_balanced && pieces && std::strcmp(pieces, "1") == 0);
    opt_.graphs = opt_.graphs && opt_.metal_optimize;
    const char* poll = std::getenv("STRATA_POLY_QWEN4_SPIN");
    metal_poll_decode_ = opt_.qwen4_metal_fast || (opt_.metal_optimize && poll && std::strcmp(poll, "1") == 0);
    if (opt_.qwen4_metal_fast)
        std::fprintf(stderr, "strata-poly: Qwen4 Metal fast enabled (incremental buffers, spin polling, automatic experts)\n");
#elif defined(STRATA_USE_HIP)
    opt_.graphs = false;
#else
    const auto* down = gg_->find("blk.0.hc_attn_down_inject.weight");
    if (!down) down = gg_->find("blk.0.hc_attn_down.weight");
    const bool compatible = q4_cuda::fused_gr_supported(E, 4, 256);
    const bool q5_mix = compatible && down && down->type == uint32_t(quant::Type::Q5_K);
    const bool fast = compatible && down && (q5_mix || down->type == q8);
    // Native kernels cache environment switches process-wide. Leave multi-model
    // library callers alone and respect explicit overrides in the single-model CLI.
    if ((fast && opt_.cli_kernel_defaults) || opt_.kv_format == KvFmt::kNvfp4) {
        int device;
        cudaDeviceProp prop{};
        ck(cudaGetDevice(&device), "Qwen4 device");
        ck(cudaGetDeviceProperties(&prop, device), "Qwen4 device properties");
        if (opt_.kv_format == KvFmt::kNvfp4 && prop.major < 8)
            throw std::invalid_argument("--kv nvfp4 requires CUDA SM80 or later");
        if (fast && opt_.cli_kernel_defaults &&
            (opt_.qwen4_cuda_fast || (qwen4_auto_cuda_ && prop.major == 8 && prop.minor == 9) ||
             (prop.major == 12 && prop.minor == 0))) {
            auto set_default = [](const char* key, const char* value) {
                if (std::getenv(key)) return;
#ifdef _WIN32
                _putenv_s(key, value);
#else
                setenv(key, value, 0);
#endif
            };
            set_default("STRATA_Q80_ROWS1", "1");
            set_default("STRATA_EXP_MODE", "8");
            // On the desktop 4090, more blocks help the narrow Q5_K mixer
            // and Q6_K projections in verification. Keep explicit overrides.
            if (basin_device_ && opt_.draft && q5_mix && std::strcmp(prop.name, "NVIDIA GeForce RTX 4090") == 0) {
                set_default("STRATA_NO_MMVQ_ROWS2", "1");
                std::fprintf(stderr, "Qwen4 RTX 4090 STRATA_NO_MMVQ_ROWS2=%s\n", std::getenv("STRATA_NO_MMVQ_ROWS2"));
            }
        }
    }
    if (opt_.qwen4_cuda_fast)
        std::fprintf(stderr, "strata-poly: Qwen4 CUDA fast enabled (automatic experts, kernel defaults %s)\n",
                     fast ? "supported" : "unavailable for this layout");
    const auto enabled = [fast](const char* name) {
        const char* value = std::getenv(name);
        return value ? std::strcmp(value, "1") == 0 : fast;
    };
    opt_.graphs = opt_.graphs && enabled("STRATA_POLY_QWEN4_CUDA_GRAPHS");
    // Host-managed archives advance outside capture. Device-managed QSA
    // uses the current position in the graph for both selection and appends.
    cuda_attention_ = opt_.graphs && (!opt_.basinkv || basin_device_) && enabled("STRATA_POLY_QWEN4_CUDA_ATTN");
    const char* batch_ple = std::getenv("STRATA_POLY_QWEN4_BATCH_PLE");
    batch_ple_ = batch_ple && std::strcmp(batch_ple, "1") == 0;
    const char* mma = std::getenv("STRATA_POLY_QWEN4_PROMPT_MMA");
    prompt_mma_ = mma && std::strcmp(mma, "1") == 0;
    const char* mix = std::getenv("STRATA_POLY_QWEN4_CUDA_MIX");
    // Keep Q5_K mixers in the model file format for BasinKV QSA. Expanding to
    // BF16 also changes the projection kernels and can flip close answers.
    // Preserve explicit overrides and the other attention paths.
    const bool keep_q5 = opt_.basinkv && opt_.basin_index == "qsa";
    expand_mix_ = mix ? compatible && std::strcmp(mix, "bf16") == 0 : q5_mix && !keep_q5;
    cuda_mix_ = mix ? expand_mix_ || std::strcmp(mix, "1") == 0 : fast;
    group_pairs_ = enabled("STRATA_POLY_QWEN4_CUDA_GROUP");
    pass_replay_ = !opt_.batch_mtp && cuda_attention_ && enabled(opt_.draft ? "STRATA_POLY_QWEN4_CUDA_MTP" : "STRATA_POLY_QWEN4_CUDA_PASS");
    // Reserve the wider window only when the CLI can time device verification.
    if (default_window && pass_replay_) opt_.window = 4;
    if (opt_.cli_kernel_defaults && basin_device_ && fast) {
        if (!std::getenv("STRATA_B6_MMVQ_ROWS")) kernels::native_mmvq_set_b6_rows(2);
        std::fprintf(stderr, "Qwen4 CUDA: device QSA, B6 rows=%d\n", kernels::native_mmvq_b6_rows());
    }
    fuse_quant_ = cuda_mix_ && enabled("STRATA_POLY_QWEN4_CUDA_QFUSE") && (!opt_.draft || pass_replay_ || opt_.batch_mtp);
    if (opt_.draft && pass_replay_ && q5_mix && expand_mix_) q4_cuda::fused_gr_check();
    std::fprintf(stderr, "Qwen4 CUDA: graphs=%d attention=%d pass=%d mix=%d q5_bf16=%d qfuse=%d group=%d\n",
                 int(opt_.graphs), cuda_attention_, pass_replay_, cuda_mix_, q5_mix && expand_mix_, fuse_quant_, group_pairs_);
#endif
    const char* parallel = std::getenv("STRATA_POLY_QWEN4_PARALLEL_PLE");
    parallel_ple_ = parallel ? std::strcmp(parallel, "1") == 0 : qwen4_auto_cuda_;
    if (parallel && !parallel_ple_) batch_ple_ = false;
    Qwen35::load_geometry();
    if (opt_.kv_format == KvFmt::kNvfp4 && (n_head_ != 16 || n_kv_ != 2 || head_dim_ != 256 || draft_))
        throw std::invalid_argument("NVFP4 needs Qwen4 HD256, 16 query heads, 2 KV heads and no draft");
#if defined(STRATA_GPU_METAL) || (defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP))
    if ((opt_.draft_head_q4 || !opt_.draft_vocab_file.empty()) && opt_.qwen4_dflash.empty() &&
        (!draft_ || !opt_.qwen4_mtp))
        throw std::invalid_argument("the draft head options need embedded Qwen4 MTP or native DFlash2");
    if (!opt_.draft_vocab_file.empty()) {
        std::string error;
        if (!load_draft_vocab_file(opt_.draft_vocab_file, n_vocab_, draft_vocab_ids_, error))
            throw std::invalid_argument(error);
        if (!opt_.qwen4_dflash.empty() && draft_vocab_ids_.size() < 16)
            throw std::invalid_argument("DFlash2 --draft-vocab-file needs at least 16 candidates");
        opt_.draft_vocab = int(draft_vocab_ids_.size());
    }
#endif
    if (opt_.draft && !draft_)
        throw std::runtime_error("missing embedded Qwen4 draft block");
    if (n_layer_ != 40 || n_embd_ != E || n_vocab_ != 248320 || n_expert_ != 256 || n_used_ != 8 || n_ff_exp_ != 512 ||
        n_ff_shexp_ != 512 || head_dim_ != 256 || n_head_ != 16 || n_kv_ != 2 || n_rot_ != 64 || s_dim_ != 128 ||
        k_heads_ != 16 || v_heads_ != 32 || rms_eps_ != 1.e-6f || shape_i("hyper_connection.count") != 4 ||
        shape_i("hyper_connection.low_rank") != 256 || shape_i("ple.conv_kernel") != 4 ||
        shape_i("ple.ngram_size") != 3 || shape_i("ple.eos_token_id") != 248044 ||
        shape_i("attention.indexer.top_k") != 2048)
        throw std::runtime_error("strata-poly requires Qwen4-35B-A3B geometry");
    if (shape_i("attention.indexer.head_count") != 4 || shape_i("attention.indexer.key_length") != 128)
        throw std::runtime_error("invalid Qwen4 indexer dimensions");
#ifdef STRATA_GPU_METAL
    const char* bell = std::getenv("STRATA_METAL_BELL");
    metal_bell_requested_ = bell && std::strcmp(bell, "1") == 0;
    if (metal_bell_requested_ &&
        ((draft_ && opt_.window != 2) || opt_.batch || opt_.graphs || !opt_.metal_optimize || split_ || opt_.basinkv || opt_.dump ||
         opt_.cache_bias != 0 || opt_.defer_rank >= 0 || opt_.skip_weight != 0 || opt_.route_top || opt_.tail_skip ||
         !opt_.qwen4_dflash.empty() || opt_.ram_experts_mib >= 0 || opt_.qwen4_metal_fast))
        throw std::invalid_argument("STRATA_METAL_BELL needs Qwen4 single-sequence --no-graphs (no draft or MTP window 2) "
                                    "with ordinary routing, Metal optimization and mapped CPU experts");
#endif
    if (draft_) {
        const auto mode = opt_.qwen4_mtp_hnorm;
        mtp_pooled_hnorm_ = mode == Qwen4MtpHnorm::Pooled;
        const char* reason = "explicit";
        if (mode == Qwen4MtpHnorm::Auto) {
            reason = "auto: unrecognized MTP head";
            const auto* t = tensor(n_layer_, "nextn.hnorm.weight");
            if (t && t->type == kTypeF32 && !t->shape.empty() && t->shape.front() == H) {
                const auto& file = home(*t);
                const size_t bytes = file.payload(*t);
                if (bytes == H * sizeof(float)) {
                    // FNV-1a over the GGUF's F32 bytes. Legacy and the Dec 7
                    // Qwen MTP update have identical shape and revision metadata.
                    const auto* data = file.data(*t);
                    uint64_t hash = 14695981039346656037ull;
                    for (size_t i = 0; i < bytes; ++i)
                        hash = (hash ^ data[i]) * 1099511628211ull;
                    if (hash == 0x741bc256faffd99full) {
                        mtp_pooled_hnorm_ = true;
                        reason = "auto: MTP-v2 head";
                    } else if (hash == 0x5f38ceec531037c0ull) {
                        reason = "auto: legacy MTP head";
                    }
                }
            }
        }
        std::fprintf(stderr, "Qwen4 MTP hidden-input RMS: %s (%s)\n",
                     mtp_pooled_hnorm_ ? "pooled" : "stream", reason);
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    std::fprintf(stderr, "Qwen4 CUDA: model geometry q4_lite, main build geometry %s\n", core::kGeometryName);
#endif
    auto read = [&](const char* key, auto& out) {
        const auto* v = meta_in(*gg_, key);
        if (!v || v->items.size() != std::size(out))
            throw std::runtime_error(std::string("bad ") + key);
        for (size_t i = 0; i < std::size(out); ++i)
            out[i] = v->items[i].u;
    };
    uint64_t ple_layers[1], ratios[41], recurrent[41];
    read("ple.layers", ple_layers);
    read("attention.compress_ratios", ratios);
    read("attention.recurrent_layers", recurrent);
    if (ple_layers[0] != 1 || shape_i("ple.heads_per_ngram") != 8 ||
        shape_i("embedding_length_per_layer_input") != 128 || shape_i("nextn_predict_layers") != 1)
        throw std::runtime_error("unexpected Qwen4 PLE or draft layout");
    for (int il = 0; il <= n_layer_; ++il) {
        const bool gdn_layer = il < n_layer_ && il % 4 != 3;
        if (bool(recurrent[il]) != gdn_layer || ratios[il] != (gdn_layer ? 0u : 4u))
            throw std::runtime_error("unexpected Qwen4 attention layout at layer " + std::to_string(il));
    }
    read("ple.layer_multipliers", mult_);
    read("ple.head_vocab_sizes", vocab_);
    read("ple.head_offsets", offset_);
    const auto* embedded = gg_->find("per_layer_token_embd.weight");
    const auto* t = embedded;
    if (!opt_.ple_gguf.empty()) {
        auto source = std::make_unique<GgufFile>(opt_.ple_gguf);
        t = source->find("per_layer_token_embd.weight");
        if (!t) throw std::runtime_error("--ple-gguf is missing per_layer_token_embd.weight");
        ple_replaced_bytes_ = embedded ? gg_->payload(*embedded) : 0;
        ple_gg_ = std::move(source);
    }
    if (!t || t->shape.size() != 2 || t->shape[0] != 128)
        throw std::runtime_error("invalid Qwen4 PLE table");
    for (int i = 0; i < 16; ++i)
        if (!vocab_[i] || offset_[i] >= t->shape[1] || vocab_[i] > t->shape[1] - offset_[i])
            throw std::runtime_error("Qwen4 PLE head outside table");
    const std::string type = t->type_name();
    if (type == "IQ4_NL")
        decode_ = dequantize_iq4_nl;
    else if (type == "Q4_0")
        decode_ = dequantize_q4_0;
    else if (type == "Q4_1")
        decode_ = dequantize_q4_1;
    else if (type == "Q5_0")
        decode_ = dequantize_q5_0;
    else if (type == "Q5_1")
        decode_ = dequantize_q5_1;
    else if (type == "Q8_0")
        decode_ = dequantize_q8_0;
    else
        throw std::runtime_error("unsupported Qwen4 PLE type " + type);
    const size_t payload = ple_gg_ ? Shards::tensor_payload(*ple_gg_, *t) : gg_->payload(*t);
    row_bytes_ = payload / t->shape[1];
#ifdef STRATA_ARV_CUDA
    ple_bytes_ = payload;
#endif
    table_ = ple_gg_ ? ple_gg_->tensor_data(*t) : gg_->data(*t);
    if (ple_gg_)
        std::fprintf(stderr, "strata-poly: external Qwen4 PLE %s, %llu rows\n", type.c_str(),
                     (unsigned long long) t->shape[1]);
    // Decide before Poly budgets its expert cache. In auto mode leave room
    // for all remaining weights and 4 GiB of scratch, KV and system memory.
    const auto& mode = opt_.ple_io;
#if defined(STRATA_ARV_CUDA) || defined(STRATA_GPU_METAL)
#ifdef STRATA_GPU_METAL
    const char* gpu_ple = std::getenv("STRATA_METAL_GPU_PLE");
    if (mode == "direct" && gpu_ple && std::strcmp(gpu_ple, "1") == 0)
        throw std::invalid_argument("Metal GPU PLE requires --ple-io mmap");
#endif
    if (mode == "direct") {
        const auto [file, start] = ple_gg_ ? std::pair<int, uint64_t>{0, ple_gg_->data_start() + t->offset}
                                           : gg_->place(table_);
        const auto count = t->shape[1];
        if (file < 0 || count > UINT32_MAX || !row_bytes_ || row_bytes_ > ngram::PAGE ||
            row_bytes_ * count != payload)
            throw std::runtime_error("invalid direct Qwen4 PLE table layout");
        // Account for cache keys, replacement cursors, direct I/O slab, queue and staging.
        size_t cache_rows = kDirectPleRows;
        if (const char* v = std::getenv("STRATA_PLE_CACHE_ROWS"); v && *v) {
            char* end = nullptr;
            const auto rows = std::strtoull(v, &end, 10);
            if (*v < '0' || *v > '9' || *end || rows > (1ULL << 26))
                std::fprintf(stderr, "strata-poly: bad STRATA_PLE_CACHE_ROWS (expected 0..67108864), using %zu\n",
                             cache_rows);
            else
                cache_rows = size_t(rows / 8) * 8;
        }
        constexpr size_t chunk_rows = kPleChunk * 16;
        const size_t bytes = direct_ple_scratch_bytes(cache_rows, chunk_rows, row_bytes_);
        if (cache_rows > kDirectPleRows && !host_budget_ &&
            saturating_add_sz(bytes, kPinnedRamHeadroomBytes) > core::available_host_bytes().value_or(0))
            throw std::runtime_error("STRATA_PLE_CACHE_ROWS exceeds available host memory reserve");
        require_host(HostUse::scratch, bytes);
        const char* ahead = std::getenv("STRATA_QWEN4_PLE_AHEAD");
        if (ahead && std::strcmp(ahead, "1") == 0 && !opt_.batch) {
            constexpr size_t rows = size_t(kPleAheadTokens) * 16;
            require_host(HostUse::scratch, rows * row_bytes_ + (8u << 20));
            ple_ahead_raw_.resize(rows * row_bytes_);
        }
        ple_indices_.resize(chunk_rows);
        ple_raw_.resize(chunk_rows * row_bytes_);
        ple_reader_ = std::make_unique<ngram::PleReader>();
        std::string err;
        if (!ple_reader_->open(ple_gg_ ? ple_gg_->path() : gg_->paths().at((size_t) file), start, count, 256, cache_rows, err, true,
                               (uint32_t) row_bytes_))
            throw std::runtime_error("Qwen4 direct PLE open failed: " + err);
        std::fprintf(stderr, "strata-poly: Qwen4 PLE direct, %zu bytes/row, %zu cached rows, embedded MTP %s\n",
                     row_bytes_, cache_rows, draft_ ? "on" : "off");
        return;
    }
#endif
    if (mode != "auto" && mode != "mmap" && mode != "ram")
        throw std::runtime_error("--ple-io takes auto, mmap or ram");
    const auto available = core::available_host_bytes().value_or(0);
#ifdef STRATA_GPU_METAL
    if (gpu_ple && std::strcmp(gpu_ple, "1") == 0) {
        if (mode != "mmap" || !opt_.metal_optimize || opt_.batch || !opt_.qwen4_dflash.empty())
            throw std::runtime_error("Metal GPU PLE requires --ple-io mmap and --metal-optimize, single sequence without DFlash");
        constexpr size_t page = 16384;
        const size_t delta = uintptr_t(table_) % page;
        auto* base = reinterpret_cast<void*>(uintptr_t(table_) - delta);
        const size_t limit = metal_max_buffer_length() / page * page;
        if (!row_bytes_ || row_bytes_ * t->shape[1] != payload || limit < delta || payload > limit - delta)
            throw std::runtime_error("Qwen4 PLE table does not fit one Metal buffer");
        if (available < active_model_bytes() + (4ull << 30))
            throw std::runtime_error("insufficient memory for the mapped Metal PLE table and 4 GiB reserve");
        const size_t span = (delta + payload + page - 1) / page * page;
        ck(gpu::metal::register_file_view(&metal_ple_base_, base, span), "Metal PLE no-copy registration");
        metal_ple_table_ = static_cast<uint8_t*>(metal_ple_base_) + delta;
        metal_ple_type_ = int(t->type);
        metal_ple_rows_ = t->shape[1];
        std::fprintf(stderr, "strata-poly: Metal GPU PLE no-copy %s, %llu rows, offset %zu\n",
                     type.c_str(), (unsigned long long) metal_ple_rows_, delta);
    }
#endif
    if (mode == "ram" || (mode == "auto" && available > active_model_bytes() + (4ull << 30))) {
        auto result = platform::lock_resident(const_cast<uint8_t*>(table_), payload);
        if (result.ok)
            locked_ = std::move(result.locked_ranges);
        else {
            for (auto [p, bytes] : result.locked_ranges)
                platform::unlock_resident(p, bytes);
            if (mode == "ram")
                throw std::runtime_error("cannot hold the full PLE table: " + result.note);
            std::fprintf(stderr, "strata-poly: PLE lock unavailable: %s\n", result.note.c_str());
        }
    }
    std::fprintf(stderr, "strata-poly: Qwen4 PLE %s, %llu MiB, embedded MTP %s\n", locked_.empty() ? "mmap" : "ram",
                 (unsigned long long)(payload >> 20), draft_ ? "on" : "off");
}

#include "qwen4_dflash2.inc"

#ifdef STRATA_GPU_METAL
// Register only once, after the loader has checked the token tensor.
void Qwen4::setup_metal_token_table() {
    if (metal_token_base_) return;
    const char* decode = std::getenv("STRATA_METAL_GPU_EMBED");
    metal_gpu_embed_ = decode && std::strcmp(decode, "1") == 0;
    const char* enable = std::getenv("STRATA_METAL_PREFILL_EMBED");
    if (!metal_gpu_embed_ && (!enable || std::strcmp(enable, "1") != 0)) return;
    if (metal_gpu_embed_ && (opt_.basinkv || (draft_ && (!opt_.qwen4_mtp || opt_.window != 2))))
        throw std::invalid_argument("STRATA_METAL_GPU_EMBED needs native KV and either no draft or MTP window 2");
    if (!opt_.metal_optimize || opt_.batch || !opt_.qwen4_dflash.empty())
        throw std::runtime_error("Metal token lookup requires --metal-optimize, one sequence without DFlash");
    // Adjacent tensors in one GGUF can share a page. Do not register it twice.
    if (metal_ple_base_)
        throw std::runtime_error("Metal token lookup requires STRATA_METAL_GPU_PLE off");
    if (!metal_detail::quant_name(tok_type_) || embed_scale() != 1.f)
        throw std::runtime_error("Metal token lookup requires quantized unscaled Qwen4 token rows");
    constexpr size_t page = 16384;
    const size_t delta = uintptr_t(tok_embd_) % page;
    const size_t limit = metal_max_buffer_length() / page * page;
    if (!tok_row_ || n_vocab_ <= 0 || limit < delta || size_t(n_vocab_) > (limit - delta) / tok_row_)
        throw std::runtime_error("Qwen4 token table does not fit one Metal buffer");
    const size_t bytes = tok_row_ * size_t(n_vocab_);
    if (core::available_host_bytes().value_or(0) < bytes + (1ull << 30))
        throw std::runtime_error("insufficient memory for the mapped Metal token table and 1 GiB reserve");
    const size_t span = (delta + bytes + page - 1) / page * page;
    const auto* base = reinterpret_cast<const void*>(uintptr_t(tok_embd_) - delta);
    ck(gpu::metal::register_file_view(&metal_token_base_, base, span), "Metal token no-copy registration");
    metal_token_table_ = static_cast<uint8_t*>(metal_token_base_) + delta;
    std::fprintf(stderr, "strata-poly: Metal %s embed no-copy %s, %d rows\n",
                 metal_gpu_embed_ ? "GPU" : "prefill", metal_detail::quant_name(tok_type_), n_vocab_);
}
#endif

void Qwen4::begin_pass() {
#ifdef STRATA_GPU_METAL
    setup_metal_token_table();
#endif
    if (!opt_.qwen4_dflash.empty() && !df_) df_=std::make_shared<DFlash>(*this);
    Qwen35::begin_pass();
    mixes_.resize(layers_.size());
    index_.resize(layers_.size());
}

void Qwen4::load_layer(int il) {
    Qwen35::load_layer(il);
    if (blocks_[il].gdn != (il % 4 != 3 && il < 40))
        throw std::runtime_error("unexpected Qwen4 recurrent layer");
    // Only recurrent layers have position-independent launches. Layer 1 also
    // gathers PLE rows on the host and must execute for every new token.
    layers_[il].fixed = opt_.graphs && blocks_[il].gdn && il != 1;
    auto get = [&](std::string name, int in, int out = 1, Want type = kF32) {
        name += ".weight";
        return upload(gg_->find(name), name, in, out, type);
    };
    auto load = [&](Mix& m, const std::string& prefix, bool inject) {
        m.norm = get(prefix + "norm", H);
        const auto* merged = inject ? gg_->find(prefix + "down_inject.weight") : nullptr;
        // Charge the expanded IQ2 mixers to the dense arena in both passes,
        // before Poly decides how many expert slots fit. Keep only one copy.
        const auto* down = merged ? merged : gg_->find(prefix + "down.weight");
        const Want format = expand_mix_ && down && down->type == uint32_t(quant::Type::Q5_K) ? kFloatMat : kAnyMat;
        if (merged)
            std::tie(m.down, m.inject) = upload_row_pair(*merged, H, 256, 4, format);
        else
            m.down = get(prefix + "down", H, 256, format);
        m.up = get(prefix + "up", 256, H, format);
        if (inject && !merged)
            m.inject = get(prefix + "inject", H, 4, format);
    };
    load(mixes_[il].attention, blk(il, "hc_attn_"), true);
    load(mixes_[il].ffn, blk(il, "hc_ffn_"), true);
    if (!blocks_[il].gdn) {
        auto& idx = index_[il];
        idx.q = get(blk(il, "indexer.q_proj"), E, 512, kAnyMat);
        idx.k = get(blk(il, "indexer.k_proj"), E, 128, kAnyMat);
        idx.qn = get(blk(il, "indexer.q_norm"), 128);
        idx.kn = get(blk(il, "indexer.k_norm"), 128);
    }
    if (il == n_layer_)
        load(draft_head_, blk(il, "nextn.hc_head_"), false);
    if (il == 0)
        load(head_, "output_hc_", false);
    if (il == 1) {
        key_ = get("blk.1.ple_key", E, H, kAnyMat);
        value_ = get("blk.1.ple_value", E, E, kAnyMat);
        kn_ = get("blk.1.ple_norm_key", H);
        qn_ = get("blk.1.ple_norm_query", H);
        cn_ = get("blk.1.ple_norm_conv", H);
        conv_ = get("blk.1.ple_conv1d", 4, H);
    }
}

// The FFN injection survives the router wait. When Poly overlaps the CPU
// experts of one half with the other half's projections, keep both sets.
void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    inject_ += 4 * by;
}

static int prompt_share_mode() {
#ifdef STRATA_ARV_CUDA
    static const int mode = [] {
        const char* v = std::getenv("STRATA_POLY_QWEN4_PROMPT_SHARE");
        if (v && !std::strcmp(v, "3")) return 3;
        if (v && !std::strcmp(v, "2")) return 2;
        return v && !std::strcmp(v, "1") ? 1 : 0;
    }();
    return mode;
#else
    return 0;
#endif
}

bool Qwen4::share_prompt_scratch() const {
    return prompt_share_mode() && buf_rows_ >= kStageRows && opt_.qwen4_mtp && draft_ && opt_.basinkv &&
           opt_.basin_index == "qsa" && !opt_.batch && !opt_.qwen4_tree && !opt_.qwen4_probe &&
           opt_.qwen4_dflash.empty() && !split_;
}

void Qwen4::assign_scratch() {
    const size_t n = buf_rows_;
    const bool shared = share_prompt_scratch();
    const bool mix_shared = shared && prompt_share_mode() >= 2;
    const bool share_products = mix_shared && prompt_share_mode() == 3;
    auto persistent = [&] {
        selection_ = opt_.basinkv && opt_.basin_index != "qsa" ? nullptr : fbuf(n * ((opt_.max_context + 3) / 4));
        if (draft_ && !shared)
            joined_ = fbuf(n * 2 * H);
        if (!mix_shared) {
            norm_ = fbuf(n * H);
            gate_ = fbuf(n * H);
        }
        low_ = fbuf(n * 256);
        inject_ = fbuf(n * 4);
        emb_ = fbuf(n * E);
    };
    // Mode 3 leaves the transient layer storage last. The FFN injection,
    // prefetched embedding and selection must survive the expert products.
    if (share_products) persistent();
    const size_t base = scratch_at_;
    Qwen35::assign_scratch();
    // PolyStrata eb5ff835a. PLE, the draft projection and the layer
    // temporaries execute in sequence on st_. In modes 2 and 3, the attention
    // mixer finishes before GDN/QSA, and sparse scoring consumes norm_
    // and gate_ before writing qg_. The FFN mixer starts after projection
    // to ao_. Keep emb_, inject_, selection_ and persistent state separate.
    if (shared) {
        float* arena = scratch_ ? scratch_ + base : nullptr;
        auto at = [&](size_t offset) { return arena ? arena + offset : nullptr; };
        joined_ = value_buf_ = arena;
        if (mix_shared) {
            const auto layout = poly_scratch::qwen4_mix_phases(scratch_at_ - base, n * H, n * E);
            gated_ = at(layout.b[1]);
            gate_ = at(layout.b[2]);
            norm_ = at(layout.b[3]);
            scratch_at_ = poly_scratch::plus(base, layout.total);
        } else {
            const auto layout = poly_scratch::qwen4_phases(scratch_at_ - base, n * H, n * E);
            gated_ = at(layout.b[1]);
            scratch_at_ = poly_scratch::plus(base, layout.total);
        }
        if (arena && opt_.trace_events)
            std::fprintf(stderr, "Qwen4 shared scratch rows=%zu phase_bytes=%zu mix=%d\n",
                         n, (scratch_at_ - base) * sizeof(float), int(mix_shared));
    }
#if defined(STRATA_GPU_METAL)
    metal_tail_ = fbuf(2 * n);
    if (metal_token_table_ && !metal_gpu_embed_) metal_token_ids_ = reinterpret_cast<int32_t*>(fbuf(n));
    if (metal_ple_table_) metal_ple_ctx_ = reinterpret_cast<int32_t*>(fbuf(3 * n));
    if (opt_.metal_balanced)
        score_ = fbuf(size_t(chunk_) * 16 * opt_.max_context);
#endif
    if (share_products) prompt_layer_floats_ = scratch_at_ - base;
    else persistent();
    if (!shared) {
        value_buf_ = fbuf(n * E);
        gated_ = fbuf(n * H);
    }
}

size_t Qwen4::recurrent_floats() const {
    return Qwen35::recurrent_floats() + history;
}

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    Qwen35::save_layer(il, pos, dst);
#ifdef STRATA_ARV_CUDA
    if (basin_ && opt_.basin_index == "qsa" && il < n_layer_ && !blocks_[il].gdn) {
        const int layer = basin_layers_[il];
        constexpr size_t raw = 4 * 128 * sizeof(float);
        auto* tail = dst + state_n_ * sizeof(float) + layer * (raw + basin_->qsa_state_bytes());
        std::memset(tail, 0, raw);
        if (pos % 4)
            ck(cudaMemcpyAsync(tail, index_[il].rows, (pos % 4) * 128 * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)), "save open QSA group");
        basin_->save_qsa_state(layer, int(pos), tail + raw, st_);
    }
#endif
    if (il != 1)
        return;
    const size_t off = Qwen35::recurrent_floats();
    ck(cudaMemcpyAsync(dst + off * sizeof(float), state_ + off, history * sizeof(float), cudaMemcpyDeviceToHost,
                       cs(st_)),
       "save PLE");
}

#if defined(STRATA_GPU_METAL)
namespace {
bool compact_experts(const Layer& l) {
    using T = quant::Type;
    return !l.mixed() && l.h_s_gate.empty() && l.h_s_up.empty() && l.h_s_down.empty() &&
           ((l.gu_type == uint32_t(T::Q4_K) && l.d_type == uint32_t(T::Q5_K)) ||
            (l.gu_type == uint32_t(T::Q5_K) && l.d_type == uint32_t(T::Q6_K)));
}
bool iq3_experts(const Layer& l) {
    using T = quant::Type;
    return !l.mixed() && l.h_s_gate.empty() && l.h_s_up.empty() && l.h_s_down.empty() &&
           ((l.gu_type == uint32_t(T::IQ3_S) && l.d_type == uint32_t(T::IQ4_XS)) ||
            (l.gu_type == uint32_t(T::IQ4_XS) && l.d_type == uint32_t(T::Q4_K)));
}
bool iq2_experts(const Layer& l) {
    using T = quant::Type;
    return !l.mixed() && l.h_s_gate.empty() && l.h_s_up.empty() && l.h_s_down.empty() &&
           ((l.gu_type == uint32_t(T::IQ2_XS) && l.d_type == uint32_t(T::IQ2_S)) ||
            (l.gu_type == uint32_t(T::IQ2_S) && l.d_type == uint32_t(T::IQ3_XXS)));
}
} // namespace
// These three stages share a predicate. Only a fully resident trunk window can leave
// the shared gate and weighted sum pending until layer_tail. Poly invalidates
// all recordings when it changes the cache or moves its scratch buffers.
bool Qwen4::resident_step(const Layer& l, int n) const {
    const bool six = metal_piecewise_ && l.sh_gate.type == uint32_t(quant::Type::Q6_K) && iq2_experts(l);
    const bool eight = l.sh_gate.type == q8 && (compact_experts(l) || (metal_piecewise_ && iq3_experts(l)));
    return (n == 1 || (draft_ && n == 2)) && (!draft_ || &l != &layers_[n_layer_]) && opt_.metal_optimize &&
           !opt_.dump && trunk_cached() && d_slots_ && card_rows() >= n * n_used_ && (six || eight) &&
           l.gate_inp.type == uint32_t(quant::Type::F32) && l.sh_up.type == l.sh_gate.type &&
           l.sh_down.type == l.sh_gate.type && l.gate_inp.scale == 1 && l.sh_gate.scale == 1 && l.sh_up.scale == 1;
}

void Qwen4::clear_arch_graphs() {
    // The draft has its own indirect table outside the trunk. Drop the
    // dependency list before retiring pieces, even if addresses get reused.
    last_draft_slots_.clear();
    if (draft_slots_)
        ck(gpu::metal::register_indirect(draft_slots_, nullptr, 0), "clear draft dependencies");
}

bool Qwen4::metal_submit_after_layer(int il) const {
    // Give Metal the first layer immediately. As the GPU falls behind the
    // encoder, larger batches amortize submission. Keep the last layers
    // together with the output head. No host wait or change to slot ownership.
    return (il == 0 || il == 3 || il == 11 || il == 23) && metal_piecewise_ && opt_.metal_optimize &&
           (iq2_experts(layers_[il]) || (draft_ && (iq3_experts(layers_[il]) || compact_experts(layers_[il]))));
}

bool Qwen4::route_card(int il, int n, int32_t* ids, float* w) {
    if (!metal_piecewise_ || block_pass_ || n_expert_ != 256 || n_used_ != 8 || !iq2_experts(layers_[il]) ||
        !resident_step(layers_[il], n))
        return Qwen35::route_card(il, n, ids, w);
    using A = gpu::metal::Access;
    const A modes[Q4Args::pointers] = {A::R, A::W, A::W};
    const size_t sizes[Q4Args::pointers] = {size_t(n) * 256 * sizeof(float), size_t(n) * 8 * sizeof(int32_t),
                             size_t(n) * 8 * sizeof(float)};
    q4_dispatch(st_, n, Q4Args{{rl_, ids, w}, Q4Op::Inject, n}, "q4_route", 32, false, modes, sizes);
    return true;
}

void Qwen4::moe_shared(const Layer& l, int il, int n) {
    if (!resident_step(l, n))
        return Qwen35::moe_shared(l, il, n);
    lin(l.sh_down, h_, fo_, n);
}

bool Qwen4::metal_decode_experts(const Layer& l, int il, int n, const void* const* table) {
    // Keep Poly’s router picks and its current slot table.
    if (metal_piecewise_ && iq2_experts(l) && resident_step(l, n)) {
        metal_detail::qwen_iq(st_, table, d_ids_, xn_, h_, d_, n * n_used_, unsigned(l.gu2()), clamp_exp_[il],
                              l.gu_type == uint32_t(quant::Type::IQ2_XS));
        return true;
    }
    if (metal_piecewise_ && iq3_experts(l) && resident_step(l, n)) {
        const int rows = n * n_used_;
        metal_detail::qwen_iq3_gate(st_, table, d_ids_, xq_, q8_, rows, clamp_exp_[il],
                                    l.gu_type == uint32_t(quant::Type::IQ3_S));
        const kernels::MmvqIds down{table, d_ids_, l.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_),
                                    1, d_, size_t(n_embd_)};
        kernels::native_mmvq_ids(int(l.d_type), down, rows, n_ff_exp_, n_embd_, st_);
        return true;
    }
    if (!compact_experts(l) || !trunk_cached())
        return false;
    const int rows = n * n_used_;
    const int wide = l.gu_type == uint32_t(quant::Type::Q5_K);
    q4_run(st_, rows * 128, {{table, d_ids_, xn_, h_}, Q4Op::ExpertGate, n, wide, 0, clamp_exp_[il]});
    q4_run(st_, rows * 32, {{table, d_ids_, h_, d_}, Q4Op::ExpertDown, n, wide, int(l.gu2())});
    if (!resident_step(l, n))
        moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
    return true;
}

bool Qwen4::metal_decode_product(const Dev& w, const float* x, float* y, int n) {
    if (metal_piecewise_ && w.type == uint32_t(quant::Type::Q6_K) && w.n_in % 256 == 0) {
        constexpr int rows = 8;
        q4_run(st_, (w.n_out + rows - 1) / rows, {{w.p, x, y}, Q4Op::DenseK, n, w.n_out, w.n_in});
        return true;
    }
    if (w.type != q8 || w.n_in % 32)
        return false;
    const int rows = w.n_out <= 640 ? 4 : 8;
    q4_run(st_, n * ((w.n_out + rows - 1) / rows), {{w.p, x, y}, Q4Op::DenseQ8, n, w.n_out, w.n_in});
    return true;
}
#endif

bool Qwen4::mix(const Mix& m, float* r, int n, float* out, const float* add) {
#if defined(STRATA_GPU_METAL)
    // Window::gr_read, using Poly's per-row buffers and optional final injection.
    const bool five = metal_piecewise_ && m.down.type == uint32_t(quant::Type::Q5_K);
    // PolyStrata #647/#652. Use Atomic's packed GGUF kernels on short
    // prompt chunks. Keep verification and DFlash on their existing paths.
    static const bool wide_gr = [] {
        const char* v = std::getenv("STRATA_METAL_GR_FUSED");
        return v && !std::strcmp(v, "1");
    }();
    const bool prompt = wide_gr && in_read_ && n >= 3 && n <= 8 && !opt_.batch && opt_.qwen4_dflash.empty();
    if (opt_.metal_optimize && (n <= 2 || prompt) && (five || m.down.type == q8) && m.up.type == m.down.type &&
        (!m.inject.p || m.inject.type == m.down.type) &&
        m.down.scale == 1 && m.up.scale == 1 && m.inject.scale == 1) {
        if (prompt && opt_.trace_events && &m == &mixes_.front().attention)
            std::fprintf(stderr, "Qwen4 Metal fused GR prompt rows=%d type=%u\n", n, m.down.type);
        q4_run(st_, 4 * n, {{r, fp(m.norm), norm_, add, inject_}, Q4Op::HcNorm, n});
        q4_run(st_, n * (m.inject.p ? 260 : 256),
               {{m.down.p, m.inject.p, norm_, low_, inject_}, Q4Op::HcDown, n, m.inject.p ? 260 : 256, int(five)});
        q4_run(st_, n * 128, {{m.up.p, low_, norm_, out}, Q4Op::HcUp, n, 0, int(five)});
        return false;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // Keep FP32 outputs for routing and residuals. Both Q5_K projections
    // share the packed stream input. The following layer consumes packed xn_.
    if (basin_device_ && fuse_quant_ && verify_rows(n) && out == xn_ && m.inject.p &&
        m.down.type == uint32_t(quant::Type::Q5_K) && m.inject.type == m.down.type) {
        qwen4_stream_q8(r, fp(m.norm), add, inject_, norm_, q8_, n, st_);
        lin_pair(m.down, m.inject, norm_, low_, inject_, n, q8_);
        static const bool gr_pack = [] {
            const char* v = std::getenv("STRATA_POLY_QWEN4_GR_PACK");
            return v && !std::strcmp(v, "1");
        }();
        // The down and injection projections have consumed q8_ on this
        // stream. Only the native quantized up projection can ignore low_.
        if (gr_pack && n < kStageRows && m.up.n_in == 256 && kernels::native_mmvq_supported(int(m.up.type))) {
            qwen4_low_silu_q8(low_, q8_, n, st_);
            lin(m.up, low_, gate_, n, q8_);
            static const int logged = std::fprintf(stderr, "Qwen4 CUDA: GR packing active up=%u\n", m.up.type);
            (void) logged;
        } else {
            q4_run(st_, n, {{low_}, Q4Op::LowSilu, n});
            lin(m.up, low_, gate_, n);
        }
        qwen4_mix_q8(norm_, gate_, out, xq_, n, st_);
        return true;
    }
#endif
    if (add)
        q4_run(st_, 4 * n, {{r, inject_, add}, Q4Op::Inject, n});
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // Strata's Q8 mixer accepts the original GGUF blocks. Apply the previous
    // injection above because Poly reuses its four outputs for the next half.
    const bool packed = m.down.type == q8;
    if (cuda_mix_ && n <= 2 && (packed || m.down.type == uint32_t(quant::Type::BF16)) &&
        m.up.type == m.down.type && (!m.inject.p || m.inject.type == m.down.type) && m.down.scale == 1 && m.up.scale == 1 &&
        m.inject.scale == 1 && q4_cuda::fused_gr_supported(E, 4, 256)) {
        kernels::FusedGrArgs args[2]{};
        for (int i = 0; i < n; ++i) {
            auto& a = args[i];
            a.R = r + i * H;
            a.w_norm = fp(m.norm);
            if (packed) {
                a.q8_down = static_cast<const uint8_t*>(m.down.p);
                a.q8_up = static_cast<const uint8_t*>(m.up.p);
                a.q8_inject = static_cast<const uint8_t*>(m.inject.p);
            } else {
                a.w_down = static_cast<const uint16_t*>(m.down.p);
                a.w_up = static_cast<const uint16_t*>(m.up.p);
            }
            // Strata uses w_inject as the presence flag even for Q8. With
            // q8_inject set, the kernel reads that pointer for the weights.
            a.w_inject = static_cast<const uint16_t*>(m.inject.p);
            a.lo = low_ + i * 256;
            a.rs = gate_ + i * 4;
            a.inject_out = inject_ + i * 4;
            a.mixed = out + i * E;
            if (mix_counts_ && (n == 1 || staged_ids_) && m.inject.p && out == xn_) {
                a.q8_cnt = mix_counts_;
                a.q8_mixed = static_cast<uint8_t*>(xq_) + i * kernels::native_q8_1_bytes(E);
            }
        }
        return q4_cuda::fused_gr_read_multi(args, n, norm_, st_, nullptr, 0);
    }
#endif
    q4_run(st_, 4 * n, {{r, fp(m.norm), norm_}, Q4Op::StreamNorm, n});
    // IQ2's Q5_K down and injection matrices consume the same activation.
    void* shared = nullptr;
    if (cuda_mix_ && verify_rows(n) && m.inject.p && m.down.type == uint32_t(quant::Type::Q5_K) &&
        m.inject.type == m.down.type) {
        shared = q8_;
        kernels::native_quantize_q8_1(norm_, shared, n * H, 1, st_);
    }
    lin(m.down, norm_, low_, n, shared);
    if (m.inject.p)
        lin(m.inject, norm_, inject_, n, shared);
    q4_run(st_, n, {{low_}, Q4Op::LowSilu, n});
    lin(m.up, low_, gate_, n);
    q4_run(st_, n, {{norm_, gate_, out}, Q4Op::MixStreams, n});
    return false;
}

void Qwen4::ple_hashes(int32_t token, const float* prev, uint64_t* hashes) const {
    uint64_t hash = uint64_t(token) * mult_[0];
    bool cut = false;
    for (int k = 1; k <= 2; ++k) {
        cut = cut || prev[2 - k] == 248044;
        hash ^= uint64_t(cut ? 248044 : prev[2 - k]) * mult_[k];
        hashes[k - 1] = hash;
    }
}

#if defined(STRATA_ARV_CUDA) || defined(STRATA_GPU_METAL)
// Warm only the row cache. Actual gathering still uses the authoritative
// device history, even if a checkpoint split or cancellation changes the call.
void Qwen4::read_begins(const int32_t* tokens, int n) {
    if (ple_ahead_raw_.empty() || n < 2) return;
    collect_ple();
    const int count = std::min(n, kPleAheadTokens);
    // The first two rows of a continuation need history from the GPU. Do
    // not synchronize for it or guess what a restored conversation contains.
    const int start = pos_ ? 2 : 0;
    if (start >= count) return;
    std::vector<uint32_t> asked;
    asked.reserve(size_t(count - start) * 16);
    for (int i = start; i < count; ++i) {
        const float prev[] = {i >= 2 ? float(tokens[i - 2]) : 248044.f, i ? float(tokens[i - 1]) : 248044.f};
        uint64_t hashes[2];
        ple_hashes(tokens[i], prev, hashes);
        for (int h = 0; h < 16; ++h)
            asked.push_back((uint32_t) (offset_[h] + hashes[h / 8] % vocab_[h]));
    }
    std::sort(asked.begin(), asked.end());
    asked.erase(std::unique(asked.begin(), asked.end()), asked.end());
    ple_pending_[0] = ple_reader_->issue(asked.data(), asked.size(), ple_ahead_raw_.data());
    ple_pending_count_ = 1;
    ple_prefetched_ += asked.size();
}

void Qwen4::prefetch_draft_ple(const std::vector<int32_t>& history, const int32_t* guesses, int i) {
    if (ple_ahead_raw_.empty() || rows_of_ || i < 0 || i >= kPleDraftTickets ||
        history.empty() || (int64_t) history.size() != pos_ + 1) return;
    if (i == 0) collect_ple();  // stale round after a cancelled proposal
    if (i != ple_pending_count_) return;
    // Look back from the token being drafted. Never append speculative IDs
    // to the session or reuse a previous round's guesses after a rejection.
    const auto at = [&](int j) -> int32_t {
        if (j > 0) return guesses[j - 1];
        const int64_t p = pos_ + j;
        return p >= 0 ? history[(size_t) p] : 248044;
    };
    const float prev[] = {float(at(i - 2)), float(at(i - 1))};
    uint64_t hashes[2];
    ple_hashes(at(i), prev, hashes);
    uint32_t ids[16];
    for (int h = 0; h < 16; ++h) ids[h] = (uint32_t) (offset_[h] + hashes[h / 8] % vocab_[h]);
    ple_pending_[i] = ple_reader_->issue(ids, 16, ple_ahead_raw_.data() + i * 16 * row_bytes_);
    ++ple_pending_count_;
    ple_draft_rows_ += 16;
}

void Qwen4::collect_ple() {
    if (!ple_pending_count_) return;
    std::string err;
    bool ok = true;
    // All destinations must be free before the next prompt or draft round.
    for (int i = 0; i < ple_pending_count_; ++i)
        if (!ple_reader_->collect(ple_pending_[i], err)) ok = false;
    ple_pending_count_ = 0;
    if (!ok) throw std::runtime_error("Qwen4 PLE read-ahead failed: " + err);
}

void Qwen4::read_ends() noexcept {
    try {
        collect_ple();
    } catch (const std::exception& e) {
        // PleReader retains the failure and reports it on the next use.
        std::fprintf(stderr, "strata-poly: draining PLE read-ahead: %s\n", e.what());
    }
}

// One ticket per chunk. Keep the same per-token history, including tree parents,
// as the mapped gather. Only the source of the quantized bytes changes.
void Qwen4::gather_direct(int n, float* prev, float* rows, float* tail) {
    collect_ple();
    for (int first = 0; first < n; first += kPleChunk) {
        const int count = std::min(n - first, kPleChunk);
        for (int t = 0; t < count; ++t) {
            const int i = first + t;
            if (tree_shape_ && i) std::copy_n(tail + 2 * tree_.parent[i], 2, prev);
            uint64_t hashes[2];
            ple_hashes(tok_[i], prev, hashes);
            for (int h = 0; h < 16; ++h)
                ple_indices_[16 * t + h] = (uint32_t) (offset_[h] + hashes[h / 8] % vocab_[h]);
            tail[2 * i] = prev[0] = prev[1];
            tail[2 * i + 1] = prev[1] = float(tok_[i]);
        }
        const auto ticket = ple_reader_->issue(ple_indices_.data(), 16 * count, ple_raw_.data());
        std::string err;
        if (!ple_reader_->collect(ticket, err)) throw std::runtime_error("Qwen4 direct PLE read failed: " + err);
        for (int h = 0; h < 16 * count; ++h)
            for (int j = 0; j < 4; ++j)
                decode_(ple_raw_.data() + h * row_bytes_ + j * row_bytes_ / 4,
                        rows + size_t(first) * E + h * 128 + j * 32);
    }
}
#endif

void Qwen4::gather_row(int32_t token, const float* prev, float* out, bool parallel_heads) {
    uint64_t hashes[2];
    ple_hashes(token, prev, hashes);
    // Each head reads a different mapped row. Let independent page faults overlap
    // without pinning the table or keeping a second copy. Each task owns 128 floats.
    const auto read_head = [&](int h) {
        const auto* row = table_ + (offset_[h] + hashes[h / 8] % vocab_[h]) * row_bytes_;
        for (int j = 0; j < 4; ++j)
            decode_(row + j * row_bytes_ / 4, out + h * 128 + j * 32);
    };
    if (parallel_heads && parallel_ple_ && locked_.empty() && threads() > 1) on_threads(16, read_head);
    else for (int h = 0; h < 16; ++h) read_head(h);
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::metal_embed_tokens(const int32_t* tokens, int n) {
    if (!metal_token_table_ || (!metal_gpu_embed_ && (n < kStageRows || !in_read_))) return false;
    if (metal_gpu_embed_ && size_t(n) > metal_token_capacity_) return false;
    // Keep speculative windows and short multi-row prompt tails on CPU.
    // The latter changed a continuation token in the indexed MTP path.
    if (draft_ && (windowed_ || (n > 1 && n < kStageRows))) return false;
    auto* ids = static_cast<int32_t*>(gpu::host_view(metal_token_ids_));
    if (!ids || size_t(n) > buf_rows_) throw std::runtime_error("invalid Qwen4 Metal token staging");
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab_)
            throw std::runtime_error("a token id is outside the vocabulary");
        ids[i] = tokens[i];
    }
    q4_embed_gather(metal_token_table_, tok_type_, tok_row_, n_vocab_, metal_token_ids_, r_, n, st_);
    if (opt_.trace_events) std::fprintf(stderr, "Qwen4 Metal GPU embed rows=%d\n", n);
    return true;
}

void Qwen4::metal_prepare_tokens(const int32_t* tokens, int n) {
    // Window::run gathers before submission. Engine::run has already waited
    // for the previous call, so read the authoritative history here instead
    // of draining layer zero in ple(). Commit IDs at the usual snapshot cuts.
    const auto* ids = static_cast<const float*>(gpu::host_view(state_ + Qwen35::recurrent_floats() + 9 * H));
    auto* emb = static_cast<float*>(gpu::host_view(emb_));
    auto* tail = static_cast<float*>(gpu::host_view(metal_tail_));
    auto* ctx = metal_ple_table_ ? static_cast<int32_t*>(gpu::host_view(metal_ple_ctx_)) : nullptr;
    if (metal_ple_table_ && (!ids || !ctx || !tail || size_t(n) > buf_rows_))
        throw std::runtime_error("invalid Qwen4 Metal PLE staging");
    if (!ids || !emb || !tail) return;
    float prev[2] = {pos_ ? ids[0] : 248044.f, pos_ ? ids[1] : 248044.f};
    if (ple_reader_) {
        // Engine::run has set tok_ to tokens. Preserve the same history cuts
        // as the mapped gather and write directly into the shared buffers.
        if (tok_ != tokens || size_t(n) > buf_rows_)
            throw std::runtime_error("invalid direct Metal PLE staging");
        gather_direct(n, prev, emb, tail);
        prepared_ = true;
        return;
    }
    for (int i = 0; i < n; ++i) {
        if (ctx) {
            ctx[3 * i] = tokens[i];
            ctx[3 * i + 1] = int32_t(prev[1]);
            ctx[3 * i + 2] = int32_t(prev[0]);
        } else {
            gather_row(tokens[i], prev, emb + size_t(i) * E);
        }
        tail[2 * i] = prev[0] = prev[1];
        tail[2 * i + 1] = prev[1] = float(tokens[i]);
    }
    if (ctx)
        q4_ple_gather_dequant(metal_ple_table_, metal_ple_type_, row_bytes_, metal_ple_rows_,
                              metal_ple_ctx_, mult_, offset_, vocab_, emb_, n, st_);
    prepared_ = true;
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
// Match Strata's resident-only dependent launches. The native dispatcher
// checks the GPU, driver, graph edges and STRATA_DF_PDL before opting in.
bool Qwen4::whole_pdl() const {
    return pass_replay_ && !bell_ && all_cached() && kernels::pdl_supported();
}

// Piggyback on run's existing input-buffer wait. Always read the actual
// recurrent state, including after a rejected draft or a conversation swap.
void Qwen4::begin_eval() {
    if (pos_)
        ck(cudaMemcpyAsync(history_, state_ + Qwen35::recurrent_floats() + 9 * H, 2 * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "PLE input history");
    Engine::begin_eval();
    staged_ = true;
}
#endif

// The saved device history stays authoritative across resets and parked requests.
float* Qwen4::prepare_ple(int n, float* ids, float* staging) {
    float prev[2] = {248044, 248044};
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (staged_) {
        staged_ = false;
        if (pos_) std::memcpy(prev, history_, sizeof(prev));
    } else
#endif
    {
        // Layer-major calls can bypass run. Also wait for prior host_ reads at position zero.
        if (pos_) ck(cudaMemcpyAsync(prev, ids, sizeof(prev), cudaMemcpyDeviceToHost, cs(st_)), "PLE history");
        sync_st("PLE history");
    }
    if (!staging) host_.resize(size_t(n) * (E + 2));
    float* rows = staging ? staging : host_.data();
    float* tail = rows + size_t(n) * E;
#if defined(STRATA_ARV_CUDA) || defined(STRATA_GPU_METAL)
    if (ple_reader_) {
        gather_direct(n, prev, rows, tail);
    } else
#endif
    // Batch the mapped prompt across tokens independently of per-head
    // threading at decode. A speculative tree needs its actual parent IDs.
    if (batch_ple_ && n >= 4 && !tree_shape_ && !rows_of_ && locked_.empty() && threads() > 1) {
        static const int logged = std::fprintf(stderr, "Qwen4 CUDA: batched PLE active n=%d threads=%d\n", n, threads());
        (void) logged;
        // Publish both preceding IDs before dispatch. Each worker writes only its own row.
        for (int i = 0; i < n; ++i) {
            tail[2 * i] = i ? tail[2 * i - 1] : prev[1];
            tail[2 * i + 1] = float(tok_[i]);
        }
        on_threads(n, [&](int i) {
            gather_row(tok_[i], i ? tail + 2 * (i - 1) : prev, rows + i * E, false);
        });
    } else {
        for (int i = 0; i < n; ++i) {
            if (tree_shape_ && i) std::copy_n(tail + 2 * tree_.parent[i], 2, prev);
            gather_row(tok_[i], prev, rows + i * E);
            tail[2 * i] = prev[0] = prev[1];
            tail[2 * i + 1] = prev[1] = float(tok_[i]);
        }
    }
    if (!staging)
        ck(cudaMemcpyAsync(emb_, rows, size_t(n) * E * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "PLE rows");
    return tail;
}

bool Qwen4::can_replay_pass(int n, bool cold_route) {
    // A replay must use the same checkpoint addresses and mask.
    const bool verify = n >= 2 && n <= opt_.window && n <= 8 && staged_ids_ &&
                        snap_bits_ == ((1u << (n - 1)) - 1) && snap_at_ == snap_;
    if (basin_device_ && (!basin_decode_ || pos_ + n <= 2051 || sparse_batch_ < n)) return false;
    if (!pass_replay_ || (!verify && (n != 1 || snap_bits_)) || prefetch_k_ > 0 || kv_ring() || (!sparse_batch_ && pos_ + n > 2052) ||
        (!all_cached() && !bell_))
        return false;
    // The final prompt row can precede the first routed decode token.
    // Qwen35::route_card supports Qwen4. Check every expert type without
    // marking an untried layer as routed until moe_card actually runs.
    for (int il = 0; il < n_layer_; ++il) {
        const Layer& l = layers_[il];
        if (l.moe && l.card != 1 && !(cold_route && picks_like_alone(l))) return false;
    }
    return true;
}

#ifdef STRATA_ARV_CUDA
// begin_eval waits for the last use of the pinned inputs and retrieves the
// current PLE history, including after a session restore. Only the transfers
// are recorded. Gather the next row on every call, even on a graph hit.
bool Qwen4::prepare_graph_input() {
    if (!can_replay_pass(1, df_ != nullptr) || !staged_) return false;
    prepare_ple(1, state_ + Qwen35::recurrent_floats() + 9 * H, history_ + 2);
    return true;
}

void Qwen4::upload_graph_input() {
    float* rows = history_ + 2;
    float* ids = state_ + Qwen35::recurrent_floats() + 9 * H;
    copy2(h_r_, r_, streams() * n_embd_, h_at_, at_, 2 * int(sizeof(long long) / 4), st_);
    copy2(rows, emb_, E, rows + E, ids, 2, st_);
}
#endif

bool Qwen4::prepare_dynamic_pass(int n) {
    if (!can_replay_pass(n)) return false;
    const bool verify = n > 1;
    // Each verified prefix needs its own history for rollback.
    // Stage them on device so replay never captures a host buffer address.
    float* ids = state_ + Qwen35::recurrent_floats() + 9 * H;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // begin_eval already waited for the previous read of the pinned rows.
    // One launch copies both arrays without staging pageable host transfers.
    float* rows = history_ + 2;
    float* tail = prepare_ple(n, ids, rows);
    copy2(rows, emb_, n * E, tail, verify ? staged_ids_ : ids, 2 * n, st_);
#else
    float* tail = prepare_ple(n, ids);
    ck(cudaMemcpyAsync(verify ? staged_ids_ : ids, tail, 2 * n * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "PLE token IDs");
#endif
    return true;
}

void Qwen4::ple(int n) {
    const size_t off = Qwen35::recurrent_floats();
    float* past = state_ + off;
    float* ids = past + 9 * H;
    const bool prepared = prepared_ || (pass_replay_ && whole_rec_);
    float* tail = prepared ? nullptr : prepare_ple(n, ids);
    prepared_ = false;
#ifdef STRATA_ARV_CUDA
    // Both native products consume the same Q8_1 embedding. Keep MMQ
    // prompt batches and non-quantized projections on their own paths.
    static const bool pair_ple = [] {
        const char* v = std::getenv("STRATA_POLY_QWEN4_PLE_PAIR");
        return v && !std::strcmp(v, "1");
    }();
    if (pair_ple && n <= 8 && !rows_of_ && kernels::native_mmvq_supported(key_.type) &&
        kernels::native_mmvq_supported(value_.type)) {
        kernels::native_quantize_q8_1(emb_, q8_, E * n, 1, st_);
        lin_pair(key_, value_, emb_, gate_, value_buf_, n, q8_);
        static const int logged = std::fprintf(stderr, "Qwen4 CUDA: PLE shared Q8_1 active types=%u/%u\n",
                                               key_.type, value_.type);
        (void) logged;
    } else
#endif
    {
        lin(key_, emb_, gate_, n);
        lin(value_, emb_, value_buf_, n);
    }
    q4_run(st_, 4 * n, {{gate_, fp(kn_), gate_}, Q4Op::StreamNorm, n});
    q4_run(st_, 4 * n, {{r_, fp(qn_), norm_}, Q4Op::StreamNorm, n});
    q4_run(st_, 4 * n, {{gate_, norm_, gated_, value_buf_}, Q4Op::PleGate, n});
    q4_run(st_, 4 * n, {{gated_, fp(cn_), norm_}, Q4Op::StreamNorm, n});
    int start = 0, snap = 0;
    for (int i = 0; i < n; ++i) {
        bool keep = i < 32 && (snap_bits_ & (1u << i));
        if (!keep && i != n - 1)
            continue;
#ifdef STRATA_ARV_CUDA
        if (tree_shape_ && i) q4_tree_parent(st_, past, snap_at_ + off, rec_n_, history, at_, i);
#endif
        Q4Args conv{{r_ + start * H, norm_ + start * H, gated_ + start * H, fp(conv_), past},
                    Q4Op::PleConv, i + 1 - start};
#if !defined(STRATA_USE_HIP)
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_optimize && conv.n >= 9) {
#else
        if (conv.n >= 9) {
#endif
            // All nine history rows come from this segment. Read the old
            // history concurrently, then publish the tail before any snapshot.
#if defined(STRATA_GPU_METAL)
            q4_dispatch(st_, 32 * conv.n, conv, "q4_ple_rows", 256);
#else
            q4_run(st_, 32 * conv.n, conv);
#endif
            ck(cudaMemcpyAsync(past, norm_ + (i - 8) * H, 9 * H * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)), "PLE convolution history");
        } else
#endif
            q4_run(st_, 32, conv);
        if (!prepared)
            ck(cudaMemcpyAsync(ids, tail + 2 * i, 2 * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "PLE token IDs");
#if defined(STRATA_GPU_METAL)
        else
            // A host-to-device copy here would wait for the entire stream.
            copy2(metal_tail_ + 2 * i, ids, 2, nullptr, nullptr, 0, st_);
#else
        else if (whole_rec_ && n >= 2)
            ck(cudaMemcpyAsync(ids, staged_ids_ + 2 * i, 2 * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "staged PLE token IDs");
#endif
        if (keep)
            ck(cudaMemcpyAsync(snap_at_ + rec_n_ * (snap++) + off, past, history * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "snapshot PLE");
        start = i + 1;
    }
}

#ifdef STRATA_ARV_CUDA
bool Qwen4::batch_step_head(int il, int n) const {
    // PLE reads the bound sequence's history, and QSA needs its own archive.
    return batch_gdn_ && n == 2 && il != 1 && blocks_[il].gdn;
}
#endif

void Qwen4::layer_head(Layer& l, int il, int n) {
    if (il == 1) {
        ple(n);
        dbg("ple", il, r_, H);
    }
    const bool attn_quantized = mix(mixes_[il].attention, r_, n, xn_);
    if (df_) df_->capture(il,n);
    if (taps_) {
        taps_->capture(il, pos_, n, [&](float* dst, size_t count) {
            sync_st("DFlash2 tap sync");
            ck(cudaMemcpy(dst, xn_, count * sizeof(float), cudaMemcpyDeviceToHost), "DFlash2 tap read");
        }, opt_.qwen4_probe && windowed_);
    }
    dbg("hc_attn", il, xn_, E);
    auto& b = blocks_[il];
#if defined(STRATA_GPU_METAL)
    // A rejected second token restores Poly's ordinary snapshot of row zero.
    // Keep the general recurrence for split CPU windows and longer prompts.
    if (opt_.metal_optimize && b.gdn && (n == 1 || (draft_ && n == 2)) && snap_bits_ <= 1 && !rows_of_ &&
        (!draft_ || trunk_cached())) {
        lin(b.wqkv, xn_, proj_, n);
        lin(b.wz, xn_, z_, n);
        lin(b.alpha, xn_, alpha_, n);
        lin(b.beta, xn_, beta_, n);
        float* conv_snap = snap_bits_ ? snap_at_ + (b.past - state_) : nullptr;
        float* state_snap = snap_bits_ ? snap_at_ + (b.s - state_) : nullptr;
        conv4_silu(proj_, b.past, fp(b.conv), qkv_, conv_dim_, n, st_, conv_snap, rec_n_, snap_bits_);
        q4_dispatch(st_, 32,
                    Q4GdnArgs{{qkv_, alpha_, beta_, fp(b.dt), fp(b.a), b.s, z_, fp(b.o_norm), gated_, state_snap}},
                    n == 2 ? "q4_gdn_pair" : "q4_gdn", 512);
        lin(b.wo, gated_, ao_, n);
    } else
#endif
    {
        if (!attn_quantized) kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        // The only multi-sequence caller supplies one row per slot, without a draft.
        const bool pair = rows_of_ && n == 2 && opt_.batch;
        if (b.gdn && (pair || (!rows_of_ && ((n <= 2 && snap_bits_ <= 1) ||
            (n >= 3 && verify_rows(n) && snap_bits_ == (1u << (n - 1)) - 1))))) {
#ifdef STRATA_ARV_CUDA
            const Dev* weights[] = {&b.wqkv, &b.wz};
            float* outputs[] = {proj_, z_};
            // For equal formats lin_pair already handles two input rows.
            const bool mixed = basin_decode_ && (n == 1 || b.wqkv.type != b.wz.type) &&
                               q4_mixed_decode(weights, outputs, xq_, n, st_);
            if (!mixed)
#endif
                lin_pair(b.wqkv, b.wz, xn_, proj_, z_, n, xq_);
            lin_pair(b.alpha, b.beta, xn_, alpha_, beta_, n, xq_);
            void* packed = fuse_quant_ && b.wo.type == q8 ? q8_ : nullptr;
            // A short final call can still use the prompt layout. In
            // that layout the PLE output overlaps the recurrent inputs.
            float* const gdn_out = share_prompt_scratch() ? Qwen35::gated_ : gated_;
            if (pair) {
                Qwen4GdnPair slots{};
                for (int row = 0; row < 2; ++row) {
                    slots.past[row] = seq_state(rows_of_[row].seq, b.past);
                    slots.state[row] = seq_state(rows_of_[row].seq, b.s);
                }
                qwen4_gdn_decode_two_seqs(proj_, slots, fp(b.conv), qkv_, alpha_, beta_, fp(b.dt), fp(b.a),
                                          z_, fp(b.o_norm), gdn_out, rms_eps_, st_, packed);
#ifdef STRATA_ARV_CUDA
                if (batch_gdn_trace_ && il == 0)
                    std::fprintf(stderr, "Qwen4 fused GDN: seq=%d pos=%lld seq=%d pos=%lld\n",
                                 rows_of_[0].seq, (long long) rows_of_[0].pos,
                                 rows_of_[1].seq, (long long) rows_of_[1].pos);
#endif
            } else {
                qwen4_gdn_decode(proj_, b.past, fp(b.conv), qkv_, alpha_, beta_, fp(b.dt), fp(b.a), b.s,
                                 z_, fp(b.o_norm), gdn_out, n, rms_eps_, st_,
                                 snap_bits_ ? snap_at_ + (b.past - state_) : nullptr,
                                 snap_bits_ ? snap_at_ + (b.s - state_) : nullptr,
                                 packed, rec_n_, 0, tree_shape_ ? at_ + 1 : nullptr);
            }
            lin(b.wo, gdn_out, ao_, n, packed);
        } else
#endif
        if (b.gdn)
            gdn(b, n);
#ifdef STRATA_ARV_CUDA
        else if (tree_shape_)
            tree_attention(il, n);
#endif
        else
            sparse_attention(il, int(pos_), n);
    }
    dbg(b.gdn ? "gdn" : "qsa", il, ao_, E);
    const bool ffn_quantized = mix(mixes_[il].ffn, r_, n, xn_, ao_);
    dbg("hc_ffn", il, xn_, E);
#if defined(STRATA_GPU_METAL)
    if (resident_step(l, n)) {
        // IQ3 keeps the indexed product’s Q8_1 input and rounding.
        // Their final sum can still share the Compact residual kernel.
        if (iq3_experts(l))
            kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
        const bool pair = n == 2 && (metal_piecewise_ || l.sh_gate.type != q8);
        q4_dispatch(
            st_, pair ? 193 : n * 193,
            Q4SharedArgs{{xn_, l.gate_inp.p, b.sh_gate_inp.p, l.sh_gate.p, l.sh_up.p, rl_, sg_, h_}, clamp_shexp_[il]},
            l.sh_gate.type == q8 ? (pair ? "q4_shared_pair" : "q4_shared")
            : pair               ? "q4_shared_q6_pair"
                                 : "q4_shared_q6",
            128);
        return;
    }
#endif
    if (!ffn_quantized) kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
    // Whole passes route on the GPU. The doorbell supplies any CPU misses,
    // so there is no reason to copy every layer's scores and input to the host.
    if (whole_early_ && l.moe)
        lin_pair(l.gate_inp, b.sh_gate_inp, xn_, rl_, sg_, n, xq_);
    else if (!whole_rec_ && !batched(l, n))
        moe_router(l, n);
}

void Qwen4::layer_tail(Layer& l, int, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (sum_in_tail(l, n)) {
        q4_combine(st_, d_, d_wts_, fo_, sg_, inject_, r_, n);
        return;
    }
#elif defined(STRATA_GPU_METAL)
    if (resident_step(l, n)) {
        q4_dispatch(st_, n * 8, Q4Args{{d_, d_wts_, fo_, sg_, inject_, r_}, Q4Op::Inject, n}, "q4_combine", 256);
        return;
    }
#endif
    q4_run(st_, 4 * n, {{r_, inject_, fo_}, Q4Op::Inject, n});
}
void Qwen4::output_rows(int first, int n, float* h) {
#ifdef STRATA_ARV_CUDA
    if (basin_ && basin_->collecting())
        basin_->finish_prompt(basin_stage_k_, basin_stage_v_, k_, v_, chunk_, st_);
#endif
    float* residual = r_ + size_t(first) * H;
    // Verification can reject any suffix. Store all pre-head residuals
    // until keep() tells draft_rows which one becomes the next draft input.
    if (draft_ && !(in_step_ && opt_.batch_mtp))
        ck(cudaMemcpyAsync(hn_ + H, residual, size_t(n) * H * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "MTP residuals");
    mix(head_, residual, n, h);
}

#ifdef STRATA_ARV_CUDA
// Pack only after the expert cache, KV and temporary buffers have their share.
// Do not evict experts or spend the user's VRAM reserve to enable this option.
void Qwen4::prepare_lm_head() {
    if (opt_.dump || !output_.p || output_.scale != 1.f || !q4_lm_head_sm120_enabled()) return;
    const size_t bytes = q4_lm_head_sm120_estimate_bytes(output_.type, output_.n_in, output_.n_out);
    if (!bytes) return;
    const int guard = std::max(512, std::max(reserve_mib_, opt_.vram_reserve_mib));
    if (vram_free_mib() - guard < int64_t((bytes + 1048575) >> 20)) {
        std::fprintf(stderr, "Qwen4 CUDA: bit-plane head skipped (need %.1f MiB beyond %d MiB reserve)\n",
                     bytes / 1048576.0, guard);
        return;
    }
    lm_head_sm120_ = q4_lm_head_sm120_create(output_.type, output_.p, output_.n_in, output_.n_out);
    if (lm_head_sm120_)
        std::fprintf(stderr, "Qwen4 CUDA: bit-plane head type=%u rows=%d %.1f MiB\n", output_.type,
                     output_.n_out, q4_lm_head_sm120_bytes(lm_head_sm120_) / 1048576.0);
}

bool Qwen4::try_bitplane_picks(const float* h, int rows, Likeliest* out) {
    if (!lm_head_sm120_ || !xq_ || rows < 1 || rows > 16) return false;
    kernels::native_quantize_q8_1(h, xq_, output_.n_in, rows, st_);
    if (!q4_lm_head_sm120_pick_likeliest(lm_head_sm120_, xq_, rows, out, st_))
        throw std::runtime_error("Qwen4 CUDA: bit-plane head launch failed");
    static const int logged = std::fprintf(stderr, "Qwen4 CUDA: bit-plane greedy picks active rows=%d\n", rows);
    (void) logged;
    return true;
}
#endif

void Qwen4::load_drafter() {
    auto part = [&](const char* name, int in, int out, Want want) {
        return upload(tensor(n_layer_, name), blk(n_layer_, name), in, out, want);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * E, E, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", E, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", H, 1, kF32);
#if defined(STRATA_GPU_METAL)
    if (output_.p && !draft_vocab_ids_.empty()) {
        if (!kernels::native_mmvq_supported(output_.type) || output_.scale != 1.f)
            throw std::invalid_argument("--draft-vocab-file needs native unscaled Metal output weights");
        const size_t bytes = draft_vocab_ids_.size() * sizeof(int32_t);
        mtp_row_ids_ = static_cast<int32_t*>(dmalloc(bytes, "MTP vocabulary rows"));
        h2d(mtp_row_ids_, draft_vocab_ids_.data(), bytes);
        std::fprintf(stderr, "Qwen4 MTP indexed draft vocab rows=%zu bytes=%zu verifier=%d\n",
                     draft_vocab_ids_.size(), bytes, n_vocab_);
    }
#elif defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
    const char* head2 = std::getenv("STRATA_QWEN4_DRAFT_HEAD2");
    if (head2 && !std::strcmp(head2, "1")) {
        if (opt_.draft_head_q4 || !draft_vocab_ids_.empty())
            throw std::invalid_argument("STRATA_QWEN4_DRAFT_HEAD2 excludes --draft-head-q4 and --draft-vocab-file");
        if (output_.type != 14u || output_.n_in != 2048)
            throw std::invalid_argument("STRATA_QWEN4_DRAFT_HEAD2 requires Q6_K output weights of width 2048");
        if (output_.p) {
            const int rows = Engine::draft_rows();
            head2_ = dmalloc(q4_head2_bytes(rows), "MTP 2-bit head");
            head2_scratch_ = dmalloc(q4_head2_scratch_bytes(rows), "MTP 2-bit scratch");
            q4_head2_pack(output_.p, E, rows, head2_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "MTP 2-bit pack");
            std::fprintf(stderr, "Qwen4 MTP 2-bit rows=%d bytes=%zu verifier=%d\n",
                         rows, q4_head2_bytes(rows), n_vocab_);
        }
    }
    if (opt_.draft_head_q4 && output_.p) {
        static_assert(E == 2048);
        if (!q4_draft_head_type_supported(output_.type))
            throw std::invalid_argument("--draft-head-q4 cannot pack this output weight format");
        const int rows = Engine::draft_rows();
        const size_t bytes = q4_draft_head_bytes(E, rows);
        mtp_q4_ = dmalloc(bytes, "MTP Q4_0 head");
        mtp_q4_act_ = dmalloc(q4_draft_head_act_bytes(E, 1), "MTP Q4_0 activation");
        // The small ID map is used once, by the packing kernel. Keep only the CPU remap for each guess.
        int32_t* ids = nullptr;
        if (!draft_vocab_ids_.empty()) {
            const size_t n = draft_vocab_ids_.size() * sizeof(int32_t);
            ids = static_cast<int32_t*>(hmalloc(n, "MTP Q4_0 gather indices"));
            std::memcpy(ids, draft_vocab_ids_.data(), n);
        }
        q4_draft_head_pack(output_.p, output_.type, E, n_vocab_, ids, rows, mtp_q4_, st_);
        ck(cudaStreamSynchronize(cs(st_)), "MTP Q4_0 pack");
        hfree(ids);
        std::fprintf(stderr, "Qwen4 MTP Q4_0 rows=%d bytes=%zu verifier=%d source=%u\n",
                     rows, bytes, n_vocab_, output_.type);
    }
#endif
}

#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
void Qwen4::pick_guess() {
    if (!head2_) return Engine::pick_guess();
    q4_head2_pick(head2_, output_.p, xn_, Engine::draft_rows(), head2_scratch_,
                  &h_guess_->token, &h_guess_->prob, st_);
}
#endif

void Qwen4::project_draft(const float* hidden, int n, bool store_only, int offset) {
    rms_norm(cur_, fp(d_enorm_), emb_, E, n, rms_eps_, st_);
    if (mtp_pooled_hnorm_)
        rms_norm(hidden, fp(d_hnorm_), norm_, H, n, rms_eps_, st_);
    else
        q4_run(st_, 4 * n, {{hidden, fp(d_hnorm_), norm_}, Q4Op::StreamNorm, n});
    q4_run(st_, 4 * n, {{emb_, norm_, joined_}, Q4Op::JoinDraft, n});
    // Each stream projects independently. Bound each call by the MMQ scratch row count.
    const int batch = staged_ids_ && n == 1 && buf_rows_ >= 4 ? 4 : n;
    for (int at = 0; at < 4 * n; at += batch)
        lin(d_proj_, joined_ + size_t(at) * 2 * E, r_ + size_t(at) * E, batch);
    if (!mix(mixes_[n_layer_].attention, r_, n, xn_))
        kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
    sparse_attention(n_layer_, int(pos_) + offset, n, store_only);
}

void Qwen4::draft_rows(const int32_t* tokens, int first, int n) {
    if (first < n) {
        draft_embeddings(tokens + first, pos_ + first, n - first);
        // A committed draft row only supplies K/V and the sparse index.
        project_draft(hn_ + size_t(first) * H, n - first, draft_card_picks() && !kv_ring(), first);
    }
    ck(cudaMemcpyAsync(hn_, hn_ + size_t(n) * H, H * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
       "keep MTP residual");
    ahead_pos_ = -1;
}

void Qwen4::draft_step(int32_t token, int i) {
    if (i < 0 || i >= verification_limit() - 1)
        throw std::logic_error("Qwen4 draft exceeds the current verification limit");
    // All position-dependent draft kernels and graph keys use the proposed
    // position. The committed cursor advances only when keep() accepts rows.
    struct Restore { int64_t& pos; int64_t saved; ~Restore() { pos = saved; } } restore{pos_, pos_};
    pos_ += i;
    draft_embeddings(&token, pos_, 1);
    run_draft(resident_draft(), 1, i != 0);
}

bool Qwen4::joined_draft(const int32_t* tokens, int rows) {
#if defined(STRATA_GPU_METAL)
    // Metal submits live positions, including sparse attention. Keep a
    // pair that straddles the dense/sparse boundary on the ordinary path.
    if (!draft_card_picks() || pos_ == 2051) return false;
#else
    if (!pair_plan_enabled() || (!sparse_batch_ && pos_ + rows > 2052)) return false;
#endif
    if (buf_rows_ < rows) return false;
    const bool resident = resident_draft();
    // With CPU misses, project the accepted row and its successor together.
    // Only the successor needs routing, which stays outside the draft graph.
    if (!resident && !basin_device_) return false;
#if defined(STRATA_GPU_METAL)
    if (trace_draft_ && !traced_join_[pos_ >= 2052]) {
        std::fprintf(stderr, "Qwen4 Metal joined draft at %lld\n", (long long)pos_);
        traced_join_[pos_ >= 2052] = true;
    }
#endif
    draft_embeddings(tokens, pos_, rows);
    run_draft(resident, rows);
    return true;
}

bool Qwen4::resident_draft() {
    auto& l = layers_[n_layer_];
    // The draft layer is outside the trunk slot table. Only use its own
    // indirect table while every expert is resident. Refresh after a resize.
#if defined(STRATA_GPU_METAL)
    if (!d_slots_ || card_rows() < n_used_) return false;
#else
    // Past the dense cutoff, replay needs the position-aware sparse path.
    if (!sparse_batch_ && pos_ >= 2052) return false;
#endif
    const bool resident = draft_slots_ && all_cached() && l.slot.size() == size_t(n_expert_) && !kv_ring() &&
                          !opt_.dump && kernels::native_mmvq_ids_supported((int) l.gu_type) &&
                          kernels::native_mmvq_ids_supported((int) l.u_type) &&
                          kernels::native_mmvq_ids_supported((int) l.d_type);
    if (resident) refresh_draft_slots();
    return resident;
}

void Qwen4::refresh_draft_slots() {
    const auto& l = layers_[n_layer_];
    if (last_draft_slots_ != l.slot) {
        last_draft_slots_ = l.slot;
        h2d(draft_slots_, last_draft_slots_.data(), last_draft_slots_.size() * sizeof(void*));
#if defined(STRATA_GPU_METAL)
        const std::vector<const void*> refs(l.slot.begin(), l.slot.end());
        ck(gpu::metal::register_indirect(draft_slots_, refs.data(), refs.size()),
           "draft expert dependencies");
        if (trace_draft_)
            std::fprintf(stderr, "Qwen4 Metal refreshed draft slots\n");
#endif
    }
}

void Qwen4::run_draft(bool resident, int rows, bool chained, const float* hidden) {
    auto& l = layers_[n_layer_];
    const auto step = [&] {
        // Joined rows consume verified residuals 1..rows. A chained
        // proposal consumes the preceding draft residual in slot one.
        project_draft(hidden ? hidden : hn_ + (chained || rows > 1 ? H : 0), rows, false, 0);
        if (rows > 1) {
            auto last = [&](float* dst, const float* src, int width) {
                ck(cudaMemcpyAsync(dst, src, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                   "select draft row");
            };
            last(hn_, hn_ + rows * H, H);
            last(r_, r_ + (rows - 1) * H, H);
            last(inject_, inject_ + (rows - 1) * 4, 4);
            last(ao_, ao_ + (rows - 1) * E, E);
        }
        q4_run(st_, 4, {{r_, inject_, ao_}, Q4Op::Inject, 1});
        if (!mix(mixes_[n_layer_].ffn, r_, 1, xn_))
            kernels::native_quantize_q8_1(xn_, xq_, E, 1, st_);
        if (resident) {
            shared_with_router(l, n_layer_, 1, true);
            if (!moe_card(l, n_layer_, 1, false, -1, 0, false, draft_slots_))
                throw std::logic_error("Qwen4 draft router unavailable");
        } else {
            moe_router(l, 1);
            ck(cudaEventRecord((cudaEvent_t)ev_, cs(st_)), "MTP router");
            moe_shared(l, n_layer_, 1);
            tok_ = nullptr;
#if defined(STRATA_GPU_METAL)
            // Draft experts live beyond the trunk table. Never index d_slots_ at n_layer_.
            if (bell_on(1) && draft_slots_ && rows == 1 && !kv_ring() && card_rows() >= n_used_ &&
                l.slot.size() == size_t(n_expert_) && kernels::native_mmvq_ids_supported((int) l.gu_type) &&
                kernels::native_mmvq_ids_supported((int) l.u_type) &&
                kernels::native_mmvq_ids_supported((int) l.d_type)) {
                refresh_draft_slots();
                const auto before = metal_bell_misses_;
                // Unlike run(), the draft has not charged these picks to the GPU.
                // bell_job transfers each miss to the CPU counter.
                stats_.gpu_experts += n_used_;
                metal_bell_layer(l, n_layer_, draft_slots_);
                draft_bell_misses_ += metal_bell_misses_ - before;
                ++draft_bell_steps_;
            } else
#endif
            if (moe(l, n_layer_, 1)) moe_add(1);
        }
        layer_tail(l, n_layer_, 1);
        // The next proposal consumes the raw four-stream residual. Trunk
        // verification replaces this scratch row before committing real KV.
        if (opt_.window > 2)
            ck(cudaMemcpyAsync(hn_ + H, r_, H * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "chain MTP residual");
        mix(draft_head_, r_, 1, xn_);
#if defined(STRATA_GPU_METAL)
        if (mtp_row_ids_) {
            kernels::native_quantize_q8_1(xn_, q8_, E, 1, st_);
            mmvq_rows_indexed(output_.type, output_.p, mtp_row_ids_, q8_, logits_, E, Engine::draft_rows(), 1, st_);
        } else
#elif defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
        if (head2_) return;  // pick_guess scores xn_ after the draft step, including replay.
        if (mtp_q4_)
            q4_draft_head_step(mtp_q4_, xn_, mtp_q4_act_, logits_, Engine::draft_rows(), output_.scale, st_);
        else
#endif
        {
            Dev head = draft_output_.p ? draft_output_ : output_;
            head.n_out = Engine::draft_rows();
            lin(head, xn_, logits_, 1);
        }
        finish_logits(logits_, 1);
    };
    if (resident) {
        tok_ = nullptr;
#if defined(STRATA_GPU_METAL)
        step();
#else
        replay_resident_draft(step, rows, chained);
#endif
        stats_.gpu_experts += n_used_;
    } else step();
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
bool Qwen4::paired_products(const Layer& l, int il, int n, const void* const* slots) {
    if (n > 8 || !verify_rows(n) || !pair_plan_ || n_used_ != 8 || n_ff_exp_ != 512 || l.mixed() || !std::isinf(clamp_exp_[il]) || !l.h_s_gate.empty() ||
        !l.h_s_up.empty() || !l.h_s_down.empty() || !kernels::native_expert_supported(l.gu_type, l.d_type, E, 512))
        return false;
    const auto layout = kernels::native_expert_layout(l.gu_type, l.d_type, E, 512);
    if (layout.tail_off || layout.up_off != l.gu_bytes || layout.down_off != l.gu2() ||
        layout.bytes != l.gu2() + l.d_bytes) return false;
    auto* p = static_cast<Q4PairPlan*>(pair_plan_);
    const unsigned bit = il == n_layer_ ? 1u : 1u << n;
    if (!(traced_groups_ & bit)) {
        traced_groups_ |= bit;
        if (std::getenv("STRATA_POLY_QWEN4_TRACE"))
            std::fprintf(stderr, "Qwen4 grouped experts layer=%d rows=%d\n", il, n);
    }
    q4_plan_pair(st_, p, slots, d_ids_, n * 8);
    kernels::native_expert_grouped(layout, p->ptr, p->start, &p->count, p->dst, p->token, n * 8, n * 8,
                                   xq_, pair_scratch_, d_, st_);
    return true;
}
#endif

#ifdef STRATA_ARV_CUDA
void Qwen4::init_basin(BasinSequence& seq, const BasinKvConfig& cfg) {
    if (opt_.batch || opt_.basin_packed_sessions)
        require_host(HostUse::scratch, basinkv_estimate_footprint(cfg).host_pinned_bytes);
    seq.pool = std::make_unique<BasinKvPool>();
    seq.pool->init(cfg);
}

void Qwen4::alloc_sequence_draft(BasinSequence& seq) {
    const size_t rows = opt_.max_context;
    const size_t bytes = rows * n_kv_ * head_dim_ * sizeof(uint16_t);
    seq.draft_k = static_cast<uint16_t*>(dmalloc(bytes, "BasinKV draft K"));
    seq.draft_v = static_cast<uint16_t*>(dmalloc(bytes, "BasinKV draft V"));
    seq.index_rows[n_layer_] = static_cast<float*>(dmalloc(rows * 256 * sizeof(float), "BasinKV draft index"));
}

void Qwen4::bind_basin(BasinSequence& seq) {
    basin_ = seq.pool.get();
    for (int il = 0; il < n_layer_; ++il)
        if (!blocks_[il].gdn) index_[il].rows = seq.index_rows[il];
    if (draft_) {
        blocks_[n_layer_].keys = seq.draft_k;
        blocks_[n_layer_].vals = seq.draft_v;
        index_[n_layer_].rows = seq.index_rows[n_layer_];
    }
}

void Qwen4::copy_sequence_cache(int from, int to, int64_t pos) {
    auto& src = basin_sequence(from);
    auto& dst = basin_sequence(to);
    dst.pool->copy_from(*src.pool, st_);
    // The index owns four raw keys and one summary per completed four-token group.
    const size_t rows = std::min<int64_t>(pos, 4) + pos / 4;
    if (!rows) return;
    for (int il = 0; il < n_layer_; ++il)
        if (!blocks_[il].gdn)
            ck(cudaMemcpyAsync(dst.index_rows[il], src.index_rows[il], rows * 128 * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)), "copy QSA index");
    if (draft_) {
        const size_t bytes = size_t(pos) * n_kv_ * head_dim_ * sizeof(uint16_t);
        const auto copy = [&](void* dest, const void* source, size_t count) {
            ck(cudaMemcpyAsync(dest, source, count, cudaMemcpyDeviceToDevice, cs(st_)), "copy Qwen4 draft prefix");
        };
        copy(dst.draft_k, src.draft_k, bytes);
        copy(dst.draft_v, src.draft_v, bytes);
        copy(dst.index_rows[n_layer_], src.index_rows[n_layer_], size_t(pos) * 256 * sizeof(float));
    }
}

bool Qwen4::allow_step_proposal() const {
    // At a block boundary a speculative row would wrap the resident FP16
    // slot (including the transition out of the dense window).
    return pos_ % basin_->config().block_size < basin_->config().block_size - 2;
}

void Qwen4::discard_step_suffix(int64_t pos) {
    // An eager proposal can only overwrite its own row. Summaries and
    // archive blocks from the rejected position stay invisible until resealed.
    basin_->resume_qsa(int(pos), st_);
}

void Qwen4::draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) {
    // The target verifier still batches MoE over all rows. Reuse the
    // single-row draft projection and norm with each slot's committed state.
    for (int i = 0; i < n; ++i) {
        hold(rows[i].seq);
        struct Restore { int64_t& pos; int64_t saved; ~Restore() { pos = saved; } } restore{pos_, pos_};
        pos_ = rows[i].pos;
        draft_embeddings(tokens + i, pos_, 1);
        const float* hidden = step_h_ + size_t(i) * H;
        if (out) {
            run_draft(false, 1, false, hidden);
            likeliest(logits_, Engine::draft_rows(), out + i, st_);
        } else {
            project_draft(hidden, 1, true, 0);
        }
    }
}
#endif

void Qwen4::alloc_caches() {
#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
    // The DFlash2 constructor runs before output_ is uploaded. Pack only once,
    // after conversion and before sizing the expert cache or capturing graphs.
    if (df_ && opt_.draft_head_q4 && !df_->packed_head) df_->pack_head();
#endif
    if (draft_ && basin_device_)
        std::fprintf(stderr, "Qwen4 MTP proposal vocabulary=%d verifier=%d\n", Engine::draft_rows(), n_vocab_);
    Qwen35::alloc_caches();
#ifdef STRATA_GPU_METAL
    // Keep host-written IDs separate from the prompt and decode scratch
    // layouts. Cache growth can rebind the layer buffers between calls.
    if (metal_gpu_embed_ && !metal_token_ids_) {
        metal_token_capacity_ = size_t(rows_);
        metal_token_ids_ = static_cast<int32_t*>(dmalloc(metal_token_capacity_ * sizeof(int32_t), "Metal token IDs"));
    }
#endif
#ifdef STRATA_ARV_CUDA
    // Only the archive and learned index belong to the sequence. Staging and
    // attention scratch stay shared, in stream order, across the step's rows.
    if (opt_.batch && basin_) {
        auto& seq = basin_sequence(bound());
        if (!seq.pool) {
            init_basin(seq, primary_basin_.pool->config());
            if (!seq.pool->is_using_uva()) throw std::runtime_error("BasinKV QSA requires UVA");
            seq.index_rows.resize(index_.size());
            const size_t bytes = (4 + size_t(opt_.max_context) / 4) * 128 * sizeof(float);
            for (int il = 0; il < n_layer_; ++il)
                if (!blocks_[il].gdn) seq.index_rows[il] = static_cast<float*>(dmalloc(bytes, "BasinKV QSA index"));
            if (draft_) alloc_sequence_draft(seq);
        }
        bind_basin(seq);
        return;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    history_ = static_cast<float*>(hmalloc((2 + std::max(2, opt_.window) * (E + 2)) * sizeof(float), "Qwen4 history and PLE window"));
    // One cell per page maps Strata's reader directly onto Poly's [cell,head,dim]
    // buffers. Reuse score_ for split attention, including after cache resizing.
    const auto shape = core::qsa_shapes(core::kQwen4Geometry);
    const char* sparse = std::getenv("STRATA_POLY_QWEN4_CUDA_SPARSE");
    const bool basin_qsa = opt_.basinkv && opt_.basin_index == "qsa";
    const bool nv4 = opt_.kv_format == KvFmt::kNvfp4;
    if ((cuda_attention_ || basin_qsa || nv4) && (!sparse || std::strcmp(sparse, "0")) &&
        opt_.max_context > (basin_qsa ? 2051 : 2052) &&
        !kv_ring() && !codes_read() && shape.n_head == 16 && shape.n_head_kv == 2 && shape.head_dim == 256) {
        const size_t capacity = size_t(chunk_) * 16 * opt_.max_context;
        const size_t rows = capacity / kernels::qsa_decode_attn_scratch_floats(2052, shape);
        if (rows >= 2) {
            sparse_batch_ = int(std::min<size_t>(rows, 64));
            pages_ = static_cast<int*>(dmalloc(opt_.max_context * sizeof(int), "Qwen4 KV page indices"));
            cells_ = static_cast<int*>(dmalloc(sparse_batch_ * 2052 * sizeof(int), "Qwen4 selected cells"));
            steps_ = static_cast<int*>(dmalloc(sparse_batch_ * 4 * sizeof(int), "Qwen4 sparse positions"));
            q4_pages(st_, pages_, int(opt_.max_context));
            std::fprintf(stderr, "Qwen4 CUDA sparse attention: live positions, %d scratch rows\n", sparse_batch_);
        }
    }
    if (nv4) {
        if (opt_.max_context > 2052 && !sparse_batch_)
            throw std::invalid_argument("NVFP4 needs CUDA sparse attention beyond 2052 tokens");
        std::fprintf(stderr, "Qwen4 CUDA: native NVFP4 G16, 576 KV bytes per token per attention layer\n");
    }
#endif
    if (draft_card_picks() || df_replay()
#if defined(STRATA_GPU_METAL)
        || (draft_ && metal_bell_requested_)
#endif
    ) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (group_pairs_) {
            pair_plan_ = dmalloc(sizeof(Q4PairPlan), "Qwen4 expert groups");
            pair_scratch_ = dmalloc(kernels::native_expert_scratch_bytes(8 * std::max(2, opt_.window), 512), "Qwen4 grouped products");
        }
#endif
        if (draft_) draft_slots_ = static_cast<void**>(dmalloc(n_expert_ * sizeof(void*), "Qwen4 draft slots"));
#if !defined(STRATA_GPU_METAL)
        staged_ids_ = static_cast<float*>(dmalloc(2 * opt_.window * sizeof(float), "Qwen4 verification histories"));
#endif
    }
    if (fuse_quant_) {
        // One counter per Q8 block. Strata's last writer resets each counter.
        constexpr size_t bytes = E / 32 * sizeof(unsigned);
        mix_counts_ = static_cast<unsigned*>(dmalloc(bytes, "Qwen4 mixer counters"));
        ck(cudaMemsetAsync(mix_counts_, 0, bytes, cs(st_)), "Qwen4 mixer counters");
    }
#ifdef STRATA_ARV_CUDA
    if (opt_.basinkv) {
        BasinKvConfig cfg;
        cfg.n_layers = 0;
        basin_layers_.assign(blocks_.size(), -1);
        for (int il = 0; il < n_layer_; ++il)
            if (il < size_t(n_layer_) && !blocks_[il].gdn) basin_layers_[il] = cfg.n_layers++;
        cfg.n_head_q = n_head_;
        cfg.n_head_kv = n_kv_;
        cfg.head_dim = head_dim_;
        cfg.rope_dim = n_rot_;
        cfg.max_seq_len = opt_.max_context;
        cfg.block_size = 16;
        basinkv_partition_window(opt_.basin_resident, 16, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.transfer_cap = opt_.basin_cap;
        const bool qsa = opt_.basin_index == "qsa";
        // QSA ranks trunk history itself. Eliding unused summaries gives the expert cache more
        // VRAM, which can change greedy tokens. Keep the existing placement by default.
        const char* elide = std::getenv("STRATA_BASINKV_SUMMARY_ELISION");
        if (qsa && elide && std::strcmp(elide, "1") == 0) {
            cfg.summary_first_layer = cfg.n_layers;
            std::fprintf(stderr, "BasinKV QSA: unused trunk summaries disabled\n");
        }
        cfg.index_mode = basinkv_parse_index_mode(qsa ? "quest" : opt_.basin_index);
        cfg.host_quant = basinkv_parse_host_quant(opt_.basin_quant);
        batch_basins_.resize(opt_.batch);
        cfg.hot_quant = basinkv_parse_hot_quant(opt_.basin_hot_quant);
        cfg.fit_int8_scale = qsa;
        init_basin(primary_basin_, cfg);
        basin_ = primary_basin_.pool.get();
        basin_stage_rows_ = qsa ? opt_.max_context : std::min(opt_.max_context, std::max(4096, rows_));
        const size_t bytes = size_t(basin_stage_rows_) * n_kv_ * head_dim_ * sizeof(uint16_t);
        basin_stage_k_ = static_cast<uint16_t*>(dmalloc(bytes, "BasinKV prefill K"));
        basin_stage_v_ = static_cast<uint16_t*>(dmalloc(bytes, "BasinKV prefill V"));
        std::fprintf(stderr, "ARV BasinKV layers=%d resident=%d cap=%d index=%s quant=%s UVA=%d\n",
                     cfg.n_layers, cfg.resident_tokens(), cfg.transfer_cap, opt_.basin_index.c_str(),
                     opt_.basin_quant.c_str(), int(basin_->is_using_uva()));
        const char* defer = std::getenv("STRATA_BASINKV_DEFER");
        if (defer && std::strcmp(defer, "0")) {
            if (opt_.batch) throw std::invalid_argument("Qwen4 --batch excludes deferred compression");
            if (!qsa || std::strcmp(defer, "1"))
                throw std::invalid_argument("STRATA_BASINKV_DEFER=1 requires BasinKV QSA");
            // The first output_rows converts the archive and frees host pages.
            // That transition cannot run inside the single-row logits capture.
            if (opt_.graphs || basin_device_) throw std::invalid_argument("Deferred compression requires eager host decode");
            basin_->defer_prompt();
        }
        if (!qsa || cfg.hot_is_q8())
            std::fprintf(stderr, "Qwen4 BasinKV: hot=%s hot_bytes=%zu\n",
                         basinkv_hot_quant_name(cfg.hot_quant), basin_->footprint().gpu_hot_kv_bytes);
        if (!qsa) return;
        if (opt_.max_context > 2051 && !sparse_batch_)
            throw std::runtime_error("BasinKV QSA requires CUDA sparse attention");
        if (!basin_->is_using_uva() || cfg.host_quant != BasinHostQuant::kInt8)
            throw std::runtime_error("BasinKV QSA requires UVA and INT8");
        if (horizon_enabled() && !basin_->deferred() && !basin_->collecting()) {
            // Share one union across the 64-row attention tiles.
            if (const char* value = opt_.batch ? nullptr : std::getenv("STRATA_BASINKV_PREFILL_PREFIX_ROWS")) {
                char* end = nullptr;
                const long rows = std::strtol(value, &end, 10);
                if (end == value || *end || rows < 0 || rows > 2147483647L)
                    throw std::invalid_argument("invalid STRATA_BASINKV_PREFILL_PREFIX_ROWS");
                const size_t bytes = basin_->enable_prefill_prefix(static_cast<int>(rows));
                std::fprintf(stderr, "BasinKV prefill prefix requested=%ld bytes=%zu\n", rows, bytes);
            }
            selective_capacity_ = std::min(rows_, horizon_capacity);
            prefill_ids_ = static_cast<int*>(dmalloc(selective_capacity_ * 2052 * sizeof(int), "QSA prefill IDs"));
            prefill_steps_ = static_cast<int*>(dmalloc(selective_capacity_ * 4 * sizeof(int), "QSA prefill steps"));
            prefill_rows_ = static_cast<int*>(dmalloc(size_t(opt_.max_context) * sizeof(int), "QSA prefill row map"));
        }
        const char* shared = std::getenv("STRATA_DF2_UNION");
        if (opt_.qwen4_tree || (!opt_.qwen4_dflash.empty() && shared && !std::strcmp(shared, "1")))
            tree_owner_ = static_cast<int*>(dmalloc(((opt_.max_context + 3) / 4) * sizeof(int), "tree QSA owners"));
        const size_t bytes_per_index = (4 + size_t(opt_.max_context) / 4) * 128 * sizeof(float);
        if (opt_.batch) primary_basin_.index_rows.resize(index_.size());
        for (size_t il = 0; il < index_.size(); ++il)
            if (il < size_t(n_layer_) && !blocks_[il].gdn) {
                if (opt_.qwen4_tree)
                    index_[il].branches = static_cast<float*>(dmalloc(
                        (8 * (128 + 2 * n_kv_ * head_dim_)) * sizeof(float), "tree QSA paths"));
                index_[il].rows = static_cast<float*>(dmalloc(bytes_per_index, "BasinKV QSA index"));
                if (opt_.batch) primary_basin_.index_rows[il] = index_[il].rows;
                if (df_open_groups_)
                    index_[il].rollback = static_cast<float*>(dmalloc(
                        (4 + opt_.window) * 128 * sizeof(float), "DFlash2 QSA rollback"));
            }
        if (draft_ && opt_.batch) {
            alloc_sequence_draft(primary_basin_);
            bind_basin(primary_basin_);
        } else if (draft_) {
            // The one draft layer keeps its native FP16 history and position-indexed
            // raw keys. A rejected proposal is overwritten by the next draft.
            auto& d = blocks_[n_layer_];
            d.keys = static_cast<uint16_t*>(dmalloc(bytes, "BasinKV draft K"));
            d.vals = static_cast<uint16_t*>(dmalloc(bytes, "BasinKV draft V"));
            index_[n_layer_].rows = static_cast<float*>(dmalloc(
                size_t(opt_.max_context) * 256 * sizeof(float), "BasinKV draft index"));
        }
        std::fprintf(stderr, "BasinKV QSA: shared prompt staging, selected decode rows outside Quest cap\n");
        return;
    }
#endif
    for (size_t il = 0; il < index_.size(); ++il)
        if (!blocks_[il].gdn)
            index_[il].rows = static_cast<float*>(kv_alloc(256 * sizeof(float), 1));
}

#ifdef STRATA_ARV_CUDA
void Qwen4::finish_placement() {
    if (opt_.batch || !prefill_rows_ || basin_->config().hot_is_q8() ||
        std::getenv("STRATA_BASINKV_PREFILL_PREFIX_ROWS")) return;
    const auto& c = basin_->config();
    const size_t per = size_t(c.n_layers) * c.n_head_kv * 2 * (c.head_dim + sizeof(float));
    const size_t free = size_t(std::max<int64_t>(0, vram_free_mib() - reserve_mib_)) << 20;
    const size_t growth = prompt_kv_growth(opt_.max_context);
    const size_t room = all_cached() && free > growth ? free - growth : 0;
    int rows = int(std::min<size_t>(c.max_seq_len, room / per));
    rows -= rows % c.block_size;
    size_t bytes = 0;
    while (rows && !(bytes = basin_->enable_prefill_prefix(rows, true)))
        rows = (rows / 2 / c.block_size) * c.block_size;
    std::fprintf(stderr, "BasinKV automatic prefix rows=%d bytes=%zu reserve_mib=%d\n", rows, bytes, reserve_mib_);
}

void Qwen4::reset_archive() {
    // Engine::reset starts the target at position zero. The draft ring
    // uses the same absolute positions and masks rows beyond its cursor.
    if (df_) {
        df_->position = 0;
        df_->last_count = 0;
#if !defined(STRATA_USE_HIP)
        df_->staged = 0;
#endif
    }
    basin_decode_ = false;
    if (basin_) basin_->reset_all(st_);
}

void Qwen4::begin_request() {
    if (!basin_ || opt_.basin_index != "qsa") return;
    // The device may have speculatively sealed the next block. Only pos_
    // was accepted. Keep sealed mirror rows and discard speculative tags.
    if (basin_decode_) basin_->resume_qsa(int(pos_), st_);
    basin_decode_ = false;
}

size_t Qwen4::extra_bytes() const {
    return basin_ && opt_.basin_index == "qsa" ?
        basin_->config().n_layers * (4 * 128 * sizeof(float) + basin_->qsa_state_bytes()) : 0;
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    if (!basin_ || opt_.basin_index != "qsa") return Qwen35::load_extra(src, pos);
    constexpr size_t raw = 4 * 128 * sizeof(float);
    for (int il = 0; il < n_layer_; ++il) {
        if (blocks_[il].gdn) continue;
        ck(cudaMemcpyAsync(index_[il].rows, src, raw, cudaMemcpyHostToDevice, cs(st_)), "restore open QSA group");
        basin_->load_qsa_state(basin_layers_[il], src + raw, st_);
        src += raw + basin_->qsa_state_bytes();
    }
    basin_->resume_qsa(int(pos), st_);
    basin_decode_ = false;
    sync_st("restore QSA checkpoint");
}

// The fourth row owns its complete group summary. This keeps slices valid
// when a file piece or a shared conversation prefix ends inside a group.
void Qwen4::archive_rows(int64_t from, int64_t count, int64_t first, int64_t n, uint8_t* out, const uint8_t* in) {
    if (from < 0 || first < from || n < 0 || count < 0 || count > opt_.max_context ||
        first > opt_.max_context - n || first + n > from + count)
        throw std::logic_error("QSA session range outside context");
    if (!n) return;
    sync_st("QSA session rows");
    const size_t codes = 2 * n_kv_ * (head_dim_ + sizeof(float));
    constexpr size_t summary = 128 * sizeof(float);
    for (int il = 0; il < n_layer_; ++il) {
        if (blocks_[il].gdn) continue;
        basin_->qsa_session_rows(basin_layers_[il], from, count, first, n, out, in);
        const int64_t groups = (first + n) / 4 - first / 4;
        const size_t slot = size_t(first / 4 * 4 + 3 - from);
        auto* gpu = index_[il].rows + (4 + first / 4) * 128;
        if (out) {
            out += count * codes;
            std::memset(out, 0, count * summary);
            if (groups) ck(cudaMemcpy2D(out + slot * summary, 4 * summary, gpu, summary, summary, groups,
                                       cudaMemcpyDeviceToHost), "save QSA summaries");
            out += count * summary;
        } else {
            in += count * codes;
            if (groups) ck(cudaMemcpy2D(gpu, summary, in + slot * summary, 4 * summary, summary, groups,
                                       cudaMemcpyHostToDevice), "restore QSA summaries");
            in += count * summary;
        }
    }
    if (draft_) {
        auto plane = [&](void* base, size_t width) {
            auto* gpu = static_cast<uint8_t*>(base) + first * width;
            if (out) {
                ck(cudaMemcpy(out, gpu, n * width, cudaMemcpyDeviceToHost), "save draft rows");
                out += count * width;
            } else {
                ck(cudaMemcpy(gpu, in + (first - from) * width, n * width, cudaMemcpyHostToDevice), "restore draft rows");
                in += count * width;
            }
        };
        plane(blocks_[n_layer_].keys, n_kv_ * head_dim_ * sizeof(uint16_t));
        plane(blocks_[n_layer_].vals, n_kv_ * head_dim_ * sizeof(uint16_t));
        plane(index_[n_layer_].rows, 256 * sizeof(float));
    }
}
#endif

size_t Qwen4::card_row_bytes() const {
#ifdef STRATA_ARV_CUDA
    if (basin_ && opt_.basin_index == "qsa")
        return basin_->config().n_layers * (2 * n_kv_ * (head_dim_ + sizeof(float)) + 128 * sizeof(float))
             + (draft_ ? 2 * n_kv_ * head_dim_ * sizeof(uint16_t) + 256 * sizeof(float) : 0);
#endif
    if (opt_.basinkv) return 0;
    return Qwen35::card_row_bytes() + size_t(n_attn_) * 256 * sizeof(float);
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
#ifdef STRATA_ARV_CUDA
    if (basin_ && opt_.basin_index == "qsa") return archive_rows(first, n, first, n, dst, nullptr);
#endif
    if (opt_.basinkv) throw std::logic_error("BasinKV session persistence unavailable");
    Qwen35::save_card_rows(first, n, dst);
    dst += n * Qwen35::card_row_bytes();
    for (auto& idx : index_)
        if (idx.rows && n) {
            ck(cudaMemcpy(dst, idx.rows + first * 256, n * 256 * sizeof(float), cudaMemcpyDeviceToHost), "save QSA");
            dst += n * 256 * sizeof(float);
        }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
#ifdef STRATA_ARV_CUDA
    if (basin_ && opt_.basin_index == "qsa") return archive_rows(from, count, first, n, nullptr, src);
#endif
    if (opt_.basinkv) throw std::logic_error("BasinKV session persistence unavailable");
    Qwen35::load_card_rows(src, from, count, first, n);
    src += count * Qwen35::card_row_bytes();
    for (auto& idx : index_)
        if (idx.rows && n) {
            ck(cudaMemcpy(idx.rows + first * 256, src + (first - from) * 256 * sizeof(float), n * 256 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "load QSA");
            src += count * 256 * sizeof(float);
        }
}

bool Qwen4::replay_head(int il, int n) const {
    if (basin_device_ && !blocks_[il].gdn && (!basin_decode_ || pos_ + n <= 2051 || sparse_batch_ < n)) return false;
    return layers_[il].fixed || (cuda_attention_ && !blocks_[il].gdn && kv_ring() == 0 &&
                                 (sparse_batch_ || pos_ + n <= 2052));
}

int Qwen4::head_key(int il, int n) const {
    // Dense and sparse graphs share a power-of-two room at the cutoff.
    // Separate them for layer, whole-window and draft replay, also on rewind.
    if (basin_device_ && il < n_layer_ && !blocks_[il].gdn)
        return 2 * Qwen35::head_key(il, n) + int(pos_ + n > 2051);
    return Qwen35::head_key(il, n) + int(sparse_batch_ && !blocks_[il].gdn && pos_ + n > 2052);
}

#ifdef STRATA_ARV_CUDA
// A single causal QSA piece needs no softmax statistics for a later merge.
// Keep the original reduction order unless explicitly requested.
static bool qsa_prompt_flash() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_BASINKV_QSA_FLASH");
        return v && !std::strcmp(v, "1");
    }();
    return enabled;
}

// PolyStrata c297bf19c, adapted to the inherited Qwen35 scratch layout.
void Qwen4::basin_prefill(int layer, int64_t pos, int n, const float* q, float* out) {
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const bool fd = fdec_ && pos >= fdec_from_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;
    const Kvq8 empty_q8{};

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        basin_->materialize_range_f16(layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const bool single_qsa = first_piece && m == total && n >= kStageRows && fattn_ && opt_.basin_index == "qsa";
        if (single_qsa && n_head_ == 16 && n_kv_ == 2 && head_dim_ == 256 &&
            q4_qsa_prompt_tc(q, basin_stage_k_, basin_stage_v_, pos, n, out, st_)) return;

        if (single_qsa &&
            qsa_prompt_flash() &&
            fattn_f16(q, basin_stage_k_, basin_stage_v_, pos, n, out, head_dim_, n_head_, n_kv_,
                      1.f / std::sqrt(float(head_dim_)), score_, size_t(chunk_) * n_head_ * opt_.max_context, st_)) {
            static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA staged FP16 flash prompt active\n");
            (void) logged;
            return;
        }

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            // Preserve the baseline reduction order for streamed Quest and Sphere prompts.
            const size_t scores = size_t(chunk_) * n_head_ * opt_.max_context;
            attend(q_sub, basin_stage_k_, basin_stage_v_, pos + t0 - r0, n_causal, score_, chunk_, dst_out,
                   head_dim_, n_head_, n_kv_, 1.f / std::sqrt(float(head_dim_)), st_, 0, 0, false, nullptr, 0,
                   scores, {}, {}, nullptr, scores, dst_ml);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (int64_t) m - n_full, n_full, true,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    }
}

void Qwen4::basin_attention(int il, int pos, int n) {
    const int layer = basin_layers_.at(il);
    auto& b = blocks_[il];
    const Dev* weights[] = {&b.wq, &b.wk, &b.wv};
    float* outputs[] = {qg_, kraw_, v_};
    const bool mixed = basin_decode_ && q4_mixed_decode(weights, outputs, xq_, n, st_);
    if (!mixed) lin(b.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(b.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, pos, n,
                   rms_eps_, st_, nullptr, nullptr, sections_, nullptr);
    if (!mixed) lin_pair(b.wk, b.wv, xn_, kraw_, v_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(b.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, pos, n,
                   rms_eps_, st_, nullptr, nullptr, sections_, nullptr);
    if (basin_decode_) {
        for (int i = 0; i < n; ++i) {
            const int p = pos + i, width = n_kv_ * head_dim_, h = n_head_ * head_dim_;
            basin_->qsa_row(layer, k_ + i * width, v_ + i * width, p, nullptr, nullptr,
                            basin_stage_k_, basin_stage_v_, st_);
            const bool hot = p < basin_->resident_tokens();
            Kvq8 kq{}, vq{};
            if (hot && basin_->config().hot_is_q8()) {
                kq = {basin_->hot_k_q8(layer), basin_->hot_k_scale(layer), size_t(width)};
                vq = {basin_->hot_v_q8(layer), basin_->hot_v_scale(layer), size_t(width)};
            }
            attn_piece(q_ + i * h, hot ? basin_->hot_k(layer) : basin_stage_k_,
                       hot ? basin_->hot_v(layer) : basin_stage_v_, kq, vq, p, 1, false,
                       att_ + i * h, nullptr, fdec_ && p >= fdec_from_);
        }
        // A quantized output projection consumes Q8_1 immediately. Pack
        // the gated value directly, using the same operation as sparse QSA.
        static const bool pack_gate = [] {
            const char* v = std::getenv("STRATA_POLY_QWEN4_DENSE_GATE");
            return v && !std::strcmp(v, "1");
        }();
        if (pack_gate && fuse_quant_ && verify_rows(n) && n < kStageRows &&
            head_dim_ == 256 && b.wo.n_in == n_head_ * head_dim_ &&
            kernels::native_mmvq_supported(b.wo.type)) {
            qwen4_gate_q8(att_, qg_ + head_dim_, q8_, n * b.wo.n_in, st_);
            lin(b.wo, att_, ao_, n, q8_);
            static thread_local bool reported = false;
            if (!reported) {
                std::fprintf(stderr, "Qwen4 CUDA: dense QSA gate Q8_1 active type=%u rows=%d\n", b.wo.type, n);
                reported = true;
            }
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(b.wo, att_, ao_, n);
        }
        return;
    }
    const bool exact = basin_->collecting();
    if (exact) stage_exact_prompt(layer, pos, n);
    else if (n == 1 && opt_.basin_index == "qsa")
        basin_->append_qsa_token(layer, k_, v_, pos, st_);
    else if (n == 1)
        basin_->append_decode_token_f32(layer, k_, v_, pos, st_);
    else
        basin_->append_prefill_chunk_f32(layer, k_, v_, pos, n, st_);
    const bool qsa = opt_.basin_index == "qsa";
    // Between the hot window and the sparse cutoff QSA still needs every key.
    if (exact || (n == 1 && !qsa) || pos + n <= basin_->resident_tokens()) {
        const auto end = !exact && n == 1 ? basin_->effective_pos(pos) : pos;
        auto* keys = exact ? basin_stage_k_ : basin_->hot_k(layer);
        auto* values = exact ? basin_stage_v_ : basin_->hot_v(layer);
        const size_t scores = size_t(chunk_) * n_head_ * opt_.max_context;
        Kvq8 kq{}, vq{};
        if (!exact && basin_->config().hot_is_q8()) {
            const size_t stride = size_t(n_kv_) * head_dim_;
            kq = {basin_->hot_k_q8(layer), basin_->hot_k_scale(layer), stride};
            vq = {basin_->hot_v_q8(layer), basin_->hot_v_scale(layer), stride};
        }
        static const bool hot_tc = [] {
            const char* v = std::getenv("STRATA_QSA_V3_HOT_Q8");
            return v && !std::strcmp(v, "1");
        }();
        if (hot_tc && kq.codes && qsa && n >= kStageRows && n_head_ == 16 && n_kv_ == 2 && head_dim_ == 256 &&
            q4_qsa_hot_q8_tc(q_, kq.codes, kq.scales, vq.codes, vq.scales, pos, n, att_, st_)) {
            if (opt_.trace_events && layer == 0)
                std::fprintf(stderr, "QSA v3 hot Q8 active pos=%d rows=%d\n", pos, n);
        } else if (kq.codes && qsa && n >= kStageRows && fattn_ && qsa_prompt_flash() &&
            fattn_q8(q_, kq, vq, pos, n, att_, head_dim_, n_head_, n_kv_,
                     1.f / std::sqrt(float(head_dim_)), score_, scores, st_)) {
            static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA hot Q8 flash prompt active\n");
            (void) logged;
        } else if (kq.codes || n < kStageRows || !fattn_ ||
            !fattn_f16(q_, keys, values, pos, n, att_, head_dim_, n_head_, n_kv_,
                        1.f / std::sqrt(float(head_dim_)), score_, scores, st_))
            attn_piece(q_, keys, values, kq, vq, end, n, false, att_, nullptr, fdec_ && end >= fdec_from_);
        if (n == 1 && !qsa) basin_->submit_lookahead_f32(layer, q_, st_);
    } else {
        basin_prefill(layer, pos, n, q_, att_);
        if (!qsa)
            basin_->submit_lookahead_f32(layer, q_ + size_t(n - 1) * n_head_ * head_dim_, st_,
                                         std::min(64, basin_->config().sparse_blocks));
    }
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(b.wo, att_, ao_, n);
    ++basin_calls_;
}
#endif

#ifdef STRATA_ARV_CUDA
bool Qwen4::dflash_tree(DFlashTree& out, int limit, DFlashBudget& budget, const int32_t* greedy, int linear) {
    // All provisional paths stay within the open block. A regular window
    // handles sealing. Sparse selection remains active at every depth.
    if (!opt_.qwen4_tree || !basin_decode_ || !all_cached() || !pass_replay_ ||
        pos_ < 2052 || sparse_batch_ < limit || split_ || tree_shape_) return false;
    const int rows = df_->last_count;
    if (!tree_.build(df_->last_anchor, rows, limit, df_->host + 2 * rows, df_->host + 34 * rows)) return false;
    // A linear row can seal the block. Speculative siblings cannot.
    for (int i = 1; i < tree_.n; ++i)
        if (tree_.depth[i] + 1 >= 16 - pos_ % 16) { tree_.n = i; break; }
    if (tree_.n < 3) return false;
    const int chosen = budget.tree_width(tree_, df_->confidence, greedy, rows, linear);
    const char* check = std::getenv("STRATA_DF2_TREE_CHECK");
    // A real candidate may lose to the linear plan on cost alone. In the
    // diagnostic, compare its leaves too, without committing any of them
    // or changing the window selected by the controller.
    if (!chosen) {
        if (check && !std::strcmp(check, "all") && tree_.n < 16 - pos_ % 16) {
            tree_shape_ = tree_.shape();
            check_tree_paths();
            tree_shape_ = 0;
        }
        return false;
    }
    tree_.n = chosen;
    out = tree_;
    tree_shape_ = tree_.shape();
    // Padding keeps the linear launch width identical. Never let a padding
    // row seal the current KV block.
    if (check && tree_.n < 16 - pos_ % 16) check_tree_paths();
    return true;
}

void Qwen4::check_tree_paths() {
    const int n = tree_.n;
    auto read = [&](const float* src, size_t count) {
        std::vector<float> result(count);
        ck(cudaMemcpyAsync(result.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "tree check");
        sync_st("tree check");
        return result;
    };
    const auto initial = read(state_, rec_n_);
    std::vector<std::vector<float>> raw(index_.size());
    for (size_t i = 0; i < index_.size(); ++i)
        if (index_[i].branches) raw[i] = read(index_[i].rows, 512);
    auto reset = [&] {
        auto write = [&](float* dst, const std::vector<float>& src) {
            ck(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "tree reset");
        };
        write(state_, initial);
        for (size_t i = 0; i < raw.size(); ++i)
            if (!raw[i].empty()) write(index_[i].rows, raw[i]);
        sync_st("tree reset");
        win_ = 0;
    };
    eval_picks();
    window(tree_.token, n);
    bool inner[8]{};
    int ids[8]{};
    for (int i = 0; i < n; ++i) {
        ids[i] = picked(i);
        if (i) inner[tree_.parent[i]] = true;
    }
    const auto taps = read(df_->pending, n * 5 * E);
    std::vector<float> states[8];
    for (int i = 1; i < n; ++i)
        if (!inner[i]) states[i] = read(i == n - 1 ? state_ : snap_ + rec_n_ * i, rec_n_);
    tree_shape_ = 0;
    for (int leaf = 1; leaf < n; ++leaf) {
        if (inner[leaf]) continue;
        reset();
        int path[8];
        int32_t tokens[8]{};
        const int rows = tree_.path(leaf, path);
        for (int j = 0; j < rows; ++j) tokens[j] = tree_.token[path[j]];
        eval_picks();
        window(tokens, n);
        const auto linear = read(df_->pending, rows * 5 * E);
        for (int j = 0; j < rows; ++j) {
            if (picked(j) != ids[path[j]]) throw std::runtime_error("tree check: target pick differs");
            if (std::memcmp(linear.data() + j * 5 * E, taps.data() + path[j] * 5 * E, 5 * E * sizeof(float)))
                throw std::runtime_error("tree check: target taps differ");
        }
        // A block boundary can trim the tree to one chain. The last
        // linear row lives in state_, only earlier rows have snapshots.
        const auto state = read(rows == n ? state_ : snap_ + rec_n_ * (rows - 1), rec_n_);
        if (std::memcmp(state.data(), states[leaf].data(), rec_n_ * sizeof(float)))
            throw std::runtime_error("tree check: recurrent state differs");
        std::fprintf(stderr, "DF2_TREE_CHECK pos=%lld leaf=%d rows=%d picks+taps+state match\n",
                     (long long) pos_, leaf, rows);
    }
    reset();
    tree_shape_ = tree_.shape();
}

void Qwen4::tree_attention(int il, int n) {
    auto& idx = index_[il];
    auto& b = blocks_[il];
    const int width = n_kv_ * head_dim_, pools = (room(n) + 3) / 4;
    lin(idx.k, xn_, low_, n, xq_);
    lin(idx.q, xn_, norm_, n, xq_);
    lin(b.wq, xn_, qg_, n, xq_);
    lin_pair(b.wk, b.wv, xn_, kraw_, v_, n, xq_);
    head_norm_rope_rows(norm_, 128, fp(idx.qn), gate_, 128, 4, 64, theta_scale_, n, rms_eps_, st_, 1, at_);
    head_norm_rope_rows(qg_, 512, fp(b.q_norm), q_, 256, 16, 64, theta_scale_, n, rms_eps_, st_, 1, at_);
    head_norm_rope_rows(kraw_, head_dim_, fp(b.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, n,
                        rms_eps_, st_, sections_, at_);
    q4_tree_select(st_, at_, idx.rows, fp(idx.kn), low_, gate_, k_, v_, width, theta_scale_, rms_eps_,
                   idx.branches, basin_stage_k_, basin_stage_v_, selection_, pools, cells_, steps_, tree_owner_, n);
    basin_->qsa_tree(basin_layers_[il], at_, cells_, steps_, tree_owner_, n, basin_stage_k_, basin_stage_v_, st_, k_, v_);
    auto shape = core::qsa_shapes(core::kQwen4Geometry);
    shape.page_size = 1;
    kernels::QsaAttnPools kv{};
    kv.k_pool = basin_stage_k_;
    kv.v_pool = basin_stage_v_;
    kv.page_table = pages_;
    q4_cuda::qsa_decode_attn_batch(q_, kv, cells_, steps_, 2052, shape, score_, att_, n, st_);
    if (fuse_quant_ && b.wo.type == q8) {
        qwen4_gate_q8(att_, qg_ + 256, q8_, n * 4096, st_);
        lin(b.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + 256, 256, n * 16, 512, false, st_);
        lin(b.wo, att_, ao_, n);
    }
    ++basin_calls_;
}

void Qwen4::keep_tree(int leaf) {
    if (!tree_shape_ || win_ != tree_.n || leaf < 0 || leaf >= win_)
        throw std::logic_error("invalid DFlash2 tree commit");
    int path[8];
    const int keep = tree_.path(leaf, path);
    const int width = n_kv_ * head_dim_, stride = 128 + 2 * width;
    auto copy = [&](float* dst, const float* src, size_t count) {
        ck(cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "commit tree path");
    };
    if (leaf != win_ - 1) copy(state_, snap_ + rec_n_ * leaf, rec_n_);
    for (int il = 0; il < n_layer_; ++il) {
        auto& idx = index_[il];
        if (!idx.branches) continue;
        for (int j = 0; j < keep; ++j) {
            const float* row = idx.branches + path[j] * stride;
            q4_index_append(st_, row, fp(idx.kn), idx.rows, int(pos_) + j, 1, theta_scale_, rms_eps_);
            basin_->qsa_open_row(basin_layers_[il], row + 128, row + 128 + width, int(pos_) + j, st_);
        }
    }
    // Topological order makes in-place tap compaction safe.
    for (int j = 1; j < keep; ++j)
        if (path[j] != j) copy(df_->pending + j * 5 * E, df_->pending + path[j] * 5 * E, 5 * E);
    pos_ += keep;
    df_->commit(keep);
    stats_.tokens += keep;
    win_ = 0;
    tree_shape_ = 0;
}
#endif

// keep() already advanced pos_. Completed group summaries have absolute
// slots, so a rejected one stays invisible until its fourth key overwrites
// it. Only the unfinished group's raw prefix can have been clobbered.
void Qwen4::restore_dflash_index(int keep) {
    if (!df_open_groups_ || keep >= win_) return;
    const int tail = int(pos_ % 4);
    q4_restore_open(tail, win_, keep, [&](int dst, int src, int rows) {
        for (auto& idx : index_) {
            if (!idx.rollback) continue;
            ck(cudaMemcpyAsync(idx.rows + dst * 128, idx.rollback + src * 128, rows * 128 * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)), "restore open QSA group");
        }
    });
}

void Qwen4::sparse_attention(int il, int pos, int n, bool store_only) {
#ifdef STRATA_ARV_CUDA
    const bool archive = basin_ && il < n_layer_;
    const bool selective = archive && prefill_rows_ && !basin_decode_ && !recording_ &&
                           !basin_->collecting() && !basin_->deferred() && n > 1 && n <= selective_capacity_;
    // Only selective staging owns the full batch of causal lists.
    // Leave verification pairs, small tails and explicit MMA requests alone.
    const auto enabled = [](const char* name) {
        const char* value = std::getenv(name);
        return !value || !std::strcmp(value, "1");
    };
    static const bool reference_order = [] {
        const char* v = std::getenv("STRATA_QSA_G8_ORDER");
        return v && !std::strcmp(v, "1");
    }();
    static const bool selected_q8 = [] {
        const char* v = std::getenv("STRATA_QSA_V3_SELECTIVE_Q8");
        return v && !std::strcmp(v, "1");
    }();
    bool direct_q8 = false;
    const bool use_g8 = selective && sparse_batch_ && n > 16 && !prompt_mma_ && enabled("STRATA_BASINKV_PREFILL_G8");
    const char* tile = selective && n > 16 ? std::getenv("STRATA_QSA_TILED") : nullptr;
    const bool tiled = tile && !std::strcmp(tile, "1");
    const bool grouped_scores = !tiled && selective && n > 16 && enabled("STRATA_BASINKV_GROUPED_SCORES");
    if (archive) {
        if ((recording_ && !basin_decode_) || store_only) throw std::logic_error("BasinKV host attention cannot be captured or used as a draft layer");
        if (opt_.basin_index != "qsa") return basin_attention(il, pos, n);
    }
#endif
    auto& idx = index_[il];
    auto& b = blocks_[il];
    lin(idx.k, xn_, low_, n, xq_);
    const long long* position = recording_ && cuda_attention_ ? at_ : nullptr;
#ifdef STRATA_ARV_CUDA
    if (archive) {
        // The raw-key ring wraps every four rows. Save both the old partial
        // group and the new raw keys before any speculative writes. The
        // offsets stay fixed on graph replay even as the live position moves.
        if (idx.rollback && windowed_) {
            ck(cudaMemcpyAsync(idx.rollback, idx.rows, 4 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "save QSA prefix");
            ck(cudaMemcpyAsync(idx.rollback + 4 * 128, low_, n * 128 * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "save QSA proposals");
        }
        if (position) q4_live_index(st_, low_, fp(idx.kn), idx.rows, position, n, theta_scale_, rms_eps_);
        else if (basin_decode_) {
            // Save row zero even when the speculative row completes a group.
            for (int i = 0; i < n; ++i)
                q4_index_append(st_, low_ + i * 128, fp(idx.kn), idx.rows, pos + i, 1, theta_scale_, rms_eps_);
        } else {
            auto append = basin_->deferred() ? deferred_q4_index_append : q4_index_append;
            append(st_, low_, fp(idx.kn), idx.rows, pos, n, theta_scale_, rms_eps_);
        }
        if (pos + n <= 2051) return basin_attention(il, pos, n);
    } else
#endif
    {
        q4_run(st_, n, {{low_, idx.rows, nullptr, nullptr, nullptr, position}, Q4Op::StoreIndex, n, pos});
        // Only a fourth key completes a pool. Keep storing every raw key for rollback.
        // A recorded window can complete a pool on a later replay.
        if (position || (pos + n) / 4 != pos / 4)
            q4_run(st_, n,
                   {{idx.rows, fp(idx.kn), nullptr, nullptr, nullptr, position}, Q4Op::PoolIndex, n, pos, 0, theta_scale_});
    }
    if (store_only) return attn_store(b, pos, n);
    const int stride = pos + n, pools = ((position && sparse_batch_ ? room(n) : stride) + 3) / 4;
    // PolyStrata scores a group as soon as its fourth key is visible.
    // ScorePools normally excludes the group containing the current row.
    const bool complete = il < n_layer_ && opt_.basinkv && opt_.basin_index == "qsa";
    const bool sparse = stride > (complete ? 2051 : 2052);
#if defined(STRATA_GPU_METAL)
    // Reuse the score matrix for partial softmax rows. Short contexts use
    // contiguous ranges. Long contexts also need the 512 selected pool IDs.
    const auto tiles_at = [](int position) { return std::min(64, position / 32 + 1); };
    const int tiles = tiles_at(stride - 1);
    const size_t parts = size_t(16) * tiles * 258;
    const size_t capacity = size_t(chunk_) * 16 * opt_.max_context;
    // Tile sparse prefill into the existing scratch space. A large batch
    // spanning the cutoff still uses the general causal mask.
    const int fit = int(std::min<size_t>(n, capacity / (parts + (sparse ? 512 : 0))));
    const bool split = opt_.metal_optimize && fit > 0 && (n <= 2 || (sparse && pos >= 2052));
    if (!sparse && !split)
#else
    if (!sparse)
#endif
        return attn(b, il, pos, n);
    if (sparse) {
        lin(idx.q, xn_, norm_, n, xq_);
        head_norm_rope(norm_, 128, fp(idx.qn), gate_, 128, 4, 64, theta_scale_, pos, n, rms_eps_, st_,
                       nullptr, nullptr, 1, position ? at_ + 1 : nullptr);
#ifdef STRATA_ARV_CUDA
        if (archive && position) q4_live_score(st_, gate_, idx.rows, selection_, position, n, pools);
        else if (tiled) {
            q4_index_score_tiled(st_, gate_, idx.rows, selection_, pos, n, pools);
            ck(cudaGetLastError(), "QSA tiled scores");
            if (!selective_logged_)
                std::fprintf(stderr, "BasinKV tiled scores and selection active at pos=%d n=%d\n", pos, n);
        } else if (grouped_scores) {
            if (!q4_qsa_prompt_score(gate_, idx.rows, selection_, pools, pos, n, st_)) {
                q4_index_score_grouped(st_, gate_, idx.rows, selection_, pos, n, pools);
                ck(cudaGetLastError(), "QSA grouped scores");
                if (!selective_logged_)
                    std::fprintf(stderr, "BasinKV grouped scores active at pos=%d n=%d\n", pos, n);
            }
        } else if (archive) (basin_->deferred() ? deferred_q4_index_score : q4_index_score)(st_, gate_, idx.rows, selection_, pos, n, pools);
        else
#endif
            q4_run(st_, n * pools, {{gate_, idx.rows, selection_, nullptr, nullptr, position}, Q4Op::ScorePools, n, pos, pools});
#if defined(STRATA_GPU_METAL)
        if (!split)
#else
        if (!sparse_batch_)
#endif
            q4_run(st_, n, {{selection_}, Q4Op::SelectPools, n, pos, pools});
    }
    lin(b.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 512, fp(b.q_norm), q_, 256, 16, 64, theta_scale_, pos, n, rms_eps_, st_,
                   nullptr, nullptr, 1, position ? at_ + 1 : nullptr);
#ifdef STRATA_ARV_CUDA
    if (archive) {
        // Keep the learned causal pool selection. Only this layer needs a
        // contiguous view of the compressed history for the native QSA kernels.
        const int layer = basin_layers_.at(il);
        lin_pair(b.wk, b.wv, xn_, kraw_, v_, n, xq_);
        head_norm_rope(kraw_, head_dim_, fp(b.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, pos, n,
                       rms_eps_, st_, nullptr, nullptr, sections_, position ? at_ + 1 : nullptr);
        if (!basin_decode_) {
            if (basin_->collecting()) {
                stage_exact_prompt(layer, pos, n);
            } else if (n == 1) {
                basin_->append_qsa_token(layer, k_, v_, pos, st_);
            } else {
                basin_->append_prefill_chunk_f32(layer, k_, v_, pos, n, st_);
                if (selective) {
                    // Append first: a newly sealed block must use the same INT8 snapshot as full staging.
                    // Each query keeps its own causal list. Only the set of rows to restore is shared.
                    if (tiled) q4_cells_tiled(st_, selection_, pools, pos, n, prefill_ids_, prefill_steps_);
                    else if (!q4_qsa_prompt_topk(selection_, pools, pos, n, prefill_ids_, prefill_steps_,
                                                score_, size_t(chunk_) * n_head_ * opt_.max_context * sizeof(float), st_))
                        q4_cells(st_, selection_, pools, nullptr, pos, n, prefill_ids_, prefill_steps_, complete);
                    // Absolute IDs are physical Q8 rows only until the first eviction.
                    // Keep the archive update above, including the last partial block.
                    if (use_g8 && selected_q8 && !reference_order && basin_->config().hot_is_q8() &&
                        stride <= basin_->resident_tokens()) {
                        direct_q8 = q4_qsa_selected_q8_tc(q_, basin_->hot_k_q8(layer), basin_->hot_k_scale(layer),
                            basin_->hot_v_q8(layer), basin_->hot_v_scale(layer), prefill_ids_, prefill_steps_,
                            n, att_, st_);
                        if (direct_q8 && layer == 0 && opt_.trace_events)
                            std::fprintf(stderr, "QSA v3 selective Q8 active pos=%d rows=%d\n", pos, n);
                    }
                    if (!direct_q8) {
                        ck(cudaMemsetAsync(prefill_rows_, 0xff, size_t(stride) * sizeof(int), cs(st_)), "clear QSA row map");
                        q4_mark_selected(st_, prefill_ids_, prefill_steps_, n, prefill_rows_);
                        ck(cudaGetLastError(), "mark QSA rows");
                        basin_->stage_prefill_map_f16(layer, prefill_rows_, stride, basin_stage_k_, basin_stage_v_, st_);
                    }
                    if (!selective_logged_) {
                        std::fprintf(stderr, "BasinKV selective prefill active at pos=%d n=%d\n", pos, n);
                        if (use_g8) std::fprintf(stderr, "BasinKV G8 prefill active at pos=%d n=%d\n", pos, n);
                        selective_logged_ = true;
                    }
                } else {
                    basin_->materialize_range_f16(layer, 0, stride, basin_stage_k_, basin_stage_v_, st_);
                }
            }
        }
        ++basin_calls_;
    } else
#endif
        attn_store(b, pos, n);
    int first_tile = 0;
    int batch = sparse_batch_ ? sparse_batch_ : chunk_;
#if defined(STRATA_GPU_METAL)
    // At a tile or sparsity boundary, each verification row must use the
    // same reduction order it would have used as a single accepted token.
    if (split) batch = fit;
    if (split && (tiles_at(pos) != tiles || (pos < 2052 && sparse)))
        batch = 1;
#endif
    const bool quantized = opt_.kv_format == KvFmt::kQ8_0;
    const void* keys = quantized ? static_cast<const void*>(b.k_codes) : b.keys;
    const void* vals = quantized ? static_cast<const void*>(b.v_codes) : b.vals;
#ifdef STRATA_ARV_CUDA
    if (archive) {
        keys = basin_stage_k_;
        vals = basin_stage_v_;
    }
#endif
    const auto* ks = quantized ? b.k_scales : nullptr;
    const auto* vs = quantized ? b.v_scales : nullptr;
#ifdef STRATA_ARV_CUDA
    if (direct_q8) {
        first_tile = n;
    } else if (use_g8) {
        static const bool selected_tc = [] {
            const char* v = std::getenv("STRATA_QSA_V3_SELECTIVE");
            return v && !std::strcmp(v, "1");
        }();
        if (!reference_order && selected_tc &&
            q4_qsa_selected_tc(q_, basin_stage_k_, basin_stage_v_, prefill_ids_, prefill_steps_, n, att_, st_)) {
            if (opt_.trace_events) {
                static const int logged = std::fprintf(stderr, "QSA v3 selective FP16 active rows=%d\n", n);
                (void) logged;
            }
        } else {
            q4_prefill_g8(st_, q_, keys, vals, prefill_ids_, prefill_steps_, att_, n, reference_order);
        }
        if (reference_order && opt_.trace_events) {
            static const int logged = std::fprintf(stderr, "QSA Horizon G8 reference order active rows=%d\n", n);
            (void) logged;
        }
        ck(cudaGetLastError(), "QSA G8 prefill");
        first_tile = n;
    }
#endif
    for (int at = first_tile; at < n; at += batch) {
        int m = std::min(n - at, batch);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (sparse_batch_) {
            auto shape = core::qsa_shapes(core::kQwen4Geometry);
            shape.page_size = 1;
            kernels::QsaAttnPools kv{};
            kv.k_pool = static_cast<const uint16_t*>(keys);
            kv.v_pool = static_cast<const uint16_t*>(vals);
            kv.page_table = pages_;
            // Replay requires the complete window to fit one tile, so the live base needs no offset.
#ifdef STRATA_ARV_CUDA
            const bool aligned = archive && basin_->deferred();
            auto select_cells = aligned ? deferred_q4_cells : q4_cells;
#else
            auto select_cells = q4_cells;
#endif
            int* ids = cells_;
            int* steps = steps_;
#ifdef STRATA_ARV_CUDA
            if (selective) {
                ids = prefill_ids_ + at * 2052;
                steps = prefill_steps_ + at * 4;
            } else
#endif
            {
                select_cells(st_, selection_ + size_t(at) * pools, pools, position ? at_ : nullptr,
                             pos + at, m, ids, steps, complete);
            }
#ifdef STRATA_ARV_CUDA
            if (opt_.kv_format == KvFmt::kNvfp4) {
                const auto* q = q_ + size_t(at) * 4096;
                auto* out = att_ + size_t(at) * 4096;
                const bool ok = m == 1
                    ? q4_qsa_verify_nvfp4_tc(q, b.k_nvfp4, b.v_nvfp4, ids, steps, out, score_,
                                             size_t(chunk_) * n_head_ * opt_.max_context, st_)
                    : q4_qsa_selected_nvfp4_tc(q, b.k_nvfp4, b.v_nvfp4, ids, steps, m, out, st_);
                if (!ok) throw std::runtime_error("Qwen4 NVFP4 sparse attention unavailable");
                continue;
            }
            if (archive && basin_decode_) {
                if (tree_owner_ && position && windowed_ && m == n && n >= 3 && head_dim_ == 256 &&
                    !basin_->config().hot_is_q8()) {
                    const int layer = basin_layers_[il], last = n - 1;
                    basin_->qsa_window(layer, position, cells_, steps_, tree_owner_, pools, n, k_, v_,
                                       basin_stage_k_, basin_stage_v_, st_);
                    q4_cuda::qsa_decode_attn_batch(q_, kv, cells_, steps_, 2052, shape, score_, att_, last, st_);
                    basin_->qsa_finish_window(layer, position, n, cells_ + last * 2052,
                                              basin_stage_k_, basin_stage_v_, st_);
                    q4_cuda::qsa_decode_attn_batch(q_ + last * 4096, kv, cells_ + last * 2052, steps_ + last * 4,
                                                  2052, shape, score_, att_ + last * 4096, 1, st_);
                    continue;
                }
                // A verification pair may complete a block. Finish attention for
                // row zero before row one can seal or replace its FP16 tail.
                const bool direct = position && basin_->config().hot_is_q8() && head_dim_ == 256 &&
                    n_head_ == 16 && n_kv_ == 2 && basin_->config().block_size == 16 &&
                    q4_qsa_verify_q8_ready(q_, score_, size_t(chunk_) * n_head_ * opt_.max_context);
                for (int i = 0; i < m; ++i) {
                    const int r = at + i, width = n_kv_ * head_dim_;
                    QsaQ8View view;
                    basin_->qsa_row(basin_layers_[il], k_ + r * width, v_ + r * width,
                                    (position ? 0 : pos) + r, position, cells_ + i * 2052,
                                    basin_stage_k_, basin_stage_v_, st_, direct ? &view : nullptr);
                    if (direct) {
                        q4_qsa_verify_q8_tc(q_ + r * 4096, view, cells_ + i * 2052, steps_ + i * 4,
                                           att_ + r * 4096, score_, st_);
                        continue;
                    }
                    // A DFlash verification of three or more rows stays in one KV block.
                    // Only its last row can seal a 16-row block and change the
                    // earlier keys from FP16 to INT8. Finish the prefix first.
                    const bool batch_prefix = df_ && windowed_ && m == n && n >= 3 && !basin_->config().hot_is_q8();
                    if (batch_prefix && i < m - 2) continue;
                    const int count = batch_prefix && i == m - 2 ? m - 1 : 1;
                    const int first = i + 1 - count, row = at + first;
                    // BasinKV has already converted the selected rows to FP16.
                    // Keep the per-proposal ordering across INT8 block seals.
                    if (count == 1 && head_dim_ == 256 && n_head_ == 16 && n_kv_ == 2 &&
                        q4_qsa_verify_tc(q_ + row * 4096, basin_stage_k_, basin_stage_v_,
                                         cells_ + first * 2052, steps_ + first * 4, att_ + row * 4096,
                                         score_, size_t(chunk_) * n_head_ * opt_.max_context, st_))
                        continue;
                    q4_cuda::qsa_decode_attn_batch(q_ + row * 4096, kv, cells_ + first * 2052, steps_ + first * 4,
                                                  2052, shape, score_, att_ + row * 4096, count, st_);
                }
                continue;
            }
            if (archive && !basin_->collecting() && n == 1) {
                const int count = 2048 + stride % 4;
                basin_->stage_selected_f16(basin_layers_[il], cells_, count, basin_stage_k_, basin_stage_v_, st_);
            }
            if (aligned) {
                deferred_attention(st_, q_ + at * 4096, keys, vals, cells_, steps_, att_ + at * 4096,
                                   score_, m, size_t(chunk_) * n_head_ * opt_.max_context);
                continue;
            }
#endif
            // The tensor-core reduction can round differently. Keep single-token
            // decode and draft verification on the original kernel.
            if (prompt_mma_ && n > 2 &&
                q4_cuda::qsa_prompt_attn_batch(q_ + at * 4096, kv, ids, steps, 2052, shape,
                                              att_ + at * 4096, m, st_)) {
                if (!prompt_mma_logged_) {
                    std::fprintf(stderr, "Qwen4 CUDA: prompt MMA active\n");
                    prompt_mma_logged_ = true;
                }
                continue;
            }
            q4_cuda::qsa_decode_attn_batch(q_ + at * 4096, kv, ids, steps, 2052, shape,
                                          score_, att_ + at * 4096, m, st_);
            continue;
        }
#endif
#if defined(STRATA_GPU_METAL)
        if (split) {
            const int count = tiles_at(pos + at);
            float* selected = pos + at >= 2052 ? score_ + parts * m : nullptr;
            if (selected)
                q4_run(st_, m, {{selection_ + size_t(at) * pools, selected}, Q4Op::CompactPools, m, pos + at, pools});
            q4_run(st_, m * 16 * count,
                   {{q_ + at * 4096, keys, vals, selected, score_, ks, vs}, Q4Op::PartialValues, m, pos + at, count});
            q4_run(st_, m * 16, {{score_, att_ + at * 4096, qg_ + at * 8192 + 256}, Q4Op::MergeValues, m, 0, count});
            continue;
        }
#endif
        q4_run(st_, m * 16 * ((stride + 7) / 8),
               {{q_ + at * 4096, keys, selection_ + at * pools, score_, nullptr, ks}, Q4Op::ScoreKeys, m, pos + at, stride});
        q4_run(st_, m * 16, {{score_, vals, att_ + at * 4096, nullptr, nullptr, vs}, Q4Op::SumValues, m, pos + at, stride});
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (fuse_quant_ && verify_rows(n) && b.wo.type == q8) {
        qwen4_gate_q8(att_, qg_ + 256, q8_, n * 4096, st_);
        return lin(b.wo, att_, ao_, n, q8_);
    }
#elif defined(STRATA_GPU_METAL)
    if (!split)
#endif
        mul_sigmoid(att_, qg_ + 256, 256, n * 16, 512, false, st_);
    lin(b.wo, att_, ao_, n);
}
} // namespace strata::poly

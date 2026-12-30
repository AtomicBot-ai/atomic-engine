// Muse Glimmer text GGUF. Tensor names and operator order follow the pinned
// graph in third_party/strata-llama/src/models/muse-glimmer.cpp.
#include "muse_cuda.hpp"
#include "memory_snapshot.hpp"
#include "runtime.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/quantized.hpp"
#endif
#include "gguf_types.hpp"
#include "inkling2_kernels.hpp"
#include "dflash2_poly.hpp"
#include "strata/kernels/native_mmvq.hpp"

#if defined(STRATA_MUSE_CUDA)
#include "strata/quant/isa.hpp"
#include "muse_auto.hpp"
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "muse_prefill.hpp"
#include "muse_cpu.hpp"
#include "muse_mmvq.hpp"
#include <chrono>
#include "muse_pi_fixed.hpp"
#include <fstream>
#include <new>
#include <numeric>
#include <algorithm>
#include <type_traits>
#include <utility>
namespace strata::kernels {
void muse_pi_pair(const void*, const void*, const void*, const uint32_t*, float*, float*, void*);
}
#endif
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {

#if defined(STRATA_MUSE_CUDA)
void MuseGlimmer::muse_memory_snapshot(MemorySnapshot& s) const {
    s.cpu_tiles = cpu_tile_bytes_;
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    s.cpu_tiles_reclaimable = can_trim_tiles() ? cpu_tile_bytes_ : 0;
#endif
    s.host_ffn = host_ffn_bytes_;  // pinned weights already included in the engine's host allocations
}

#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
// One complete output row per worker, at most 18 KiB of IQ tiles.
static constexpr int kMuseRowBlocks = 128;

bool MuseGlimmer::can_trim_tiles() const {
    return cpu_ffn_ && iq_input_ && !pi_heads_ && !split_ &&
           std::max(n_embd_, n_ff_) / 256 <= kMuseRowBlocks;
}
#endif

bool MuseGlimmer::memory_balance_tiles(uint64_t target, const MemorySnapshot& s) {
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    if (!memory_auto() || !can_trim_tiles() || in_read_ || in_step_ ||
        recording_ || graph_recording_ || block_pass_ || win_ ||
        !step_seqs_.empty() || !step_batch_seqs_.empty()) return false;
    // The ordinary tile allocations are not charged to HostBudget. Dropping
    // them cannot resolve a budget-only deficit.
    if (target && s.host_limit && s.host_charged && *s.host_charged > *s.host_limit &&
        s.ram_available.value_or(0) >= s.ram_reserve.value_or(0) &&
        s.host_commit_free.value_or(0) >= s.commit_reserve.value_or(0)) return false;
    for (auto& cache : iq_cache_) {
        if (!cache.blocks) continue;
        const size_t bytes = cache.bytes();
        if (target) {
            if (!cache.full && !cache.packed) continue;
            cache.full.reset();
            cache.packed.reset();
            cpu_tile_bytes_ -= bytes;
            ++retired_matrices_;
            pending_split_ = nullptr;
            return true;
        }
        if (cache.full || cache.packed) continue;
        // Leave a second matrix's worth of headroom beyond the configured floors.
        const auto room = [bytes](uint64_t free, uint64_t floor) {
            return free >= floor && (free - floor) / 2 >= bytes;
        };
        if (s.incomplete || !s.ram_available || !s.ram_reserve || !room(*s.ram_available, *s.ram_reserve) ||
            (s.commit_reserve && !s.host_commit_free) ||
            (s.host_commit_free && !room(*s.host_commit_free, s.commit_reserve.value_or(0))) ||
            (s.host_limit && (!s.host_charged || !room(*s.host_limit, *s.host_charged)))) continue;
        try {
            fill_tiles(cache);
            --retired_matrices_;
        } catch (const std::bad_alloc&) {
            return false;  // The pinned rows remain usable without a cache.
        }
        return true;
    }
#else
    (void) target;
    (void) s;
#endif
    return false;
}

// Owner thread, between requests. Advise each whole GGUF source page at most once.
// Neither the pinned FFN weights nor the CPU decode tiles are part of these ranges.
bool MuseGlimmer::memory_balance_host(uint64_t target) {
    if (!target || ffn_sources_.empty() || in_read_ || in_step_ || recording_ || graph_recording_ ||
        block_pass_ || win_ || !step_seqs_.empty() || !step_batch_seqs_.empty()) return false;
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const long page_size = info.dwPageSize;
#else
    const long page_size = sysconf(_SC_PAGESIZE);
#endif
    if (page_size <= 0) return false;
    const size_t page = size_t(page_size);
    bool advised = false;
    while (target && !ffn_sources_.empty()) {
        FfnSource& src = ffn_sources_.back();
        const size_t skip = (page - uintptr_t(src.data) % page) % page;
        const size_t pages = src.bytes > skip ? (src.bytes - skip) / page : 0;
        if (!pages) {
            ffn_sources_.pop_back();
            continue;
        }
        const size_t bytes = size_t(std::min<uint64_t>(pages, 1 + (target - 1) / page)) * page;
        void* start = const_cast<uint8_t*>(src.data + skip);
#ifdef _WIN32
        // VirtualUnlock trims unlocked file pages and reports ERROR_NOT_LOCKED.
        const bool ok = VirtualUnlock(start, bytes) || GetLastError() == ERROR_NOT_LOCKED;
#else
        const bool ok = madvise(start, bytes, MADV_DONTNEED) == 0;
#endif
        if (!ok) {
            ffn_sources_.pop_back();  // Do not retry a rejected mapping one page at a time.
            continue;
        }
        advised = true;
        target -= std::min<uint64_t>(target, bytes);
        src.data += skip + bytes;
        src.bytes -= skip + bytes;
        if (src.bytes < page) ffn_sources_.pop_back();
    }
    return advised;
}

// RTX 4070 Laptop, Muse 30B. Use the short-window specialization only
// where native time / candidate time reached 1.04 in poly_muse_gpu_test.
// Gate and up share their activation even when the file mixes formats.
static bool muse_gpu_projection(int type, int n, bool gate_up) {
    switch (type) {
        case 10: // Q2_K
        case 16: return n >= 2; // IQ2_XXS
        case 17: // IQ2_XS
        case 22: return n >= (gate_up ? 3 : 2); // IQ2_S
        case 18: return n >= 4; // IQ3_XXS
        case 21: return n >= (gate_up ? 4 : 3); // IQ3_S
        case 23: return n >= (gate_up ? 7 : 5); // IQ4_XS
        case 12: return gate_up && n == 5; // Q4_K
        case 13: return gate_up && (n == 5 || n == 7); // Q5_K
        case 14: return gate_up && (n == 5 || n == 6); // Q6_K
        default: return false;
    }
}

void muse_unpack_mode(const void*,void*,int,int,void*,bool);
static bool split_requested() {
    const char* flag=std::getenv("STRATA_MUSE_PI_SPLIT");
    return flag && !std::strcmp(flag,"1");
}
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
#include "muse_split.inc"
#include "muse_replay.inc"
#endif

void muse_pi_select(void*, const void*, const void*, void*, uint32_t*, unsigned long long*, float, bool, void*, const uint8_t*, bool, int, int);

#include "muse_tree.inc"
bool muse_flash128(const float* q, const uint16_t* k, const uint16_t* v, float* out, int64_t pos, int rows,
                   float scale, void* stream);
void muse_unpack(const void* packed, void* dst, int in, int out, void* stream);

// Position tags identify a row within one conversation only. Target
// checkpoints contain no draft KV. Discard old tags when changing history
// and let encode() repopulate them from the next verified prefix.
void MuseGlimmer::on_reset() {
    if (graph_last_pos_ && tree_calls_) report_graph();
    for (const auto& layer : draft_layers_)
        ck(cudaMemsetAsync(layer.tags, 0xff, size_t(draft_ring_) * sizeof(long long), cs(st_)), "Muse reset draft tags");
}

void MuseGlimmer::load_extra(const uint8_t* src, int64_t pos) {
    Gemma4::load_extra(src, pos);
    on_reset();
}

MuseGlimmer::~MuseGlimmer() {
    if (graph_last_pos_) report_graph();
    if (fast_swa_ || fast_xxs_)
        std::fprintf(stderr, "Muse fast prefill used SWA=%d IQ2_XXS 128x128 gate/up=%d down=%d\n",
                     int(used_swa_), int(used_gate_up_), int(used_down_));
    if (verify_exec_) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(verify_exec_));
    if (graph_step_) cudaFree(graph_step_);
    if (fuse_tree_) std::fprintf(stderr, "Muse fused tree calls %d\n", fused_tree_calls_);
    if (tree_prompt_)
        std::fprintf(stderr,"Muse prompt matches %d extras %d selected %d\n",
                     prompt_matches_,prompt_extras_,prompt_selected_);
    if(tree_weights_) std::fprintf(stderr,"Muse tree calls %d forks %d commits %d moves %d\n",
                                   tree_calls_,tree_forks_,tree_kept_,tree_moves_);
    if (!replay_order_.empty()) for (int i=0;i<5;i++)
        std::fprintf(stderr,"Muse replay slot %d calls %llu skipped %llu total %llu instructions %zu/%zu\n",
                     i,replay_calls_[i],replay_skips_[i],replay_calls_[i]*19968,replay_step_,replay_order_.size()*replay_windows);
    if (profile_ffn_) {
        for (const auto& [key, state] : splits_) {
            const auto [n, a, b] = key;
            std::fprintf(stderr, "Muse auto n=%d type=%d second=%d initial=%d pct=%d samples=%d\n",
                         n, a, b, state.initial(), state.percent(), state.samples());
        }
        for (int type = 0; type < 24; ++type)
            if (gpu_calls_[type]) std::fprintf(stderr, "Muse CUDA FFN type=%d matrices=%d\n", type, gpu_calls_[type]);
        for (int n = 1; n <= max_block; ++n) {
            const auto& t = times_[n];
            if (t.layers)
                std::fprintf(stderr, "Muse FFN n=%d layers=%d wait=%.2f prep=%.2f gate_up=%.2f down=%.2f ms\n",
                             n, t.layers, t.wait, t.prep, t.gate_up, t.down);
        }
    }
    if (compact_iq2_)
        std::fprintf(stderr, "Muse IQ2 compact XXS=%llu XS=%llu S=%llu\n",
                     compact_matrices_[0], compact_matrices_[1], compact_matrices_[2]);
    if (balance_iq2_) std::fprintf(stderr, "Muse IQ2 balance pairs=%llu\n", balanced_pairs_);
    if (compact_) std::fprintf(stderr, "Muse XXS8 compact cache 112 bytes\n");
    if (xxs8_) std::fprintf(stderr, "Muse AVX-VNNI XXS8 matrices=%llu\n", xxs8_matrices_);
    if (tree_repeat_) std::fprintf(stderr, "Muse tree repeat boosts=%d\n", prompt_matches_);
    if (prefetch8_ || iq2_8_)
        std::fprintf(stderr, "Muse window8 prefetched_layers=%llu iq2_matrices=%llu\n",
                     prefetch_layers_, iq2_matrices_);
    if (parallel_calls_) std::fprintf(stderr,"Muse split GPU pending after CPU prep %llu/%llu\n",
                                         cpu_before_gpu_done_,parallel_calls_);
    if (pi_counts_) {
        unsigned long long v[4]{};
        if (cudaStreamSynchronize(cs(st_)) == cudaSuccess &&
            cudaMemcpy(v, pi_counts_, sizeof(v), cudaMemcpyDeviceToHost) == cudaSuccess)
            std::fprintf(stderr, "Muse PI256 skipped GPU %llu/%llu CPU %llu/%llu\n", v[0],v[1],v[2],v[3]);
    }
    if (upload_stream_) {
        cudaStreamSynchronize(cs(upload_stream_));
        for (void* event : {uploaded_[0], uploaded_[1], consumed_[0], consumed_[1], copy_start_[0], copy_start_[1], split_start_, split_end_})
            if (event) cudaEventDestroy(static_cast<cudaEvent_t>(event));
        cudaStreamDestroy(cs(upload_stream_));
    }
}

// IQ4_XS needs a layout conversion, so its packed upload can overlap
// the previous read. Native K and IQ copies must wait before writing.
static bool is_iq4(uint32_t type) { return type == uint32_t(quant::Type::IQ4_XS); }
void MuseGlimmer::load_pi(const std::string& directory) {
    if (!assistant_ || opt_.window != 8 || n_layer_ != 52 || n_embd_ != 6656 || n_ff_ != 19968 ||
        !opt_.dense_requant.empty() || opt_.dump)
        throw std::runtime_error("Muse PI256 requires Muse 1.5 IQ4_XS and DFlash2 window 8");
    for (const auto& b : blocks_) {
        if (!is_iq4(b.ffn_gate.type) || !is_iq4(b.ffn_up.type) || !is_iq4(b.ffn_down.type) ||
            b.ffn_gate.scale != 1.f || b.ffn_up.scale != 1.f)
            throw std::runtime_error("Muse PI256 requires IQ4_XS FFN weights");
    }
    auto open = [&](const char* name, const char* magic, size_t bytes) {
        std::ifstream f(directory + "/" + name, std::ios::binary | std::ios::ate);
        char header[8];
        if (!f || f.tellg() != std::streamoff(bytes + 8) ||
            !f.seekg(0).read(header,8) || std::memcmp(header,magic,8))
            throw std::runtime_error(std::string("Bad PI256 file ") + name);
        return f;
    };
    auto caps = open("caps.bin", "MUSECA01", sizeof(pi_caps_));
    if (!caps.read(reinterpret_cast<char*>(pi_caps_),sizeof(pi_caps_)))
        throw std::runtime_error("Truncated PI256 caps");
    for (const auto& mode : pi_caps_) for (float x : mode)
        if (!(x >= 0 && x <= .25f)) throw std::runtime_error("Invalid PI256 threshold");
    auto heads = open("heads.bin","MUSEPI01",n_layer_*head_bytes);
    pi_heads_ = static_cast<uint8_t*>(dmalloc(n_layer_*head_bytes,"Muse predictor"));
    if (split_requested()) {
        if (!host_ffn_ || !cpu_ffn_ || resident_) throw std::runtime_error("Muse split needs all CPU FFNs and AVX-VNNI");
        hot_.resize(n_layer_);
        hot_g_=static_cast<float*>(dmalloc(8*hot_rows*sizeof(float),"Muse hot gate"));
        hot_u_=static_cast<float*>(dmalloc(8*hot_rows*sizeof(float),"Muse hot up"));
        hot_y_=static_cast<float*>(dmalloc(8*n_embd_*sizeof(float),"Muse hot down"));
        const char* flag=std::getenv("STRATA_MUSE_SPLIT_CHECK");
        check_split_=flag && !std::strcmp(flag,"1");
    }
    std::vector<char> block(head_bytes);
    for (int i = 0; i < n_layer_; ++i) {
        if (!heads.read(block.data(),head_bytes)) throw std::runtime_error("Truncated PI256 weights");
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
        if (!hot_.empty()) load_hot(i,reinterpret_cast<uint8_t*>(block.data()));
#endif
        ck(cudaMemcpy(pi_heads_ + i*head_bytes,block.data(),head_bytes,cudaMemcpyHostToDevice),"Muse PI256 upload");
    }
    if (!hot_.empty()) std::fprintf(stderr,"Muse split %d layers %d GPU rows each\n",n_layer_,hot_rows);
    pi_work_ = dmalloc(1 << 20, "Muse predictor scratch");
    pi_mask_ = static_cast<uint32_t*>(dmalloc(n_ff_/8,"Muse mask"));
    if (cpu_ffn_) pi_host_ = static_cast<uint32_t*>(hmalloc(n_ff_/8,"Muse CPU mask"));
    pi_counts_ = static_cast<unsigned long long*>(dmalloc(4*sizeof(unsigned long long),"Muse counts"));
    ck(cudaMemsetAsync(pi_counts_,0,4*sizeof(unsigned long long),cs(st_)),"Muse counters");
    std::fprintf(stderr,"Muse PI256 approximate DFlash2 verification, 52 predictors loaded\n");
}

static bool muse_host_type(uint32_t type) {
    using T = quant::Type;
    switch (T(type)) {
        case T::Q2_K: case T::Q4_K: case T::Q5_K: case T::Q6_K:
        case T::IQ2_XXS: case T::IQ2_XS: case T::IQ2_S:
        case T::IQ3_XXS: case T::IQ3_S: case T::IQ4_XS: return true;
        default: return false;
    }
}
static size_t matrix_size(const Dev& w) {
    return quant::row_bytes(w.type, w.n_in) * size_t(w.n_out);
}

// Settle the optional stream and the three-slot budget before changing
// residency. The two-slot path needs neither the stream nor these events.
bool MuseGlimmer::prepare_spread(uint64_t bytes) {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, available = nullptr;
    auto status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&available, cudaEventDisableTiming);
    size_t free = 0, total = 0;
    if (status == cudaSuccess) status = cudaMemGetInfo(&free, &total);
    const auto budget = muse::resident_target(free, 0, opt_.vram_reserve_mib, 32).budget;
    if (status != cudaSuccess || bytes > budget) {
        if (available) cudaEventDestroy(available);
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
        if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported) cudaGetLastError();
        else if (status != cudaSuccess) ck(status, "Muse FFN upload setup");
        return false;
    }
    upload_stream_ = stream;
    uploaded_[0] = ready;
    consumed_[0] = available;
    std::fprintf(stderr, "Muse FFN prefetch layers 25,51, three slots, %zu/%zu MiB budget\n",
                 size_t(bytes >> 20), size_t(budget >> 20));
    return true;
}

void MuseGlimmer::queue_spread(int il) {
    if (pending_layer_ != -1) throw std::runtime_error("Muse FFN upload still pending");
    // The previous down projection and all earlier scratch users precede
    // this event. Do not reuse any of the three slots until they finish.
    const auto stream = cs(upload_stream_);
    const auto available = static_cast<cudaEvent_t>(consumed_[0]);
    ck(cudaEventRecord(available, cs(st_)), "Muse FFN release");
    ck(cudaStreamWaitEvent(stream, available, 0), "Muse FFN acquire");
    const auto& b = blocks_[il];
    int slot = 0;
    for (const auto* w : {&b.ffn_up, &b.ffn_gate, &b.ffn_down}) {
        ck(cudaMemcpyAsync(ffn_stage_ + slot * matrix_bytes_, w->p, matrix_size(*w),
                           cudaMemcpyHostToDevice, stream), "Muse FFN upload");
        ++slot;
    }
    ck(cudaEventRecord(static_cast<cudaEvent_t>(uploaded_[0]), stream), "Muse FFN ready");
    pending_layer_ = il;
}

void MuseGlimmer::queue_matrix(Dev w, int slot) {
    const auto stream = cs(upload_stream_);
    if (is_iq4(w.type))
        ck(cudaMemcpyAsync(packed_stage_, w.p, packed_bytes_, cudaMemcpyHostToDevice, stream), "Muse FFN copy");
    ck(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(consumed_[slot]), 0), "Muse slot available");
    auto* dst = ffn_stage_ + slot * matrix_bytes_;
    if (is_iq4(w.type)) muse_unpack_mode(packed_stage_, dst, w.n_in, w.n_out, upload_stream_, !hot_.empty() && w.n_in==n_ff_);
    else ck(cudaMemcpyAsync(dst, w.p, matrix_size(w), cudaMemcpyHostToDevice, stream), "Muse GGUF copy");
    ck(cudaEventRecord(static_cast<cudaEvent_t>(uploaded_[slot]), stream), "Muse ready");
}

Dev MuseGlimmer::await_matrix(Dev w, int slot) {
    ck(cudaStreamWaitEvent(cs(st_), static_cast<cudaEvent_t>(uploaded_[slot]), 0), "Muse FFN ready");
    w.p = ffn_stage_ + slot * matrix_bytes_;
    return w;
}

// Reuse prompt staging only on dense IQ2 host layers. The pair fits in
// one slot because each matrix sends at most 50% of its rows. The second
// slot can receive down while the pair is still being evaluated.
bool MuseGlimmer::prefetch_layer(int il) const {
    if (!prefetch8_ || il < resident_ || il >= n_layer_ || !runs(il)) return false;
    const auto& b = blocks_[il];
    return muse::iq2(b.ffn_gate.type) && muse::iq2(b.ffn_up.type) && muse::iq2(b.ffn_down.type);
}

void MuseGlimmer::queue_prefix(const Dev& a, const Dev* b) {
    const int slot = b ? 0 : 1;
    int split = device_rows(a.n_out);
    if (auto_overlap_) {
        const auto key = std::make_tuple(max_block, int(a.type), b ? int(b->type) : 0);
        auto& state = splits_.try_emplace(key, int(a.type)).first->second;
        split = muse::Overlap::rows(a.n_out, n_ff_, state.percent());
    }
    const auto stream = cs(upload_stream_);
    ck(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(consumed_[slot]), 0), "Muse prefix slot");
    if (auto_overlap_)
        ck(cudaEventRecord(static_cast<cudaEvent_t>(copy_start_[slot]), stream), "Muse prefix copy start");
    size_t offset = 0;
    auto copy = [&](const Dev& mat) {
        const size_t bytes = size_t(split) * quant::row_bytes(mat.type, mat.n_in);
        if (!bytes || bytes > matrix_bytes_ - offset) throw std::runtime_error("Muse prefix size");
        ck(cudaMemcpyAsync(ffn_stage_ + slot*matrix_bytes_ + offset, mat.p, bytes,
                           cudaMemcpyHostToDevice, stream), "Muse prefix upload");
        offset += bytes;
    };
    copy(a);
    if (b) copy(*b);
    ck(cudaEventRecord(static_cast<cudaEvent_t>(uploaded_[slot]), stream), "Muse prefix ready");
}

void MuseGlimmer::release_matrix(int slot) {
    ck(cudaEventRecord(static_cast<cudaEvent_t>(consumed_[slot]), cs(st_)), "Muse FFN consumed");
}
#endif

void MuseGlimmer::load_geometry() {
    check_tu_abi("muse-glimmer");
    auto need = [](bool ok, const char* why) {
        if (!ok) throw std::runtime_error(std::string("Muse Glimmer: ") + why);
    };
    need(!opt_.batch && !split_, "only a single sequence is supported");
    // Position is passed by value to the Muse rotary and attention kernels.
    opt_.graphs = false;
    if (!opt_.draft_model.empty()) {
        need(opt_.draft && dg_ && opt_.window != 1 && !opt_.dump && opt_.prompt_batch >= 2 &&
             opt_.max_context >= 2 && !opt_.tree_window, "DFlash2 needs a GGUF and a linear window of 2 to 8 rows");
        need(opt_.window <= max_block, "maximum DFlash2 window is 8");
        assistant_ = std::move(dg_);
    }
    need(opt_.kv_format == KvFmt::kFp16, "use fp16 KV");
    n_layer_ = shape_i("block_count");
    n_embd_ = shape_i("embedding_length");
    n_ff_ = shape_i("feed_forward_length");
    n_head_ = shape_i("attention.head_count");
    const int kv = shape_i("attention.head_count_kv");
    const TensorInfo* emb = gg_->find("token_embd.weight");
    need(emb && emb->shape.size() >= 2 && emb->shape[1] > 0 && emb->shape[1] <= INT32_MAX, "bad token table");
    n_vocab_ = (int) emb->shape[1];
    need(n_layer_ > 0 && n_layer_ <= 256 && n_embd_ > 0 && n_embd_ % 32 == 0 &&
         n_ff_ > 0 && n_ff_ % 32 == 0 && n_head_ > 0 && n_head_ <= 256 &&
         kv > 0 && n_head_ % kv == 0, "invalid dimensions");
    const auto* key = meta_in(*gg_, "attention.key_length");
    dim_full_ = dim_swa_ = key ? (int) key->u : n_embd_ / n_head_;
    const auto* value = meta_in(*gg_, "attention.value_length");
    need(!value || value->u == uint64_t(dim_swa_), "different key and value widths");
    const auto* rot = meta_in(*gg_, "rope.dimension_count");
    rot_swa_ = rot ? (int) rot->u : dim_swa_;
    need(dim_swa_ > 0 && dim_swa_ <= 1024 && dim_swa_ % 32 == 0 &&
         rot_swa_ > 0 && rot_swa_ <= dim_swa_ && rot_swa_ % 2 == 0, "bad head or rotary width");
    window_ = shape_i("attention.sliding_window");
    const auto* pattern = meta_in(*gg_, "attention.sliding_window_pattern");
    need(window_ > 0 && window_ <= INT32_MAX - opt_.max_context &&
         pattern && pattern->items.size() == (size_t) n_layer_, "invalid sliding window pattern");
    kv_.assign(n_layer_, kv);
    swa_.resize(n_layer_);
    for (int il = 0; il < n_layer_; ++il) swa_[il] = pattern->items[il].u != 0;
    const auto* base = meta_in(*gg_, "rope.freq_base_swa");
    base_swa_ = base ? (float) base->f : shape_f("rope.freq_base");
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    logit_scale_ = shape_f("logit_scale");
    const auto* cap = meta_in(*gg_, "final_logit_softcapping");
    softcap_ = cap ? (float) cap->f : 0.f;
    need(base_swa_ > 0 && rms_eps_ > 0 && logit_scale_ > 0 && softcap_ >= 0, "invalid normalization or logit scale");
    gates_.resize(n_layer_);
#if defined(STRATA_MUSE_CUDA)
    const uint64_t spread_bytes = muse::next_spread_bytes;
    muse::next_spread_bytes = 0;
    const char* host = std::getenv("STRATA_MUSE_HOST_FFN");
    host_ffn_ = host && std::strcmp(host, "1") == 0;
    const char* mmvq = std::getenv("STRATA_MUSE_GPU_MMVQ");
    gpu_mmvq_ = mmvq && std::strcmp(mmvq, "1") == 0 && n_embd_ == 6656 && n_ff_ == 19968;
    const char* prefill = std::getenv("STRATA_MUSE_PREFILL_MMQ");
    if (prefill && std::strcmp(prefill, "1") == 0 && opt_.prompt_batch >= kStageRows &&
        n_embd_ == 6656 && n_ff_ == 19968 &&
        Mmq::int8(int(quant::Type::IQ2_XXS), n_embd_))
        prompt_mm_ = std::make_unique<Mmq>();
    const char* profile = std::getenv("STRATA_MUSE_PROFILE_FFN");
    profile_ffn_ = profile && std::strcmp(profile, "1") == 0;
    if (host_ffn_) {
        need(n_embd_ % 256 == 0 && n_ff_ % 256 == 0 && !opt_.dump && opt_.dense_requant.empty(),
             "host FFN requires unmodified matrices with 256-value blocks");
        const size_t blocks = size_t(n_embd_ / 256) * n_ff_;
        need(blocks > 0 && blocks <= SIZE_MAX / (256u * 3u * n_layer_), "host FFN size");
        if (const char* count = std::getenv("STRATA_MUSE_GPU_FFN_LAYERS")) {
            char* tail = nullptr;
            long value = std::strtol(count, &tail, 10);
            need(tail != count && !*tail && value >= 0 && value <= n_layer_, "invalid GPU FFN layer count");
            resident_ = int(value);
        }
        const char* cpu = std::getenv("STRATA_MUSE_CPU_FFN");
        cpu_ffn_ = cpu && std::strcmp(cpu, "1") == 0 && resident_ < n_layer_;
        if (spread_bytes && !cpu_ffn_ && resident_ == 50 && n_layer_ == 52 && opt_.window == 4 &&
            opt_.prompt_batch == 32 && opt_.max_context <= 4096 && prompt_mm_)
            spread_ = prepare_spread(spread_bytes);
        if (cpu_ffn_) {
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
            const char* cache = std::getenv("STRATA_MUSE_IQ_TILE");
            cache_iq_ = cache && std::strcmp(cache, "1") == 0;
            const char* iq3 = std::getenv("STRATA_MUSE_IQ3S_TILE");
            cache_iq3s_ = iq3 && std::strcmp(iq3, "1") == 0;
            if (const char* pct = std::getenv("STRATA_MUSE_OVERLAP_PCT")) {
                auto_overlap_ = std::strcmp(pct, "auto") == 0;
                if (auto_overlap_) {
                    overlap_pct_ = muse::Overlap::minimum;
                    // Keep the initial split instead of learning it from prior timings.
                    if (opt_.deterministic) auto_overlap_ = false;
                } else {
                    char* tail = nullptr;
                    const long value = std::strtol(pct, &tail, 10);
                    need(tail != pct && !*tail && value >= 0 && value <= 50, "CPU FFN overlap percentage or auto");
                    overlap_pct_ = int(value);
                }
            }
            if (const char* v = std::getenv("STRATA_MUSE_PREFETCH8"))
                prefetch8_ = overlap_pct_ && !std::strcmp(v, "1");
            if (const char* v = std::getenv("STRATA_MUSE_IQ2_8"))
                iq2_8_ = cache_iq_ && !std::strcmp(v, "1");
            if (const char* v = std::getenv("STRATA_MUSE_XXS8"))
                xxs8_ = cache_iq_ && !std::strcmp(v, "1");
            if (const char* v = std::getenv("STRATA_MUSE_XXS8_COMPACT"))
                compact_ = xxs8_ && !std::strcmp(v, "1");
            if (const char* v = std::getenv("STRATA_MUSE_IQ2_COMPACT"))
                compact_iq2_ = compact_ && !std::strcmp(v, "1");
            if (const char* v = std::getenv("STRATA_MUSE_IQ2_BALANCE"))
                balance_iq2_ = auto_overlap_ && !prefetch8_ && !std::strcmp(v, "1");
            // The dense GPU prefix does not apply the PI256 mask. Its split
            // also has a different layout from the resident PI256 hot rows.
            const char* predictor = std::getenv("STRATA_MUSE_PI256");
            need(!overlap_pct_ || !predictor || !*predictor, "Muse dense FFN overlap requires PI256 off");
            need(quant::isa_ok(quant::Isa::AvxVnni), "CPU FFN requires AVX-VNNI");
            need(blocks / 8 <= INT32_MAX / 32 && n_ff_ <= INT32_MAX / (2 * max_block) &&
                 n_embd_ <= INT32_MAX / max_block, "CPU FFN dimensions");
#else
            throw std::runtime_error("Muse: this build lacks CPU AVX-VNNI kernels");
#endif
        }

    }
#else
    // The shared MMQ workspace is tied to routed experts. Muse needs only the dense input rows.
    grid_enabled_ = gpu::metal::optimize() && n_embd_ == 6656 && n_ff_ == 19968;
    if (grid_enabled_ && opt_.prompt_batch >= kStageRows) prompt_mm_ = std::make_unique<Mmq>();
#endif
}

void MuseGlimmer::load_layer(int il) {
    Layer& L = layers_[il];
    Block& B = blocks_[il];
    B.swa = swa_[il];
    B.dim = dim_swa_;
    B.n_kv = kv_[il];
    B.n_rot = B.swa ? rot_swa_ : 0;
    B.theta_scale = std::pow(base_swa_, -2.f / rot_swa_);
    auto norm = [&](const char* name, int width) {
        return upload(tensor(il, name), blk(il, name), width, 1, kF32);
    };
    auto mat = [&](const char* name, int in, int out) {
        return upload(tensor(il, name), blk(il, name), in, out, kAnyMat);
    };
    const int q = n_head_ * B.dim, kv = B.n_kv * B.dim;
    L.attn_norm = norm("attn_norm.weight", n_embd_);
    B.wq = mat("attn_q.weight", n_embd_, q);
    B.wk = mat("attn_k.weight", n_embd_, kv);
    B.wv = mat("attn_v.weight", n_embd_, kv);
    B.wo = mat("attn_output.weight", q, n_embd_);
    gates_[il] = mat("attn_gate.weight", n_embd_, q);
    B.q_norm = norm("attn_q_norm.weight", B.dim);
    B.k_norm = norm("attn_k_norm.weight", B.dim);
    B.post_attn = norm("post_attention_norm.weight", n_embd_);
    L.ffn_norm = norm("ffn_norm.weight", n_embd_);
#if defined(STRATA_MUSE_CUDA)
    if (host_ffn_ && dense_ && il == resident_)
        std::fprintf(stderr, "strata-poly: Muse CUDA host FFN, %zu MiB pinned, %d resident layers, VNNI %d, "
                             "%zu MiB per device slot\n",
                     pinned_bytes_ >> 20, resident_, int(cpu_ffn_), matrix_bytes_ >> 20);
#endif
#if defined(STRATA_MUSE_CUDA) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    // The upload stream must not write into scratch lent between batches.
    // Allocate its buffers once, after the engine has chosen the device.
    if (cpu_ffn_ && dense_ && il == resident_) {
        if (auto_overlap_) std::fprintf(stderr, "strata-poly: Muse host FFN auto %d..%d percent\n",
                                        muse::Overlap::minimum, muse::Overlap::maximum);
        else if (overlap_pct_) std::fprintf(stderr, "strata-poly: Muse host FFN GPU rows %d gate/up, %d down\n",
                                       device_rows(n_ff_), device_rows(n_embd_));
        if (packed_bytes_) packed_stage_ = static_cast<uint8_t*>(dmalloc(packed_bytes_, "Muse upload"));
        ffn_stage_ = static_cast<uint8_t*>(dmalloc(2 * matrix_bytes_, "Muse prompt weights"));
        cudaStream_t stream = nullptr;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Muse upload stream");
        upload_stream_ = stream;
        for (void** item : {&uploaded_[0], &uploaded_[1], &consumed_[0], &consumed_[1]}) {
            cudaEvent_t event = nullptr;
            const bool timed = prefetch8_ && auto_overlap_ && (item == &uploaded_[0] || item == &uploaded_[1]);
            ck(cudaEventCreateWithFlags(&event, timed ? cudaEventDefault : cudaEventDisableTiming), "Muse upload event");
            *item = event;
        }
        if (auto_overlap_) {
            for (void** item : {&split_start_, &split_end_, &copy_start_[0], &copy_start_[1]}) {
                if (!prefetch8_ && (item == &copy_start_[0] || item == &copy_start_[1])) continue;
                cudaEvent_t event = nullptr;
                ck(cudaEventCreate(&event), "Muse split timer");
                *item = event;
            }
        }
        const size_t groups = size_t(max_block) * std::max(n_embd_, n_ff_) / 32;
        cpu_q_ = static_cast<uint8_t*>(hmalloc(groups * 36, "Muse Q8_1"));
        if (packed_bytes_) cpu_input_ = hmalloc(groups * sizeof(muse::Input), "Muse IQ4 inputs");
        native_input_ = hmalloc(groups / 8 * sizeof(detail::IqQ81Block), "Muse GGUF inputs");
        group_sums_ = hmalloc(groups / 8 * sizeof(muse::Sums), "Muse integer sums");
        cpu_out_ = static_cast<float*>(hmalloc(size_t(max_block) * std::max(2*n_ff_, n_embd_) * sizeof(float),
                                              "Muse FFN outputs"));
    }
#endif
    auto ffn = [&](const char* name, int in, int out) {
#if defined(STRATA_MUSE_CUDA)
        if (streamed(il)) {
            const auto* t = tensor(il, name);
            if (!t || !muse_host_type(t->type))
                throw std::runtime_error("Muse CUDA unsupported host FFN type " +
                                         std::to_string(t ? int(t->type) : -1) + " at " + blk(il, name));
            const size_t bytes = quant::row_bytes(t->type, in) * size_t(out);
            if (!bytes || t->shape.size() < 2 || t->shape[0] != uint64_t(in) || t->shape[1] != uint64_t(out) ||
                t->elements() != uint64_t(in) * out || gg_->payload(*t) != bytes)
                throw std::runtime_error("Muse CUDA invalid host FFN tensor " + blk(il, name));
            // The two passes see identical shapes. Reserve each device slot
            // for the largest matrix. Copy only the current tensor's bytes.
            const bool tiled = cpu_ffn_ && is_iq4(t->type);
            void* pinned = nullptr;
            if (!dense_) {
                matrix_bytes_ = std::max(matrix_bytes_, bytes);
                if (tiled) packed_bytes_ = size_t(in / 256) * (out / 8) * sizeof(muse::Tile);
                pinned_bytes_ += tiled ? packed_bytes_ : bytes;
            } else {
                const size_t weight_bytes = tiled ? packed_bytes_ : bytes;
                pinned = hmalloc(weight_bytes, "Muse host FFN");
                host_ffn_bytes_ += weight_bytes;
                const uint8_t* source = gg_->data(*t);
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
                if (tiled) muse::pack(static_cast<muse::Tile*>(pinned), source, in, 0, out);
                else
#endif
                    std::memcpy(pinned, source, bytes);
                if (memory_auto()) ffn_sources_.push_back({source, bytes});
            }
            return Dev{pinned, t->type, in, out};
        }
#endif
        return mat(name, in, out);
    };
    B.ffn_gate = ffn("ffn_gate.weight", n_embd_, n_ff_);
    B.ffn_up = ffn("ffn_up.weight", n_embd_, n_ff_);
    B.ffn_down = ffn("ffn_down.weight", n_ff_, n_embd_);
    B.post_ffn = norm("post_ffw_norm.weight", n_embd_);
}

void MuseGlimmer::project(const Dev& w, const float* x, float* y, int n, const void* xq,
                          const Dev* second, float* y2) {
    const auto tiled = [&](const Dev& a) {
        if (a.scale != 1.f || a.n_in != w.n_in) return false;
#if defined(STRATA_MUSE_CUDA)
        // Only the INT8 path shares a packing across mixed GGUF types and needs no dequantization buffer.
        return Mmq::int8(a.type, a.n_in);
#else
        return Mmq::fits(a.type, a.n_out, a.n_in);
#endif
    };
    if (n >= kStageRows && prompt_mm_ && tiled(w) && (!second || tiled(*second))) {
        // Pack the input once for both projections.
        Mmq::quantize(x, nullptr, prompt_x_, w.type, w.n_in, w.n_in, n, st_);
        const auto mul = [&](const Dev& a, float* out) {
#if defined(STRATA_MUSE_CUDA)
            // Only full GGUF tiles. The original MMQ packing above is shared by gate and up.
            if (fast_xxs_ && muse::xxs_projection(n, a.type, a.n_in, a.n_out)) {
                muse::prefill_xxs(a.p, prompt_x_, a.n_in, out, st_);
                (a.n_in == 6656 ? used_gate_up_ : used_down_) = true;
                return;
            }
#endif
            prompt_mm_->mul(a.p, a.type, a.n_out, a.n_in, 0, 1, prompt_x_, nullptr, nullptr, n, n, out, a.n_out, st_);
        };
        mul(w, y);
        if (second) mul(*second, y2);
        return;
    }
#if defined(STRATA_GPU_METAL)
    if (grid_enabled_ && n >= 2 && n <= max_block &&
        (w.type == uint32_t(quant::Type::IQ4_XS) || w.type == kTypeQ4_0) && w.scale == 1.f &&
        w.n_in % 256 == 0 && w.n_out % 64 == 0 &&
        (!second || (second->type == w.type && second->n_in == w.n_in &&
                     second->scale == 1.f && second->n_out % 64 == 0))) {
        if (!xq) {
            kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
            xq = q8_;
        }
        if (w.type == uint32_t(quant::Type::IQ4_XS)) {
            muse_pack(xq, packed_x_, w.n_in, n, st_);
            muse_iq4(w.p, packed_x_, y, w.n_in, w.n_out, n, st_);
            if (second) muse_iq4(second->p, packed_x_, y2, w.n_in, second->n_out, n, st_);
            return;
        }
        muse_grid256(w.type, w.p, xq, y, w.n_in, w.n_out, n, st_);
        if (second) muse_grid256(second->type, second->p, xq, y2, second->n_in, second->n_out, n, st_);
        return;
    }
#endif
    if (second) lin_pair(w, *second, x, y, y2, n, xq);
    else lin(w, x, y, n, xq);
}

#if defined(STRATA_MUSE_CUDA)
void MuseGlimmer::report_graph() const {
    std::fprintf(stderr, "Muse full graph captures=%d replays=%d fallback=%d packing=%d linear=%d forks=%d "
                 "build_ms=%.4f trees=%d nodes=%zu\n", graph_captures_, graph_replays_, graph_fallbacks_,
                 graph_cold_, graph_linear_, graph_forks_, graph_ms_, tree_calls_, graph_nodes_);
}

// Called after embedding, before layer 0. Only dense verification is eligible.
bool MuseGlimmer::launch_verify_graph() {
    if (!graph_last_pos_ || pos_ > graph_last_pos_) return false;
    auto fallback = [&] { ++graph_fallbacks_; return false; };
    if (graph_failed_ || graph_recording_ || !st_ || lo_ || hi_!=52 || !own_blocks() ||
        !tree_weights_ || host_ffn_ || pi_heads_ || !replay_order_.empty() || n_head_!=32 ||
        window_<8 || ring_<std::min(window_+7,opt_.max_context) || chunk_<8 ||
        pos_<128 || pos_>opt_.max_context-8 || (tree_verify_ && cur_tree_.n!=8) ||
        !((share_short_prefix_ && pos_<=1024) || (share_long_prefix_ && pos_>=3584)))
        return fallback();
    // Model weights are fixed for this object's lifetime. Check every cache
    // and scratch address that can change when switching request or layout.
    decltype(graph_addresses_) addresses{st_,r_,cur_,xn_,ao_,fo_,g_,u_,h_,xq_,q8_,gpu_codes_,
        qraw_,q_,kraw_,k_,v_,att_,score_,features_,scratch_,layers_.data(),blocks_.data()};
    for (int i=0;i<52;++i) {
        const auto& b=blocks_[i];
        if (layers_[i].moe || b.dim!=128 || b.n_kv!=2 || !b.keys || !b.vals) return fallback();
        if (!iq2_packed_[i] || !iq2_attn_packed_[i]) {
            // MMQ prompts restore GGUF. Let one normal step finish all transitions.
            ++graph_cold_;
            return false;
        }
        addresses[23+2*i]=b.keys;
        addresses[24+2*i]=b.vals;
    }
    const bool replay=verify_exec_!=nullptr;
    if (replay && addresses!=graph_addresses_) return fallback();
    auto stream=cs(st_);
    if (!replay) {
        using Timer=std::chrono::steady_clock;
        const auto start=Timer::now();
        constexpr size_t MiB=size_t(1)<<20, budget=128*MiB;
        const size_t reserve=size_t(std::max(768,opt_.vram_reserve_mib))*MiB;
        size_t before=0,after=0,total=0;
        ck(cudaMemGetInfo(&before,&total),"Muse graph memory");
        if (before<reserve+budget) {
            graph_failed_=true;
            return fallback();
        }
        cudaGraph_t graph=nullptr;
        cudaGraphExec_t exec=nullptr;
        cudaError_t status=cudaMalloc(reinterpret_cast<void**>(&graph_step_),sizeof(MuseGraphStep));
        if (status==cudaSuccess) status=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
        if (status==cudaSuccess) {
            graph_recording_=true;
            try {
                for (int i=0;i<52;++i) layer_head(layers_[i],i,max_block);
            } catch (...) {
                graph_recording_=false;
                cudaStreamEndCapture(stream,&graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            graph_recording_=false;
            status=cudaStreamEndCapture(stream,&graph);
            if (status==cudaSuccess) status=cudaGraphGetNodes(graph,nullptr,&graph_nodes_);
            if (status==cudaSuccess) status=cudaGraphInstantiateWithFlags(&exec,graph,0);
            if (graph) cudaGraphDestroy(graph);
        }
        graph_ms_+=std::chrono::duration<double,std::milli>(Timer::now()-start).count();
        if (status!=cudaSuccess) {
            if (status!=cudaErrorMemoryAllocation && status!=cudaErrorNotSupported &&
                status!=cudaErrorStreamCaptureUnsupported && status!=cudaErrorStreamCaptureInvalidated)
                ck(status,"Muse full graph capture");
            cudaGetLastError();
            std::fprintf(stderr,"Muse full graph disabled: %s\n",cudaGetErrorString(status));
            if (graph_step_) cudaFree(graph_step_);
            graph_step_=nullptr;
            graph_failed_=true;
            return fallback();
        }
        ck(cudaMemGetInfo(&after,&total),"Muse graph free memory");
        std::fprintf(stderr,"Muse full graph layers=52 nodes=%zu free_before=%zu free_after=%zu "
                     "reserve=%zu budget=%zu descriptor=%zu window=%d ring=%d\n",
                     graph_nodes_,before,after,reserve,budget,sizeof(MuseGraphStep),window_,ring_);
        if (after<reserve || before>after+budget) {
            cudaGraphExecDestroy(exec);
            cudaFree(graph_step_);
            graph_step_=nullptr;
            graph_failed_=true;
            return fallback();
        }
        verify_exec_=exec;
        graph_addresses_=addresses;
        ++graph_captures_;
    }
    MuseGraphStep step{};
    if (tree_verify_) step.tree=cur_tree_;
    else fill_linear_poly_tree(step.tree,8);
    step.pos=int(pos_);
    const int first=std::max(0,step.pos+1-window_);
    step.local_count=step.pos-first;
    step.local_start=first%ring_;
    step.local_stride=std::min(step.pos+8,window_);
    for (int i=0;i<8;++i) {
        const int rotated=step.pos+step.tree.depth[i];
        step.offsets[2*i]=step.pos+i;
        step.offsets[2*i+1]=rotated;
        step.dropped|=unsigned(std::max(0,rotated+1-window_)-first)<<(4*i);
    }
    muse_graph_step(graph_step_,step,st_);
    // Never retry after submission: r_ and the KV stores may already be live.
    ck(cudaGraphLaunch(static_cast<cudaGraphExec_t>(verify_exec_),stream),"Muse full graph launch");
    if (replay) ++graph_replays_;
    if (tree_verify_) ++graph_forks_;
    else {
        ++graph_linear_;
        encode(max_block);
    }
    return true;
}
#endif

void MuseGlimmer::layer_head(Layer& L, int il, int n) {
    const Block& B = blocks_[il];
    const int all = n * n_embd_;
#if defined(STRATA_MUSE_CUDA)
    const bool host = streamed(il);
    // Keep both streamed FFNs in GGUF order. Only resident weights can
    // reuse a packed layout across decode steps.
    if (spread_ && (il == 0 || il == 26)) queue_spread(il + 25);
    const bool pipeline = host && cpu_ffn_ && n > max_block;
    if (n == max_block && prefetch_layer(il) && !prefetch_layer(il - 1))
        queue_prefix(B.ffn_gate, &B.ffn_up);
    if (pipeline) {
        // Prompt uploads reuse both ready events. Drop the final decode
        // sample before the prompt can replace its timestamp.
        if (pending_copy_ >= 0) {
            pending_split_ = nullptr;
            pending_copy_ = -1;
        }
        queue_matrix(B.ffn_gate, 1);
        queue_matrix(B.ffn_up, 0);
    }
#endif
    if (own_blocks()) capture(il, n);
    if (il == 0) rms_norm(r_, nullptr, r_, n_embd_, n, rms_eps_, st_);
    // Prompts keep GGUF layout. Verification shares the packed layout with
    // scalar steps so a failed guess never repacks the model.
    void* qx = xq_;
    if (n >= kStageRows && prompt_mm_) qx = nullptr;
#if defined(STRATA_MUSE_CUDA)
    // The assistant file has already been released by the time we verify.
    const bool df_window = df_iq2_warps_ && windowed_ && n == max_block;
    const bool packed_rows = iq2_decode_ && !host &&
        (n == 1 || (repeat_tree_ && windowed_ && n >= 2 && n <= 4) || df_window);
    const bool fused_norm = (repeat_tree_ || df_window) && packed_rows;
    if (fused_norm)
        kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, qx, n_embd_, n,
                                         rms_eps_, sum_threads(n_embd_), st_);
    else
#endif
    {
        rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
        if (qx) kernels::native_quantize_q8_1(xn_, qx, all, 1, st_);
    }
    float* attn_gate = qraw_;
#if defined(STRATA_MUSE_CUDA)
    if (iq2_decode_ && iq2_attn_packed_[il] != packed_rows) {
        muse::iq2_layout(B.wq.p, gates_[il].p, muse::iq2(B.wo.type) ? B.wo.p : nullptr,
                         {B.wq.type, gates_[il].type, B.wo.type}, 4096, packed_rows, st_);
        iq2_attn_packed_[il] = packed_rows;
    }
    if (packed_rows) {
        // The FFN scratch is free until attention has consumed the gate.
        attn_gate = g_;
        muse::iq2_decode(B.wq.p, gates_[il].p, qx, gpu_codes_, qraw_, attn_gate,
                         B.wq.type, gates_[il].type, 4096, st_, n, df_iq2_warps_,
                         pair_attention_ && graph_recording_ && df_window);
    } else
#endif
        project(B.wq, xn_, qraw_, n, qx);
#if defined(STRATA_MUSE_CUDA)
    if (repeat_tree_ && packed_rows && n >= 3) {
        // The four-row K-quant value projection can round differently
        // from scalar decode. Keep the exact two-row reduction on V.
        project(B.wk, xn_, kraw_, n, qx);
        for (int i : {0, 2}) {
            const auto* codes = static_cast<const uint8_t*>(qx) + i * kernels::native_q8_1_bytes(n_embd_);
            project(B.wv, xn_ + i*n_embd_, v_ + i*B.wv.n_out, std::min(2, n-i), codes);
        }
    } else
#endif
        project(B.wk, xn_, kraw_, n, qx, &B.wv, v_);
    // The converter folds Q scaling into the norm weights. V is unnormalized.
    auto normalize = [&](float* src, const Dev& norm, float* dst, int heads) {
#if defined(STRATA_MUSE_CUDA)
        if (graph_recording_)
            return muse_graph_norm(src,fp(norm),dst,heads,B.n_rot,B.theta_scale,rms_eps_,graph_step_,st_);
        if (tree_verify_)
            return muse_tree_norm(src,fp(norm),dst,heads,B.n_rot,B.theta_scale,pos_,rms_eps_,cur_tree_,st_);
#endif
        muse_head_norm(src, fp(norm), dst, B.dim, heads, B.n_rot, B.theta_scale, pos_, n, rms_eps_, st_);
    };
    normalize(qraw_, B.q_norm, q_, n_head_);
    normalize(kraw_, B.k_norm, k_, B.n_kv);
#if defined(STRATA_MUSE_CUDA)
    if (graph_recording_) {
        // Store in DFS order. Rotary positions may repeat on sibling branches.
        const int ring = B.swa ? ring_ : 0;
        store_f16_at(k_, B.keys, 256, graph_step_->offsets, n, ring, st_);
        store_f16_at(v_, B.vals, 256, graph_step_->offsets, n, ring, st_);
    } else
#endif
    {
        store(k_, B, pos_, n, false);
        store(v_, B, pos_, n, true);
    }
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const float scale = 1.f / std::sqrt(float(B.dim));
#if defined(STRATA_MUSE_CUDA)
    if (graph_recording_) {
        // pair_attention_ is restricted to the RTX 5060 Ti verification graph.
        const bool pair_values = pair_attention_ && opt_.max_context == 16384 &&
                                 window_ == 2048 && ring_ == 2560;
        muse_graph_attend(q_,B.keys,B.vals,score_,att_,window,ring,graph_step_,st_,pair_values);
    } else if (tree_verify_) {
        const bool share = (share_short_prefix_ && pos_ <= 1024) ||
                           (share_long_prefix_ && pos_ >= 3584);
        muse_tree_attend(q_,B.keys,B.vals,pos_,score_,att_,window,ring,cur_tree_,share,st_);
    }
    else
#endif
    if (n >= kStageRows) {
        bool flash = false;
#if defined(STRATA_MUSE_CUDA)
#if defined(__linux__)
        if (fast_swa_ && prefill_request_tokens() >= fast_swa_min_ &&
            B.swa && window == 2048 && ring == 2560 && B.dim == 128 && B.n_kv == 2 &&
            n_head_ == 32 && n == 512 && pos_ >= 0 && pos_ <= 16384 - n) {
            muse::prefill_swa(q_, B.keys, B.vals, att_, pos_, scale, st_);
            used_swa_ = flash = true;
        }
#endif
        if (prompt_mm_ && !B.swa && B.dim == 128 && n_head_ == 32 && B.n_kv == 2 && pos_ >= 4096)
            flash = muse_flash128(q_, B.keys, B.vals, att_, pos_, n, scale, st_);
#endif
        if (!flash)
            attend_batch(blas_, q_, B.keys, B.vals, pos_, n, score_, (size_t) chunk_ * n_head_ * opt_.max_context,
                         awork_, att_, B.dim, n_head_, B.n_kv, scale, st_, window, ring, false);
    } else
        attend(q_, B.keys, B.vals, pos_, n, score_, chunk_, att_, B.dim, n_head_, B.n_kv, scale, st_, window, ring);
    // Reuse the raw query buffer once normalization has consumed it.
    if (attn_gate == qraw_) project(gates_[il], xn_, qraw_, n, qx);
    mul_sigmoid(att_, attn_gate, B.dim, n * n_head_, B.dim, false, st_);
#if defined(STRATA_MUSE_CUDA)
    if (packed_rows && muse::iq2(B.wo.type)) {
        kernels::native_quantize_q8_1(att_, q8_, B.wo.n_in * n, 1, st_);
        muse::iq2_decode(B.wo.p, nullptr, q8_, gpu_codes_, ao_, nullptr, B.wo.type, 0, 4096, st_, n, df_iq2_warps_,
                         pair_attention_ && graph_recording_ && df_window);
    } else
#endif
        project(B.wo, att_, ao_, n);
    constexpr float post_eps = 1e-8f;
    rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, post_eps, st_);
#if defined(STRATA_MUSE_CUDA)
    if (fused_norm) {
        // xn_ is free after attention. Keep the residual update and the
        // normalized output in different buffers, with Q8_1 ready for gate/up.
        kernels::native_add_rms_norm_q8_1(r_, cur_, fp(L.ffn_norm), xn_, q8_, n_embd_, n,
                                         rms_eps_, sum_threads(n_embd_), st_);
    } else
#endif
    {
        axpy(cur_, 1.f, r_, all, true, st_);
        rms_norm(r_, fp(L.ffn_norm), cur_, n_embd_, n, rms_eps_, st_);
    }
#if defined(STRATA_MUSE_CUDA)
    // MMQ prefill still reads GGUF. Track the format of each device layer
    // across requests and enqueue the transition on the same compute stream.
    if (spread_ && host) {
        if (pending_layer_ != il) throw std::runtime_error("Muse FFN upload mismatch");
        ck(cudaStreamWaitEvent(cs(st_), static_cast<cudaEvent_t>(uploaded_[0]), 0), "Muse FFN wait");
        pending_layer_ = -1;
    } else if (iq2_decode_ && iq2_packed_[il] != packed_rows) {
        muse::iq2_layout(B.ffn_gate.p, B.ffn_up.p, B.ffn_down.p,
                         {B.ffn_gate.type, B.ffn_up.type, B.ffn_down.type}, n_ff_, packed_rows, st_);
        iq2_packed_[il] = packed_rows;
    }
    const bool grouped = host && cpu_ffn_;
    const float cap = pi_heads_ ? pi_caps_[grouped][il] : 0.f;
    const bool replay=!replay_order_.empty();
    const int pct = pi_heads_ ? pi_fixed_pct_[il] : 0;
    const bool masked = (pct || replay || cap > 0) && windowed_ && n == max_block;
    if (masked) {
        kernels::native_quantize_q8_1(cur_, q8_, n_embd_, n, st_);
        if (replay && replay_step_/replay_windows>=replay_order_.size())
            throw std::runtime_error("Muse replay exhausted");
        if (!replay || replay_order_[replay_step_/replay_windows]=='0') {
            muse_pi_select(blas_, pi_heads_ + il*head_bytes, q8_, pi_work_, pi_mask_, pi_counts_,
                           cap, grouped, st_, hot_.empty()?nullptr:hot_[il].resident, replay, pct, il);
            if (grouped)
                ck(cudaMemcpyAsync(pi_host_, pi_mask_, n_ff_/8, cudaMemcpyDeviceToHost, cs(st_)), "Muse mask");
        }
    }
#endif
#if defined(STRATA_MUSE_CUDA) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    if (cpu_ffn_ && host && n <= max_block) {
        if (!hot_.empty()) split_project(B, il, n, masked);
        else host_project(B, il, n, masked);
    } else
#endif
    {
        auto stage = [&](Dev w, int slot) {
#if defined(STRATA_MUSE_CUDA)
            if (pipeline) return await_matrix(w, slot);
            if (host) {
                auto* device = ffn_stage_ + size_t(slot) * matrix_bytes_;
                if (!spread_) h2d(device, w.p, matrix_size(w));
                w.p = device;
            }
#else
            (void) slot;
#endif
            return w;
        };
        auto ffn = [&](const Dev& w, const float* x, float* y, const Dev* second, float* y2) {
#if defined(STRATA_MUSE_CUDA)
            if (packed_rows) {
                if (!second || !fused_norm) kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
                muse::iq2_decode(w.p, second ? second->p : nullptr, q8_, gpu_codes_, y, y2,
                                 w.type, second ? second->type : 0, n_ff_, st_, n, df_iq2_warps_,
                                 pair_ffn_ && (df_window || repeat_tree_));
                if (profile_ffn_) {
                    ++gpu_calls_[w.type];
                    if (second) ++gpu_calls_[second->type];
                }
                return;
            }
            const auto eligible = [&](const Dev& a) {
                return a.scale == 1.f && a.n_in == (second ? n_embd_ : n_ff_) &&
                       a.n_out == (second ? n_ff_ : n_embd_) && muse_gpu_projection(a.type, n, second != nullptr);
            };
            if (gpu_mmvq_ && !host && n <= max_block && kernels::native_mmvq_multi_exact() &&
                eligible(w) && (!second || eligible(*second))) {
                kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
                auto run = [&](const Dev& a, float* out, const Dev* b) {
                    muse::ffn_mmvq(a.type, a.p, b ? b->p : nullptr, q8_, gpu_codes_, out, b ? y2 : nullptr,
                                   a.n_in, a.n_out, n, st_);
                    if (profile_ffn_) gpu_calls_[a.type] += b ? 2 : 1;
                };
                if (second && second->type != w.type) {
                    run(w, y, nullptr);
                    run(*second, y2, nullptr);
                } else run(w, y, second);
                return;
            }
#endif
            project(w, x, y, n, nullptr, second, y2);
        };
#if defined(STRATA_MUSE_CUDA)
        if (pipeline && prompt_mm_ && n >= kStageRows) {
            // Compute gate while up is in flight. The gate slot can then
            // receive down while up is being multiplied on the compute stream.
            project(await_matrix(B.ffn_gate, 1), cur_, g_, n);
            release_matrix(1);
            queue_matrix(B.ffn_down, 1);
            project(await_matrix(B.ffn_up, 0), cur_, u_, n);
            release_matrix(0);
            swiglu_clamp(g_, u_, h_, n * n_ff_, INFINITY, st_);
            project(await_matrix(B.ffn_down, 1), h_, fo_, n);
            release_matrix(1);
        } else
#endif
        {
            int down_slot = 0;
#if defined(STRATA_MUSE_CUDA)
            if (spread_) down_slot = 2;
#endif
            const Dev gate = stage(B.ffn_gate, 1), up = stage(B.ffn_up, 0);
#if defined(STRATA_MUSE_CUDA)
            if (masked) kernels::muse_pi_pair(gate.p, up.p, q8_, pi_mask_, g_, u_, st_);
            else
#endif
                ffn(gate, cur_, g_, &up, u_);
#if defined(STRATA_MUSE_CUDA)
            if (pipeline) {
                release_matrix(1);
                release_matrix(0);
                queue_matrix(B.ffn_down, 0);
            }
#endif
            swiglu_clamp(g_, u_, h_, n * n_ff_, INFINITY, st_);
            ffn(stage(B.ffn_down, down_slot), h_, fo_, nullptr, nullptr);
#if defined(STRATA_MUSE_CUDA)
            if (pipeline) release_matrix(0);
#endif
        }
    }
    rms_norm(fo_, fp(B.post_ffn), cur_, n_embd_, n, post_eps, st_);
    axpy(cur_, 1.f, r_, all, true, st_);
#if defined(STRATA_MUSE_CUDA)
    if (graph_recording_) return; // encode must see the current position and commit path
#endif
    if (own_blocks() && il == n_layer_ - 1 && !tree_verify_) encode(n);
}

#if defined(STRATA_MUSE_CUDA) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
// An evicted matrix still uses its original kernel and pitch. Reconstruct
// each complete row locally without allocating or splitting its reduction.
template<class Tile, class Pack, class Product>
static void muse_tile_rows(const Tile* tiles, const uint8_t* src, size_t stride, const Dev& mat,
                           float* dst, int first, int end, Pack pack, Product product) {
    if (tiles) {
        product(tiles, dst, first, end);
        return;
    }
    Tile row[kMuseRowBlocks];
    const int blocks = mat.n_in / 256;
    for (int r = first; r < end; ++r) {
        pack(mat.type, row, src + size_t(r) * blocks * stride, blocks);
        product(row, dst + r, 0, 1);
    }
}

void MuseGlimmer::fill_tiles(IqCache& cache) {
    // Publish only after every worker has finished, including on idle recovery.
    const auto fill = [&](auto& dst, auto pack) {
        using Tile = typename std::decay_t<decltype(dst)>::element_type;
        std::unique_ptr<Tile[]> tiles(new Tile[cache.blocks]);
        constexpr int batch = 1024;
        on_threads(int((cache.blocks + batch - 1) / batch), [&](int task) {
            const size_t offset = size_t(task) * batch;
            pack(cache.type, tiles.get() + offset, cache.source + offset * cache.stride,
                 int(std::min<size_t>(batch, cache.blocks - offset)));
        });
        dst = std::move(tiles);
    };
    if (cache.compact) fill(cache.packed, muse::pack_compact);
    else fill(cache.full, muse::pack_iq);
    cpu_tile_bytes_ += cache.bytes();
}

// Keep the original pinned GGUF bytes for prompt DMA. This optional
// decode cache lives in ordinary RAM and can be rebuilt by the CPU pool.
void MuseGlimmer::on_loaded() {
    if ((!cache_iq_ && !cache_iq3s_) || !iq_cache_.empty()) return;
    iq_cache_.resize(3 * n_layer_);
    for (int il = resident_; il < n_layer_; ++il) {
        const auto& layer = blocks_[il];
        int slot = 3 * il;
        for (const Dev* w : {&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down}) {
            auto& cache = iq_cache_[slot++];
            const bool enabled = w->type == 21 ? cache_iq3s_ : cache_iq_ && muse::tileable(w->type);
            if (!w->p || !enabled) continue;
            // Rows streamed to CUDA never need a second copy in the CPU cache.
            const size_t per_row = w->n_in / 256;
            const size_t skip = per_row * device_rows(w->n_out);
            const size_t blocks = per_row * w->n_out - skip;
            const size_t stride = matrix_size(*w) / (blocks + skip);
            // Choose one input layout for both matrices, even when their scales differ.
            const auto eligible = [&](int type) { return compact_iq2_ ? muse::iq2(type) : type == 16; };
            cache.compact = compact_ && eligible(w->type) && (w == &layer.ffn_down ||
                (eligible(layer.ffn_gate.type) && eligible(layer.ffn_up.type)));
            cache.type = w->type;
            cache.source = static_cast<const uint8_t*>(w->p) + skip * stride;
            cache.blocks = blocks;
            cache.stride = stride;
            fill_tiles(cache);
        }
    }
    if (cpu_tile_bytes_) {
        iq_input_.reset(new muse::IqInput[size_t(max_block) * std::max(n_embd_, n_ff_) / 256]);
        std::fprintf(stderr, "strata-poly: Muse CPU IQ cache %zu MiB\n", cpu_tile_bytes_ >> 20);
    }
}

void MuseGlimmer::host_project(const Block& B, int il, int n, bool masked) {
    auto* x = static_cast<muse::Input*>(cpu_input_);
    auto* native = static_cast<detail::IqQ81Block*>(native_input_);
    auto* sums = static_cast<muse::Sums*>(group_sums_);
    using Clock = std::chrono::steady_clock;
    const bool prefetch = n == max_block && prefetch_layer(il);
    if (prefetch) ++prefetch_layers_;
    auto& stats = times_[n];
    if (profile_ffn_) ++stats.layers;
    auto product = [&](const Dev& a, const Dev* b) {
        auto begin = profile_ffn_ ? Clock::now() : Clock::time_point{};
        auto record = [&](double& ms) {
            const auto now = Clock::now();
            ms += std::chrono::duration<double, std::milli>(now - begin).count();
            begin = now;
        };
        const int groups = n * (a.n_in / 32);
        ck(cudaMemcpyAsync(cpu_q_, q8_, size_t(groups) * 36, cudaMemcpyDeviceToHost, cs(st_)), "Muse CPU inputs");
        sync_st("Muse CPU projection");
        // Includes all queued GPU work up to the Q8_1 read, not just PCIe time.
        if (profile_ffn_) record(stats.wait);
        // Submit the first rows to the same stream before the pool starts
        // the remainder. The input read above fences the previous upload,
        // so the prompt staging buffers and h_ can be reused serially.
        const int rows = a.n_out;
        constexpr int chunk = 16;
        // The previous product's events are now complete. Their time is
        // independent of attention work and needs no extra synchronization.
        const int cached_first = device_rows(rows);
        int split = cached_first;
        muse::Overlap* sample = nullptr;
        if (auto_overlap_) {
            if (pending_split_) {
                float gpu_ms = 0;
                ck(cudaEventElapsedTime(&gpu_ms, static_cast<cudaEvent_t>(split_start_),
                                        static_cast<cudaEvent_t>(split_end_)), "Muse split elapsed");
                // DMA can finish before the consumer starts. Ignoring it drives
                // the tuner to 50% and saturates PCIe. The streams overlap, so
                // use the slower interval, not the sum of the two intervals.
                if (pending_copy_ >= 0) {
                    float copy_ms = 0;
                    ck(cudaEventElapsedTime(&copy_ms, static_cast<cudaEvent_t>(copy_start_[pending_copy_]),
                                            static_cast<cudaEvent_t>(uploaded_[pending_copy_])), "Muse prefix elapsed");
                    gpu_ms = std::max(gpu_ms, copy_ms);
                }
                // Keep a small GPU margin on IQ2 window 8. A late prefix stalls
                // the following quantization and CPU input read on the same stream.
                pending_split_->observe(pending_cpu_ms_, pending_margin_ ? 1.10 * gpu_ms : gpu_ms);
                pending_split_ = nullptr;
            }
            const auto key = std::make_tuple(n, int(a.type), b ? int(b->type) : 0);
            auto& state = splits_.try_emplace(key, int(a.type)).first->second;
            split = muse::Overlap::rows(rows, n_ff_, state.percent());
            // Both the prefetcher and the product keep using the learned split.
            // Don't train it on temporary costs of repacking evicted CPU rows.
            if (split && !retired_matrices_ && state.begin()) sample = &state;
        }
        const bool margin = balance_iq2_ && n == 8 && muse::iq2(a.type) && (!b || muse::iq2(b->type));
        const bool pipeline_pair = margin && b && split;
        const int stage = b ? 0 : 1;
        size_t offset = 0;
        auto submit = [&](const Dev& mat, float* dst) {
            const bool packed = is_iq4(mat.type);
            const size_t bytes = packed ? size_t(split/8)*(mat.n_in/256)*sizeof(muse::Tile)
                                        : size_t(split)*quant::row_bytes(mat.type,mat.n_in);
            auto* weights = packed ? packed_stage_ : ffn_stage_;
            if (pipeline_pair) {
                // sync_st above fenced both old slots. Gate can run as soon
                // as slot 0 is ready, while DMA fills slot 1 with up.
                const int slot = dst == g_ ? 0 : 1;
                weights = ffn_stage_ + slot * matrix_bytes_;
                ck(cudaStreamWaitEvent(cs(st_), static_cast<cudaEvent_t>(uploaded_[slot]), 0),
                   "Muse IQ2 pair ready");
            } else if (prefetch) {
                weights = ffn_stage_ + stage * matrix_bytes_ + offset;
                offset += bytes;
            } else {
                ck(cudaMemcpyAsync(weights, mat.p, bytes, cudaMemcpyHostToDevice, cs(st_)), "Muse split weights");
            }
            muse::host_rows(mat.type, weights, q8_, gpu_codes_, h_, mat.n_in, split, n, st_);
            ck(cudaMemcpy2DAsync(dst, rows*sizeof(float), h_, split*sizeof(float), split*sizeof(float), n,
                                 cudaMemcpyDeviceToDevice, cs(st_)), "Muse split prefix");
        };
        const auto started = sample ? Clock::now() : Clock::time_point{};
        if (sample) ck(cudaEventRecord(static_cast<cudaEvent_t>(split_start_), cs(st_)), "Muse split start");
        if (pipeline_pair) {
            const auto upload = [&](const Dev& mat, int slot) {
                const size_t bytes = size_t(split) * quant::row_bytes(mat.type, mat.n_in);
                if (bytes > matrix_bytes_) throw std::runtime_error("Muse IQ2 split size");
                ck(cudaMemcpyAsync(ffn_stage_ + slot * matrix_bytes_, mat.p, bytes,
                                   cudaMemcpyHostToDevice, cs(upload_stream_)), "Muse IQ2 pair copy");
                ck(cudaEventRecord(static_cast<cudaEvent_t>(uploaded_[slot]), cs(upload_stream_)),
                   "Muse IQ2 pair event");
            };
            upload(a, 0);
            upload(*b, 1);
            ++balanced_pairs_;
        }
        if (split) {
            if (prefetch)
                ck(cudaStreamWaitEvent(cs(st_), static_cast<cudaEvent_t>(uploaded_[stage]), 0), "Muse prefix wait");
            submit(a, b ? g_ : fo_);
            if (b) submit(*b, u_);
        }
        if (sample) ck(cudaEventRecord(static_cast<cudaEvent_t>(split_end_), cs(st_)), "Muse split end");
        if (prefetch) {
            release_matrix(stage);
            // The pending timing sample above already updated the *other*
            // projection's split. Its row count stays fixed until it runs.
            if (b) queue_prefix(B.ffn_down, nullptr);
            else if (prefetch_layer(il + 1)) {
                const auto& next = blocks_[il + 1];
                queue_prefix(next.ffn_gate, &next.ffn_up);
            }
        } else if (prefetch8_ && !b) {
            // A shorter window or mixed-format layer used slot zero inline.
            release_matrix(0);
        }
        // A gate/up pair can have two different formats in one layer.
        if (is_iq4(a.type) || (b && is_iq4(b->type))) muse::prepare(x, cpu_q_, groups);
        const int slot = 3*il + (b ? 0 : 2);
        const auto* ca = iq_input_ && iq_cache_[slot].source ? &iq_cache_[slot] : nullptr;
        const auto* cb = iq_input_ && b && iq_cache_[slot+1].source ? &iq_cache_[slot+1] : nullptr;
        const bool packed = ca && ca->compact && (!b || (cb && cb->compact));
        // A lone compact matrix cannot use the pair's full-tile layout.
        if (!packed && ca && ca->compact) ca = nullptr;
        if (!packed && cb && cb->compact) cb = nullptr;
        if (packed && compact_iq2_ && n == 8) {
            const auto count = [&](int type) { ++compact_matrices_[type == 16 ? 0 : type == 17 ? 1 : 2]; };
            count(a.type);
            if (b) count(b->type);
        }
        const bool tile8 = xxs8_ && n == 8 && a.type == 16 && (!b || b->type == 16) &&
                           (packed || (ca && (!b || cb)));
        const bool wide = !packed && iq2_8_ && n == max_block && ca && muse::iq2(a.type) &&
                          (!b || (cb && muse::iq2(b->type)));
        if (tile8) {
            xxs8_matrices_ += b ? 2 : 1;
            muse::prepare_xxs8(iq_input_.get(), cpu_q_, a.n_in / 256);
        } else if (wide || (packed && n == 8)) {
            iq2_matrices_ += b ? 2 : 1;
            muse::prepare_iq2_8(iq_input_.get(), cpu_q_, a.n_in / 256);
        } else if (packed || ca || cb) muse::prepare_iq(iq_input_.get(), cpu_q_, groups / 8);
        if (!packed && ((!ca && !is_iq4(a.type)) || (b && !cb && !is_iq4(b->type)))) {
            const bool k = a.type <= 14 || (b && b->type <= 14);
            muse::prepare_native(native, k ? sums : nullptr, cpu_q_, groups / 8);
        }
        if (profile_ffn_) record(stats.prep);
        const int pieces = (rows - split + chunk - 1) / chunk;
        on_threads(pieces * (b ? 2 : 1), [&](int task) {
            const int start = split + (task % pieces) * chunk;
            const auto& mat = task < pieces ? a : *b;
            float* dst = cpu_out_ + (task < pieces ? 0 : n * rows);
            const int end = std::min(start + chunk, rows);
            if (masked && b) {
                const auto* w = static_cast<const muse::Tile*>(mat.p);
                for (int j = start; j < end; j += 8) {
                    if ((pi_host_[j/32] >> (j%32)) & 1u) {
                        for (int t = 0; t < n; ++t) std::fill_n(dst + t*rows + j, 8, 0.f);
                    } else muse::mul(w, x, dst, mat.n_in, rows, n, j, j+8);
                }
            } else if (const auto* cache = task < pieces ? ca : cb) {
                const int first = start - cached_first, last = end - cached_first;
                if (packed) {
                    muse_tile_rows(cache->packed.get(), cache->source, cache->stride, mat,
                                   dst + cached_first, first, last, muse::pack_compact,
                                   [&](const auto* w, float* y, int lo, int hi) {
                        muse::mul_compact(mat.type, tile8, w, iq_input_.get(), y, mat.n_in, rows, n, lo, hi);
                    });
                } else {
                    muse_tile_rows(cache->full.get(), cache->source, cache->stride, mat,
                                   dst + cached_first, first, last, muse::pack_iq,
                                   [&](const auto* w, float* y, int lo, int hi) {
                        if (tile8) muse::mul_xxs8(w, iq_input_.get(), y, mat.n_in, rows, lo, hi);
                        else if (wide) muse::mul_iq2_8(mat.type, w, iq_input_.get(), y, mat.n_in, rows, lo, hi);
                        else muse::mul_iq(mat.type, w, iq_input_.get(), y, mat.n_in, rows, n, lo, hi);
                    });
                }
            } else if (is_iq4(mat.type)) {
                muse::mul(static_cast<const muse::Tile*>(mat.p), x, dst, mat.n_in, rows, n, start, end);
            } else {
                muse::mul_native(mat.type, static_cast<const uint8_t*>(mat.p), native, sums, dst,
                                 mat.n_in, rows, n, start, end);
            }
        });
        if (sample) {
            pending_cpu_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
            pending_split_ = sample;
            pending_margin_ = margin;
            pending_copy_ = prefetch ? stage : -1;
        }
        if (profile_ffn_) record(b ? stats.gate_up : stats.down);
        auto finish = [&](float* dst, const float* src) {
            if (!split) return h2d(dst, src, size_t(n)*rows*sizeof(float));
            ck(cudaMemcpy2DAsync(dst+split, rows*sizeof(float), src+split, rows*sizeof(float),
                                 (rows-split)*sizeof(float), n, cudaMemcpyHostToDevice, cs(st_)), "Muse split tail");
        };
        finish(b ? g_ : fo_, cpu_out_);
        if (b) finish(u_, cpu_out_ + size_t(n)*rows);
    };
    if (!masked) kernels::native_quantize_q8_1(cur_, q8_, n_embd_, n, st_);
    product(B.ffn_gate, &B.ffn_up);
    kernels::native_swiglu_quantize_q8_1(g_, u_, q8_, n_ff_, n, st_);
    product(B.ffn_down, nullptr);
}
#endif

void MuseGlimmer::finish_logits(float* logits, int rows) {
    axpy(logits, logit_scale_, logits, (size_t) rows * n_vocab_, false, st_);
    Gemma4::finish_logits(logits, rows);
}

void muse_select_q4(const int32_t* ids, const float* values, const float* gate, const void* prev, const void* next,
                    int anchor, int steps, int vocab, Likeliest* picks, void* stream);

void MuseGlimmer::load_block_drafter() {
#if defined(STRATA_MUSE_CUDA)
    const char* repeat = std::getenv("STRATA_MUSE_REPEAT_TREE");
    repeat_tree_ = repeat && !std::strcmp(repeat, "1");
    if (repeat_tree_ && (n_head_ != 32 || dim_swa_ != 128 || kv_[0] != 2 || opt_.window != 4))
        throw std::runtime_error("Muse repeat tree needs Muse Auto with a four-row window");
    if (const char* w = std::getenv("STRATA_MUSE_DF_IQ2_WARPS"); w && std::strcmp(w, "0")) {
        if (!assistant_ || opt_.window != max_block || host_ffn_ || repeat_tree_ ||
            !std::getenv("STRATA_MUSE_TREE_WEIGHTS") ||
            (std::strcmp(w, "1") && std::strcmp(w, "2") && std::strcmp(w, "8")))
            throw std::runtime_error("Muse DFlash2 IQ2 needs a resident eight-row tree and 1, 2 or 8 warps");
        df_iq2_warps_ = static_cast<unsigned char>(*w - '0');
    }
    // Full prompt rows use GGUF layout even with a packed verifier. Probe
    // both kernels before any graph capture. A miss keeps ordinary MMQ.
    const char* fast = std::getenv("STRATA_MUSE_FAST_PREFILL");
    const bool requested = fast && muse::fast_projection_requested(fast, opt_.prompt_batch, host_ffn_, bool(prompt_mm_));
#if defined(__linux__)
    const bool verifier = df_iq2_warps_ || (repeat_tree_ && !host_ffn_ && std::getenv("STRATA_MUSE_REPEAT_NET"));
#else
    constexpr bool verifier = false;
#endif
    if (requested || verifier) {
        int device = 0;
        cudaDeviceProp prop{};
        auto status = cudaGetDevice(&device);
        if (status == cudaSuccess) status = cudaGetDeviceProperties(&prop, device);
        if (requested) {
            ck(status, "Muse prefill device");
            if (prop.major >= 8 && prop.warpSize == 32 && prop.maxThreadsPerBlock >= 512)
                fast_xxs_ = muse::prepare_xxs(prop.sharedMemPerBlockOptin);
        }
#if defined(__linux__)
        if (verifier && status == cudaSuccess) {
            if (requested && prop.major == 12 && prop.minor == 0 &&
                muse::checked_swa(prop.name, opt_.max_context, opt_.prompt_batch, df_iq2_warps_)) {
                fast_swa_min_ = !std::strcmp(fast, "auto") ? int(muse::wide_threshold) : 0;
                fast_swa_ = muse::prepare_swa(prop.sharedMemPerBlockOptin);
            }
            const char* graph = std::getenv("STRATA_MUSE_FULL_GRAPH");
            // Pair FFN outputs only with the measured IQ2 attention block size.
            const int measured_warps = muse::paired_attention_warps(prop.name);
            pair_ffn_ = repeat_tree_ ? !std::strcmp(prop.name, "NVIDIA GeForce RTX 3060")
                                     : df_iq2_warps_ == measured_warps;
            if (df_iq2_warps_ && pair_ffn_ && graph && !profile_ffn_)
                graph_last_pos_ = muse::graph_last_position(prop.name, graph);
            pair_attention_ = graph_last_pos_ && df_iq2_warps_ == 8 &&
                              !std::strcmp(prop.name, "NVIDIA GeForce RTX 5060 Ti");
            // On 3090 and GB10 only the graph uses shared keys for short prefixes.
            share_short_prefix_ = measured_warps == 1 || measured_warps == 8 || graph_last_pos_;
            share_long_prefix_ = measured_warps != 0;
        }
#endif
    }
    if (const char* mode = std::getenv("STRATA_MUSE_IQ2_DECODE"); df_iq2_warps_ || (mode && !std::strcmp(mode, "1"))) {
        if (n_layer_ != 52 || blocks_.size() != 52 || !gpu_mmvq_ ||
            (host_ffn_ && (cpu_ffn_ || !repeat_tree_ || resident_ < 50)) ||
            !kernels::native_mmvq_multi_exact() ||
            (!df_iq2_warps_ && (assistant_ || opt_.window != (repeat_tree_ ? 4 : 1))) ||
            opt_.dump || !opt_.dense_requant.empty() || std::getenv("STRATA_MUSE_PI256"))
            throw std::runtime_error("Muse IQ2 decode needs CUDA MMVQ, at least 50 GPU FFNs and a compatible window");
        auto check = [](const Dev& w, int in, int out) {
            if (!w.p || !muse::iq2(w.type) || w.scale != 1.f ||
                w.n_in != in || w.n_out != out)
                throw std::runtime_error("Muse IQ2 decode needs unmodified IQ2_XXS, IQ2_XS or IQ2_S weights");
        };
        for (int il = 0; il < n_layer_; ++il) {
            const auto& b = blocks_[il];
            check(b.wq, n_embd_, 4096);
            check(gates_[il], n_embd_, 4096);
            // GSQ-RCO also uses IQ3_S here. Leave it in GGUF for project().
            if (muse::iq2(b.wo.type)) check(b.wo, 4096, n_embd_);
            check(b.ffn_gate, n_embd_, n_ff_);
            check(b.ffn_up, n_embd_, n_ff_);
            check(b.ffn_down, n_ff_, n_embd_);
        }
        iq2_decode_ = true;
        std::fprintf(stderr, "Muse IQ2 decode enabled, in-place attention and FFN layout\n");
        if (df_iq2_warps_)
            std::fprintf(stderr, "Muse DFlash2 packed verification, 8 rows, IQ2_XXS warps %d%s%s\n",
                         int(df_iq2_warps_), share_short_prefix_ || share_long_prefix_ ? ", shared prefix keys" : "",
                         pair_ffn_ ? ", paired FFN (4 warps)" : "");
        else if (pair_ffn_)
            std::fprintf(stderr, "Muse repeat IQ2_XXS paired FFN (4 warps), 1-4 rows\n");
    }
    if (repeat_tree_ && !iq2_decode_) throw std::runtime_error("Muse repeat tree needs STRATA_MUSE_IQ2_DECODE=1");
    const char* fixed = std::getenv("STRATA_MUSE_PI_FIXED_PCT");
    const char* per_layer = std::getenv("STRATA_MUSE_PI_LAYER_PCT");
    if (fixed || per_layer) {
        if (!split_requested() || std::getenv("STRATA_MUSE_PI_REPLAY") || (fixed && per_layer))
            throw std::runtime_error("Muse quotas require one live PI256 split policy");
        if (fixed) {
            for (int p : {25, 40, 50}) if (std::to_string(p) == fixed) std::fill_n(pi_fixed_pct_,52,p);
            if (!pi_fixed_pct_[0]) throw std::runtime_error("Muse fixed sparsity must be 25, 40 or 50");
            std::fprintf(stderr,"Muse live PI256 fixed %d%%, protected GPU rows\n",pi_fixed_pct_[0]);
        } else {
            // Each quota is a percentage of all neurons, including the protected rows.
            for (int il=0;il<52;++il) {
                if (per_layer[0]<'1' || per_layer[0]>'6' || per_layer[1]<'0' || per_layer[1]>'9' ||
                    per_layer[2] != (il==51 ? '\0' : ','))
                    throw std::runtime_error("Expected 52 comma-separated Muse quotas");
                const int pct=10*(per_layer[0]-'0')+(per_layer[1]-'0');
                if (pct>60 || pct%5) throw std::runtime_error("Muse quotas require 10 to 60 in steps of 5");
                pi_fixed_pct_[il]=pct;
                if (il<51) per_layer+=3;
            }
            std::fprintf(stderr,"Muse live PI256 per layer %s\n",std::getenv("STRATA_MUSE_PI_LAYER_PCT"));
        }
    }
    if (const char* dir = std::getenv("STRATA_MUSE_PI256"); dir && *dir) load_pi(dir);
    else if (split_requested()) throw std::runtime_error("Muse split needs STRATA_MUSE_PI256");
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    if (const char* order=std::getenv("STRATA_MUSE_PI_REPLAY")) plan_replay(order);
#endif
#endif
    if (!assistant_) return;
    const auto& file = *assistant_;
    const auto need = [](bool ok, const std::string& field) {
        if (!ok) throw std::runtime_error("Muse Glimmer DFlash2: incompatible " + field);
    };
    const auto get = [&](const std::string& name) -> const MetaValue& {
        const auto* v = file.get(name);
        need(v != nullptr, name);
        return *v;
    };
    need(get("general.architecture").s == "dflash", "architecture");
    const auto field = [&](const char* key) -> const MetaValue& { return get(std::string("dflash.") + key); };
    const auto expect = [&](const char* key, uint64_t value) { need(field(key).u == value, key); };
    const int e = n_embd_, ff = n_ff_;
    expect("embedding_length", e);
    expect("feed_forward_length", ff);
    expect("attention.key_length", 128);
    expect("attention.value_length", 128);
    expect("attention.causal", 0);
    expect("conv_kernel_size", 2);
    expect("conv_group_size", 16);
    expect("selector_rank", 256);
    expect("selector_top_k", 16);
    expect("block_size", 16);
    expect("block_count", 5);
    expect("attention.head_count", n_head_);
    expect("attention.head_count_kv", n_head_ / 4);
    need(n_head_ % 4 == 0 && n_head_ <= 32 && dim_swa_ == 128 && n_vocab_ >= 16, "target dimensions");
    draft_heads_ = n_head_;
    draft_kv_ = n_head_ / 4;
    draft_theta_ = field("rope.freq_base").f;
    draft_eps_ = field("attention.layer_norm_rms_epsilon").f;
    need(draft_theta_ > 0 && draft_eps_ > 0 && std::isfinite(draft_theta_) && std::isfinite(draft_eps_), "norm or RoPE");
    expect("attention.sliding_window", window_);
    draft_window_ = window_;
    need(draft_window_ > 1 && draft_window_ <= 2048, "window");
    draft_ring_ = draft_window_ + max_block;
    const auto& pattern = field("attention.sliding_window_pattern").items;
    need(pattern.size() == 5 && std::all_of(pattern.begin(), pattern.end(), [](const auto& v) { return v.u == 1; }),
         "sliding layers");
    const auto mask = get("tokenizer.ggml.mask_token_id").u;
    need(mask < uint64_t(n_vocab_), "mask token");
    mask_id_ = int(mask);
    // GGUF records layer inputs. The original Transformers configuration numbers layer outputs.
    for (const auto& layer : field("target_layers").items) {
        need(layer.u > 0 && layer.u < uint64_t(n_layer_) &&
             (taps_.empty() || layer.u > uint64_t(taps_.back())), "target layers");
        taps_.push_back(int(layer.u));
    }
    need(taps_.size() == 5, "feature count");
    const auto copy = [&](const std::string& key, uint32_t type, int in, int out) {
        const auto* t = file.find(key);
        need(t && !t->shape.empty() && t->shape[0] == uint64_t(in) &&
             t->elements() == uint64_t(in) * out && t->type == type, key);
        const size_t bytes = file.payload(*t);
        void* p = dmalloc(bytes, "Muse DFlash2");
        ck(cudaMemcpy(p, file.data(*t), bytes, cudaMemcpyHostToDevice), "Muse DFlash2 weights");
        return Dev{p, type, in, out};
    };
    const auto mat = [&](const std::string& key, int in, int out) {
        return copy(key + ".weight", kTypeQ4_0, in, out);
    };
    const auto norm = [&](const std::string& key, int width) {
        return fp(copy(key + ".weight", kTypeF32, width, 1));
    };
    fusion_ = mat("fc", 5 * e, e);
    enc_norm_ = norm("enc.output_norm", e);
    final_norm_ = norm("output_norm", e);
    selector_ = mat("selector_hidden", e, 256);
    prev_ = mat("selector_predecessor", 256, n_vocab_);
    next_code_ = mat("selector_successor", 256, n_vocab_);
    const int q = 128 * draft_heads_, kv = 128 * draft_kv_;
    draft_layers_.resize(5);
    for (int i = 0; i < 5; ++i) {
        DraftLayer& l = draft_layers_[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        l.q = mat(b + "attn_q", e, q);
        l.k = mat(b + "attn_k", e, kv);
        l.v = mat(b + "attn_v", e, kv);
        l.out = mat(b + "attn_output", q, e);
        l.gate = mat(b + "ffn_gate", e, ff);
        l.up = mat(b + "ffn_up", e, ff);
        l.down = mat(b + "ffn_down", ff, e);
        l.attn_norm = norm(b + "attn_norm", e);
        l.ffn_norm = norm(b + "ffn_norm", e);
        l.q_norm = norm(b + "attn_q_norm", 128);
        l.k_norm = norm(b + "attn_k_norm", 128);
        l.attn_proj = mat(b + "attn_conv_proj", e, e / 4);
        l.ffn_proj = mat(b + "ffn_conv_proj", e, e / 4);
        l.attn_base = fp(copy(b + "attn_conv_base", kTypeF32, e, 4));
        l.ffn_base = fp(copy(b + "ffn_conv_base", kTypeF32, e, 4));
        const size_t bytes = size_t(draft_ring_) * kv * sizeof(uint16_t);
        l.keys = static_cast<uint16_t*>(dmalloc(bytes, "Muse draft keys"));
        l.values = static_cast<uint16_t*>(dmalloc(bytes, "Muse draft values"));
        l.tags = static_cast<long long*>(dmalloc(draft_ring_ * sizeof(long long), "Muse draft positions"));
        ck(cudaMemset(l.tags, 0xff, draft_ring_ * sizeof(long long)), "Muse draft tags");
    }
    host_row_ = static_cast<float*>(hmalloc(e * sizeof(float), "Muse draft input"));
    mask_ = static_cast<float*>(dmalloc(e * sizeof(float), "Muse mask"));
    input(mask_id_, -1, host_row_);
    ck(cudaMemcpy(mask_, host_row_, e * sizeof(float), cudaMemcpyHostToDevice), "Muse mask");
#if defined(STRATA_MUSE_CUDA)
    load_tree(std::getenv("STRATA_MUSE_TREE_WEIGHTS"));
#endif
    assistant_.reset();
    std::fprintf(stderr, "strata-poly: Muse DFlash2 Q4_0, 5 taps, window %d, up to %d guesses\n",
                 draft_window_, opt_.window - 1);
}

int MuseGlimmer::widest() const {
    // Includes the fusion projection's concatenated input for Engine's quantization workspace.
    return std::max(Gemma4::widest(), own_blocks() ? 5 * n_embd_ : 0);
}

void MuseGlimmer::assign_scratch() {
    Gemma4::assign_scratch();
#if defined(STRATA_GPU_METAL)
    if (grid_enabled_) packed_x_ = fbuf(muse_tile_bytes(std::max({widest(), n_ff_, n_embd_})) / sizeof(float));
#else
    if (gpu_mmvq_ || overlap_pct_) gpu_codes_ = fbuf(muse::mmvq_scratch_bytes(std::max(n_ff_, n_embd_), max_block) / sizeof(float));
    if (host_ffn_ && !cpu_ffn_ && resident_ < n_layer_)
        ffn_stage_ = reinterpret_cast<uint8_t*>(fbuf((spread_ ? 3 : 2) * matrix_bytes_ / sizeof(float)));
#endif
    if (prompt_mm_) {
        const int width = std::max({widest(), n_embd_, n_ff_});
        prompt_x_ = fbuf((Mmq::q8_bytes(rows_, width) + sizeof(float) - 1) / sizeof(float));
    }
    if (!own_blocks()) return;
    const size_t n = rows_, b = opt_.window;
    features_ = fbuf(n * n_embd_ * 5);
    dk_ = fbuf(n * draft_kv_ * 128);
    dv_ = fbuf(n * draft_kv_ * 128);
    dq_ = fbuf(b * draft_heads_ * 128);
    da_ = fbuf(b * draft_heads_ * 128);
    dynamic_ = fbuf(b * n_embd_ / 4);
    part_ = fbuf(ds_attend_floats(draft_kv_));
    draft_logits_ = fbuf(b * n_vocab_);
    projected_ = fbuf(b * 256);
    scores_ = fbuf(b * 16);
    partial_scores_ = fbuf(b * 16 * kDs2TopKSplits);
    indices_ = reinterpret_cast<int32_t*>(fbuf(b * 16));
    partial_indices_ = reinterpret_cast<int32_t*>(fbuf(b * 16 * kDs2TopKSplits));
    draft_picks_ = reinterpret_cast<Likeliest*>(fbuf(b * 2));
}

void MuseGlimmer::capture(int il, int n) {
    for (size_t t = 0; t < taps_.size(); ++t) {
        if (taps_[t] != il) continue;
        // The Metal 2D copy shim issues one blit per token. Copy all rows in one dispatch.
        DFlash2Drafter::tap_copy_rows(r_, n_embd_, features_ + t * n_embd_, int64_t(taps_.size()) * n_embd_,
                                     n_embd_, n, st_);
        return;
    }
}

// The verified prefix overwrites speculative rows. Extra cells in the ring keep
// the previous window intact even if all guesses are rejected.
void MuseGlimmer::encode(int n) {
    project(fusion_, features_, xn_, n);
    rms_norm(xn_, enc_norm_, cur_, n_embd_, n, draft_eps_, st_);
    const int skip = std::max(0, n - draft_window_);
    const DsPos pos{nullptr, pos_ + skip};
    const size_t offset = size_t(skip) * draft_kv_ * 128;
    for (auto& l : draft_layers_) {
        project(l.k, cur_, dk_, n, nullptr, &l.v, dv_);
        ds_rope(dk_ + offset, draft_kv_, n - skip, l.k_norm, draft_eps_, draft_theta_, pos,
                l.keys, draft_ring_, dv_ + offset, l.values, st_, l.tags);
    }
}

void MuseGlimmer::guess_block(int32_t token) {
    const int staged = staged_rows_;
    staged_rows_ = 0;
    tree_ready_ = false;
    block_n_ = 0;
    const int b = int(std::min<int64_t>(opt_.window, opt_.max_context - pos_));
    if (b < 2 || !own_blocks() || pos_ < 1) return;
    const int e = n_embd_, nd = b - 1;
    const DsPos pos{nullptr, pos_};
    // Unlike the target, the draft starts with the unnormalized embedding.
    input(token, pos_, host_row_);
    ck(cudaMemcpyAsync(mlp_, host_row_, e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "Muse anchor");
    ds2_block_in(mlp_, mask_, e, b, st_);
    const auto conv = [&](const float* base, int side) {
        ds2_conv(xn_, dynamic_, e / 4, base, side, 2, 16, e, b, side ? mlp_ : nullptr, side ? mlp_ : cur_, st_);
    };
    for (auto& l : draft_layers_) {
        rms_norm(mlp_, l.attn_norm, xn_, e, b, draft_eps_, st_);
        project(l.attn_proj, xn_, dynamic_, b);
        conv(l.attn_base, 0);
        kernels::native_quantize_q8_1(cur_, xq_, b * e, 1, st_);
        project(l.q, cur_, dq_, b, xq_);
        project(l.k, cur_, dk_, b, xq_, &l.v, dv_);
        ds_rope(dq_, draft_heads_, b, l.q_norm, draft_eps_, draft_theta_, pos, nullptr, 0, nullptr, nullptr, st_);
        ds_rope(dk_, draft_kv_, b, l.k_norm, draft_eps_, draft_theta_, pos, l.keys, draft_ring_, dv_, l.values, st_, l.tags);
        ds_attend(dq_, l.keys, l.values, l.tags, draft_ring_, pos, draft_window_ - 1, b, draft_heads_,
                  draft_kv_, 1.f / std::sqrt(128.f), part_, da_, st_);
        project(l.out, da_, xn_, b);
        conv(l.attn_base, 1);
        rms_norm(mlp_, l.ffn_norm, xn_, e, b, draft_eps_, st_);
        project(l.ffn_proj, xn_, dynamic_, b);
        conv(l.ffn_base, 0);
        project(l.gate, cur_, g_, b, nullptr, &l.up, u_);
        swiglu_clamp(g_, u_, h_, b * n_ff_, INFINITY, st_);
        project(l.down, h_, xn_, b);
        conv(l.ffn_base, 1);
    }
    rms_norm(mlp_ + e, final_norm_, xn_, e, nd, draft_eps_, st_);
    lin(output_, xn_, draft_logits_, nd);
    lin(selector_, xn_, projected_, nd);
    ds2_topk(draft_logits_, n_vocab_, n_vocab_, nd, indices_, scores_, partial_indices_, partial_scores_, st_);
    muse_select_q4(indices_, scores_, projected_, prev_.p, next_code_.p, token, nd, n_vocab_, draft_picks_, st_);
    if (staged && nd == 7) {
        // The selector reuses draft_logits_ after top-k and the linear picks.
        // Both device-to-host copies complete at the existing draft fence.
        queue_tree(staged, staged_prompt_, token);
        tree_ready_ = true;
    }
    ck(cudaMemcpyAsync(h_block_, draft_picks_, nd * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "Muse guesses");
    sync_st("Muse DFlash2");
    block_n_ = nd;
}

}  // namespace strata::poly

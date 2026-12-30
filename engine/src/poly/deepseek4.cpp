// src/poly/deepseek4.cpp - DeepSeek V4's layers.  The reference for the math is llama.cpp's deepseek4 graph
// (src/models/deepseek4.cpp) and its compressed caches (src/llama-kv-cache-dsv4.cpp).
#include "deepseek4.hpp"

#include "runtime.hpp"
#include "dsv41_kernels.hpp"
#include "dsv41_groups.hpp"
#include "dsv41_memory_plan.hpp"
#include "dsv41_schedule.hpp"
#ifdef STRATA_DS41_R2_CUDA
#include "dsv41_adapt.hpp"
#include <filesystem>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#endif
#include "strata/core/conversation_memory.hpp"
#include <exception>
#include <thread>
#ifdef STRATA_DS41_R2_CUDA
#include "strata/kernels/quantize_act.hpp"
#endif
#include "dsv41_prefill_batch.hpp"
#include "gguf_types.hpp"
#include "gguf_vocab.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "strata/quant/types.hpp"

#include <algorithm>
#include <fstream>
#include <array>
#include <chrono>
#include <cmath>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kHc = 4;   // what kernels.cu is written for; checked at load
constexpr size_t kScoreBytes = size_t(128) << 20;   // a prompt batch's indexer scores at most
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr uint32_t kTypeI32 = 26;
constexpr float kPi = 3.14159265358979323846f;

// The arguments of ggml's rope_ext as the deepseek4 graph gives them, and its rope_yarn_corr_dims().
Rope make_rope(float base, int n_rot, float freq_scale, float ext_factor, int n_ctx_orig, float beta_fast,
               float beta_slow) {
    Rope r;
    r.theta_scale = powf(base, -2.0f / (float) n_rot);
    r.freq_scale = freq_scale;
    r.ext_factor = ext_factor;
    r.attn_factor = ext_factor == 0.0f ? 1.0f : 1.0f / (1.0f + 0.1f * logf(1.0f / freq_scale));
    const auto corr = [&](float rot) {
        return (float) n_rot * logf((float) n_ctx_orig / (rot * 2 * kPi)) / (2 * logf(base));
    };
    r.corr0 = std::max(0.0f, floorf(corr(beta_fast)));
    r.corr1 = std::min((float) (n_rot - 1), ceilf(corr(beta_slow)));
    return r;
}

// The positions [pos - keep, pos) as runs of a ring's rows: f(the run's first slot among the keep, its first ring
// row, its rows).  A position before the sequence's start has no run.
template <class F>
void ring_runs(int64_t pos, int keep, int ring, F&& f) {
    for (int64_t p = std::max<int64_t>(0, pos - keep); p < pos;) {
        const int64_t at = p % ring, m = std::min<int64_t>(pos - p, ring - at);
        f((size_t) (p - (pos - keep)), (size_t) at, (size_t) m);
        p += m;
    }
}

}  // namespace

void DeepSeek4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    hc_head_fn_ = hc_head_scale_ = hc_head_base_ = Dev{};
}

int DeepSeek4::streams() const { return kHc; }

// The routed experts' sum goes back into the residual streams.
void DeepSeek4::layer_tail(Layer&, int, int n) { hc_post(fo_, hcw_, r_, n_embd_, n, st_); }

// The weights a layer's head mixes the streams with are the ones its tail puts the experts' sum back with.
void DeepSeek4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    hcw_ += by * (kHc + kHc * kHc);
    if (v41_) {
        attn_pre_ += by * kHc;
        ffn_pre_ += by * kHc;
    }
    // Scalar verification visits all tokens of a layer before the next
    // layer reuses their selection. Keep each token's staged KV and L20 picks.
    if (long41_) {
        stage41_ += by * idx_top_k_ * head_dim_;
        slots_ += by * idx_top_k_;
        if (shortlist_) {
            shortlist_ += by * Ds41IndexLayout::blocks;
            short_keys_ += by * Ds41IndexLayout::candidates * idx_dim_;
        }
    }
}

// The model's output for `rows` tokens from row `first` of the call: the streams mixed by their own weights, normed.
void DeepSeek4::output_rows(int first, int rows, float* h) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (v41_) {
        dsv41_read(r_ + (size_t) first * kHc * n_embd_, ffn_pre_ + first * kHc, cur_, n_embd_, rows, st_);
    } else
#endif
    {
        hc_head(r_ + (size_t) first * kHc * n_embd_, fp(hc_head_fn_), fp(hc_head_scale_), fp(hc_head_base_),
                mix_, cur_, n_embd_, rows, rms_eps_, hc_eps_, st_);
    }
    rms_norm(cur_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void DeepSeek4::load_geometry() {
    check_tu_abi("deepseek4");
    load_shape();
    v41_ = gg_->get("general.architecture")->s == "deepseek41";
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    n_head_ = shape_i("attention.head_count");
    head_dim_ = shape_i("attention.key_length");
    n_rot_ = shape_i("rope.dimension_count");
    window_ = shape_i("attention.sliding_window");
    q_rank_ = shape_i("attention.q_lora_rank");
    o_groups_ = shape_i("attention.output_group_count");
    o_rank_ = shape_i("attention.output_lora_rank");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    sinkhorn_ = shape_i("hyper_connection.sinkhorn_iterations");
    hc_eps_ = shape_f("hyper_connection.epsilon");
    hash_layers_ = shape_i("hash_layer_count");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 4");
    need(shape_i("attention.head_count_kv") == 1, "more than one key head");
    need(shape_i("attention.value_length") == head_dim_, "the values are not as long as the keys");
    need(shape_i("expert_gating_func") == 4, "the expert gate is not sqrt(softplus)");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(head_dim_ % 2 == 0 && head_dim_ <= 2048 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_ && n_rot_ <= idx_dim_,
         "bad attention.key_length or rope.dimension_count");
    need(idx_dim_ == 128 && idx_heads_ > 0 && idx_top_k_ > 0, "the indexer's keys are not 128 values");
    need(o_groups_ > 0 && n_head_ % o_groups_ == 0 && window_ > 0, "bad attention.output_group_count or window");

    const MetaValue* ratios = find("attention.compress_ratios");
    need(ratios && ratios->type == MetaType::ARRAY && (int) ratios->items.size() >= n_layer_,
         "attention.compress_ratios has no value for every layer");
    ratio_.assign((size_t) n_layer_, 0);
    for (int il = 0; il < n_layer_; ++il) {
        const int r = (int) ratios->items[(size_t) il].u;
        need(v41_ ? (r >= 0 && r <= 2) : (r == 0 || r == 4 || r == 128), "unsupported attention compression");
        ratio_[(size_t) il] = r;
    }

    if (v41_) geometry41();

    // The window layers turn by rope.freq_base alone.  The compressed ones, their compressed rows and the indexer
    // turn by the compressor's base with the file's YaRN scaling.
    rope_raw_ = make_rope(shape_f("rope.freq_base"), n_rot_, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    const MetaValue* kind = find("rope.scaling.type");
    const MetaValue* factor = find("rope.scaling.factor");
    const MetaValue* orig = find("rope.scaling.original_context_length");
    const MetaValue* fast = find("rope.scaling.yarn_beta_fast");
    const MetaValue* slow = find("rope.scaling.yarn_beta_slow");
    const bool yarn_on = kind && kind->s == "yarn";
    const float freq_scale = factor && factor->f > 0 ? (float) (1.0 / factor->f) : 1.0f;
    rope_comp_ = make_rope(shape_f("attention.compress_rope_freq_base"), n_rot_, freq_scale, yarn_on ? 1.0f : 0.0f,
                           orig ? (int) orig->u : 0, fast ? (float) fast->f : 32.0f, slow ? (float) slow->f : 1.0f);

    clamp_exp_ = clamp_limits(find("swiglu_clamp_exp"), n_layer_);
    clamp_shexp_ = find("swiglu_clamp_shexp") ? clamp_limits(find("swiglu_clamp_shexp"), n_layer_) : clamp_exp_;
}

// Only the first 64 elements of a large GGUF array are retained in MetaValue.
// Read the compact I32 map from the first shard without copying the vocabulary.
static std::vector<int32_t> engram_map(const Shards& model, int vocab) {
    // Shards::views() omits the metadata-only shard in the Atomic 7-file pack.
    detail::FileVocabSource src(model.paths().front());
    uint64_t count;
    if (!src.skip_bytes(16) || !detail::read_pod(src, count) || count > src.remaining() / 12)
        throw std::runtime_error("deepseek41: invalid metadata directory");
    for (uint64_t i = 0; i < count; ++i) {
        std::string key;
        uint32_t type;
        if (!detail::read_string(src, key, 65536) || !detail::read_pod(src, type)) break;
        if (key == "deepseek41.engram.token_map") {
            uint32_t elem;
            uint64_t len;
            if (type != detail::kGgufArray || !detail::read_pod(src, elem) || elem != detail::kGgufI32 ||
                !detail::read_pod(src, len) || len != (uint64_t) vocab) break;
            std::vector<int32_t> map((size_t) vocab);
            if (!src.read_bytes(map.data(), map.size() * sizeof(int32_t))) break;
            for (int32_t v : map)
                if (v < -1 || v >= vocab) throw std::runtime_error("deepseek41: invalid Engram token");
            return map;
        }
        if (!detail::skip_value(src, type)) break;
    }
    throw std::runtime_error("deepseek41: missing or invalid Engram token map");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
// The partial mode keeps the verification policy and DSpark footprint of
// the 64-row release control. Value "1" still stages all 40 pairs.
static bool ds41_partial_attention() {
#ifdef STRATA_DS41_R2_CUDA
    static const bool partial = [] {
        const char* mode = std::getenv("STRATA_POLY_DS41_ATTN_STREAM");
        return mode && !std::strcmp(mode, "12");
    }();
    return partial || ds41_budget::active.staged_attention == 12;
#else
    return false;
#endif
}

#include "dsv41_dspark.inc"
#include "dsv41_hybrid.inc"
#include "dsv41_preload.inc"

// DS41 1214 only. Each of these Q5_K matrices is 27.5 MiB. Keep
// layer-specific host storage but just two stable pairs on the GPU. CUDA
// graphs reference the same addresses on replay as during capture.
struct Dsv41Attention {
    static constexpr size_t matrix = size_t(1280) * 32768 / 256 * 176;
    static constexpr size_t step = matrix + kTail;
    static constexpr size_t pair = 2 * step;
    static constexpr int layers = 40;
    // Alternate the two slots across layers 2, 5, ..., 35. The two
    // intervening resident layers leave time for the next pair to arrive.
    static constexpr int first = 2, gap = 3, staged = 12;
    static constexpr int last = first + (staged - 1) * gap;
    static_assert(last < layers && (gap & 1) && !(staged & 1));
    const bool partial = ds41_partial_attention();
    bool streams(int il) const {
        return !partial || (il >= first && il <= last && (il - first) % gap == 0);
    }
    size_t copies = 0;
    uint8_t* src[layers]{};
    uint8_t* dst = nullptr;
    Ds41Stream dma;
    Ds41Event ready[2], consumed;
    int loaded[2] = {-1, -1};
    int active = -1;

    ~Dsv41Attention() {
        // A final look-ahead can still be reading pinned input on unwind.
        if (dma.p) cudaStreamSynchronize(dma.p);
        if (partial)
            std::fprintf(stderr, "strata-poly: DS41_ATTN_TOTAL copies=%zu bytes=%zu\n", copies, copies * pair);
    }
    void copy(int il) {
        const int slot = il & 1;
        if (loaded[slot] == il) return;
        if (!src[il]) throw std::logic_error("DS41 missing attention pair");
        ck(cudaMemcpyAsync(dst + slot * pair, src[il], pair, cudaMemcpyHostToDevice, dma.p),
           "DS41 prefetch attention");
        ready[slot].record(dma.p);
        loaded[slot] = il;
        ++copies;
        if (auto* g = Dsv41Groups::current) g->attention_bytes += pair;
    }
    void prepare(int il, cudaStream_t compute) {
        if (active == il) return;
        if (!streams(il)) {
            // Start the first transfer outside graph capture. Later passes
            // normally find this pair prefetched by layer 35.
            if (il == 0 && loaded[first & 1] != first) {
                consumed.record(compute);
                ck(cudaStreamWaitEvent(dma.p, consumed.p, 0), "DS41 first attention reuse");
                copy(first);
            }
            active = il;
            return;
        }
        // Only overwrite a slot after all prior readers on the compute
        // stream have finished. The copy of the NEXT layer doesn't block
        // the current one. A jump or a cancelled window may miss both.
        consumed.record(compute);
        ck(cudaStreamWaitEvent(dma.p, consumed.p, 0), "DS41 attention reuse");
        copy(il);
        ck(cudaStreamWaitEvent(compute, ready[il & 1].p, 0), "DS41 attention ready");
        copy(partial ? (il == last ? first : il + gap) : (il + 1) % layers);
        active = il;
    }
};

// The hook runs outside the graph on every replay of an eval layer.
void DeepSeek4::prefetch_layer(int il, int) {
    if (attn_stage_) attn_stage_->prepare(il, cs(st_));
}

Dev DeepSeek4::attention_weight(int il, const char* name, int in, int out, int part) {
    using A = Dsv41Attention;
    const auto* t = tensor(il, name);
    constexpr uint32_t type = uint32_t(strata::quant::Type::Q5_K);
    if (!t || t->type != type || t->shape.size() != 2 || t->shape[0] != uint64_t(in) ||
        t->shape[1] != uint64_t(out) || home(*t).payload(*t) != A::matrix ||
        !kernels::native_mmvq_supported(int(type)))
        throw std::invalid_argument("DS41 attention staging requires the 1214 Q5_K projections");
    Dev d{nullptr, type, in, out};
    if (!dense_) return d;  // sizing pass excludes both weights
    auto& a = *attn_stage_;
    if (!a.dst) {
        a.dst = static_cast<uint8_t*>(dmalloc(2 * A::pair, "DS41 attention buffers"));
        std::fprintf(stderr,
            "strata-poly: DS41_ATTN_INIT layers=%d pinned_bytes=%zu device_bytes=%zu pair_bytes=%zu\n",
            a.partial ? A::staged : A::layers, (a.partial ? A::staged : A::layers) * A::pair,
            2 * A::pair, A::pair);
    }
    if (!a.src[il]) a.src[il] = static_cast<uint8_t*>(hmalloc(A::pair, "DS41 pinned attention"));
    auto* p = a.src[il] + part * A::step;
    std::memcpy(p, home(*t).data(*t), A::matrix);
    std::memset(p + A::matrix, 0, kTail);
    d.p = a.dst + (il & 1) * A::pair + part * A::step;
    mats_.push_back(d);  // preserve the same dense scratch requirements
    return d;
}
#endif

#ifdef STRATA_DS41_R2_CUDA
// Pure file-cache warming. No staging buffer is used by inference. The
// jthreads belong to the engine and stop before its model mappings go away.
void DeepSeek4::warm_host() {
    const auto plan = ds41_budget::active;
    const char* draft = std::getenv("STRATA_POLY_DS41_DSPARK");
    if (!plan || !draft || !*draft || !host_readers_.empty()) return;
    constexpr uint64_t margin = 512 * ds41_budget::MiB;
    const auto available = Dsv41Memory::cache_available(strata::core::available_host_bytes().value_or(0));
    if (available <= plan.reserve + margin) return;
    auto room = std::min<uint64_t>(available - plan.reserve - margin, plan.experts);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(draft, ec)) return;
    const auto draft_bytes = std::filesystem::file_size(draft, ec);
    if (ec || !draft_bytes || draft_bytes > room) return;
    room -= draft_bytes;
    const auto views = gg_->views();
    const auto& paths = gg_->paths();
    // The seven-part 1214 pack stores the sparse Engram table by itself.
    // Never sweep its 110 GB of hashed rows. Unknown layouts get draft only.
    bool all = Dsv41Groups::enabled("STRATA_POLY_DS41_WARM_EXPERTS") &&
               views.size() == 7 && gg_->place(eg_table_).first == 2;
    if (all) {
        for (size_t i = 3; i < views.size(); ++i) {
            if (!views[i].first || views[i].second > room) { all = false; break; }
            room -= views[i].second;
        }
    }
    const auto floor = plan.reserve + margin;
    const auto read_file = [floor](std::stop_token stop, std::string path,
                                   uint64_t length, const uint8_t* mapping, int part) {
        try {
            std::ifstream input(path, std::ios::binary);
            constexpr size_t chunk = 2 << 20;
            std::vector<char> buffer(chunk);
            uint64_t pos = 0, fetched = 0, cursor = 0;
            const auto t0 = SparkClock::now();
            while (input && pos < length && !stop.stop_requested()) {
                if (pos % (256 << 20) == 0 &&
                    Dsv41Memory::cache_available(strata::core::available_host_bytes().value_or(0)) < floor) break;
                const size_t size = std::min<uint64_t>(chunk, length - pos);
                // A warm restart should not copy the entire cache through RAM.
                if (!mapping || !Dsv41Memory::in_working_set(mapping + pos, size)) {
                    if (cursor != pos) input.seekg(pos);
                    input.read(buffer.data(), size);
                    if (size_t(input.gcount()) != size) break;
                    fetched += size; cursor = pos + size;
                }
                pos += size;
            }
            std::fprintf(stderr, "DS41_HOST_READ part=%d scanned=%llu read=%llu ms=%.2f\n",
                         part, (unsigned long long)pos, (unsigned long long)fetched, spark_elapsed(t0));
        } catch (...) {
            std::fprintf(stderr, "DS41_HOST_READ part=%d interrupted=1\n", part);
        }
    };
    try {
        host_readers_.emplace_back(read_file, std::string(draft), draft_bytes, nullptr, 0);
        if (all) {
            for (size_t i = 3; i < views.size(); ++i)
                host_readers_.emplace_back(read_file, paths[i], views[i].second, views[i].first, int(i+1));
        }
    } catch (const std::exception&) {
        // Reader creation is optional. Missing pages use the normal mapped path.
    }
    std::fprintf(stderr, "DS41_HOST_READ readers=%zu reserve=%llu\n",
                 host_readers_.size(), (unsigned long long)floor);
}
#endif

void DeepSeek4::geometry41() {
    // Persistent DSpark also needs index keys and the replay tape below 513.
    // Short no-draft and single-prompt release runs retain their original path.
    const bool persistent = opt_.draft && Ds41PrefillBatch::long_spark(opt_.max_context);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    long41_ = persistent || (opt_.max_context > idx_top_k_ && Dsv41Groups::enabled("STRATA_POLY_DS41_LONG"));
#endif
    if (opt_.max_context < 16 || idx_top_k_ != 512 || (!long41_ && opt_.max_context > idx_top_k_))
        throw std::runtime_error("deepseek41: use --max-context 16..512 or opt into STRATA_POLY_DS41_LONG=1 on CUDA");
    const bool long_draft = long41_ && persistent && opt_.window == 6 && opt_.prompt_batch == Ds41PrefillBatch::rows &&
                            !opt_.pool_uncached && !opt_.gpu_experts;
    if (long41_) {
        const auto limit = std::min<int64_t>(Ds41IndexLayout::limit, meta_u("deepseek41.context_length", 0));
        if (opt_.max_context > limit)
            throw std::runtime_error("deepseek41: requested context " + std::to_string(opt_.max_context) +
                                     " exceeds GGUF/CUDA limit " + std::to_string(limit));
    }
    if (long41_ && (opt_.graphs || (!long_draft && (opt_.draft || opt_.prompt_batch > 32)) || opt_.prompt_batch < 1 ||
                    std::getenv("STRATA_POLY_DS41_REPLAY")))
        throw std::runtime_error("deepseek41: CUDA indexer needs --no-graphs, no STRATA_POLY_DS41_REPLAY and either "
                                 "--no-draft --prompt-batch 1..32 or persistent DSpark full/MICRO");
    if (split_ || opt_.batch || draft_ || !opt_.draft_model.empty())
        throw std::runtime_error("deepseek41: use one GPU, one sequence and no draft model");
    if (n_layer_ != 40 || n_embd_ != 5120 || n_vocab_ != 129280 || head_dim_ != 512 || n_head_ != 64 ||
        n_expert_ != 384 || n_used_ != 6 || hash_layers_ || shape_i("ple.ngram_size") != kOrders + 1 ||
        shape_i("ple.heads_per_ngram") != kHeads || shape_i("embedding_length_per_layer_input") != kCols)
        throw std::runtime_error("deepseek41: expected Flash 1214 text geometry");
    auto array = [&](const char* name, size_t count) {
        const MetaValue* a = meta_in(*gg_, name);
        if (!a || a->type != MetaType::ARRAY || (a->elem != MetaType::U64 && a->elem != MetaType::U32) ||
            a->count != count || a->items.size() != count)
            throw std::runtime_error(std::string("deepseek41: invalid ") + name);
        std::vector<uint64_t> out;
        for (auto& i : a->items) out.push_back(i.u);
        return out;
    };
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const bool stage = ds41_partial_attention() || ds41_budget::active.staged_attention == 40 ||
                       Dsv41Groups::enabled("STRATA_POLY_DS41_ATTN_STREAM");
    if (ds41_partial_attention() && !long_draft &&
        (!Ds41PrefillBatch::enabled() || !Dsv41Groups::enabled("STRATA_POLY_DS41_PREFILL_RELEASE") ||
         !Dsv41Groups::enabled("STRATA_POLY_DS41_DRAFT_CACHE") || opt_.prompt_batch != 64 ||
         opt_.max_context != 384 || opt_.pool_uncached || n_layer_ != Dsv41Attention::layers))
        throw std::invalid_argument("DS41 partial attention requires persistent DSpark or the 1214 single-prompt profile");
    const char* trunk = std::getenv("STRATA_POLY_DS41_TRUNK");
    if (trunk && *trunk && std::strcmp(trunk, "q5_k")) {
        if (stage) throw std::invalid_argument("DS41 trunk requantization requires resident attention");
        using Q = strata::quant::Type;
        ds41_attention_only_ = !std::strcmp(trunk, "attn_q4_k");
        if (ds41_attention_only_ || !std::strcmp(trunk, "q4_k")) guess_type_ = uint32_t(Q::Q4_K);
        else if (!std::strcmp(trunk, "q3_k")) guess_type_ = uint32_t(Q::Q3_K);
        else throw std::invalid_argument("STRATA_POLY_DS41_TRUNK expects q5_k, q4_k, q3_k or attn_q4_k");
        if (!kernels::native_mmvq_supported(int(guess_type_)))
            throw std::invalid_argument("DS41 target format needs native CUDA MMVQ");
        ds41_requant_ = true;
    }
    if (stage || ds41_requant_ || Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_TRIPLES")) {
        const auto* path = std::getenv("STRATA_POLY_DS41_DSPARK");
        if (!path || !*path || !opt_.draft || opt_.gpu_experts || opt_.window != 6 ||
            !Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_GU_HOT") ||
            !Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_GU") ||
            !Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_DOWN") ||
            !Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID"))
            throw std::invalid_argument("DS41 VRAM experiment needs DSpark and the mapped hot GU lane");
        if (stage) attn_stage_ = std::make_shared<Dsv41Attention>();
    }
#endif
    const auto src = array("attention.kv_source_layers", 4);
    if (long41_) {
        if (src != std::vector<uint64_t>{2, 8, 14, 20} || idx_heads_ != 32 || n_rot_ != 64 || window_ != 128 ||
            array("attention.indexer.source_layers", 8) != std::vector<uint64_t>{2, 8, 14, 20, 24, 28, 32, 36} ||
            shape_i("attention.indexer.candidate_source_layer") != 20 ||
            shape_i("attention.indexer.candidate_top_k_blocks") != Ds41IndexLayout::blocks ||
            shape_i("attention.indexer.candidate_block_size") != Ds41IndexLayout::block_size)
            throw std::runtime_error("deepseek41: expected the 1214 two-stage indexer");
        // The metadata also includes three draft layers after the 40 text layers.
        // Layers 37..39 share the L36 selection and the L20 cache.
        for (int l = 0; l < n_layer_; ++l)
            if (ratio_[l] != (l < 2 ? 0 : l < 20 ? 2 : 1))
                throw std::runtime_error("deepseek41: unexpected 1214 KV ratio");
    }
    int last = -1;
    size_t cursor = 0;
    sources_.assign(n_layer_, -1);
    for (int i = 0; i < n_layer_; ++i) {
        if (cursor < src.size() && src[cursor] == (size_t) i) {
            if (!ratio_[i]) throw std::runtime_error("deepseek41: uncompressed KV source");
            last = i;
            ++cursor;
        }
        if (!ratio_[i]) continue;
        if (last < 0 || ratio_[last] != ratio_[i]) throw std::runtime_error("deepseek41: missing KV source");
        sources_[i] = last;
    }
    if (cursor != src.size()) throw std::runtime_error("deepseek41: invalid KV source layers");

    const auto eg = array("ple.layers", 2);
    eg_index_.assign(n_layer_, -1);
    for (size_t j = 0; j < eg.size(); ++j) {
        if (eg[j] >= (size_t) n_layer_ || eg_index_[eg[j]] >= 0)
            throw std::runtime_error("deepseek41: invalid Engram layers");
        eg_index_[eg[j]] = (int) j;
    }
    eg_mul_ = array("ple.layer_multipliers", eg.size() * (kOrders + 1));
    eg_offset_ = array("ple.head_offsets", eg.size() * kOrders * kHeads);
    eg_mod_ = array("ple.head_vocab_sizes", eg_offset_.size());
    eg_map_ = engram_map(*gg_, n_vocab_);
    const int pad = shape_i("engram.pad_token_id");
    if (pad < 0 || pad >= n_vocab_ || eg_map_[pad] < 0) throw std::runtime_error("deepseek41: bad pad id");
    eg_pad_ = eg_map_[pad];
    eg_history_.assign(opt_.max_context, -1);

    const TensorInfo* t = gg_->find("per_layer_token_embd.weight");
    if (!t || t->shape.size() != 2 || t->shape[0] != kCols || !t->shape[1] ||
        !type_converts(t->type) || type_block_values(t->type) <= 0 || kCols % type_block_values(t->type))
        throw std::runtime_error("deepseek41: expected a supported per_layer_token_embd.weight matrix");
    for (size_t j = 0; j < eg_mod_.size(); ++j) {
        if (!eg_mod_[j] || eg_offset_[j] >= t->shape[1] || eg_mod_[j] > t->shape[1] - eg_offset_[j])
            throw std::runtime_error("deepseek41: out-of-range Engram table");
    }
    eg_stride_ = gg_->payload(*t) / t->shape[1];
    eg_table_ = gg_->data(*t);
    eg_type_ = t->type;
#ifdef STRATA_DS41_R2_CUDA
    if (long_draft && Dsv41Groups::enabled("STRATA_POLY_DS41_WARM_DRAFT")) warm_host();
#endif
#if defined(__linux__) && defined(STRATA_DS41_R2_CUDA)
    if (Dsv41Groups::enabled("STRATA_POLY_DS41_SPARSE_ENGRAM")) {
        // These hash lookups touch tiny, unrelated rows. Disable speculative
        // reads only on full pages of this mapped tensor, never its neighbours.
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page > 0) {
            const auto addr = reinterpret_cast<uintptr_t>(eg_table_);
            const auto begin = (addr + page - 1) / page * page;
            const auto end = (addr + gg_->payload(*t)) / page * page;
            if (end > begin) {
                const int rc = ::madvise(reinterpret_cast<void*>(begin), end - begin, MADV_RANDOM);
                std::fprintf(stderr, "DS41_SPARSE_ENGRAM bytes=%zu stride=%zu advice=%d\n",
                             size_t(end - begin), size_t(eg_stride_), rc);
            }
        }
    }
#endif
    if (!long41_)
        std::fprintf(stderr, "strata-poly: native deepseek41 text, %zu KV sources, full selection through %d, "
                             "%zu Engram layers, mapped row %zu bytes\n", src.size(), opt_.max_context, eg.size(), eg_stride_);
}

void DeepSeek4::begin_step(const int32_t* tokens, int n) {
    if (!v41_) return;
    if (rows_of_ || pos_ < 0 || n < 1 || pos_ + n > (int64_t) eg_history_.size())
        throw std::runtime_error("deepseek41: invalid sequence");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (spark_.file) {
        if (auto* g = Dsv41Groups::current; g && g->allow_hybrid) g->hybrid = spark_.hybrid.get();
        if (auto* mem = Dsv41Memory::active; mem && mem->owner == this) {
            static const bool prompt_gpu = Dsv41Groups::enabled("STRATA_POLY_DS41_PREFILL_HOT");
            mem->prompt_lane = (prompt_gpu || (Ds41Schedule::enabled() && ds41_sched.seeded)) &&
                               mem->phase == 0 ? spark_.hybrid.get() : nullptr;
        }
        // A new step overwrites any rejected suffix. Do not mix in cached turns for
        // which the three feature rows have not been captured by this process.
        if (pos_ > spark_.captured) throw std::runtime_error("DSpark needs an uncached text prompt");
        spark_.captured = int(pos_) + n;
        spark_.injected = std::min(spark_.injected, int(pos_));
    }
#endif
#ifdef STRATA_DS41_R2_CUDA
    static const bool parallel_rows = Dsv41Groups::enabled("STRATA_POLY_DS41_PARALLEL_ENGRAM");
    // History and diagnostic records stay in token order. Only the independent
    // reads and conversion of the selected rows can run on the expert pool.
    std::vector<size_t> rows;
    if (parallel_rows && workers_ && workers_->threads() > 1)
        rows.resize(size_t(n) * 2 * kOrders * kHeads);
#endif
    for (int t = 0; t < n; ++t) {
        const int64_t p = pos_ + t;
        if (tokens[t] < 0 || tokens[t] >= n_vocab_ || image_at(p))
            throw std::runtime_error("deepseek41: only text tokens are supported");
        eg_history_[p] = eg_map_[tokens[t]];
        uint64_t id[kOrders + 1];
        bool blocked = false;
        for (int k = 0; k <= kOrders; ++k) {
            blocked = blocked || p < k || eg_history_[p - k] < 0;
            id[k] = blocked ? eg_pad_ : eg_history_[p - k];
        }
        for (int e = 0; e < 2; ++e) {
            const uint64_t* mult = eg_mul_.data() + e * (kOrders + 1);
            uint64_t hash = id[0] * mult[0];
            float* dst = eg_host_ + (size_t) (e * n + t) * kWidth;
            for (int order = 0; order < kOrders; ++order) {
                hash ^= id[order + 1] * mult[order + 1];
                for (int h = 0; h < kHeads; ++h) {
                    const int col = (e * kOrders + order) * kHeads + h;
                    const size_t row = eg_offset_[col] + hash % eg_mod_[col];
#ifdef STRATA_DS41_R2_CUDA
                    if (!rows.empty()) rows[size_t(dst - eg_host_) / kCols] = row;
                    else
#endif
                        type_to_floats(eg_type_, eg_table_ + row * eg_stride_, dst, kCols);
                    dst += kCols;
                }
            }
        }
    }
#ifdef STRATA_DS41_R2_CUDA
    if (!rows.empty()) {
        workers_->run(int(rows.size()), [&](int i) {
            type_to_floats(eg_type_, eg_table_ + rows[i] * eg_stride_,
                           eg_host_ + size_t(i) * kCols, kCols);
        });
    }
#endif
    ck(cudaMemcpyAsync(eg_input_, eg_host_, (size_t) 2 * n * kWidth * sizeof(float), cudaMemcpyHostToDevice,
                       cs(st_)), "deepseek41 Engram rows");
}

void DeepSeek4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        if (attn_stage_ && attn_stage_->streams(il)) {
            if (!std::strcmp(n, "attn_q_b.weight")) return attention_weight(il, n, int(a), int(b), 0);
            if (!std::strcmp(n, "attn_output_b.weight")) return attention_weight(il, n, int(a), int(b), 1);
        }
#endif
        return upload(tensor(il, n), blk(il, n), a, b, kAnyMat);
    };
    const int n_mix = kHc * (2 + kHc);

    B.ratio = ratio_[(size_t) il];
    B.rope = B.ratio ? rope_comp_ : rope_raw_;
    L.fixed = true;   // the launches read the position on the card when recorded; head_key() numbers their sizes
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.hc_attn_fn = f32("hc_attn_fn.weight", kHc * n_embd_, n_mix);
    B.hc_attn_scale = f32("hc_attn_scale.weight", 3);
    B.hc_attn_base = f32("hc_attn_base.weight", n_mix);
    B.hc_ffn_fn = f32("hc_ffn_fn.weight", kHc * n_embd_, n_mix);
    B.hc_ffn_scale = f32("hc_ffn_scale.weight", 3);
    B.hc_ffn_base = f32("hc_ffn_base.weight", n_mix);

    B.q_a = mat("attn_q_a.weight", n_embd_, q_rank_);
    B.q_a_norm = f32("attn_q_a_norm.weight", q_rank_);
    B.q_b = mat("attn_q_b.weight", q_rank_, (int64_t) n_head_ * head_dim_);
    B.wkv = mat("attn_kv.weight", n_embd_, head_dim_);
    B.kv_norm = f32("attn_kv_a_norm.weight", head_dim_);
    B.wo_a = mat("attn_output_a.weight", (int64_t) n_head_ * head_dim_ / o_groups_, (int64_t) o_groups_ * o_rank_);
    B.wo_b = mat("attn_output_b.weight", (int64_t) o_groups_ * o_rank_, n_embd_);
    B.sinks = f32("attn_sinks.weight", n_head_);
    auto squeeze_of = [&](Squeeze& S, const char* kv, const char* gate, const char* ape, const char* norm, int dim) {
        S.dim = dim;
        S.width = B.ratio == 4 ? 2 * dim : dim;   // the 4-to-1 compressors overlap the block before
        S.wkv = mat(kv, n_embd_, S.width);
        S.wgate = mat(gate, n_embd_, S.width);
        S.ape = f32(ape, S.width, B.ratio);
        S.norm = f32(norm, dim);
    };
    if (v41_) {
        B.source = sources_[il];
        if (B.source == il) {
            B.comp.dim = B.comp.width = head_dim_;
            B.comp.wkv = mat("attn_compressor_kv.weight", n_embd_, head_dim_);
            if (B.ratio == 2) B.comp.wgate = mat("attn_compressor_gate.weight", n_embd_, head_dim_);
            B.comp.norm = f32("attn_compressor_norm.weight", head_dim_);
        }
        if (long41_ && (B.source == il || (il > 20 && il <= 36 && il % 4 == 0))) {
            B.index_layer = il;
            if (B.source == il) {
                B.idx_k = mat("indexer.attn_k.weight", head_dim_, idx_dim_);
                B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
            }
            B.idx_q_b = mat("indexer.attn_q_b.weight", q_rank_, (int64_t) idx_heads_ * idx_dim_);
            B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
        }
        B.engram = eg_index_[il];
        if (B.engram >= 0) {
            const char* kv = tensor(il, "engram_kv.weight") ? "engram_kv.weight" : "engram_wkv.weight";
            B.eg_kv = mat(kv, kWidth, (kHc + 1) * n_embd_);
            B.eg_gate = f32("engram_gate.weight", n_embd_, kHc);
        }
    } else if (B.ratio)
        squeeze_of(B.comp, "attn_compressor_kv.weight", "attn_compressor_gate.weight", "attn_compressor_ape.weight",
                   "attn_compressor_norm.weight", head_dim_);
    if (B.ratio == 4) {
        squeeze_of(B.idx, "indexer_compressor_kv.weight", "indexer_compressor_gate.weight",
                   "indexer_compressor_ape.weight", "indexer_compressor_norm.weight", idx_dim_);
        B.idx_q_b = mat("indexer.attn_q_b.weight", q_rank_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
    }

    load_moe(il);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(b->name + " is " + shape_of(*b) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
    }
    if (il < hash_layers_) {
        const TensorInfo* t = tensor(il, "ffn_gate_tid2eid.weight");
        if (!t || t->type != kTypeI32 || t->shape.size() != 2 || (int64_t) t->shape[0] != n_used_ ||
            (int64_t) t->shape[1] < n_vocab_)
            throw std::runtime_error(blk(il, "ffn_gate_tid2eid.weight") + " is " + (t ? shape_of(*t) : "missing") +
                                     ", expected I32 [" + std::to_string(n_used_) + ", " + std::to_string(n_vocab_) +
                                     "]");
        home(*t).payload(*t);
        B.by_token.resize((size_t) n_used_ * n_vocab_);
        std::memcpy(B.by_token.data(), home(*t).data(*t), B.by_token.size() * sizeof(int32_t));
        for (int32_t e : B.by_token)
            if (e < 0 || e >= n_expert_) throw std::runtime_error(t->name + " names an expert the layer has not");
    }

    if (!v41_ && il == n_layer_ - 1) {   // the output's read of the streams, on the card that has the output
        auto top = [&](const char* n, int64_t a, int64_t b = 1) { return upload(gg_->find(n), n, a, b, kF32); };
        hc_head_fn_ = top("output_hc_fn.weight", kHc * n_embd_, kHc);
        hc_head_scale_ = top("output_hc_scale.weight", 1);
        hc_head_base_ = top("output_hc_base.weight", kHc);
    }
}

int DeepSeek4::widest() const {
    return std::max({q_rank_, o_groups_ * o_rank_, n_head_ * head_dim_ / o_groups_});
}

// A window ring for every layer, two rings for each compressor, and the compressed rows, which grow with the
// sequence: a row for each block of ratio positions.
static bool device_prefix41(int context) {
#ifdef STRATA_DS41_R2_CUDA
    static const bool on=Dsv41Groups::enabled("STRATA_POLY_DS41_DEVICE_PREFIX");
    return on && Ds41IndexLayout{context}.supported();
#else
    (void)context;
    return false;
#endif
}
void DeepSeek4::alloc_caches() {
    raw_ring_ = std::min(opt_.max_context, window_ + rows_);
    if (v41_) {
        const size_t bytes = (size_t) 2 * rows_ * kWidth * sizeof(float);
        eg_host_ = (float*) hmalloc(bytes, "Engram inputs");
        eg_input_ = (float*) dmalloc(bytes, "Engram inputs");
    }
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        B.raw = (uint16_t*) seq_alloc((size_t) raw_ring_ * head_dim_ * sizeof(uint16_t), "the attention cache");
        if (!B.ratio || (v41_ && B.source != il)) continue;
        // a call's rows and the ones before it that its first block reads: the block's own, and with the overlap
        // the block before
        B.ring = rows_ + (B.ratio == 4 ? 2 : 1) * B.ratio;
        for (Squeeze* S : {&B.comp, &B.idx}) {
            if (!S->dim) continue;
            S->kv = (float*) seq_alloc((size_t) B.ring * S->width * sizeof(float), "the compressor's rows");
            S->score = (float*) seq_alloc((size_t) B.ring * S->width * sizeof(float), "the compressor's rows");
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        if (long41_) {
            const size_t count = opt_.max_context / B.ratio;
            if (device_prefix41(opt_.max_context)) {
                B.rows = static_cast<uint16_t*>(dmalloc(count * head_dim_ * sizeof(uint16_t), "1214 device compressed rows"));
                B.keys = static_cast<uint16_t*>(dmalloc(count * idx_dim_ * sizeof(uint16_t), "1214 index keys"));
                std::fprintf(stderr,"DS41_DEVICE_PREFIX layer=%d bytes=%zu\n",il,count*head_dim_*sizeof(uint16_t));
                continue;
            }
            void* host = hmalloc(count * head_dim_ * sizeof(uint16_t), "1214 compressed rows", true);
            void* mapped = nullptr;
            ck(cudaHostGetDevicePointer(&mapped, host, 0), "1214 mapped compressed rows");
            B.rows = static_cast<uint16_t*>(mapped);
            B.keys = (uint16_t*) dmalloc(count * idx_dim_ * sizeof(uint16_t), "1214 index keys");
            continue;
        }
#endif
        B.rows = (uint16_t*) kv_alloc((size_t) head_dim_ * sizeof(uint16_t), B.ratio);
        if (B.ratio == 4) B.keys = (uint16_t*) kv_alloc((size_t) idx_dim_ * sizeof(uint16_t), 4);
    }
    if (long41_) {
        const Ds41IndexLayout layout{opt_.max_context};
        const size_t compressed = 3 * size_t(opt_.max_context / 2) + opt_.max_context;
        std::fprintf(stderr, "strata-poly: native deepseek41 text, two-stage selection, context %d, "
                             "4 KV sources, 8 index sources, %s KV=%zu bytes, device keys=%zu bytes, "
                             "rows=%d scores=%zu maxima=%zu candidates=%zu bytes\n", opt_.max_context,
                             device_prefix41(opt_.max_context) ? "device" : "host", compressed * 1024, compressed * 256,
                             rows_, size_t(rows_) * opt_.max_context * sizeof(float),
                             size_t(rows_) * layout.maxima_stride() * sizeof(float),
                             rows_ * (layout.list_bytes() + layout.key_bytes(idx_dim_)));
        const size_t count = size_t(rows_) * idx_top_k_;
        stage41_ = (uint16_t*) dmalloc(count * head_dim_ * sizeof(uint16_t), "1214 selected KV");
        slots_ = (int32_t*) dmalloc(count * sizeof(int32_t), "1214 local slots");
        sel_ = (int32_t*) dmalloc(count * sizeof(int32_t), "1214 selected IDs");
        if (layout.sparse()) {
            shortlist_ = (int32_t*) dmalloc(rows_ * layout.list_bytes(), "1214 candidate blocks");
            short_keys_ = (uint16_t*) dmalloc(rows_ * layout.key_bytes(idx_dim_), "1214 candidate keys");
        }
    }
    if (v41_) return;
    score_stride_ = opt_.max_context / 4 + 1;
    score_rows_ = (int) std::clamp<size_t>(kScoreBytes / (score_stride_ * sizeof(float)), 1, (size_t) rows_);
    if (!sel_) sel_ = (int32_t*) dmalloc((size_t) rows_ * idx_top_k_ * sizeof(int32_t), "scratch");
}

// Per-token buffers hold rows_ tokens, row after row.
void DeepSeek4::assign_scratch() {
    const size_t n = (size_t) rows_, heads = n * n_head_ * head_dim_;
    mix_ = fbuf(n * (kHc * (2 + kHc) + 1));
    hcw_ = fbuf(n * (kHc + kHc * kHc));
    t1_ = fbuf(n * q_rank_);
    qr_ = fbuf(n * q_rank_);
    q_ = fbuf(heads);   // the queries, and after the attention its output in groups (project_groups())
    kv_ = fbuf(n * head_dim_);
    att_ = fbuf(heads);
    oa_ = fbuf(n * o_groups_ * o_rank_);
    ob_ = fbuf(n * o_groups_ * o_rank_);
    ckv_ = fbuf(n * 2 * head_dim_);
    cscore_ = fbuf(n * 2 * head_dim_);
    if (v41_) {
        attn_pre_ = fbuf(n * kHc);
        ffn_pre_ = fbuf(n * kHc);
        eg_kv_ = fbuf(n * (kHc + 1) * n_embd_);
        if (!long41_) return;
        latent41_ = fbuf(n * head_dim_);
        ik41_ = fbuf(n * idx_dim_);
        // The last score used in this layer is consumed before the next projection.
        score_stride_ = opt_.max_context;
        score_rows_ = rows_;
        const Ds41IndexLayout layout{score_stride_};
        max41_ = layout.sparse() ? fbuf(n * layout.maxima_stride()) : nullptr;
    }
    iq_ = fbuf(n * idx_heads_ * idx_dim_);
    iw_ = fbuf(n * idx_heads_);
    score_ = fbuf((size_t) score_rows_ * score_stride_);
}

// A compressor's rows for n tokens from position `pos`, and the compressed row of each block they finish: normed,
// turned by the block's first position and stored as fp16.  xn_ and xq_ hold the layer's input.
void DeepSeek4::squeeze(Block& B, Squeeze& S, int64_t pos, int n) {
    const long long* at = recording_ ? at_ : nullptr;
    if (B.ratio == 1) lin(S.wkv, xn_, ckv_, n, xq_);
    else pair(S.wkv, S.wgate, ckv_, cscore_, n);
    dsv4_state(ckv_, B.ratio == 1 ? nullptr : cscore_, v41_ ? nullptr : fp(S.ape), S.kv, S.score,
               B.ring, S.width, B.ratio, pos, n, st_, at);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (long41_) {
        dsv41_compress(S.kv, S.score, B.ring, B.ratio, fp(S.norm), rms_eps_, rope_comp_, pos, n,
                       B.rows, latent41_, st_);
        return;
    }
#endif
    dsv4_squeeze(S.kv, S.score, B.ring, S.dim, B.ratio, S.width != S.dim, fp(S.norm), rms_eps_, rope_comp_, n_rot_,
                 pos, n, &S == &B.comp ? B.rows : B.keys, st_, at);
}

// 1214 shares the latest selection across layers. L20 also publishes the best
// 2048 blocks of eight for L24/28/32/36. Indices stay in chronological order.
void DeepSeek4::index41(Block& B, int64_t pos, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (recording_ || rows_of_ || n < 1 || n > score_rows_ || pos < 0 || pos > score_stride_ - n ||
        score_stride_ != opt_.max_context || score_rows_ != rows_)
        throw std::logic_error("1214 indexer outside eager context or workspace");
    const int ratio = B.ratio, first = int(pos / ratio), visible = int((pos + n) / ratio);
    const int fresh = visible - first;
    Block& owner = blocks_[B.source];
    // Before the first selection we still need the index keys for future queries.
    if (&B == &owner && fresh) {
        lin(B.idx_k, latent41_, ik41_, fresh);
        rms_norm(ik41_, fp(B.idx_k_norm), ik41_, idx_dim_, fresh, rms_eps_, st_);
        dsv4_rope(ik41_, ik41_, idx_dim_, 1, idx_dim_ - n_rot_, n_rot_, rope_comp_, first * ratio, ratio,
                  fresh, false, 0.f, false, st_, nullptr);
        dsv41_fp4(ik41_, B.keys + size_t(first) * idx_dim_, fresh * idx_dim_, st_);
    }
    // At most top visible keys means the selector is the identity.
    // Still publish new index keys above for a possible later long query.
    if (device_prefix41(opt_.max_context) && visible<=idx_top_k_) return;
    constexpr int candidates = Ds41IndexLayout::candidates;
    const bool sparse = B.index_layer > 20 && visible > candidates;
    if (B.index_layer >= 20 && visible > candidates && (!max41_ || !shortlist_ || !short_keys_))
        throw std::logic_error("1214 missing candidate workspace");
    const int top = idx_top_k_;
    const float scale = 1.f / std::sqrt(float(idx_heads_ * idx_dim_));
    if (visible > top) {
        lin(B.idx_q_b, qr_, iq_, n);
        dsv4_rope(iq_, iq_, idx_dim_, idx_heads_, idx_dim_ - n_rot_, n_rot_, rope_comp_, pos, 1, n,
                  false, 0.f, false, st_, nullptr);
        dsv41_fp4(iq_, nullptr, n * idx_heads_ * idx_dim_, st_);
        lin(B.idx_proj, xn_, iw_, n);
    }
    if (sparse) {
        for (int t = 0; t < n; ++t) {
            const int len = int(pos) + t + 1;
            // The final (possibly partial) block was pinned and is last after sorting.
            const int count = Ds41IndexLayout::visible_keys(len);
            const auto* keys = len <= candidates ? owner.keys : short_keys_ + size_t(t) * candidates * idx_dim_;
            dsv4_idx_score(iq_ + size_t(t) * idx_heads_ * idx_dim_, iw_ + t * idx_heads_, keys, score_,
                           score_stride_, idx_dim_, idx_heads_, 1, count - 1, 1, scale, st_, nullptr, 0);
            dsv4_select(score_, score_stride_, sel_ + t * top, top, top, 1, count - 1, 1, st_, nullptr);
        }
    } else {
        if (visible > top)
            dsv4_idx_score(iq_, iw_, owner.keys, score_, score_stride_, idx_dim_, idx_heads_, ratio, pos, n,
                           scale, st_, nullptr, 0);
        if (B.index_layer == 20 && visible > candidates)
            dsv41_candidates(score_, score_stride_, max41_, shortlist_, B.keys, short_keys_, int(pos), n, st_);
        dsv4_select(score_, score_stride_, sel_, top, top, ratio, pos, n, st_, nullptr);
    }
    // Read each selected host row just once for all 64 heads and all the
    // following layers up to the next index source.
    dsv41_stage(owner.rows, sel_, sparse ? shortlist_ : nullptr, stage41_, slots_, ratio, int(pos), n, st_);
#else
    throw std::logic_error("1214 long context needs CUDA");
#endif
}

// A layer with compressed rows reads more of them as the sequence grows: its recordings are numbered by the rows
// they are sized for.
int DeepSeek4::head_key(int il, int n) const { return blocks_[(size_t) il].ratio ? room_key(n) : 0; }

// The output projection: the heads in groups, each group through its own low-rank matrix, then all of them through
// one.  A group of a token is n_head / groups heads that lie together.
const float* DeepSeek4::project_groups(const Dev& wa, int n) {
    const int in = n_head_ * head_dim_ / o_groups_;
    const size_t row = strata::quant::row_bytes((int) wa.type, in);
    if (n == 1 && o_groups_ <= 8 && kernels::native_mmvq_supported((int) wa.type)) {
        // a token's groups lie one behind the other: quantized as one vector, then every group in one launch
        kernels::native_quantize_q8_1(att_, q8_, n_head_ * head_dim_, 1, st_);
        kernels::MmvqSlots slots{};
        const size_t xrow = kernels::native_q8_1_bytes(in);
        for (int g = 0; g < o_groups_; ++g) {
            slots.w[g] = (const uint8_t*) wa.p + (size_t) g * o_rank_ * row;
            slots.x[g] = (const uint8_t*) q8_ + (size_t) g * xrow;
            slots.y[g] = oa_ + (size_t) g * o_rank_;
        }
        if (kernels::native_mmvq_slots((int) wa.type, slots, o_groups_, in, o_rank_, st_))
            return oa_;
    }
    const float* x = att_;
    if (n > 1) {   // a group's tokens together, for its matrix
        permute_groups(att_, q_, in, o_groups_, n, false, st_);
        x = q_;
    }
#ifdef STRATA_DS41_R2_CUDA
    // Each group owns n consecutive rows after permute_groups. Share the
    // activation quantization and issue a single multi-matrix launch.
    static const bool groups=Dsv41Groups::enabled("STRATA_POLY_DS41_GROUP_OUTPUT");
    if (groups && v41_ && long41_ && !recording_ && n>=2 && n<=6 && o_groups_<=8 &&
        in%32==0 && size_t(n)*o_groups_*kernels::native_q8_1_bytes(in)<=size_t(rows_)*kernels::native_q8_1_bytes(n_embd_)) {
        kernels::NativeMmvqMany batch{};
        batch.count=o_groups_;
        int types[8]{};
        for (int g=0;g<o_groups_;++g) {
            types[g]=int(wa.type);
            batch.w[g]=static_cast<const uint8_t*>(wa.p)+size_t(g)*o_rank_*row;
            batch.x_q8_1[g]=static_cast<const uint8_t*>(q8_)+size_t(g)*n*kernels::native_q8_1_bytes(in);
            batch.y[g]=oa_+size_t(g)*n*o_rank_;
            batch.n_out[g]=o_rank_;
        }
        if (kernels::native_mmvq_mixed_rows_fits(types,batch,in,n)) {
            kernels::native_quantize_q8_1(x,q8_,n*o_groups_*in,1,st_);
            if (kernels::native_mmvq_mixed_rows(types,batch,in,n,st_)) {
                static const bool logged=[] {
                    std::fprintf(stderr,"DS41_GROUP_OUTPUT active=1\n");
                    return true;
                }();
                (void)logged;
                permute_groups(oa_,ob_,o_rank_,o_groups_,n,true,st_);
                return ob_;
            }
        }
    }
#endif
    for (int g = 0; g < o_groups_; ++g) {
        Dev w = wa;
        w.p = (uint8_t*) wa.p + (size_t) g * o_rank_ * row;
        w.n_out = o_rank_;
        lin(w, x + (size_t) g * n * in, oa_ + (size_t) g * n * o_rank_, n);
    }
    const float* y = oa_;
    if (n > 1) {
        permute_groups(oa_, ob_, o_rank_, o_groups_, n, true, st_);
        y = ob_;
    }
    return y;
}

#ifdef STRATA_DS41_R2_CUDA
// Only replace the verifier's exact typed MMVQs (Engine::lin_raw). Both
// projections read the same already quantized xn_, with independent outputs.
template<bool Compressor>
static bool ds41_pair_qkv(const Dev& a, const Dev& b, const void* xq, float* ya, float* yb,
                          int n, void* stream) {
    static const bool enabled = Dsv41Groups::enabled("STRATA_POLY_DS41_PAIR_QKV");
    if (!enabled || !Dsv41Groups::batch(n) || a.n_in != b.n_in || a.scale != 1.f || b.scale != 1.f)
        return false;
    const int types[] = {int(a.type), int(b.type)};
    kernels::NativeMmvqMany batch{};
    batch.count = 2;
    batch.w[0] = a.p;
    batch.w[1] = b.p;
    batch.x_q8_1[0] = batch.x_q8_1[1] = xq;
    batch.y[0] = ya;
    batch.y[1] = yb;
    batch.n_out[0] = a.n_out;
    batch.n_out[1] = b.n_out;
    // The launcher checks exact mode, types and packed layouts before enqueue.
    // In particular a BF16 compressor returns false without touching either output.
    if (!kernels::native_mmvq_mixed_rows(types, batch, a.n_in, n, stream)) return false;
    Dsv41Groups::current->gpu_mm += 2;  // logical projections, as in lin_raw
    static const bool logged = [] {
        std::fprintf(stderr, "DS41_PAIR_QKV active=1 pair=%s\n", Compressor ? "compressor" : "query_kv");
        return true;
    }();
    (void) logged;
    return true;
}
#endif

// Two matrices of the layer's input (xq_): for a token alone in one launch when they are of a shape and a format.
void DeepSeek4::pair(const Dev& a, const Dev& b, float* ya, float* yb, int n) {
#ifdef STRATA_DS41_R2_CUDA
    if (v41_ && long41_ && !recording_ && ds41_pair_qkv<true>(a, b, xq_, ya, yb, n, st_)) return;
#endif
    if (n == 1 && a.type == b.type && a.n_in == b.n_in && a.n_out == b.n_out &&
        kernels::native_mmvq_supported((int) a.type)) {
        kernels::MmvqSlots slots{};
        slots.w[0] = a.p, slots.w[1] = b.p;
        slots.x[0] = slots.x[1] = xq_;
        slots.y[0] = ya, slots.y[1] = yb;
        if (kernels::native_mmvq_slots((int) a.type, slots, 2, a.n_in, a.n_out, st_)) return;
    }
    lin(a, xn_, ya, n, xq_);
    lin(b, xn_, yb, n, xq_);
}

// The queries, and the key the token leaves in the window ring, are turned on their last n_rot values; the queries
// are normed a head without weights first.  The heads' output is turned back by the query's position.
void DeepSeek4::attention(Block& B, int64_t pos, int n) {
    if (rows_of_) {
        // step(): a row at a time, the whole attention, with the row's sequence's window ring, compressed rows,
        // indexer keys and compressors, at the row's buffers, position and recorded position
        const Row* rows = std::exchange(rows_of_, nullptr);
        float *const xn = xn_, *const ao = ao_;
        void* const xq = xq_;
        long long* const at = at_;
        const int64_t keep = pos_;
        const size_t q8 = kernels::native_q8_1_bytes(n_embd_);
        for (int i = 0; i < n; ++i) {
            const int s = rows[i].seq;
            Block one = B;
            one.raw = (uint16_t*) seq_buf(s, B.raw);
            if (B.rows) one.rows = (uint16_t*) seq_buf(s, B.rows);
            if (B.keys) one.keys = (uint16_t*) seq_buf(s, B.keys);
            for (Squeeze* S : {&one.comp, &one.idx})
                if (S->dim) {
                    S->kv = (float*) seq_buf(s, S->kv);
                    S->score = (float*) seq_buf(s, S->score);
                }
            xn_ = xn + (size_t) i * n_embd_;
            xq_ = (uint8_t*) xq + (size_t) i * q8;
            ao_ = ao + (size_t) i * n_embd_;
            at_ = at + 2 * i;
            pos_ = rows[i].pos;
            attention(one, rows[i].pos, 1);
        }
        xn_ = xn;
        xq_ = xq;
        ao_ = ao;
        at_ = at;
        pos_ = keep;
        rows_of_ = rows;
        return;
    }
    const int dim = head_dim_, off = dim - n_rot_;
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    const int sized = at ? room(n) : 0;
    // kv_ is separate scratch. The query norm, Q-B and RoPE never write it.
#ifdef STRATA_DS41_R2_CUDA
    const bool paired = v41_ && long41_ && !recording_ &&
                        ds41_pair_qkv<false>(B.q_a, B.wkv, xq_, t1_, kv_, n, st_);
#else
    constexpr bool paired = false;
#endif
    if (!paired) lin(B.q_a, xn_, t1_, n, xq_);
    rms_norm(t1_, fp(B.q_a_norm), qr_, q_rank_, n, rms_eps_, st_);
    lin(B.q_b, qr_, q_, n);
    // V4.1 normalizes the low-rank query only, not the projected heads.
    dsv4_rope(q_, q_, dim, n_head_, off, n_rot_, B.rope, pos, 1, n, !v41_, rms_eps_, false, st_, at);
    if (!paired) lin(B.wkv, xn_, kv_, n, xq_);
    rms_norm(kv_, fp(B.kv_norm), kv_, dim, n, rms_eps_, st_);
    dsv4_rope(kv_, kv_, dim, 1, off, n_rot_, B.rope, pos, 1, n, false, 0.f, false, st_, at);
    if (at) {
        store_f16_at(kv_, B.raw, dim, at, n, raw_ring_, st_);
    } else {
        const int row = (int) (pos % raw_ring_), head = std::min(n, raw_ring_ - row);
        store_f16(kv_, B.raw, dim, row, head, st_);
        if (head < n) store_f16(kv_ + (size_t) head * dim, B.raw, dim, 0, n - head, st_);
    }

    // The compressed rows the tokens finish are there before they attend: a token reads its own block's.
    if (B.comp.dim) squeeze(B, B.comp, pos, n);
    const float scale = 1.f / std::sqrt((float) dim);
    if (long41_ && B.ratio) {
        if (B.index_layer >= 0) index41(B, pos, n);
        if (device_prefix41(opt_.max_context) && (pos+n)/B.ratio<=idx_top_k_) {
            const Block& owner=blocks_.at(B.source);
            if (!owner.rows || owner.ratio!=B.ratio) throw std::logic_error("DS41 invalid device KV source");
            dsv4_attend(q_, B.raw, raw_ring_, window_, owner.rows, B.ratio, nullptr, 0, 0,
                        fp(B.sinks), att_, dim, n_head_, scale, pos, n, st_, nullptr, 0);
        } else dsv4_attend(q_, B.raw, raw_ring_, window_, stage41_, B.ratio, slots_, idx_top_k_, idx_top_k_,
                    fp(B.sinks), att_, dim, n_head_, scale, pos, n, st_, nullptr, 0);
    } else if (B.ratio == 4) {
        squeeze(B, B.idx, pos, n);
        lin(B.idx_q_b, qr_, iq_, n);
        dsv4_rope(iq_, iq_, idx_dim_, idx_heads_, idx_dim_ - n_rot_, n_rot_, rope_comp_, pos, 1, n, false, 0.f, false,
                  st_, at);
        lin(B.idx_proj, xn_, iw_, n);
        const float iscale = 1.f / std::sqrt((float) (idx_dim_ * idx_heads_));
        // score_ has room for some of a batch's tokens at a long context; they take turns.  A token that sees
        // top_k compressed rows or fewer takes them all and needs no scores; a recorded launch cannot tell.
        for (int t = 0, c = 0; t < n; t += c) {
            c = std::min(score_rows_, n - t);
            const long long* at_t = at ? at + 2 * t : nullptr;
            if (at || (pos + t + c) / 4 > idx_top_k_)
                dsv4_idx_score(iq_ + (size_t) t * idx_heads_ * idx_dim_, iw_ + (size_t) t * idx_heads_, B.keys, score_,
                               score_stride_, idx_dim_, idx_heads_, 4, pos + t, c, iscale, st_, at_t, sized);
            dsv4_select(score_, score_stride_, sel_ + (size_t) t * idx_top_k_, idx_top_k_, idx_top_k_, 4, pos + t, c,
                        st_, at_t);
        }
        dsv4_attend(q_, B.raw, raw_ring_, window_, B.rows, 4, sel_, idx_top_k_, idx_top_k_, fp(B.sinks), att_, dim,
                    n_head_, scale, pos, n, st_, at, sized);
    } else {
        const uint16_t* cache = B.source >= 0 ? blocks_[(size_t) B.source].rows : B.rows;
        dsv4_attend(q_, B.raw, raw_ring_, window_, cache, std::max(B.ratio, 1), nullptr, 0, 0,
                    fp(B.sinks), att_, dim, n_head_, scale, pos, n, st_, at, sized);
    }
    dsv4_rope(att_, att_, dim, n_head_, off, n_rot_, B.rope, pos, 1, n, false, 0.f, true, st_, at);
    lin(B.wo_b, project_groups(B.wo_a, n), ao_, n);
}

// What ggml's MoE graph does for this model: sqrt(softplus) of the router's scores; the n_used largest of those
// plus the layer's bias, or in the first layers the token's own experts; their weights summed to one and scaled.
void DeepSeek4::route(int il, const float* logits, int32_t token, int* ids, float* w, float* probs) const {
    const Block& B = blocks_[(size_t) il];
    for (int e = 0; e < n_expert_; ++e) {
        const float x = logits[e];
        probs[e] = std::sqrt(x > 20.0f ? x : std::log(1.0f + std::exp(x)));
    }
    float sum = 0.f;
    if (!B.by_token.empty() && token >= 0 && token < n_vocab_) {
        for (int k = 0; k < n_used_; ++k) {
            ids[k] = B.by_token[(size_t) token * n_used_ + k];
            w[k] = probs[ids[k]];
            sum += w[k];
        }
    } else {
        float* pick = probs + n_expert_;
        for (int e = 0; e < n_expert_; ++e) pick[e] = probs[e] + B.probs_b[(size_t) e];
        for (int k = 0; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (pick[e] > pick[best]) best = e;
            pick[best] = -INFINITY;
            ids[k] = best;
            w[k] = probs[best];
            sum += w[k];
        }
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool DeepSeek4::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    if (!B.by_token.empty()) return false;
    route_rows_card(n, 2, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w);
    return true;
}

// The shared expert.  It runs on the GPU while the host routes.
void DeepSeek4::moe_shared(const Layer& L, int il, int n) {
    if (grouped_verify(n) && !Dsv41Groups::batch(n)) {
        const size_t stride = kernels::native_q8_1_bytes(n_embd_);
        for (int i = 0; i < n; ++i) {
            lin_pair(L.sh_gate, L.sh_up, xn_ + i * n_embd_, g_, u_, 1, (const uint8_t*) xq_ + i * stride);
            swiglu_clamp(g_, u_, h_, n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
            lin(L.sh_down, h_, fo_ + i * n_embd_, 1);
        }
        return;
    }
    if (Dsv41Groups::batch(n)) {
        // Keep the gate and up reductions on the exact multi-column path.
        lin(L.sh_gate, xn_, g_, n, xq_);
        lin(L.sh_up, xn_, u_, n, xq_);
    } else {
        lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
    }
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
}

// In V4.1 the input uses the preceding sublayer's mixture. Each call writes the next
// mixture to a different buffer so all blocks can still read the previous one.
void DeepSeek4::collapse(Block& B, int il, bool attention, int n) {
    const float* fn = fp(attention ? B.hc_attn_fn : B.hc_ffn_fn);
    const float* scale = fp(attention ? B.hc_attn_scale : B.hc_ffn_scale);
    const float* base = fp(attention ? B.hc_attn_base : B.hc_ffn_base);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (v41_) {
        const float* prev = attention ? (il == 0 ? nullptr : ffn_pre_) : attn_pre_;
        dsv41_hc(r_, fn, scale, base, mix_, hcw_, prev, attention ? attn_pre_ : ffn_pre_,
                 cur_, n_embd_, n, rms_eps_, hc_eps_, sinkhorn_, st_);
        return;
    }
#endif
    hc_pre(r_, fn, scale, base, mix_, hcw_, cur_, n_embd_, n, rms_eps_, hc_eps_, sinkhorn_, st_);
}

// A layer from its input to its router's copy.  A prompt batch's MoE (moe_rows) does its own routing.
void DeepSeek4::router_scores(const Layer& L, int n) {
    if (!grouped_verify(n) || Dsv41Groups::batch(n)) return Engine::router_scores(L, n);
    const size_t stride = kernels::native_q8_1_bytes(n_embd_);
    for (int i = 0; i < n; ++i)
        lin(L.gate_inp, xn_ + i * n_embd_, rl_ + i * n_expert_, 1, (const uint8_t*) xq_ + i * stride);
}


void DeepSeek4::layer_head(Layer& L, int il, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    // Unrecorded prompt paths may enter directly, without prefetch_layer().
    if (attn_stage_ && attn_stage_->active != il) {
        if (recording_) throw std::logic_error("DS41 missing attention prefetch before graph capture");
        prefetch_layer(il, n);
    }
#endif
    // Match scalar decode's projection kernels. A change of quantized reduction
    // order can flip a token even when every accepted proposal is correct.
    // The MoE dispatch still sees all rows, with one run per distinct expert.
    if (grouped_verify(n) && !Dsv41Groups::batch(n)) {
        int at = 0;
        try {
            for (int i = 0; i < n; ++i) {
                if (i) { shift_rows(1); ++at; }
                dense_head(L, il, 1, n, i);
            }
        } catch (...) {
            shift_rows(-at);
            throw;
        }
        shift_rows(-at);
    } else {
        if (grouped_verify(n) && Dsv41Groups::batch(n)) {
            ++Dsv41Groups::current->gpu_layers;
            Dsv41Groups::current->gpu_rows += n;
        }
        dense_head(L, il, n, n, 0);
    }
    if (!batched(L, n)) moe_router(L, n);
}

void DeepSeek4::dense_head(Layer& L, int il, int n, int stride, int row) {
    Block& B = blocks_[(size_t) il];
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (B.engram >= 0) {
        lin(B.eg_kv, eg_input_ + ((size_t) B.engram * stride + row) * kWidth, eg_kv_, n);
        dsv41_engram(r_, eg_kv_, fp(B.eg_gate), n_embd_, n, rms_eps_, st_);
    }
    if (spark_.file && il >= 37 && il <= 39) {
        if (long41_) {
            if (recording_ || n > Ds41PrefillBatch::rows)
                throw std::logic_error("DS41 invalid long draft tile");
            const int slot = int(pos_ % kSparkTape);
            const int head = std::min(n, kSparkTape - slot);
            dsv41_tap(r_, spark_.features, n_embd_, il - 37, slot, head, nullptr, st_);
            if (head < n)
                dsv41_tap(r_ + size_t(head) * kHc * n_embd_, spark_.features, n_embd_, il - 37,
                          0, n - head, nullptr, st_);
        } else {
            dsv41_tap(r_, spark_.features, n_embd_, il - 37, pos_, n, recording_ ? at_ : nullptr, st_);
        }
    }
#endif
    collapse(B, il, true, n);
    rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("attn_in", il, xn_, n_embd_);
    attention(B, pos_, n);
    dbg("attn", il, ao_, n_embd_);
    hc_post(ao_, hcw_, r_, n_embd_, n, st_);

    collapse(B, il, false, n);
    rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("ffn_in", il, xn_, n_embd_);
}

// The positions before the next one whose compressor rows a block still needs: its own, and with the overlap the
// block before.
int DeepSeek4::keep_rows(const Block& B) const { return B.ratio == 4 ? 2 * B.ratio - 1 : B.ratio - 1; }

// A layer's part of a state: the window's rows, and its compressors' rows of the blocks not done yet.
size_t DeepSeek4::layer_extra(const Block& B) const {
    if (!B.raw) return 0;   // another card's layer
    size_t b = (size_t) window_ * head_dim_ * sizeof(uint16_t);
    for (const Squeeze* S : {&B.comp, &B.idx})
        if (S->dim) b += (size_t) keep_rows(B) * S->width * 2 * sizeof(float);
    return b;
}

size_t DeepSeek4::extra_bytes() const {
    size_t b = v41_ ? kOrders * sizeof(int32_t) : 0;
    for (const Block& B : blocks_) b += layer_extra(B);
    return b;
}

// A layer's part, behind the recurrent state (which this architecture has none of) and the layers before it.  A
// position before the sequence's start leaves zeros.
void DeepSeek4::save_layer(int il, int64_t pos, uint8_t* dst) {
    dst += state_n_ * sizeof(float);
    if (v41_) {
        if (il == 0) {
#ifdef STRATA_DS41_R2_CUDA
            if (auto* t = Ds41TurnTape::saving) {
                const size_t stride = size_t(n_embd_) * 3 * sizeof(float);
                if (long41_ && spark_.file && spark_.captured == pos && pos_ == pos &&
                    spark_.fc.n_in == 3*n_embd_ && t->data.size() == kSparkHistory * stride) {
                    // Same stream as the raw rings. save_state synchronizes before returning.
                    ring_runs(pos, kSparkHistory, kSparkTape, [&](size_t i, size_t at, size_t n) {
                        ck(cudaMemcpyAsync(t->data.data() + i*stride,
                           (const uint8_t*)spark_.features + at*stride, n*stride,
                           cudaMemcpyDeviceToHost, cs(st_)), "RD12 save draft history");
                    });
                    t->pos = pos;
                    t->owner = this;
                }
            }
#endif
            const size_t m = (size_t) std::min<int64_t>(kOrders, pos);
            std::memset(dst, 0, kOrders * sizeof(int32_t));
            std::memcpy(dst, eg_history_.data() + pos - m, m * sizeof(int32_t));
        }
        dst += kOrders * sizeof(int32_t);
    }
    for (int j = 0; j < il; ++j) dst += layer_extra(blocks_[(size_t) j]);
    const Block& B = blocks_[(size_t) il];
    if (!B.raw) return;
    const size_t raw_row = (size_t) head_dim_ * sizeof(uint16_t);
    std::memset(dst, 0, layer_extra(B));
    ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
        ck(cudaMemcpyAsync(dst + slot * raw_row, (const uint8_t*) B.raw + at * raw_row, m * raw_row,
                           cudaMemcpyDeviceToHost, cs(st_)),
           "save state");
    });
    dst += (size_t) window_ * raw_row;
    for (const Squeeze* S : {&B.comp, &B.idx}) {
        if (!S->dim) continue;
        const size_t row = (size_t) S->width * sizeof(float);
        for (const float* ring : {S->kv, S->score}) {
            ring_runs(pos, keep_rows(B), B.ring, [&](size_t slot, size_t at, size_t m) {
                ck(cudaMemcpyAsync(dst + slot * row, (const uint8_t*) ring + at * row, m * row, cudaMemcpyDeviceToHost,
                                   cs(st_)),
                   "save state");
            });
            dst += (size_t) keep_rows(B) * row;
        }
    }
}

void DeepSeek4::load_extra(const uint8_t* src, int64_t pos) {
    if (v41_) {
        // A stored checkpoint contains trunk KV and Engram history only. Failing
        // closed avoids silently injecting features from a different conversation.
        if (block_guess_ && pos == 0) on_reset();
        if (block_guess_ && pos > 0) {
#ifdef STRATA_DS41_R2_CUDA
            const auto* t = Ds41TurnTape::loading;
            const size_t stride = size_t(n_embd_) * 3 * sizeof(float);
            if (!long41_ || !spark_.file || !t || t->pos != pos || t->owner != this ||
                t->data.size() != kSparkHistory * stride || spark_.fc.n_in != 3*n_embd_)
                throw std::logic_error("DSpark needs prompt caches disabled");
            ring_runs(pos, kSparkHistory, kSparkTape, [&](size_t i, size_t at, size_t n) {
                ck(cudaMemcpy((uint8_t*)spark_.features + at*stride, t->data.data() + i*stride,
                   n*stride, cudaMemcpyHostToDevice), "RD12 load draft history");
            });
            // Re-inject every still-visible row before the next proposal. No draft
            // KV or rejected target suffix from the intervening branch is trusted.
            spark_.captured = int(pos);
            spark_.injected = std::max(0, int(pos)-kSparkHistory);
#else
            throw std::runtime_error("DSpark needs prompt caches disabled");
#endif
        }
        const size_t m = (size_t) std::min<int64_t>(kOrders, pos);
        std::memcpy(eg_history_.data() + pos - m, src, m * sizeof(int32_t));
        src += kOrders * sizeof(int32_t);
    }
    const size_t raw_row = (size_t) head_dim_ * sizeof(uint16_t);
    for (const Block& B : blocks_) {
        if (!B.raw) continue;
        ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpy((uint8_t*) B.raw + at * raw_row, src + slot * raw_row, m * raw_row, cudaMemcpyHostToDevice),
               "load state");
        });
        src += (size_t) window_ * raw_row;
        for (const Squeeze* S : {&B.comp, &B.idx}) {
            if (!S->dim) continue;
            const size_t row = (size_t) S->width * sizeof(float);
            for (float* ring : {S->kv, S->score}) {
                ring_runs(pos, keep_rows(B), B.ring, [&](size_t slot, size_t at, size_t m) {
                    ck(cudaMemcpy((uint8_t*) ring + at * row, src + slot * row, m * row, cudaMemcpyHostToDevice),
                       "load state");
                });
                src += (size_t) keep_rows(B) * row;
            }
        }
    }
}

// A row: the compressed rows of the blocks it ends, which the row that ends a block has and the others have room
// for.  The window's rows are part of the state (save_layer()).
size_t DeepSeek4::card_row_bytes() const {
    size_t b = 0;
    for (const Block& B : blocks_) {
        if (!B.raw || !B.rows) continue;
        b += (size_t) head_dim_ * sizeof(uint16_t);
        if (B.keys) b += (size_t) idx_dim_ * sizeof(uint16_t);
    }
    return b;
}

void DeepSeek4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first > opt_.max_context || n > opt_.max_context - first)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    for (const Block& B : blocks_) {
        if (!B.raw || !B.rows || n == 0) continue;
        const int64_t r = B.ratio, b0 = (first + r) / r - 1, b1 = (first + n) / r;   // the blocks these rows end
        for (const auto& [cache, width] :
             {std::pair{(const uint16_t*) B.rows, head_dim_}, std::pair{(const uint16_t*) B.keys, idx_dim_}}) {
            if (!cache) continue;
            const size_t key = (size_t) width * sizeof(uint16_t);
            std::memset(dst, 0, (size_t) n * key);
            if (b1 > b0)
                copy_rows_2d(dst + (size_t) (b0 * r + r - 1 - first) * key, (size_t) r * key,
                             (const uint8_t*) cache + (size_t) b0 * key, key, key, (size_t) (b1 - b0),
                             cudaMemcpyDeviceToHost, "save rows");
            dst += (size_t) n * key;
        }
    }
}

void DeepSeek4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first > opt_.max_context || n > opt_.max_context - first ||
        first - from > count || n > count - (first - from))
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    for (const Block& B : blocks_) {
        if (!B.raw || !B.rows) continue;
        const int64_t r = B.ratio, b0 = (first + r) / r - 1, b1 = (first + n) / r;
        for (const auto& [cache, width] : {std::pair{B.rows, head_dim_}, std::pair{B.keys, idx_dim_}}) {
            if (!cache) continue;
            const size_t key = (size_t) width * sizeof(uint16_t);
            if (b1 > b0)
                copy_rows_2d((uint8_t*) cache + (size_t) b0 * key, key, src + (size_t) (b0 * r + r - 1 - from) * key,
                             (size_t) r * key, key, (size_t) (b1 - b0), cudaMemcpyHostToDevice, "load rows");
            src += (size_t) count * key;
        }
    }
}

}  // namespace strata::poly

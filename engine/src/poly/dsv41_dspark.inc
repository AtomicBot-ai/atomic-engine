// DSpark for the DeepSeek V4.1 Flash 1214 GGUF. Included by deepseek4.cpp on CUDA.
// DSpark reuses the trunk's embeddings and output projection. Its BF16 matrices
// may be packed once at load. All routed experts stay in mapped memory.
namespace {
using SparkClock = std::chrono::steady_clock;
double spark_elapsed(SparkClock::time_point start) {
    return std::chrono::duration<double, std::milli>(SparkClock::now() - start).count();
}
constexpr int kSparkRows = 5, kSparkFf = 2304, kSparkExperts = 128, kSparkUsed = 3;
// Only 128 committed positions enter the draft. Leave room for a whole
// prefill tile and for the rejected suffix of a speculative window.
constexpr int kSparkHistory = 128, kSparkTape = 256;
static_assert(kSparkTape >= kSparkHistory + Ds41PrefillBatch::rows + kSparkRows + 1);
size_t spark_matrix_bytes(uint32_t type, int in, int out) {
    return strata::quant::row_bytes((int) type, in) * size_t(out);
}
}

void DeepSeek4::load_block_drafter() {
    const char* path = std::getenv("STRATA_POLY_DS41_DSPARK");
    if (!v41_ || !path || !*path || !opt_.draft) return;
    // The eager long-context path stores the three target taps in a ring.
    const int prompt_limit = Ds41PrefillBatch::enabled() && !opt_.pool_uncached ?
                             Ds41PrefillBatch::rows : 16;
    if (opt_.window != 6 || opt_.gpu_experts || opt_.prompt_batch < 6 ||
        opt_.prompt_batch > prompt_limit || q_rank_ != 1280 || o_groups_ != 8 || o_rank_ != 1024 ||
        n_rot_ != 64 || opt_.dump)
        throw std::runtime_error("DSpark 1214 needs --window 6 --no-gpu-experts --prompt-batch 6.." +
                                 std::to_string(prompt_limit));

    auto& d = spark_;
    d.file = std::make_shared<Shards>(path);
    const auto& file = *d.file;
    const auto scalar = [&](const char* key) {
        const MetaValue* v = file.get(key);
        if (!v || !v->is_num()) throw std::runtime_error(std::string("missing DSpark key ") + key);
        return v->num();
    };
    const auto* name = file.get("general.architecture");
    const auto* taps = file.get("dflash.target_layers");
    const auto* squeeze = file.get("dflash.attention.compress_ratios");
    if (!name || name->s != "dflash" || scalar("dflash.block_size") != kSparkRows ||
        !scalar("dflash.sample_from_anchor") || scalar("dflash.block_count") != 3 ||
        !scalar("dflash.hyper_connection.single_pass") || scalar("dflash.hyper_connection.count") != 4 ||
        scalar("dflash.hyper_connection.sinkhorn_iterations") != sinkhorn_ ||
        scalar("dflash.embedding_length") != n_embd_ || scalar("dflash.expert_count") != kSparkExperts ||
        scalar("dflash.expert_used_count") != kSparkUsed || scalar("dflash.expert_gating_func") != 4 ||
        scalar("dflash.expert_weights_scale") != 1.5 || !scalar("dflash.expert_weights_norm") ||
        scalar("dflash.attention.head_count") != n_head_ || scalar("dflash.attention.key_length") != head_dim_ ||
        scalar("dflash.attention.sliding_window") != 128 || scalar("tokenizer.ggml.mask_token_id") != 128799 ||
        !taps || taps->items.size() != 3 || !squeeze || squeeze->items.size() != 3)
        throw std::runtime_error("incompatible DSpark, expected the Flash 1214 companion");
    for (int i = 0; i < 3; ++i) {
        if (taps->items[i].u != 37u + i || squeeze->items[i].u)
            throw std::runtime_error("DSpark 1214 expects layers 37..39 and uncompressed attention");
        for (auto k : {"dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"}) {
            const auto* v = file.get(k);
            if (!v || v->items.size() != 3 || v->items[i].num() != 10.)
                throw std::runtime_error("unexpected DSpark clamp");
        }
    }
    using Q = strata::quant::Type;
    const char* mode = std::getenv("STRATA_POLY_DS41_DENSE");
    if (!mode || !*mode) mode = "bf16";
    d.mre = !std::strcmp(mode, "mre");
    d.expert_type = d.mre ? int(Q::IQ2_XXS) : 39;
    std::string err;
    if (!cpu_expert_types_ok(d.expert_type, d.expert_type, n_embd_, kSparkFf, err))
        throw std::runtime_error("DSpark expert type: " + err);
    d.eps = (float) scalar("dflash.attention.layer_norm_rms_epsilon");
    if (!(d.eps > 0 && d.eps < 1.f)) throw std::runtime_error("bad DSpark RMS epsilon");
    d.stride = opt_.max_context + kSparkRows;
    const size_t f = sizeof(float);
    const auto device = [&](size_t n) { return dmalloc(n, "DSpark 1214"); };
    const auto pinned = [&](size_t n) { return (float*) hmalloc(n * f, "DSpark 1214"); };
    uint32_t dtype = kTypeBF16;
    strata::quant::ActQuantFn pack = nullptr;
    if (std::strcmp(mode, "q8_0") == 0) {
        dtype = (uint32_t) strata::quant::Type::Q8_0;
        pack = strata::quant::quantize_q8_0_ref;
    } else if (std::strcmp(mode, "q4_0") == 0) {
        dtype = (uint32_t) strata::quant::Type::Q4_0;
        pack = strata::quant::quantize_q4_0_ref;
    } else if (d.mre) {
        // MicaQuant 1214 stores its own calibrated dense matrices. Leave
        // the Markov projections in BF16 and use the native Q6_K / Q8_0 kernels.
        dtype = uint32_t(Q::Q6_K);
        if (!kernels::native_mmvq_supported(int(Q::Q6_K)) || !kernels::native_mmvq_supported(int(Q::Q8_0)))
            throw std::runtime_error("DSpark MRE needs native Q6_K and Q8_0 projections");
    } else if (std::strcmp(mode, "bf16") != 0) {
        throw std::runtime_error("STRATA_POLY_DS41_DENSE expects bf16, q8_0, q4_0 or mre");
    }
    std::unique_ptr<Workers> packers;
    std::unique_ptr<Shards> source;
    if (pack) {
        if (!kernels::native_mmvq_supported((int) dtype) || !type_converts(dtype))
            throw std::runtime_error("unsupported DSpark matrix type");
        // Release the original dense pages at the end of load. The expert
        // mapping in d.file remains valid, including for mixed BF16/MXFP4 files.
        source = std::make_unique<Shards>(path);
        packers = std::make_unique<Workers>(opt_.threads > 0 ? std::min(opt_.threads, 8) : 8);
    }
    if (pack || d.mre) {
        // The three concatenated taps can exceed the trunk's Q8 activation scratch.
        d.fc_q8 = device(kSparkRows * kernels::native_q8_1_bytes(3 * n_embd_));
    }
    d.plan_cache = Dsv41Groups::enabled("STRATA_POLY_DS41_DRAFT_CACHE");
    d.plan_hybrid = Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID");
    d.profile = Dsv41Groups::enabled("STRATA_POLY_DS41_DRAFT_PROFILE");
    if (d.plan_cache && !d.mre && dtype != uint32_t(Q::Q4_0))
        throw std::runtime_error("DS41 draft weight cache requires Q4_0 or MRE");
    d.stage_bytes = spark_matrix_bytes(dtype, 8192, 5120);
    d.stage = device(d.stage_bytes);
    d.features = (float*) device(size_t(long41_ ? kSparkTape : opt_.max_context) * 3 * n_embd_ * f);
    d.hidden = (float*) device(kSparkRows * n_embd_ * f);
    d.cpu = (float*) device(kSparkRows * n_embd_ * f);
    d.router = (float*) device(kSparkRows * kSparkExperts * f);
    d.h_router = pinned(kSparkRows * kSparkExperts);
    d.h_x = pinned(kSparkRows * n_embd_);
    d.h_cpu = pinned(kSparkRows * n_embd_);

    std::string prefix;
    auto tensor = [&](const char* key, uint32_t type, int in, int out = 1, int count = 1) {
        const auto& view = (source && type == kTypeBF16) ? *source : file;
        const auto* t = view.find(prefix + key);
        if (!t || t->type != type || t->shape.empty() || t->shape[0] != (size_t) in ||
            (out != 1 && (t->shape.size() < 2 || t->shape[1] != (size_t) out)) ||
            (count != 1 && (t->shape.size() != 3 || t->shape[2] != (size_t) count)) ||
            view.payload(*t) != spark_matrix_bytes(type, in, out) * count)
            throw std::runtime_error("bad DSpark matrix " + prefix + key);
        return view.data(*t);
    };
    auto resident = [&](const char* key, int in, int out = 1) {
        const uint8_t* src = tensor(key, kTypeF32, in, out);
        const size_t bytes = size_t(in) * out * sizeof(float);
        Dev w{device(bytes), kTypeF32, in, out};
        ck(cudaMemcpy(w.p, src, bytes, cudaMemcpyHostToDevice), "DSpark weights");
        return w;
    };
    size_t dense_bytes = 0;
    int matrices = 0;
    double convert_ms = 0;
    auto dense = [&](const char* key, int in, int out, bool on_card = false) {
        uint32_t type = dtype;
        if (d.mre) {
            if (!std::strcmp(key, "markov_w1.weight") || !std::strcmp(key, "markov_w2.weight")) type = kTypeBF16;
            else if (!std::strcmp(key, "attn_kv.weight") || !std::strcmp(key, "attn_q_a.weight") ||
                     !std::strcmp(key, "ffn_down_shexp.weight")) type = uint32_t(Q::Q8_0);
        }
        const uint8_t* src = tensor(key, d.mre ? type : kTypeBF16, in, out);
        const size_t bytes = spark_matrix_bytes(type, in, out);
        if (!bytes || in % 32) throw std::runtime_error("bad DSpark block layout");
        std::unique_ptr<uint8_t[]> buf;
        if (pack) {
            const auto start = std::chrono::steady_clock::now();
            buf.reset(new uint8_t[bytes]);
            // Every row and every tile consists of whole 32-element blocks.
            // Limit the temporary FP32 storage to 32 KiB per worker.
            constexpr int tile = 8192;
            const size_t count = size_t(in) * out;
            const size_t block = strata::quant::row_bytes((int) dtype, 32);
            packers->run(int((count + tile - 1) / tile), [&](int k) {
                const size_t first = size_t(k) * tile;
                const size_t n = std::min(size_t(tile), count - first);
                float values[tile];
                type_to_floats(kTypeBF16, src + first * 2, values, n);
                pack(values, buf.get() + first / 32 * block, n);
            });
            src = buf.get();
            convert_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        ++matrices;
        dense_bytes += bytes;
        if (on_card) {
            Dev w{device(bytes), type, in, out};
            ck(cudaMemcpy(w.p, src, bytes, cudaMemcpyHostToDevice), "DSpark resident projection");
            return w;
        }
        if (buf) d.packed.emplace_back(std::move(buf));
        return Dev{const_cast<uint8_t*>(src), type, in, out};
    };
    // Keep the same placement in all three modes. The encoder and KV
    // projections stay on the GPU. W1 needs only one host row per prediction.
    d.fc = dense("fc.weight", 3 * n_embd_, n_embd_, true);
    d.encoder_norm = resident("enc.output_norm.weight", n_embd_);
    d.norm = resident("output_norm.weight", n_embd_);
    d.w1 = dense("markov_w1.weight", 256, n_vocab_);
    // At 63 MiB the MRE head is larger than every staged projection.
    // Keeping it resident also avoids a second, head-sized staging buffer.
    d.w2 = dense("markov_w2.weight", 256, n_vocab_, d.mre);
    d.confidence.resize(n_embd_ + 256);
    std::memcpy(d.confidence.data(), tensor("conf_proj.weight", kTypeF32, n_embd_ + 256),
                d.confidence.size() * sizeof(float));
    if (file.find("conf_proj.bias")) throw std::runtime_error("unexpected 1214 confidence bias");
    const float base = (float) scalar("dflash.rope.freq_base");
    for (int i = 0; i < 3; ++i) {
        prefix = "blk." + std::to_string(i) + ".";
        SparkLayer& l = d.layers[i];
        Block& b = l.block;
        b.rope = make_rope(base, n_rot_, 1.f, 0.f, 0, 0.f, 0.f);
        b.raw = (uint16_t*) device(size_t(d.stride) * head_dim_ * sizeof(uint16_t));
        b.hc_attn_fn = resident("hc_attn_fn.weight", 4 * n_embd_, 24);
        b.hc_attn_base = resident("hc_attn_base.weight", 24);
        b.hc_attn_scale = resident("hc_attn_scale.weight", 3);
        b.hc_ffn_fn = resident("hc_ffn_fn.weight", 4 * n_embd_, 24);
        b.hc_ffn_base = resident("hc_ffn_base.weight", 24);
        b.hc_ffn_scale = resident("hc_ffn_scale.weight", 3);
        b.sinks = resident("attn_sinks.weight", n_head_);
        b.q_a_norm = resident("attn_q_a_norm.weight", q_rank_);
        b.kv_norm = resident("attn_kv_a_norm.weight", head_dim_);
        b.wkv = dense("attn_kv.weight", n_embd_, head_dim_, true);
        b.q_a = dense("attn_q_a.weight", n_embd_, q_rank_);
        b.q_b = dense("attn_q_b.weight", q_rank_, n_head_ * head_dim_);
        b.wo_a = dense("attn_output_a.weight", 4096, 8192);
        b.wo_b = dense("attn_output_b.weight", 8192, n_embd_);
        l.attn_norm = resident("attn_norm.weight", n_embd_);
        l.ffn_norm = resident("ffn_norm.weight", n_embd_);
        l.router = resident("ffn_gate_inp.weight", n_embd_, kSparkExperts);
        l.shared_gate = dense("ffn_gate_shexp.weight", n_embd_, kSparkFf);
        l.shared_up = dense("ffn_up_shexp.weight", n_embd_, kSparkFf);
        l.shared_down = dense("ffn_down_shexp.weight", kSparkFf, n_embd_);
        l.gate = tensor("ffn_gate_exps.weight", d.expert_type, n_embd_, kSparkFf, kSparkExperts);
        l.up = tensor("ffn_up_exps.weight", d.expert_type, n_embd_, kSparkFf, kSparkExperts);
        l.down = tensor("ffn_down_exps.weight", d.expert_type, kSparkFf, n_embd_, kSparkExperts);
        b.probs_b.resize(kSparkExperts);
        std::memcpy(b.probs_b.data(), tensor("exp_probs_b.bias", kTypeF32, kSparkExperts), kSparkExperts * f);
    }
    std::fprintf(stderr, "strata-poly: DS41_PACK format=%s matrices=%d bytes=%zu stage_bytes=%zu convert_ms=%.3f\n",
                 mode, matrices, dense_bytes, d.stage_bytes, convert_ms);
    std::fprintf(stderr, "strata-poly: native DSpark 1214, block 5, taps 37..39, grouped %s on CPU\n",
                 d.mre ? "IQ2_XXS" : "MXFP4");
}

// Plan only after the trunk, prompt buffers and KV cache have been allocated.
// The optional arena is engine-owned and immutable after the one-time upload.
// Keep the original staging slot for every projection that does not fit.
void DeepSeek4::spark_cache() {
    auto& d = spark_;
    const auto start = SparkClock::now();
    size_t avail = 0, total = 0;
    ck(cudaMemGetInfo(&avail, &total), "DSpark cache budget");
    const size_t reserve = size_t(std::max({1024, opt_.vram_reserve_mib, asked_reserve_mib_})) << 20;
    const size_t floor = reserve + d.workspace_margin;
    size_t budget = avail > floor ? avail - floor : 0;
    // On 8 GiB cards the draft cache alone can take all available space.
    // Share that space, never the configured reserve or the graph margin.
    if (d.plan_hybrid) budget -= std::min(d.mre ? budget : budget / 2, size_t(96) << 20);
    // Keep the 1214 control's seven resident draft matrices. Only give
    // newly available space to the target, not to the draft.
    // The short-context release control fits six Q4 matrices (118.83 MiB).
    if (ds41_partial_attention()) budget = std::min(budget, size_t(124600320));
    else if (attn_stage_ || ds41_requant_) budget = std::min(budget, size_t(131235840));
    const bool probe12 = ds41_sched.compact;
    // Match the exact single 18 MiB output projection in the 8K control.
    // The existing stable sort decides the order. The postcondition checks identity.
    if (probe12) budget = std::min(budget, ds41_sched.draft_limit);
    std::vector<Dev> weights;
    if (!d.mre) weights.push_back(d.w2);
    for (const auto& l : d.layers) {
        const auto& b = l.block;
        weights.insert(weights.end(), {b.q_a, b.q_b, b.wo_a, b.wo_b,
                                        l.shared_gate, l.shared_up, l.shared_down});
    }
    const auto bytes = [](const Dev& w) { return spark_matrix_bytes(w.type, w.n_in, w.n_out); };
    std::stable_sort(weights.begin(), weights.end(), [&](const Dev& a, const Dev& b) { return bytes(a) > bytes(b); });
    size_t used = 0;
    std::vector<Dev> selected;
    for (const auto& w : weights) {
        const size_t size = bytes(w);
        if (!size || size % 256 || size > budget - used) continue;
        selected.push_back(w);
        used += size;
    }
    if (probe12)
        std::fprintf(stderr,"DS41_SCHED_DRAFT count=%zu bytes=%zu\n",selected.size(),used);
    if (used) {
        auto* out = static_cast<uint8_t*>(dmalloc(used, d.mre ? "DSpark MRE cache" : "DSpark Q4 cache"));
        for (const auto& w : selected) {
            ck(cudaMemcpyAsync(out, w.p, bytes(w), cudaMemcpyHostToDevice, cs(st_)), "DSpark cache fill");
            d.copies.push_back({w.p, out});
            out += bytes(w);
        }
        sync_st("DSpark cache fill");
    }
    d.plan_cache = false;
    size_t left = 0;
    ck(cudaMemGetInfo(&left, &total), "DSpark cache free");
    std::fprintf(stderr,
        "strata-poly: DS41_CACHE matrices=%zu bytes=%zu before=%zu after=%zu reserve=%zu fill_ms=%.3f\n",
        d.copies.size(), used, avail, left, reserve, spark_elapsed(start));
    if (left < reserve) throw std::runtime_error("DS41 draft cache breached VRAM reserve");
}

void DeepSeek4::spark_sync(const char* label) {
    const auto t = spark_.profile ? SparkClock::now() : SparkClock::time_point{};
    sync_st(label);
    if (spark_.profile) spark_.sync_ms += spark_elapsed(t);
}

Dev DeepSeek4::spark_stage(Dev w) {
    const size_t bytes = spark_matrix_bytes(w.type, w.n_in, w.n_out);
    if (!bytes || (w.type != spark_.fc.type && !(spark_.mre && w.type == uint32_t(strata::quant::Type::Q8_0))) ||
        bytes > spark_.stage_bytes)
        throw std::logic_error("DSpark stage overflow");
    if (spark_.use_cache) {
        for (const auto& c : spark_.copies) {
            if (c.src != w.p) continue;
            w.p = c.gpu;
            spark_.saved += bytes;
            ++spark_.hits;
            return w;
        }
    }
    const auto t = spark_.profile ? SparkClock::now() : SparkClock::time_point{};
    ck(cudaMemcpyAsync(spark_.stage, w.p, bytes, cudaMemcpyHostToDevice, cs(st_)), "DSpark stage");
    if (spark_.profile) spark_.copy_ms += spark_elapsed(t);
    ++spark_.staged;
    spark_.transferred += bytes;
    w.p = spark_.stage;
    return w;
}

// The draft has three routed experts out of 128 and one shared expert.
// Group the fifteen routes by matrix address in the same worker pool as the target.
void DeepSeek4::spark_ffn(SparkLayer& l) {
    auto& d = spark_;
    constexpr int n = kSparkRows, width = n * kSparkFf;
    const size_t row = spark_matrix_bytes(d.expert_type, n_embd_, kSparkFf);
    lin(l.router, xn_, d.router, n);
    ck(cudaMemcpyAsync(d.h_router, d.router, n * kSparkExperts * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "DSpark router");
    ck(cudaMemcpyAsync(d.h_x, xn_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "DSpark hidden");
    spark_sync("DSpark routing");
    CpuExpert jobs[n * kSparkUsed];
    // Approximate only the proposal. Verification still runs the complete target.
    static const bool two = Dsv41Groups::enabled("STRATA_POLY_DS41_DRAFT_TWO");
    const int used = two ? 2 : kSparkUsed;
    if (two) {
        static const bool once = (std::fprintf(stderr, "DS41_DRAFT_TWO routes=10\n"), true);
        (void)once;
    }
    for (int t = 0; t < n; ++t) {
        float score[kSparkExperts], pick[kSparkExperts];
        for (int e = 0; e < kSparkExperts; ++e) {
            float x = d.h_router[t * kSparkExperts + e];
            score[e] = std::sqrt(x > 20.f ? x : std::log1p(std::exp(x)));
            pick[e] = score[e] + l.block.probs_b[e];
        }
        float sum = 0;
        for (int k = 0; k < used; ++k) {
            int best = int(std::max_element(pick, pick + kSparkExperts) - pick);
            pick[best] = -INFINITY;
            const size_t off = size_t(best) * row;
            jobs[t * used + k] = {l.gate + off, l.up + off, l.down + off, score[best], t};
            sum += score[best];
        }
        for (int k = 0; k < used; ++k)
            jobs[t * used + k].weight *= 1.5f / std::max(sum, kMinWeightSum);
    }
    // Reuse Engram workspace. It holds 5 * n_embd_ floats per target row.
    float* gate = eg_kv_;
    float* up = gate + width;
    float* product = up + width;
    lin(spark_stage(l.shared_gate), xn_, gate, n);
    lin(spark_stage(l.shared_up), xn_, up, n);
    swiglu_clamp(gate, up, product, width, 10.f, st_);
    lin(spark_stage(l.shared_down), product, fo_, n);
    const auto t0 = d.profile ? SparkClock::now() : SparkClock::time_point{};
    cpu_experts(*workers_, jobs, n * used, n, d.expert_type, d.expert_type, d.expert_type, n_embd_, kSparkFf,
                d.h_x, 10.f, false, d.h_cpu);
    if (d.profile) d.experts_ms += spark_elapsed(t0);
    ck(cudaMemcpyAsync(d.cpu, d.h_cpu, n * n_embd_ * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "DSpark experts");
    axpy(d.cpu, 1.f, fo_, n * n_embd_, true, st_);
    hc_post(fo_, hcw_, r_, n_embd_, n, st_);
}

#ifdef STRATA_DS41_R2_CUDA
// Rebind transient storage only. Leave the attention rings and tape intact.
void DeepSeek4::spark_workspace(bool direct, bool grow) {
    const auto start = SparkClock::now();
    auto& d = spark_;
    const int prompt = Ds41PrefillBatch::prompt_rows(opt_.max_context);
    const int wide = grow ? opt_.window : prompt;
    const int target_rows = grow ? prompt : opt_.window;
    const Ds41IndexLayout index{opt_.max_context};
    const auto matches = [&](int count) {
        return score_ && score_rows_ == count && score_stride_ == index.context &&
               bool(max41_) == index.sparse() && bool(shortlist_) == index.sparse() &&
               bool(short_keys_) == index.sparse();
    };
    if (grow && !direct) throw std::logic_error("unexpected workspace growth");
    const bool compatible = direct ? long41_ && Ds41PrefillBatch::long_spark(opt_.max_context) &&
          !opt_.graphs && matches(wide) && idx_top_k_==512 && head_dim_==512 && idx_dim_==128 &&
          !Dsv41Groups::enabled("STRATA_POLY_DS41_PREFILL_RELEASE") :
          !long41_ && opt_.max_context==384;
    if (!v41_ || !compatible || opt_.batch || opt_.gpu_experts ||
        opt_.pool_uncached || opt_.window != kSparkRows + 1 || split_ || next_ || two_scratch_ ||
        prompt_lends_ || in_read_ || recording_ || windowed_ || in_step_ || rows_of_ ||
        rows_ != wide || read_rows_ != wide || buf_rows_ != wide ||
        !scratch_ || !eg_input_ || !full_window_passes_.empty())
        throw std::logic_error("DS41 workspace not idle");
    const auto owns = [&](void* p) {
        return std::count(dev_allocs_.begin(), dev_allocs_.end(), p) == 1;
    };
    if (!owns(scratch_) || !owns(eg_input_) || scratch_ == eg_input_)
        throw std::logic_error("DS41 prompt buffer ownership");
    std::vector<void*> retired{scratch_,eg_input_};
    if (direct) {
        // dense_tiles restores its offsets before returning. Only original
        // allocation heads may be retired. B.raw, B.rows, B.keys and the
        // uncommitted compressor rings are separate persistent allocations.
        retired.insert(retired.end(), {stage41_, slots_, sel_});
        // max41_ and score_ are views into scratch_. Keep the candidate
        // buffers at prompt capacity so replay never needs a second copy.
        if (index.sparse() && (!owns(shortlist_) || !owns(short_keys_)))
            throw std::logic_error("RD12 candidate buffer ownership");
        for (void* p : retired) {
            if (!p || !owns(p) || std::count(retired.begin(),retired.end(),p)!=1 ||
                p==d.features || p==eg_host_ || p==shortlist_ || p==short_keys_)
                throw std::logic_error("RD12 buffer ownership");
            for (const auto& b:blocks_)
                if (p==b.raw || p==b.keys || p==b.rows || p==b.comp.kv || p==b.comp.score ||
                    p==b.idx.kv || p==b.idx.score) throw std::logic_error("RD12 permanent storage");
        }
    }
    const size_t graphs = graphs_.size();
    if (graphs) drop_all_recordings(); // includes a device barrier, invalidates the old addresses
    else ck(cudaDeviceSynchronize(), "DS41 prefill barrier");
    size_t before = 0, after = 0, total = 0;
    ck(cudaMemGetInfo(&before, &total), "DS41 prefill free");
    float* old = scratch_;
    const size_t old_bytes = scratch_at_ * sizeof(float);
    const size_t eg_row = 2 * size_t(kWidth) * sizeof(float);
    // Same count/bind passes as Engine::alloc. Limit subsequent reads too.
    // Leave attention ring sizes, KV contents, feature tape and host buffers intact.
    const auto layout = [&](int count, float* ptr) {
        rows_ = read_rows_ = buf_rows_ = count;
        scratch_ = ptr;
        scratch_at_ = 0;
        wf_ = nullptr;
        shared_scratch();
        assign_scratch();
        return scratch_at_ * sizeof(float);
    };
    const size_t stage_row = direct ? size_t(idx_top_k_)*head_dim_*sizeof(uint16_t) : 0;
    const size_t index_row = direct ? size_t(idx_top_k_)*sizeof(int32_t) : 0;
    const size_t aux_row = stage_row + 2*index_row;
    const size_t bytes = layout(target_rows, nullptr);
    const size_t reserve = size_t(std::max({1024, opt_.vram_reserve_mib, asked_reserve_mib_})) << 20;
    if (layout(wide, old) != old_bytes || !bytes || (grow ? bytes <= old_bytes : bytes >= old_bytes) ||
        before < reserve + bytes + target_rows * (eg_row + aux_row) + (size_t(8) << 20))
        throw std::runtime_error("DS41 decode layout or VRAM headroom");
    // Do not publish new pointers until the complete replacement fits.
    const size_t first_new = dev_allocs_.size();
    size_t peak_free = before;
    try {
        auto* compact = static_cast<float*>(dmalloc(bytes, "DS41 workspace"));
        auto* eg = static_cast<float*>(dmalloc(target_rows * eg_row, "DS41 Engram inputs"));
        auto* next_stage = stage41_;
        auto* next_slots = slots_;
        auto* next_sel = sel_;
        if (direct) {
            next_stage = static_cast<uint16_t*>(dmalloc(target_rows * stage_row, "RD12 selected KV"));
            next_slots = static_cast<int32_t*>(dmalloc(target_rows * index_row, "RD12 local slots"));
            next_sel = static_cast<int32_t*>(dmalloc(target_rows * index_row, "RD12 selected IDs"));
            ck(cudaMemGetInfo(&peak_free,&total),"RD12 transient headroom");
            if (peak_free<reserve) throw std::runtime_error("RD12 transient headroom");
        }
        if (layout(target_rows, compact) != bytes || (direct && !matches(target_rows)))
            throw std::logic_error("DS41 decode layout drift");
        eg_input_ = eg;
        stage41_ = next_stage;
        slots_ = next_slots;
        sel_ = next_sel;
    } catch (...) {
        layout(wide, old);
        while (dev_allocs_.size() > first_new) retire_device_buffer(dev_allocs_.back());
        throw;
    }
    for (void* p : retired) {
        retire_device_buffer(p);
    }
    ck(cudaMemGetInfo(&after, &total), "DS41 decode free");
    if (direct) {
        // Expert and draft caches can outlive this turn. The next replay
        // may need a full prompt allocation alongside the compact one.
        if (!grow) d.workspace_margin = std::max(d.workspace_margin,
            old_bytes + wide * (eg_row + aux_row) + (size_t(16) << 20));
        if (after<reserve || (!grow && after<=before)) throw std::runtime_error("RD12 no usable VRAM");
        std::fprintf(stderr,"R2_WORKSPACE grow=%d old_aux=%zu new_aux=%zu peak_free=%zu reserve=%zu before=%zu after=%zu\n",
                     int(grow),wide*aux_row,target_rows*aux_row,peak_free,reserve,before,after);
    }
    std::fprintf(stderr,
        "strata-poly: %s rows=%d decode=%d old_bytes=%zu new_bytes=%zu old_eg=%zu new_eg=%zu "
        "before=%zu after=%zu graphs=%zu switch_ms=%.3f\n",
        grow ? "DS41_EXPAND" : "DS41_RECLAIM", wide, target_rows, old_bytes, bytes, wide * eg_row, target_rows * eg_row, before, after, graphs, spark_elapsed(start));
}
#endif

#ifdef STRATA_DS41_R2_CUDA
// Only the greedy P_MIN caller can promise it never consumes the suffix.
// Still go through Engine::draft for its device, token and position checks.
void DeepSeek4::spark_draft_prefix(int32_t token, int offered, float min_prob) {
    if (!spark_.file || next_ || spark_.markov_limit || offered < 1 || offered > kSparkRows ||
        !(min_prob >= 0.f && min_prob <= 1.f))
        throw std::logic_error("invalid DSpark prefix request");
    struct Reset {
        Spark& d;
        ~Reset() { d.markov_limit = 0; }
    } reset{spark_};
    spark_.markov_limit = offered;
    spark_.markov_min = min_prob;
    float prob;
    draft(token, 0, &prob);
    if (block_n_ < 1 || block_n_ > offered ||
        (block_n_ < offered && block_prob(block_n_ - 1) >= min_prob))
        throw std::logic_error("incomplete DSpark prefix");
}
#endif

void DeepSeek4::guess_block(int32_t token) {
    if (!spark_.file) return Engine::guess_block(token);
    end_read();
    auto& d = spark_;
    constexpr int n = kSparkRows;
    if (pos_ < 1 || pos_ > d.captured || pos_ < d.injected || pos_ > opt_.max_context || rows_ < n)
        throw std::logic_error("DSpark features outside committed prefix");
#ifdef STRATA_DS41_R2_CUDA
    if (Ds41Schedule::enabled() && !ds41_sched.planned && d.plan_cache && d.plan_hybrid) {
        size_t free=0,total=0;
        ck(cudaMemGetInfo(&free,&total),"DS41 workspace plan");
        ds41_sched.workspace(free,size_t(std::max({1024,opt_.vram_reserve_mib,asked_reserve_mib_}))<<20);
    }
    if (ds41_sched.compact) {
        if (!Ds41PrefillBatch::enabled() ||
            (rows_ != opt_.window && rows_ != Ds41PrefillBatch::prompt_rows(opt_.max_context)))
            throw std::logic_error("adaptive R2 unexpected row layout");
        if (rows_ != opt_.window) spark_workspace(true, false);
    } else if (d.plan_cache && d.plan_hybrid && Ds41PrefillBatch::enabled() &&
               Dsv41Groups::enabled("STRATA_POLY_DS41_PREFILL_RELEASE")) {
        spark_workspace(false, false);
    }
#endif
    if (d.plan_cache) spark_cache();
    if (d.plan_hybrid) spark_hybrid();
    d.use_cache = !d.copies.empty() && (Dsv41Groups::probe < 0 || (Dsv41Groups::probe & 2));
    d.transferred = d.saved = 0;
    d.hits = d.staged = 0;
    d.copy_ms = d.sync_ms = d.experts_ms = d.embed_ms = 0;
    const auto t0 = d.profile ? SparkClock::now() : SparkClock::time_point{};
    const int base = (int) pos_;
    const int dim = head_dim_, off = dim - n_rot_;
    const auto write_kv = [&](Block& b, const float* x, int p, int count) {
        lin(b.wkv, x, kv_, count);
        rms_norm(kv_, fp(b.kv_norm), kv_, dim, count, d.eps, st_);
        dsv4_rope(kv_, kv_, dim, 1, off, n_rot_, b.rope, p, 1, count, false, 0.f, false, st_);
        store_f16(kv_, b.raw, dim, p, count, st_);
    };
    // Only kept inputs are eligible for injection. Predicted keys start at base,
    // are never used as target features and are overwritten at the next call.
    d.injected = std::max(d.injected, base - kSparkHistory);
    if (Dsv41Groups::enabled("STRATA_POLY_DS41_RD09_INSPECT"))
        std::fprintf(stderr, "RD12_DRAFT base=%d captured=%d injected=%d history=%d\n",
                     base, d.captured, d.injected, std::min(base, kSparkHistory));
    while (d.injected < base) {
        const int slot = long41_ ? d.injected % kSparkTape : d.injected;
        const int count = std::min({n, base - d.injected, long41_ ? kSparkTape - slot : n});
        const float* features = d.features + size_t(slot) * d.fc.n_in;
        if (d.fc_q8) kernels::native_quantize_q8_1(features, d.fc_q8, count * d.fc.n_in, 1, st_);
        lin(d.fc, features, d.hidden, count, d.fc_q8);
        rms_norm(d.hidden, fp(d.encoder_norm), d.hidden, n_embd_, count, d.eps, st_);
        for (auto& l : d.layers) write_kv(l.block, d.hidden, d.injected, count);
        d.injected += count;
    }

    int32_t tokens[n] = {token, 128799, 128799, 128799, 128799};
    const auto embed_start = d.profile ? SparkClock::now() : SparkClock::time_point{};
    embed_rows(tokens, pos_, n, h_r_);
    if (d.profile) d.embed_ms = spark_elapsed(embed_start);
    ck(cudaMemcpyAsync(r_, h_r_, size_t(n) * 4 * n_embd_ * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "DSpark token embeddings");
    for (int i = 0; i < 3; ++i) {
        auto& l = d.layers[i];
        auto& b = l.block;
        collapse(b, i, true, n);
        rms_norm(cur_, fp(l.attn_norm), xn_, n_embd_, n, d.eps, st_);
        lin(spark_stage(b.q_a), xn_, t1_, n);
        rms_norm(t1_, fp(b.q_a_norm), qr_, q_rank_, n, d.eps, st_);
        lin(spark_stage(b.q_b), qr_, q_, n);
        dsv4_rope(q_, q_, dim, n_head_, off, n_rot_, b.rope, base, 1, n, false, 0.f, false, st_);
        write_kv(b, xn_, base, n);
        // All five queries see the anchor's previous 128 keys and the whole noise block.
#ifdef STRATA_DS41_R2_CUDA
        static const bool batch_attend = Dsv41Groups::enabled("STRATA_POLY_DS41_NEW_GPU");
        if (batch_attend) {
            dsv41_spark_attend(q_, b.raw, d.stride, 128 + n, fp(b.sinks), att_, dim, n_head_,
                               1.f / std::sqrt(float(dim)), base + n - 1, n, st_);
        } else
#endif
        {
            const int span = n_head_ * dim;
            for (int t = 0; t < n; ++t)
                dsv4_attend(q_ + t * span, b.raw, d.stride, 128 + n, nullptr, 1, nullptr, 0, 0,
                            fp(b.sinks), att_ + t * span, dim, n_head_, 1.f / std::sqrt(float(dim)),
                            base + n - 1, 1, st_);
        }
        dsv4_rope(att_, att_, dim, n_head_, off, n_rot_, b.rope, base, 1, n, false, 0.f, true, st_);
        // The intermediate lives in ob_, outside the staging buffer. On st_
        // the second copy starts after all groups have consumed the first one.
        const float* projected = project_groups(spark_stage(b.wo_a), n);
        lin(spark_stage(b.wo_b), projected, ao_, n);
        hc_post(ao_, hcw_, r_, n_embd_, n, st_);
        collapse(b, i, false, n);
        rms_norm(cur_, fp(l.ffn_norm), xn_, n_embd_, n, d.eps, st_);
        spark_ffn(l);
    }
    dsv41_read(r_, ffn_pre_, cur_, n_embd_, n, st_);
    // Confidence is conditioned on the hidden state before RMSNorm and on
    // the Markov embedding. The transfer finishes at the first prediction sync.
    ck(cudaMemcpyAsync(d.h_cpu, cur_, size_t(n) * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "DSpark confidence");
    rms_norm(cur_, fp(d.norm), xn_, n_embd_, n, d.eps, st_);
    lin(output_, xn_, wlogits_, n);
    // Semi-autoregressive Markov bias. Only the previous argmax is needed
    // for the next row. No target prediction enters the chain.
    const Dev w2 = d.mre ? d.w2 : spark_stage(d.w2);
    int prev = token;
    int predictions = n;
#ifdef STRATA_DS41_R2_CUDA
    const bool fast_pick = Dsv41Groups::enabled("STRATA_POLY_DS41_DRAFT_FAST");
    const bool check_pick = fast_pick && Dsv41Groups::enabled("STRATA_POLY_DS41_RD09_INSPECT");
    static_assert(kSparkRows * kSparkExperts * sizeof(float) >= 256 * sizeof(Likeliest));
#else
    constexpr bool fast_pick = false, check_pick = false;
#endif
    for (int t = 0; t < n; ++t) {
        if (prev < 0 || prev >= n_vocab_) throw std::runtime_error("invalid DSpark Markov token");
        const size_t stride = strata::quant::row_bytes((int) d.w1.type, d.w1.n_in);
        type_to_floats(d.w1.type, (const uint8_t*) d.w1.p + size_t(prev) * stride, d.h_x, d.w1.n_in);
        ck(cudaMemcpyAsync(d.hidden, d.h_x, 256 * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "DSpark Markov");
        lin(w2, d.hidden, logits_, 1);
        float* col = wlogits_ + size_t(t) * n_vocab_;
#ifdef STRATA_DS41_R2_CUDA
        // The last FFN has consumed the router, and no later row reads this column.
        if (fast_pick)
            dsv41_spark_pick(col, logits_, n_vocab_, reinterpret_cast<Likeliest*>(d.router), h_block_ + t, st_);
#endif
        if (!fast_pick || check_pick) {
            // DSpark requires window == n + 1. Its spare slot holds the reference in inspect mode.
            axpy(logits_, 1.f, col, n_vocab_, true, st_);
            likeliest(col, n_vocab_, h_block_ + (check_pick ? n : t), st_);
        }
        spark_sync("DSpark prediction");
        if (check_pick && h_block_[t].token != h_block_[n].token)
            throw std::runtime_error("DSpark fast Markov argmax mismatch at row " + std::to_string(t));
        float conf = 0.f;
        for (int j = 0; j < n_embd_; ++j) conf += d.h_cpu[t * n_embd_ + j] * d.confidence[j];
        for (int j = 0; j < 256; ++j) conf += d.h_x[j] * d.confidence[n_embd_ + j];
        h_block_[t].prob = 1.f / (1.f + std::exp(-conf));
        prev = h_block_[t].token;
#ifdef STRATA_DS41_R2_CUDA
        // The last row is complete and synchronized, including its confidence.
        // Keep the first failing row so the caller still applies its own cut.
        if (d.markov_limit && (t + 1 == d.markov_limit || !(h_block_[t].prob >= d.markov_min))) {
            predictions = t + 1;
            break;
        }
#endif
    }
    if (d.profile) {
        // Non-overlapping host intervals. The pageable copy calls can block
        // on previous work in st_. These are not hardware DMA counters.
        std::fprintf(stderr,
            "strata-poly: DS41_DRAFT total_ms=%.3f copy_ms=%.3f sync_ms=%.3f experts_ms=%.3f embed_ms=%.3f "
            "copies=%d hits=%d saved=%zu\n",
            spark_elapsed(t0), d.copy_ms, d.sync_ms, d.experts_ms, d.embed_ms, d.staged, d.hits, d.saved);
    }
    if (std::getenv("STRATA_POLY_DS41_TRANSFER_TRACE"))
        std::fprintf(stderr, "strata-poly: DS41_TRANSFER bytes=%zu\n", d.transferred);
    if (check_pick) std::fprintf(stderr, "DS41_DRAFT_FAST checked=%d\n", predictions);
    block_n_ = predictions;
}

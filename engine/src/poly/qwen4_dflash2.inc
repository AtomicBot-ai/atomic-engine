// Included by qwen4.cpp inside strata::poly. One request owns the ring.
// Only the retained target prefix may enter the committed ring.
struct Qwen4::DFlash {
    static constexpr int width = 2048, vocab = 248320, ring = 2048, batch = 8, tiles = (vocab + 1023) / 1024;
    static constexpr int proposals = batch - 1, output_words = proposals * (2 + 32);
    static constexpr int edge_words = (1 + (proposals - 1) * 16) * 16;
    float confidence[proposals] = {};
    float host[output_words + edge_words]{};
    int last_count = 0, last_anchor = 0;
    float* live_inputs;
    Qwen4& e;
    struct Conv {
        Dev norm, base, projection;
    };
    struct Layer {
        Conv attention, mlp;
        Dev q, k, v, o, qn, kn, gate, up, down;
        float *keys, *values;
    } layers[5];
    Dev fc, context_norm, norm, selector, predecessor, successor;
    float *pending, *hidden, *normalized, *coeff, *input, *q, *k, *v, *attention, *projected, *gate, *up, *scores,
        *logits, *parts, *top, *codes, *chosen;
    void* quantized;
    int32_t* row_ids = nullptr;  // fixed address through graph capture and replay
#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
    void *packed_head = nullptr, *head_scratch = nullptr;
    void pack_head() {
        const Dev& head = e.output_;
        if (!head.p || head.n_in != width || head.n_out != vocab || !q4_draft_head_type_supported(head.type))
            throw std::invalid_argument("--draft-head-q4 needs compatible Qwen4 output weights");
        const int rows = e.Engine::draft_rows();
        const size_t size = q4_draft_head_bytes(width, rows);
        packed_head = allocate(size);
        head_scratch = allocate(q4_draft_head_act_bytes(width, proposals));
        q4_draft_head_pack(head.p, head.type, width, vocab, row_ids, rows, packed_head, e.st_);
        ck(cudaStreamSynchronize(cs(e.st_)), "DFlash2 Q4_0 pack");
        std::fprintf(stderr, "Qwen4 DFlash2 Q4_0 rows=%d bytes=%zu verifier=%d source=%u\n",
                     rows, size, vocab, head.type);
    }
#endif
    int fused_groups = 0;
    int rank_flags = 0, ranked = 0, changed = 0;
    int commit_rows = batch;
    bool short_graph = false;
#ifdef STRATA_ARV_CUDA
    std::unique_ptr<Mmq> prompt_mm;
    void* prompt_q = nullptr;
#endif
    int capacity, position = 0;
    std::vector<float> embeddings;
    size_t bytes = 0;

    // Diagnostic only. Stream intervals include any gaps between launches.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    bool proposal_pdl = false;
    cudaStream_t projection = nullptr;
    cudaEvent_t fork = nullptr, joined = nullptr;
    int staged = 0;
    int early_calls = 0, early_rows = 0, skipped_rows = 0;
    bool profile = std::getenv("STRATA_DF2_PROFILE") != nullptr;
    cudaEvent_t events[24] = {};
    int marks = 0;
    ~DFlash() {
        if (early_calls)
            std::fprintf(stderr, "DF2_EARLY windows=%d retained=%d discarded=%d\n", early_calls, early_rows, skipped_rows);
        if (projection) cudaStreamDestroy(projection);
        if (fork) cudaEventDestroy(fork);
        if (joined) cudaEventDestroy(joined);
        if (ranked) std::fprintf(stderr, "DF2_RANK_STATS calls=%d changed=%d\n", ranked, changed);
        for (auto event : events)
            if (event) cudaEventDestroy(event);
    }
    void mark() {
        if (!profile) return;
        auto& event = events[marks++];
        if (!event) ck(cudaEventCreate(&event), "DFlash2 profile event");
        ck(cudaEventRecord(event, cs(e.st_)), "DFlash2 profile mark");
    }
    void report(const char* stage, int n) {
        if (!profile) return;
        ck(cudaEventSynchronize(events[marks - 1]), "DFlash2 profile wait");
        std::fprintf(stderr, "DF2_MS %s %d", stage, n);
        for (int i = 1; i < marks; ++i) {
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, events[i-1], events[i]), "DFlash2 profile elapsed");
            std::fprintf(stderr, " %.5f", ms);
        }
        std::fprintf(stderr, "\n");
        marks = 0;
    }
#else
    void mark() {}
    void report(const char*, int) {}
#endif

    void* allocate(size_t n) {
        bytes += n;
        return e.dmalloc(n, "Qwen4 DFlash2");
    }
    float* buffer(size_t n) { return static_cast<float*>(allocate(n * sizeof(float))); }

    explicit DFlash(Qwen4& engine) : e(engine), embeddings(batch * width) {
        if (joint && e.opt_.qwen4_tree) throw std::invalid_argument("tree8 requires the greedy selector");
        Shards file(e.opt_.qwen4_dflash);
        auto require = [](bool ok, const std::string& field) {
            if (!ok)
                throw std::runtime_error("incompatible Qwen4 DFlash2 GGUF: " + field);
        };
        auto number = [&](const char* name, double expected) {
            auto m = file.get(name);
            require(m && m->is_num() && m->num() == expected, name);
        };
        auto text = [&](const char* name, const char* expected) {
            auto m = file.get(name);
            require(m && m->s == expected, name);
        };
        text("general.architecture", "dflash");
        number("dflash.block_count", 5);
        number("dflash.block_size", batch);
        number("dflash.embedding_length", width);
        number("dflash.feed_forward_length", 6144);
        number("dflash.attention.head_count", 16);
        number("dflash.attention.head_count_kv", 2);
        number("dflash.attention.key_length", 128);
        number("dflash.attention.value_length", 128);
        number("dflash.attention.sliding_window", ring);
        number("dflash.attention.causal", 1);
        number("dflash.attention.layer_norm_rms_epsilon", 1.e-6f);
        number("dflash.rope.dimension_count", 128);
        number("dflash.rope.freq_base", 10000000);
        number("dflash.conv_kernel_size", 2);
        number("dflash.conv_group_size", 16);
        number("dflash.selector_rank", 256);
        number("dflash.selector_top_k", 16);
        number("tokenizer.ggml.mask_token_id", 248077);
        const auto* taps = file.get("dflash.target_layers");
        const auto* sliding = file.get("dflash.attention.sliding_window_pattern");
        require(taps && sliding && taps->items.size() == 5 && sliding->items.size() == 5, "layer layout");
        for (int i = 0; i < 5; ++i)
            require(taps->items[i].num() == 20 + 4 * i && sliding->items[i].num() == 1,
                    "mixed inputs and sliding window");
        auto tokens = file.get("tokenizer.ggml.tokens");
        require(tokens && tokens->count == vocab && e.n_vocab_ == vocab, "vocabulary");
        enum class Weight { Quantized, Float, Selector };
        const auto q4_k = uint32_t(quant::Type::Q4_K);
        const auto bf16 = uint32_t(quant::Type::BF16);
        auto load = [&](const std::string& name, int in, int out = 1, Weight want = Weight::Quantized) {
            const auto* t = file.find(name);
            require(t && !t->shape.empty() && t->shape[0] == unsigned(in) && t->elements() == uint64_t(in) * out, name);
            const bool quantized = (t->type == q4_k || t->type == uint32_t(quant::Type::Q6_K) || t->type == q8) &&
                                   kernels::native_mmvq_supported(t->type);
            require(want == Weight::Float ? t->type == uint32_t(quant::Type::F32)
                                          : quantized || (want == Weight::Selector && t->type == bf16),
                    name);
            size_t n = file.payload(*t);
            void* dst = allocate(n + 256);
            ck(cudaMemcpy(dst, file.data(*t), n, cudaMemcpyHostToDevice), "DFlash2 weight");
            return Dev{dst, t->type, in, out};
        };
        fc = load("fc.weight", 5 * width, width);
        context_norm = load("enc.output_norm.weight", width, 1, Weight::Float);
        norm = load("output_norm.weight", width, 1, Weight::Float);
        selector = load("selector_hidden.weight", width, 256, Weight::Selector);
        predecessor = load("selector_predecessor.weight", 256, vocab, Weight::Selector);
        successor = load("selector_successor.weight", 256, vocab, Weight::Selector);
        require((predecessor.type == q4_k || predecessor.type == bf16) && successor.type == predecessor.type,
                "matching Q4_K or BF16 selector tables");
        // The RadixArk export uses mixed HC inputs and omits the optional feature tag.
        if (file.get("dflash.target_feature") || predecessor.type != bf16)
            text("dflash.target_feature", "hc_mixed");
        if (file.get("dflash.logit_scale"))
            number("dflash.logit_scale", 1.0);
        for (int i = 0; i < 5; ++i) {
            auto& l = layers[i];
            std::string p = "blk." + std::to_string(i) + ".";
            auto conv = [&](const char* name, const char* rms) {
                return Conv{load(p + rms, width, 1, Weight::Float), load(p + name + "_base", width, 4, Weight::Float),
                            load(p + name + "_proj.weight", width, 512)};
            };
            l.attention = conv("attn_conv", "attn_norm.weight");
            l.mlp = conv("ffn_conv", "ffn_norm.weight");
            l.q = load(p + "attn_q.weight", width, width);
            l.k = load(p + "attn_k.weight", width, 256);
            l.v = load(p + "attn_v.weight", width, 256);
            l.o = load(p + "attn_output.weight", width, width);
            l.qn = load(p + "attn_q_norm.weight", 128, 1, Weight::Float);
            l.kn = load(p + "attn_k_norm.weight", 128, 1, Weight::Float);
            l.gate = load(p + "ffn_gate.weight", width, 6144);
            l.up = load(p + "ffn_up.weight", width, 6144);
            l.down = load(p + "ffn_down.weight", 6144, width);
            l.keys = buffer((ring + batch) * 256);
            l.values = buffer((ring + batch) * 256);
        }
        capacity = std::max(batch, std::min(e.opt_.prompt_batch, e.opt_.max_context));
        if (e.basin_device_)
            capacity = std::max(capacity, std::min(ring, int(e.opt_.max_context)));
        pending = buffer(size_t(capacity) * 5 * width);
#ifdef STRATA_ARV_CUDA
#if !defined(STRATA_USE_HIP)
        const char* pdl = std::getenv("STRATA_POLY_DF2_PDL");
        proposal_pdl = e.opt_.graphs && !profile && pdl && !std::strcmp(pdl, "1") && kernels::pdl_supported();
#endif
        const char* short_mode = std::getenv("STRATA_DF2_SHORT");
        short_graph = e.basin_device_ && short_mode && !std::strcmp(short_mode, "1");
        // Private staging survives the target lending its prompt scratch to experts.
        const auto fits = [](const Dev& w) { return Mmq::fits(w.type, w.n_out, w.n_in); };
        bool supported = e.df_fast_ && fits(fc);
        for (auto& l : layers) supported = supported && fits(l.k) && fits(l.v);
        if (supported) {
            commit_rows = std::min(capacity, 256);
            prompt_mm = std::make_unique<Mmq>();
            prompt_q = allocate(Mmq::q8_bytes(commit_rows, 5 * width));
        }
#endif
        hidden = buffer(commit_rows * width);
        normalized = buffer(commit_rows * width);
        coeff = buffer(batch * 512);
        input = buffer(batch * width);
        q = buffer(batch * width);
        k = buffer(commit_rows * 256);
        v = buffer(commit_rows * 256);
        attention = buffer(batch * width);
        projected = buffer(batch * width);
        gate = buffer(batch * 6144);
        up = buffer(batch * 6144);
        scores = buffer(batch * 16 * ring);
        // CUDA also uses logits for 32 partial attention reductions per head.
        constexpr int attention_words = batch * 16 * 32 * 130;
#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
        const char* fused = std::getenv("STRATA_POLY_DF2_FUSED_TOPK");
        if (e.opt_.draft_head_q4 && fused && !std::strcmp(fused, "1")) {
            int device = 0, sms = 0;
            ck(cudaGetDevice(&device), "DFlash2 current device");
            ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "DFlash2 SM count");
            fused_groups = std::min(256, (e.Engine::draft_rows() + 255) / 256);
            if (sms > 0 && sms <= fused_groups) fused_groups -= fused_groups % sms;
            std::fprintf(stderr, "DFlash2 fused Q4_0 top-16 groups=%d SMs=%d\n", fused_groups, sms);
        }
#endif
        // Attention finishes before projection. Fused lists fit in its scratch.
        static_assert(proposals * 256 * 32 <= attention_words);
        logits = buffer(fused_groups ? attention_words : std::max(proposals * e.Engine::draft_rows(), attention_words));
        if (!e.draft_vocab_ids_.empty()) {
            const size_t size = e.draft_vocab_ids_.size() * sizeof(int32_t);
            row_ids = static_cast<int32_t*>(allocate(size));
            e.h2d(row_ids, e.draft_vocab_ids_.data(), size);
            std::fprintf(stderr, "DFlash2 GPU vocabulary map rows=%zu bytes=%zu\n", e.draft_vocab_ids_.size(), size);
        }
        parts = fused_groups ? logits : buffer(proposals * tiles * 32);
        top = buffer(proposals * 32);
        codes = buffer(proposals * 256);
        // DfSelect packs IDs, probabilities, trace pairs and joint edges in that order.
        // Keep replay metadata at a fixed offset independent of the active count.
        const int words = output_words + (joint || e.opt_.qwen4_tree ? edge_words : 0);
        const char* model = std::getenv("STRATA_DF2_RANK");
        const char* trace = std::getenv("STRATA_DF2_RANK_TRACE");
        rank_flags = (model && *model ? df_rank::enable : 0) |
                     (trace && !std::strcmp(trace, "1") ? df_rank::trace : 0);
        if (rank_flags) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
            throw std::invalid_argument("DFlash2 top-4 ranking requires CUDA");
#endif
            if (joint || e.opt_.qwen4_tree)
                throw std::invalid_argument("DFlash2 top-4 ranking requires the linear selector");
        }
        static_assert(output_words == df_rank::offset && df_rank::end <= output_words + edge_words);
        const int storage = rank_flags ? df_rank::end : words;
        chosen = buffer(storage + 2);
        live_inputs = chosen + storage;
        if (rank_flags & df_rank::enable) {
            std::ifstream in(model);
            std::string tag;
            float w[df_rank::features];
            if (!(in >> tag) || tag != "DF2R1") throw std::invalid_argument("expected DF2R1 rank model");
            for (float& x : w)
                if (!(in >> x) || !std::isfinite(x) || std::abs(x) > 1000.f)
                    throw std::invalid_argument("invalid DF2R1 coefficient");
            if (in >> tag) throw std::invalid_argument("extra DF2R1 coefficients");
            ck(cudaMemcpy(chosen + df_rank::weights, w, sizeof(w), cudaMemcpyHostToDevice), "DFlash2 rank weights");
            std::fprintf(stderr, "DFlash2 learned top-4 selector DF2R1 enabled\n");
        }
        if (joint) std::fprintf(stderr, "DFlash2 joint selector=%s\n", joint == 1 ? "prefix" : "map");
        quantized = allocate(batch * kernels::native_q8_1_bytes(5 * width));
        for (int i = 1; i < batch; ++i)
            e.embed(248077, embeddings.data() + i * width);
        std::fprintf(stderr, "DFlash2 proposal vocabulary=%d verifier=%d\n", e.Engine::draft_rows(), vocab);
        std::fprintf(stderr, "Qwen4 native DFlash2: %s selector, GPU ring=%d, allocated=%zu bytes, %s\n",
                     predecessor.type == bf16 ? "BF16" : "Q4_K", ring, bytes,
                     e.opt_.draft_head_q4 ? "Q4_0 proposal head requested" : "shared target head");
#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
        const char* early = std::getenv("STRATA_POLY_DF2_EARLY_COMMIT");
        if (early && !std::strcmp(early, "1") && !profile && e.opt_.graphs && !e.opt_.qwen4_tree &&
            e.basin_device_ && !e.opt_.batch && !e.split_) {
            auto rc = cudaStreamCreateWithFlags(&projection, cudaStreamNonBlocking);
            if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
            if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&joined, cudaEventDisableTiming);
            if (rc != cudaSuccess) {
                if (projection) cudaStreamDestroy(projection);
                if (fork) cudaEventDestroy(fork);
                if (joined) cudaEventDestroy(joined);
                projection = nullptr;
                fork = joined = nullptr;
                if (rc != cudaErrorMemoryAllocation) ck(rc, "DFlash2 projection resources");
                cudaGetLastError();
                std::fprintf(stderr, "DFlash2 early projection unavailable, using retained rows only\n");
            }
        }
#endif
    }

    const int joint = [] {
        const char* mode = std::getenv("STRATA_DF2_JOINT");
        if (!mode || !std::strcmp(mode, "0")) return 0;
        if (!std::strcmp(mode, "prefix")) return 1;
        if (!std::strcmp(mode, "map")) return 2;
        throw std::invalid_argument("STRATA_DF2_JOINT expects 0, prefix or map");
    }();
    const bool trace_top = std::getenv("STRATA_DF2_TOPK") != nullptr;
    bool live = false;
    int metadata[2] = {};
    // During graph construction the draft kernels use a private stream.
    // The target always keeps e.st_, including while computing logits.
    void* projection_stream = nullptr;
    void* work_stream() const { return projection_stream ? projection_stream : e.st_; }
    void run(unsigned groups, Q4Args args) {
        if (args.op == Q4Op::DfSelect && predecessor.type == uint32_t(quant::Type::BF16))
            args.stride |= kDFlashBf16Codes;
        if (live && ((args.op >= Q4Op::DfRope && args.op <= Q4Op::DfValues) || args.op == Q4Op::DfSelect)) {
            args.pos = -1;
            args.p[5] = projection_stream ? static_cast<const void*>(e.at_) : live_inputs;
        }
        strata::poly::q4_run(work_stream(), groups, args);
    }
    // Projections on this stream can share the scratch buffer until the next quantization.
    const void* quantize(const float* x, int cols, int n) {
        kernels::native_quantize_q8_1(x, quantized, n * cols, 1, work_stream());
        return quantized;
    }
    void project(const Dev& w, const void* xq, float* y, int n) {
        kernels::native_mmvq(w.type, w.p, xq, y, w.n_in, w.n_out, n, work_stream());
    }
    void linear(const Dev& w, const float* x, float* y, int n) {
        project(w, quantize(x, w.n_in, n), y, n);
    }
    void normalize(const float* x, const Dev& w, float* y, int n) { rms_norm(x, fp(w), y, w.n_in, n, 1.e-6f, work_stream()); }
    void kv(Layer& l, const void* xq, int n, bool temporary) {
        project(l.k, xq, k, n);
        project(l.v, xq, v, n);
        store_kv(l, n, temporary);
    }
    void store_kv(Layer& l, int n, bool temporary) {
        normalize(k, l.kn, k, n * 2);
        run(n * 2, {{k}, Q4Op::DfRope, n, position, 2});
        run(n, {{k, v, l.keys, l.values}, Q4Op::DfStore, n, position, int(temporary)});
    }
#ifdef STRATA_ARV_CUDA
    void prompt_commit(const float* taps, int n) {
        int type = -1;
        auto product = [&](const Dev& w, const float* x, float* out) {
            if (type != int(w.type)) {
                type = int(w.type);
                Mmq::quantize(x, nullptr, prompt_q, type, w.n_in, w.n_in, n, e.st_);
            }
            prompt_mm->mul(w.p, type, w.n_out, w.n_in, 0, 1, prompt_q, nullptr, nullptr,
                           n, n, out, w.n_out, e.st_);
        };
        product(fc, taps, hidden);
        normalize(hidden, context_norm, normalized, n);
        type = -1; // All ten K/V products share this new activation.
        for (auto& l : layers) {
            product(l.k, normalized, k);
            product(l.v, normalized, v);
            store_kv(l, n, false);
        }
    }
#endif
    void project_rows(const float* taps, int n, bool temporary) {
        linear(fc, taps, hidden, n);
        normalize(hidden, context_norm, normalized, n);
        const void* context = quantize(normalized, width, n);
        for (auto& l : layers)
            kv(l, context, n, temporary);
    }
    void commit(int keep) {
        if (keep < 1 || position + keep != e.pos_)
            throw std::logic_error("DFlash2 invalid retained prefix");
#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
        if (staged) {
            if (staged != e.win_ || keep > staged || e.dflash_read_end_)
                throw std::logic_error("DFlash2 staged window mismatch");
            // The verification graph joined both streams. Reuse DfStore
            // for wraparound, leaving rejected slots out of the ring.
            for (auto& l : layers)
                run(keep, {{l.keys + ring * 256, l.values + ring * 256, l.keys, l.values},
                           Q4Op::DfStore, keep, position, 0});
            ++early_calls;
            early_rows += keep;
            skipped_rows += staged - keep;
            position += keep;
            staged = 0;
            return;
        }
#endif
        // Prompt K/V depend only on each target row. Earlier rows of a long
        // read will already have expired when the first proposal can see them.
        if (e.dflash_read_end_ && keep > ring) {
            position += keep - ring;
            keep = ring;
        }
        if (keep > capacity)
            throw std::logic_error("DFlash2 retained prefix exceeds staging");
        // capture() packs only this read's retained rows. Skip an additional
        // prefix when later prompt chunks will evict it before the first draft.
        const int skip = e.df_fast_ ? int(std::clamp<int64_t>(e.df_prompt_end_ - ring - position, 0, keep)) : 0;
        position += skip;
        keep -= skip;
        if (!keep) return;
        const float* retained = pending + size_t(skip) * 5 * width;
        mark();
        const bool time_prompt = keep > batch && std::getenv("STRATA_DF2_COMMIT_TIME");
        if (time_prompt) ck(cudaStreamSynchronize(cs(e.st_)), "start prompt commit");
        const auto start = time_prompt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (int j = 0; j < keep;) {
#ifdef STRATA_ARV_CUDA
            if (prompt_mm && keep - j >= 32) {
                const int n = std::min(commit_rows, keep - j);
                prompt_commit(retained + size_t(j) * 5 * width, n);
                position += n;
                j += n;
                continue;
            }
#endif
            const int n = std::min(batch, keep - j);
            project_rows(retained + size_t(j) * 5 * width, n, false);
            position += n;
            j += n;
        }
        if (time_prompt) {
            ck(cudaStreamSynchronize(cs(e.st_)), "finish prompt commit");
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            std::fprintf(stderr, "DF2_COMMIT rows=%d batch=%d ms=%.4f\n", keep, commit_rows, ms);
        }
        mark();
        report("commit", keep);
    }
    void capture(int layer, int n) {
        if (layer < 20 || layer > 36 || layer % 4)
            return;
        // A replayed target graph writes the same staging slots. Advance the
        // host cursor outside capture, once per eval or accepted window.
        int skip = 0, offset = 0;
        if (e.dflash_read_end_) {
            // Different chunks visit this layer before any visits the next.
            // Index by absolute position so all five taps meet in the same row.
            const int64_t first = std::max<int64_t>(position, e.dflash_read_end_ - ring);
            if (e.pos_ + n <= first)
                return;
            skip = int(std::max<int64_t>(0, first - e.pos_));
            offset = int(e.pos_ + skip - first);
            n -= skip;
        }
        if (n < 1 || offset < 0 || offset + n > capacity)
            throw std::logic_error("DFlash2 staging capacity");
        run(n * 8, {{e.xn_ + size_t(skip) * width, pending + size_t(offset) * 5 * width},
                    Q4Op::DfPack, n, (layer - 20) / 4});
    }
    void prepare(const Conv& c, int n) {
        normalize(hidden, c.norm, normalized, n);
        linear(c.projection, normalized, coeff, n);
        run(n * 8, {{normalized, c.base.p, coeff, input}, Q4Op::DfConv, n, 0});
    }
    void finish(const Conv& c, int n) { run(n * 8, {{projected, c.base.p, coeff, hidden}, Q4Op::DfConv, n, 1}); }
    void propose(int anchor, int count, int32_t* ids) {
        if (position != e.pos_ || count < 1 || count > proposals)
            throw std::logic_error("DFlash2 invalid anchor");
        // Causality lets us omit masks beyond the prefix the target can verify.
        const int n = count + 1;
        const int span = short_graph ? (position + n <= 1024 ? 1024 : ring) : std::min(ring, position + n);
        mark();
        e.embed(anchor, embeddings.data());
        ck(cudaMemcpyAsync(hidden, embeddings.data(), n * width * sizeof(float), cudaMemcpyHostToDevice, cs(e.st_)),
           "DFlash2 anchor");
        const auto forward = [&] {
            for (auto& l : layers) {
                prepare(l.attention, n);
                const void* qkv = quantize(input, width, n);
                kv(l, qkv, n, true);
                project(l.q, qkv, q, n);
                normalize(q, l.qn, q, n * 16);
                run(n * 16, {{q}, Q4Op::DfRope, n, position, 16});
                mark();
                run(n * 16 * span, {{q, l.keys, scores}, Q4Op::DfScores, n, position, span});
                mark();
                run(n * 16, {{scores, l.values, attention, logits}, Q4Op::DfValues, n, position});
                mark();
                linear(l.o, attention, projected, n);
                finish(l.attention, n);
                prepare(l.mlp, n);
                const void* gate_up = quantize(input, width, n);
                project(l.gate, gate_up, gate, n);
                project(l.up, gate_up, up, n);
                run(n * 24, {{gate, up}, Q4Op::DfSilu, n});
                linear(l.down, gate, projected, n);
                finish(l.mlp, n);
                mark();
            }
            normalize(hidden + width, norm, normalized, count);
            if (selector.type == uint32_t(quant::Type::BF16))
                e.lin(selector, normalized, codes, count);
            else
                linear(selector, normalized, codes, count);
            const int rows = e.Engine::draft_rows();
            const int groups = fused_groups ? fused_groups : (rows + 1023) / 1024;
#if defined(STRATA_GPU_METAL)
            if (row_ids) {
                if (!kernels::native_mmvq_supported(e.output_.type) || e.output_.scale != 1.f)
                    throw std::invalid_argument("DFlash2 vocabulary needs unscaled native Metal weights");
                const void* xq = quantize(normalized, width, count);
                mmvq_rows_indexed(e.output_.type, e.output_.p, row_ids, xq, logits, width, rows, count, e.st_);
            } else
#elif defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
            if (packed_head) {
                q4_draft_head_columns(packed_head, normalized, head_scratch, logits, rows, count,
                                      e.output_.scale, e.st_, fused_groups);
            } else
#endif
            {
                Dev head = row_ids ? e.draft_output_ : e.output_;
                if (row_ids && (!head.p || head.n_out != rows))
                    throw std::logic_error("missing DFlash2 vocabulary rows");
                head.n_out = rows;
                e.lin(head, normalized, logits, count);
            }
            mark();
            if (!fused_groups) run(count * groups, {{logits, parts}, Q4Op::DfTop, rows, 0, groups});
            run(count, {{parts, top, row_ids}, Q4Op::DfTop, groups * 16, 1, 1});
            Q4Args select{{top, codes, predecessor.p, successor.p, chosen}, Q4Op::DfSelect, count, anchor, int(trace_top || e.opt_.qwen4_tree)};
            if (e.opt_.qwen4_tree && count > 1) {
                select.stride = 2;
                run(1 + (count - 1) * 16, select);
                select.stride = 8;
            }
            if (joint && count > 1) {
                select.stride = 2;
                run(1 + (count - 1) * 16, select);
                select.stride = 4 | int(trace_top);
                select.theta = joint == 2 ? 1.f : 0.f;
            }
            select.stride |= rank_flags;
            run(1, select);
            mark();
        };
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        // Keep separate score grids below and above 1024. Unwritten slots are masked.
        // Keep host embedding reads and transfers outside stream capture.
        if (e.opt_.graphs && !profile && (short_graph || position >= ring)) {
            metadata[0] = position;
            metadata[1] = anchor;
            ck(cudaMemcpyAsync(live_inputs, metadata, sizeof(metadata), cudaMemcpyHostToDevice, cs(e.st_)),
               "DFlash2 live inputs");
            live = true;
            e.replay_dflash(n + (span < ring ? batch : 0), [&] {
                // Only proposal recording owns this scope. A failed graph
                // allocation retries the same callback in direct mode.
                bool& scope = kernels::pdl_scope();
                struct Restore {
                    bool& scope;
                    bool previous;
                    ~Restore() { scope = previous; }
                } restore{scope, scope};
                scope = proposal_pdl && !e.direct_;
                forward();
            });
            live = false;
        } else
#endif
        {
            forward();
        }
        last_count = count;
        last_anchor = anchor;
        const int words = (rank_flags & df_rank::trace) ? df_rank::weights :
                          e.opt_.qwen4_tree && count > 1 ? count * 34 + (1 + (count - 1) * 16) * 16
                                                        : count * (trace_top ? 34 : 2) + int(rank_flags && !trace_top);
        ck(cudaMemcpyAsync(host, chosen, words * sizeof(float), cudaMemcpyDeviceToHost, cs(e.st_)),
           "DFlash2 selector results");
        ck(cudaStreamSynchronize(cs(e.st_)), "DFlash2 proposals");
        report("draft", n);
        for (int i = 0; i < count; ++i) {
            if (!(host[i] >= 0 && host[i] < vocab))
                throw std::runtime_error("invalid DFlash2 selector result");
            ids[i] = int(host[i]);
            confidence[i] = host[count + i];
        }
        if (rank_flags && !trace_top) {
            ++ranked;
            changed += ids[0] != int(host[2 * count]);
        }
        if (rank_flags & df_rank::trace) {
            std::fprintf(stderr, "DF2_RANK %d %d %d", position, anchor, ids[0]);
            for (int i = df_rank::offset; i < df_rank::weights; ++i)
                std::fprintf(stderr, " %.9g", double(host[i]));
            std::fprintf(stderr, "\n");
        }
        if (trace_top) {
            for (int t = 0; t < count; ++t) {
                std::fprintf(stderr, "DF2_TOP %d %d %d", position, t, ids[t]);
                for (int k = 0; k < 16; ++k) {
                    const float* pair = host + 2 * count + 32 * t + 2 * k;
                    std::fprintf(stderr, " %d %.9g", int(pair[1]), double(pair[0]));
                }
                std::fprintf(stderr, "\n");
            }
        }
        if (std::getenv("STRATA_POLY_QWEN4_TRACE")) {
            std::fprintf(stderr, "DF2_NATIVE %d %d", position, anchor);
            for (int i = 0; i < count; ++i)
                std::fprintf(stderr, " %d", ids[i]);
            std::fprintf(stderr, "\n");
        }
    }
};

#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
bool Qwen4::can_stage_dflash(int n) const {
    // All prefix checkpoints must exist, otherwise keep() can rerun a
    // suffix. A replayable text window uploads its live position to at_.
    return df_ && df_->projection && n >= 2 && n <= DFlash::batch && n - 1 <= snap_places_ &&
           !tree_shape_ && !in_read_ && !dflash_read_end_ && images_.empty() && df_->position == pos_ &&
           !df_->staged && df_replay() && all_cached() && !draft_ && !split_;
}

void Qwen4::stage_dflash(int n, const std::function<void()>& logits) {
    auto& d = *df_;
    ck(cudaEventRecord(d.fork, cs(st_)), "DFlash2 tap fork");
    ck(cudaStreamWaitEvent(d.projection, d.fork, 0), "DFlash2 wait for taps");
    // The previous proposal has finished using the eight temporary
    // slots. Never overwrite a historical key before acceptance.
    d.projection_stream = d.projection;
    d.live = true;
    try {
        d.project_rows(d.pending, n, true);
    } catch (...) {
        d.projection_stream = nullptr;
        d.live = false;
        throw;
    }
    d.projection_stream = nullptr;
    d.live = false;
    ck(cudaEventRecord(d.joined, d.projection), "DFlash2 projection done");
    logits();
    ck(cudaStreamWaitEvent(cs(st_), d.joined, 0), "DFlash2 projection join");
}

void Qwen4::staged_dflash(int rows) { df_->staged = rows; }
#endif

void Qwen4::dflash_propose(int anchor, int count, int32_t* ids) {
    df_->propose(anchor, count, ids);
}
const float* Qwen4::dflash_confidence() const {
    return df_ ? df_->confidence : nullptr;
}
void Qwen4::dflash_commit(int keep) {
    restore_dflash_index(keep);
    df_->commit(keep);
}

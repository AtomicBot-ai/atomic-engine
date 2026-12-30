// DSpark target verification on a single CUDA device. Included in deepseek4.cpp.
// Weights stay in GGUF format. HYBRID_DOWN uses the CPU's Q8_K activations,
// including the optional paired gate/up projections. The older whole-expert
// experiment uses Q8_1 instead and can produce different tokens.
#ifdef STRATA_DS41_R2_CUDA
void ds41_r2_swiglu(const float*,float*,int,int,float,void*);
#endif
namespace {

// A synchronous seed can return the remaining CPU experts in profile order.
struct Ds41CpuPrior {
    std::vector<size_t> rank;
    std::vector<size_t> uploaded;
    size_t gpu = 0, seed_bytes = 0, page = 0;
    uint64_t reclaimed = 0;
};

struct Ds41Stream {
    cudaStream_t p = nullptr;
    Ds41Stream() { ck(cudaStreamCreateWithFlags(&p, cudaStreamNonBlocking), "DS41 expert stream"); }
    Ds41Stream(const Ds41Stream&) = delete;
    ~Ds41Stream() { if (p) cudaStreamDestroy(p); }
};

struct Ds41Event {
    cudaEvent_t p = nullptr;
    Ds41Event() { ck(cudaEventCreate(&p), "DS41 expert event"); }
    Ds41Event(const Ds41Event&) = delete;
    ~Ds41Event() { if (p) cudaEventDestroy(p); }
    void record(cudaStream_t s) const { ck(cudaEventRecord(p, s), "DS41 record"); }
    double until(const Ds41Event& end) const {
        float t = 0;
        ck(cudaEventElapsedTime(&t, p, end.p), "DS41 expert time");
        return t;
    }
};

class Ds41CudaExperts final : public Dsv41Hybrid {
    // At most eight down groups per layer. Resident groups may use the same
    // slot for all their tokens. Nothing crosses a layer barrier in flight.
    static constexpr int max_groups = 8;
    struct Slot {
        const uint8_t* key = nullptr;
        uint64_t stamp = 0;
        unsigned heat = 0;
        bool busy = false;
    };
    struct Candidate {
        int group, uses, slot;
        unsigned heat;
        int gu_slot = -1;
        double score = 0;
        int offset = 0;
    };
    // Identity is stable only for this lane's immutable GGUF mapping.
    // The pair is consecutive on device regardless of its host layout.
    struct Resident {
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        size_t bytes = 0;
        uint64_t stamp = 0;
        double score = 0;
        bool busy = false;
        const uint8_t* down = nullptr;
    };
    #include "dsv41_rd09_trace.inc"
    struct Move {
        Candidate job{};
        const uint8_t* src[3]{};
        int slot = -1;
        Ds41Event upload, ready, start, done;
    };
    // By default stage two pairs. The enlarged cache can serve up to
    // one per selected down group. Each route belongs to only one group.
    static constexpr int max_gu = 2;
    static constexpr size_t tile_bytes = 64 * 1024;
    struct GateWork {
        struct Pair {
            int move = 0, slot = 0;
            bool resident = false;
            std::atomic<int> pending[2]{};
            Ds41Event upload[2], ready[2], start, done;
        } pairs[max_groups];
        Ds41Event returned;
        int tiles = 0;
        int uploads[max_groups]{}, upload_count = 0;
        double stage_ms = 0, activation_ms = 0;
    };
    struct Cost {
        // Initial guesses in ms, replaced by observations for this format pair.
        double cpu = .32, stage = .55, copy = .85, compute = .075;
        double tail = 0, gate = 0;
        double gu_kernel = .06, gu_activation = .025;
        unsigned calls = 0;
    };
    std::unordered_map<unsigned, Cost> costs_;
    struct Count {
        uint64_t last = 0;
        unsigned heat = 0;
        double score = 0;
    };
    std::vector<Resident> resident_;
    std::unordered_map<const uint8_t*, Count> uses_;
    std::vector<Slot> slots_;
    const size_t physical_slots_;
    std::array<Move, max_groups> moves_;
    std::unique_ptr<GateWork> gu_;
    int gu_count_ = 0, gu_rows_ = 0, gu_limit_ = max_gu;
    double gate_units_ = 0;
    Ds41Stream upload_, compute_;
    int device_ = -1;
    uint64_t clock_ = 0;
    // The engine owns both contiguous allocations, including the two pinned
    // upload buffers. Scratch for a group is reused in compute-stream order.
    size_t stride_;
    uint8_t *h_, *d_;
    float *hx_, *dx_, *hout_, *dout_, *gate_;
    uint8_t *xq_, *hq_;
    std::vector<float> partial_;
    Batch batch_{};
    Split split_{};
    Cost* cost_ = nullptr;
    Dsv41HybridStats* stats_ = nullptr;
    double host_units_ = 0, all_units_ = 0, gate_ms_ = 0;
    const bool down_only_;
    const char* const hot_list_ = std::getenv("STRATA_POLY_DS41_HOT_LIST");
    const bool frozen_ = hot_list_ && *hot_list_;
    const bool triples_ = frozen_ || Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_TRIPLES");
    std::unordered_map<const uint8_t*, int> calibration_ids_;
    size_t seed_count_ = 0;
#ifdef STRATA_DS41_R2_CUDA
    struct Adaptive {
        Ds41TurnProfile scores;
        struct VerifySwap {
            bool finished = false;
            struct Use { size_t id; int first_row; };
            std::vector<Use> pending;
            std::vector<unsigned> counts;
            unsigned request = 0, windows = 0;
            size_t copied = 0;
        } swap;
        const std::vector<Layer>* prompt_layers = nullptr;
        const Engine* owner = nullptr;
        unsigned prompt_request = 0;
        int prompt_rows = 0;
        bool ready = false;
        std::unordered_map<const uint8_t*,size_t> ids;
        std::vector<Ds41TurnProfile::Move> plan;
        unsigned request = 0;
        size_t cursor = 0, copied = 0, bytes = 0;
        bool done = false;
        SparkClock::time_point start;
        explicit Adaptive(const std::vector<uint32_t>& freq) : scores(freq) {}
    };
    std::unique_ptr<Adaptive> adaptive_;
    void finish_prompt_cache();
    void after_verify(int kept) override;
    size_t seed_id(size_t slot, const std::vector<Layer>& layers) const;
    bool cached_matrix(const uint8_t* gate) const {
        return find(gate) >= 0 || std::any_of(resident_.begin(),resident_.end(),
            [gate](const Resident& r) { return r.gate == gate; });
    }
    void upload_triple(size_t slot, const Layer&, const uint8_t* gate,
                       const uint8_t* up, const uint8_t* down);
    static bool new_prompt() {
        static const bool on = Ds41Schedule::enabled() && Dsv41Groups::enabled("STRATA_POLY_DS41_NEW_PROMPT");
        return on;
    }
#endif
    const bool ordered_ = Dsv41Groups::enabled("STRATA_POLY_DS41_RD09_ORDERED");
    const bool xs_exact_ = ordered_ || Dsv41Groups::enabled("STRATA_POLY_CPU_IQ2XS_EXACT");
    // Match scalar CPU dot order with existing CUDA primitives. Only XXS
    // switches reductions at five rows. Keep original expert and row order.
    static bool ordered_projection(decltype(&ds41_down_q8k) project, int type,
            const uint8_t* weights, const uint8_t* x, float* out, int uses,
            int in_bytes, int out_cols, bool ordered, bool xs_exact, void* stream) {
        if (ordered && type==16 && uses>=5) {
            return project(type,weights,x,out,4,true,stream) &&
                   project(type,weights,x+4*in_bytes,out+4*out_cols,uses-4,true,stream);
        }
        return project(type,weights,x,out,uses,xs_exact,stream);
    }
    // 0 waits for CPU gate/up, 1 publishes Q8_K rows, 2 cancels on unwind.
    std::atomic<int> gate_state_{0};
    int count_ = 0, routes_ = 0;
    double worker_ms_ = 0, stage_ms_ = 0;
    bool bound_ = false, running_ = false;
    Aside worker_;
    const std::function<void()> launch_ = [this] { execute(); };

    // The CUDA worker borrows the current split until join()/drain(). If
    // there is no GPU job the caller issues hints before the CPU pool starts.
    // Never queue a user address or keep a reference to a previous batch.
    struct ExpertReadahead {
#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__) && defined(MADV_WILLNEED)
        // One layer at a time, at most 32 MiB even with all groups cold.
        static constexpr size_t chunk = 512 * 1024;
        static constexpr int max_hints = 64;
        static size_t configure() noexcept {
            if (!Dsv41Groups::enabled("STRATA_POLY_DS41_EXPERT_READAHEAD")) return 0;
            const auto active = [](const char* key) {
                const char* v = std::getenv(key);
                return v && *v && std::strcmp(v, "0");
            };
            const long page = ::sysconf(_SC_PAGESIZE);
            if (page <= 0 || chunk % size_t(page) ||
                active("STRATA_POLY_DS41_EXPERT_PAGES") || active("STRATA_POLY_DS41_COLD_TOUCH") ||
                active("STRATA_POLY_DS41_HYBRID_AHEAD")) {
                std::fprintf(stderr, "DS41_EXPERT_READAHEAD active=0 reason=page_size_or_other_reader\n");
                return 0;
            }
            return size_t(page);
        }
        size_t page = configure();
        size_t batches = 0, workers = 0, hot = 0, cold = 0, hints = 0, advised = 0, capped = 0;

        void issue(const Batch& b, const Split* split) noexcept {
            if (!page) return;
            int calls = max_hints;
            const char* error = "none";
            const auto offer = [&](const uint8_t* src, size_t bytes) {
                if (!page || !calls || !src || !bytes) return;
                const auto p = reinterpret_cast<uintptr_t>(src);
                if (bytes - 1 > UINTPTR_MAX - p) return;
                // A midpoint hit can hide partial eviction. Let the usual
                // CPU loads handle that case without scanning a warm matrix.
                const auto mid = p + bytes / 2;
                unsigned char flags = 0;
                if (::mincore(reinterpret_cast<void*>(mid - mid % page), page, &flags)) {
                    error = "mincore";
                    page = 0;
                    return;
                }
                if (flags & 1) { ++hot; return; }
                ++cold;
                // WILLNEED targets the file cache, without a second copy or
                // a touch pass. Charge the first and last partial pages too.
                const auto base = p - p % page;
                const auto last = p + (bytes - 1);
                const auto end = last - last % page;
                for (auto at = base; calls; ) {
                    const size_t n = std::min(chunk - page, size_t(end - at)) + page;
                    if (::madvise(reinterpret_cast<void*>(at), n, MADV_WILLNEED)) {
                        error = "madvise";
                        page = 0;
                        return;
                    }
                    ++hints;
                    advised += n;
                    --calls;
                    if (end - at < n) break;
                    at += n;
                }
            };
            // Same order as the CPU gate/up jobs, followed by down. Each
            // selected group already accounts for all repeated token uses.
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t* prev = nullptr;
                for (int u = 0; u < b.groups && page && calls; ++u) {
                    if (split && split->on_gpu[u] &&
                        (pass || !split->down_only || split->gpu_gate[u])) continue;
                    const auto& e = b.jobs[b.by[b.starts[u]]];
                    if (e.gate == prev) continue;
                    prev = e.gate;
                    if (pass) offer(e.down, b.down_bytes);
                    else {
                        offer(e.gate, b.gate_bytes);
                        offer(e.up, b.gate_bytes);
                    }
                }
            }
            ++batches;
            workers += split != nullptr;
            capped += !calls;
            if (batches == 1 || batches % 256 == 0 || !page)
                std::fprintf(stderr, "DS41_EXPERT_READAHEAD active=%d batches=%zu worker=%zu hot=%zu "
                             "cold=%zu hints=%zu advised_bytes=%zu capped=%zu error=%s\n",
                             int(page != 0), batches, workers, hot, cold, hints, advised, capped, error);
        }
#else
        void issue(const Batch&, const Split*) noexcept {}
#endif
    } readahead_;

    static double units(int uses) { return 1. + .55 * (uses - 1); }
    static void update(double& value, double sample) {
        // One SSD fault or a driver wake-up must not dominate later layers.
        value += .2 * (std::clamp(sample, value * .25, value * 4.) - value);
    }
#include "dsv41_elastic.inc"
#include "dsv41_background.inc"

    int find(const uint8_t* key) const {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].key == key) return int(i);
        return -1;
    }
    // A verification window visits 40 layers. Halve the contribution of
    // older routes every eight windows, including regularly reused keys.
    double decay(uint64_t stamp) const {
        return std::exp2(-double(clock_ - stamp) / (40 * 8));
    }
    void rank(Candidate& a, const CpuExpert& e) {
        if (frozen_) {
            for (size_t i = 0; i < resident_.size(); ++i) {
                const auto& r = resident_[i];
                if (r.gate != e.gate) continue;
                if (r.up != e.up || r.down != e.down || r.bytes != batch_.gate_bytes)
                    throw std::logic_error("DS41 static key changed");
                a.gu_slot = int(i);
                break;
            }
            return;
        }
        auto& v = uses_[e.gate];
        if (!resident_.empty()) {
            v.score = v.score * decay(v.last) + a.uses;
            a.score = v.score;
            for (size_t i = 0; i < resident_.size(); ++i) {
                auto& r = resident_[i];
                if (r.gate != e.gate || r.up != e.up || r.bytes != batch_.gate_bytes) continue;
                if (triples_ && r.down != e.down) throw std::logic_error("DS41 triple key changed");
                a.gu_slot = int(i);
                r.score = a.score;
                r.stamp = clock_;
                r.busy = true;  // protect hits before selecting any victims
                break;
            }
        }
        const int uses = a.uses;
        v.heat >>= std::min<uint64_t>(15, (clock_ - v.last) / 160);
        v.heat = std::min(65535u, v.heat + unsigned(uses));
        v.last = clock_;
        a.heat = v.heat;
    }
    int admit(const Candidate& a) const {
        if (resident_.empty()) return gu_count_;  // original transient staging
        if (a.gu_slot >= 0) return a.gu_slot;
        if (seed_count_ || compact_end_ || (Ds41Schedule::enabled() && ds41_sched.stall>.06)) return -1;
        // A single busy window is not a reason to evict a frequent pair.
        // Require prior demand and a one-route advantage over the victim.
        // Spare capacity may hold a newly routed group. Only displace
        // a real incumbent on the original repeated-demand criterion.
        if (ceiling_ && !resident_.back().gate && !resident_.back().busy) {
            for (size_t i = 0; i < resident_.size(); ++i)
                if (!resident_[i].gate && !resident_[i].busy) return int(i);
        }
        if (a.score - a.uses < 2.) return -1;
        int best = -1;
        double low = a.score - 1.;
        for (size_t i = 0; i < resident_.size(); ++i) {
            const auto& r = resident_[i];
            if (r.busy) continue;
            if (!r.gate) return int(i);
            const double score = r.score * decay(r.stamp);
            if (score < low) {
                low = score;
                best = int(i);
            }
        }
        return best;
    }
    int victim() const {
        int best = -1;
        unsigned coldest = ~0u;
        for (size_t i = std::max(seed_count_,compact_end_); i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.busy) continue;
            if (!s.key) return int(i);
            const unsigned score = s.heat >> std::min<uint64_t>(15, (clock_ - s.stamp) / 160);
            if (best < 0 || score < coldest || (score == coldest && s.stamp < slots_[best].stamp)) {
                best = int(i);
                coldest = score;
            }
        }
        return best;
    }
    int first(int group) const { return batch_.by[batch_.starts[group]]; }
    size_t bytes() const { return (down_only_ ? 0 : 2 * batch_.gate_bytes) + batch_.down_bytes; }

    bool prompt_running_ = false;
    Dsv41HybridStats* resident_verify_ = nullptr;
    const Split* submit_resident(const Batch&, Dsv41HybridStats*);
    bool prompt_order() const { return prompt_running_ && !resident_verify_; }
    bool device_activation() const {
        if (!resident_verify_ || !Ds41Schedule::enabled()) return false;
#if defined(__linux__) || (defined(_WIN32) && defined(STRATA_DS41_R2_CUDA))
        // The GPU approximates the measured Linux host expf. Other libm
        // implementations may round differently, so require explicit opt-in.
        static const bool opt_in = Dsv41Groups::enabled("STRATA_POLY_DS41_R2_DEVICE_ACT");
        return opt_in;
#else
        return true;
#endif
    }
    std::vector<Candidate> prompt_jobs_;
#ifdef STRATA_DS41_R2_CUDA
    // Both verifier paths have finished reading input in the same stream.
    // The activation and packed Q8_K rows reuse their existing scratch.
    void activate_resident(int at, uint8_t* d, cudaStream_t st) {
        const auto& b = batch_;
        ds41_r2_swiglu(dout_,gate_,hidden,at,b.limit,st);
        ::strata::kernels::quantize_q8_K(gate_,d,int64_t(at)*hidden,st);
        // Optional diagnostic on the exact resident projections. Never feed
        // reference values back to the device or touch the other CPU jobs.
        static const bool check_act = Dsv41Groups::enabled("STRATA_POLY_DS41_R2_CHECK_ACT");
        if (check_act) {
            std::vector<float> gu(size_t(at)*2*hidden), act(size_t(at)*hidden);
            std::vector<uint8_t> packed(size_t(at)*q8k_bytes);
            ck(cudaMemcpyAsync(gu.data(),dout_,gu.size()*sizeof(float),cudaMemcpyDeviceToHost,st),"R2 check GU");
            ck(cudaMemcpyAsync(act.data(),gate_,act.size()*sizeof(float),cudaMemcpyDeviceToHost,st),"R2 check activation");
            ck(cudaMemcpyAsync(packed.data(),d,packed.size(),cudaMemcpyDeviceToHost,st),"R2 check Q8_K");
            ck(cudaStreamSynchronize(st),"R2 check sync");
            int native_diff=0, wide_diff=0, native_q=0, wide_q=0, quant_only=0;
            for (int r=0;r<at;++r) {
                const float* row=gu.data()+r*2*hidden;
                const float* gpu=act.data()+r*hidden;
                alignas(64) float native[hidden], wide[hidden];
                for(int j=0;j<hidden;++j) {
                    float g=std::min(row[j],b.limit), u=std::clamp(row[j+hidden],-b.limit,b.limit);
                    native[j]=g/(1.f+std::exp(-g))*u;
                    wide[j]=g/(1.f+float(std::exp(-double(g))))*u;
                    native_diff+=std::memcmp(native+j,gpu+j,sizeof(float))!=0;
                    wide_diff+=std::memcmp(wide+j,gpu+j,sizeof(float))!=0;
                }
                auto mismatches=[&](const float* x) {
                    alignas(64) uint8_t ref[q8k_bytes]{};
                    b.quantize(x,ref,hidden);
                    int count=0;
                    for(int i=0;i<q8k_bytes;i+=292)
                        count+=std::memcmp(ref+i,packed.data()+r*q8k_bytes+i,292)!=0;
                    return count;
                };
                native_q+=mismatches(native);
                wide_q+=mismatches(wide);
                quant_only+=mismatches(gpu);
            }
            std::fprintf(stderr,"DS41_ACT_CHECK rows=%d native=%d wide=%d native_q=%d wide_q=%d quant_only=%d\n",
                         at,native_diff,wide_diff,native_q,wide_q,quant_only);
        }
    }
#endif
    void execute_prompt();
#ifdef STRATA_DS41_R2_CUDA
    void execute_resident_routes(int capacity);
#endif
    void return_rows();
    void execute();
    void execute_down();
    void queue_gu();
    uint8_t* pinned_gu(int matrix) const {
        return reinterpret_cast<uint8_t*>(hout_) + out_bytes + size_t(matrix) * stride_;
    }
    void finish_gu();
public:
    // HYBRID_DOWN (including resident triples) runs the DS41 Q8_K kernels.
    // The manual whole-expert experiment instead dispatches native Q8_1.
    static bool supported(int type, bool q8k = true) {
        if (q8k) return ordered_type(type);
        using Type = strata::quant::Type;
        switch (static_cast<Type>(type)) {
        case Type::IQ1_M: case Type::IQ1_S: case Type::IQ2_XXS: case Type::IQ2_XS: case Type::IQ2_S:
        case Type::IQ3_XXS: case Type::IQ3_S: case Type::Q3_K: case Type::IQ4_XS: case Type::IQ4_NL:
        case Type::Q4_0: case Type::Q4_K:
            return kernels::native_mmvq_ids_supported(type);
        default: return false;
        }
    }
    static size_t cache_stride(const std::vector<Layer>& layers, bool down_only) {
        size_t stride = 0;
        for (const auto& l : layers) {
            if (!l.moe || l.mixed() || !supported(int(l.gu_type), down_only) ||
                !supported(int(l.d_type), down_only)) continue;
            // Even in HYBRID_DOWN, a hot pair owns two strides. Down may
            // use a smaller block format than gate/up in the same layer.
            stride = std::max(stride, ds41_budget::expert_stride(l.gu_bytes, l.u_bytes, l.d_bytes, down_only));
        }
        return stride;
    }
    bool cacheable_triple(const Layer& l) const {
        return l.moe && !l.mixed() && l.exp_gate && l.exp_up && l.exp_down &&
               supported(int(l.gu_type)) && supported(int(l.d_type)) &&
               l.gu_bytes == spark_matrix_bytes(l.gu_type, width, hidden) &&
               l.d_bytes == spark_matrix_bytes(l.d_type, hidden, width) &&
               l.gu_bytes && l.d_bytes && l.gu_bytes == l.u_bytes &&
               l.gu_stride >= l.gu_bytes && l.u_stride >= l.u_bytes &&
               l.gu_bytes <= stride_ && l.d_bytes <= stride_;
    }
    static constexpr size_t x_bytes = 6 * width * sizeof(float);
    static_assert(max_routes * q8k_bytes <= x_bytes && max_gu * 6 * input_bytes <= x_bytes);
    static_assert(max_gu * 6 * 2 * hidden <= max_routes * width);
    static constexpr size_t out_bytes = max_routes * width * sizeof(float);
    static bool can_stage_gu(bool down_only, size_t slots) {
        if (Ds41Schedule::enabled() && ds41_sched.down_only) return false;
        return down_only && slots >= max_groups + 2 * max_gu && Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_GU");
    }
    static constexpr size_t wide_x_bytes = (size_t(max_routes) * input_bytes + 255) / 256 * 256;
    static_assert(wide_x_bytes >= x_bytes && 2 * hidden <= width);
    static bool can_widen(size_t slots) { return slots >= 10 + 2 * max_groups; }
    static size_t pinned(size_t stride, bool down_only, size_t slots, bool wide) {
        const int n = can_stage_gu(down_only, slots) ? (wide ? max_groups : max_gu) : 0;
        return (2 + 2 * n) * stride + (wide ? wide_x_bytes : x_bytes) + out_bytes;
    }
    static constexpr size_t extra = size_t(2) << 20;

    Ds41CudaExperts(size_t slots, size_t stride, void* host, void* gpu, bool down_only, bool wide) :
        slots_(slots), physical_slots_(slots), stride_(stride), h_(static_cast<uint8_t*>(host)), d_(static_cast<uint8_t*>(gpu)),
        partial_(size_t(max_routes) * width), down_only_(down_only) {
        ck(cudaGetDevice(&device_), "DS41 expert device");
        const size_t input_floats = (wide ? wide_x_bytes : x_bytes) / sizeof(float);
        hx_ = reinterpret_cast<float*>(h_ + 2 * stride);
        hout_ = hx_ + input_floats;
        dx_ = reinterpret_cast<float*>(d_ + slots * stride);
        dout_ = dx_ + input_floats;
        gate_ = dout_ + max_routes * width;
        xq_ = reinterpret_cast<uint8_t*>(gate_ + 6 * 2 * hidden);
        hq_ = xq_ + 6 * kernels::native_q8_1_bytes(width);
        if (hq_ + 6 * kernels::native_q8_1_bytes(hidden) > d_ + slots * stride + extra)
            throw std::logic_error("DS41 device scratch overflow");
        uses_.reserve(40 * 384);
        if (can_stage_gu(down_only, slots)) gu_ = std::make_unique<GateWork>();
        if (gu_ && Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_GU_HOT")) {
            // Same device budget. A triple owns down[i] and the two strides
            // of pair[i]. Temporary down uploads follow the resident downs.
            if (wide) gu_limit_ = max_groups;
            const size_t pairs = frozen_ ? slots / 3 : triples_ ? (slots - 10) / 3 :
                                 wide ? (slots - 10) / 2 : std::min(slots / 3, (slots - max_groups) / 2);
            resident_.resize(pairs);
            slots_.resize(slots - 2 * pairs);
        }
        if (frozen_ && resident_.empty())
            throw std::runtime_error("DS41 static experts require the mapped hot GU lane");
        if (triples_ && !frozen_) {
            if (resident_.empty() || slots_.size() < resident_.size() + max_groups)
                throw std::runtime_error("DS41 triples require hot GU and room for temporary downs");
            std::fprintf(stderr, "strata-poly: DS41_TRIPLES slots=%zu temporary=%zu\n",
                         resident_.size(), slots_.size() - resident_.size());
        }
    }
    void enable_growth(size_t ceiling, size_t floor, size_t avail) {
        if (triples_ || rd_trace_ || resident_.empty() || !down_only_) return;
        if (Ds41Schedule::enabled() &&
            reinterpret_cast<uint8_t*>(gate_+size_t(max_routes)*hidden) > d_+physical_slots_*stride_+extra)
            throw std::logic_error("adaptive R2 activation scratch");
        base_down_ = slots_.size();
        base_gu_ = resident_.size();
        ceiling_ = ceiling;
        floor_ = floor;
        report_size("init", avail);
    }
    ~Ds41CudaExperts() override {
        if (filling_) filling_->cancel();
        drain();
        rd_save();
    }
    bool service_idle(unsigned request, bool resume) {
        if (!filling_ || !filling_->idle) return false;
        if (running_) throw std::logic_error("DS41 idle copy overlaps compute");
        auto& f=*filling_;
        if (resume) {
            std::fprintf(stderr,"DS41_IDLE state=yield request=%u loaded=%zu target=%zu matrix=%zu offset=%zu\n",
                         request,f.visible.load(),f.offered,f.idle->matrix,f.idle->offset);
            publish_seed();
            return false;
        }
        return f.step(request);
    }
    void prepare_profile(const std::vector<Layer>& layers, int experts);
#ifdef STRATA_DS41_R2_CUDA
    bool prompt_cache_active() const { return adaptive_ && adaptive_->owner; }
    void bind_prompt(const Engine* owner) {
        if (adaptive_ && adaptive_->prompt_layers) adaptive_->owner=owner;
    }
    bool adapt_idle(const std::vector<Layer>& layers, unsigned request, bool resume, uint64_t available);
#endif
    void seed(const std::vector<Layer>& layers, int experts, const char* path,
              const std::function<bool(size_t)>& host_ready, Workers* pool = nullptr,
              Ds41CpuPrior* cpu = nullptr);
    const Split* submit(const Batch&, Dsv41HybridStats&) override;
    const Split* submit_prompt(const Batch&) override;
    void copy_gate_tile(int task) noexcept override {
        const int matrix = task / gu_->tiles;
        const int i = gu_->uploads[matrix / 2];
        const size_t offset = size_t(task % gu_->tiles) * tile_bytes;
        auto& pair = gu_->pairs[i];
        const int j = matrix % 2;
        std::memcpy(pinned_gu(2 * i + j) + offset, moves_[pair.move].src[j] + offset,
                    std::min(tile_bytes, batch_.gate_bytes - offset));
        auto& pending = pair.pending[j];
        if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) pending.notify_one();
    }
    void gates_ready(double elapsed_ms) override {
        gate_ms_ = elapsed_ms;
        gate_state_.store(1, std::memory_order_release);
        gate_state_.notify_one();
    }
    void join(double cpu_ms) override;
    void drain() noexcept override {
        if (running_) {
            if (prompt_running_) {
                try { worker_.finish(); } catch (...) {}
                resident_verify_ = nullptr;
#ifdef STRATA_DS41_R2_CUDA
                if (adaptive_) adaptive_->ready=false;
#endif
                prompt_running_ = running_ = false;
                return;
            }
            // The caller may unwind before starting the pool. Release a
            // worker waiting for either the first or the last weight tile.
            for (int i = 0; i < gu_count_; ++i)
                for (auto& pending : gu_->pairs[i].pending) {
                    pending.store(-1, std::memory_order_release);
                    pending.notify_one();
                }
            gate_state_.store(2, std::memory_order_release);
            gate_state_.notify_one();
            try { worker_.finish(); } catch (...) {}
            running_ = false;
        }
    }
};

// A profile is a comma-separated ranking of flattened (layer, expert) IDs.
// The mapping is rebuilt from the current GGUF. No addresses cross processes.
void Ds41CudaExperts::prepare_profile(const std::vector<Layer>& layers, int experts) {
    if(ordered_)std::fprintf(stderr,"RD09_ORDERED iq2_xs=1 iq2_xxs_chunk=4\n");
    const bool collect = Dsv41Groups::enabled("STRATA_POLY_DS41_ROUTE_TRACE");
    if (rd_trace_) {
        if (collect || triples_ || frozen_ || resident_.empty()) throw std::logic_error("RD09 diagnostic layout");
        std::fprintf(stderr,"RD09_SLOTS gu=%zu down=%zu total=%zu\n",resident_.size(),slots_.size(),physical_slots_);
    }
    if (!collect && !frozen_ && !rd_trace_) return;
    if (experts != 384 || layers.size() < 40 || (collect && frozen_))
        throw std::invalid_argument("DS41 profiles require 40x384 and separate calibration");
    if (collect || rd_trace_) {
        calibration_ids_.reserve(40 * experts);
        for (int l = 0; l < 40; ++l) {
            const auto& layer = layers[l];
            if (!layer.moe || !layer.exp_gate || !layer.gu_stride)
                throw std::invalid_argument("DS41 profile needs mapped experts");
            for (int i = 0; i < experts; ++i)
                calibration_ids_.emplace(layer.exp_gate + size_t(i) * layer.gu_stride, l * experts + i);
        }
        return;
    }
    std::vector<int> ids;
    const char* p = hot_list_;
    for (;;) {
        char* next = nullptr;
        const long id = std::strtol(p, &next, 10);
        if (*p < '0' || *p > '9' || id < 0 || id >= 40 * experts || (*next && *next != ',') ||
            std::find(ids.begin(), ids.end(), int(id)) != ids.end())
            throw std::invalid_argument("bad DS41 static expert ID");
        ids.push_back(int(id));
        if (!*next) break;
        p = next + 1;
    }
    // Keep the original device layout even when the profile is shorter
    // than the arena. There are no transient weight uploads in this mode.
    const auto start = SparkClock::now();
    size_t bytes = 0;
    const size_t keep = std::min(ids.size(), resident_.size());
    for (size_t i = 0; i < keep; ++i) {
        const auto& layer = layers[ids[i] / experts];
        const size_t e = size_t(ids[i] % experts);
        if (!cacheable_triple(layer))
            throw std::invalid_argument("unsupported DS41 static expert layout");
        const auto* gate = layer.exp_gate + e * layer.gu_stride;
        const auto* up = layer.exp_up + e * layer.u_stride;
        const auto* down = layer.exp_down + e * layer.d_bytes;
        auto* pair = d_ + (slots_.size() + 2 * i) * stride_;
        ck(cudaMemcpy(pair, gate, layer.gu_bytes, cudaMemcpyHostToDevice), "DS41 static gate");
        ck(cudaMemcpy(pair + layer.gu_bytes, up, layer.gu_bytes, cudaMemcpyHostToDevice), "DS41 static up");
        ck(cudaMemcpy(d_ + i * stride_, down, layer.d_bytes, cudaMemcpyHostToDevice), "DS41 static down");
        resident_[i] = {gate, up, layer.gu_bytes, 0, 0, false, down};
        bytes += layer.gu2() + layer.d_bytes;
    }
    // Copies from a pageable mapping may return when only staging has
    // finished. The nonblocking worker streams need the bytes on device.
    ck(cudaStreamSynchronize(nullptr), "DS41 static preload");
    std::fprintf(stderr, "strata-poly: DS41_STATIC kept=%zu slots=%zu bytes=%zu fill_ms=%.3f\n",
                 keep, resident_.size(), bytes, spark_elapsed(start));
}

const Dsv41Hybrid::Split* Ds41CudaExperts::submit(const Batch& b, Dsv41HybridStats& stats) {
    if (running_) throw std::logic_error("overlapping DS41 expert submissions");
    publish_seed();
    if (b.groups < 2 || b.groups > max_routes ||
        !supported(b.gate_type, down_only_) || !supported(b.down_type, down_only_))
        return nullptr;
    if (down_only_ && !b.down_q8k) return nullptr;
    batch_ = b;
    if (bytes() > stride_ || !b.gate_bytes || !b.down_bytes)
        throw std::logic_error("DS41 expert slot size");
    const int n = b.starts[b.groups];
    const bool compact = n != 6 * b.rows;
    if (n > max_routes || n < b.rows || n > 6 * b.rows ||
        (compact && !Ds41PrefillBatch::micro_head())) return nullptr;
    if (!rd_trace_ && !calibration_ids_.empty()) {
        std::string ids;
        for (int j = 0; j < n; ++j) {
            if (j) ids += ',';
            ids += std::to_string(calibration_ids_.at(b.jobs[j].gate));
        }
        std::fprintf(stderr, "strata-poly: DS41_PROFILE ids=%s\n", ids.c_str());
    }
    int prev_row = -1, in_row = 0;
    for (int j = 0; j < n; ++j) {
        const auto& e = b.jobs[j];
        if (e.gate_scale != 1.f || e.up_scale != 1.f) return nullptr;
        if (compact) {
            // Merge and input lookup use the original row ID. Rows must be
            // contiguous and nonempty even when their route counts differ.
            if (e.row == prev_row + 1) { ++prev_row; in_row = 0; }
            if (e.row != prev_row || ++in_row > 6) return nullptr;
        } else if (e.row != j / 6) return nullptr;
    }
    if (compact && prev_row != b.rows - 1) return nullptr;
#if defined(__linux__) && defined(STRATA_DS41_R2_CUDA)
    if (adaptive_ && !adaptive_->prompt_layers) {
        const auto* mem=Dsv41Memory::active;
        if (mem && mem->phase==1)
            for (int i=0;i<b.groups;++i)
                adaptive_->scores.observe(mem->request,adaptive_->ids.at(b.jobs[first(i)].gate),
                                           b.starts[i+1]-b.starts[i],i==0);
    }
#endif
    if (filling_ && filling_->demand) filling_->offer(b,n);
    gu_count_ = gu_rows_ = 0;
    adjust_cache();
    // Complete triples need neither weight DMA nor host gate products.
    // The usual transfer estimator can reject even those hits after a
    // slow miss. Run them on the bounded resident lane during verification.
    if (auto* mem = Dsv41Memory::active; mem && mem->phase == 1 &&
        (Ds41Schedule::enabled() ? ds41_sched.direct : mem->direct_vram) &&
        ceiling_ && gu_ && ordered_ && b.input_q8k && b.quantize && b.rows <= 6) {
        // An entire resident group needs no weight transfer. In a window
        // with no hits, allow priced down staging only if it can avoid
        // page-in pressure and there are unseeded slots to work with.
        auto* hit=submit_resident(b,&stats);
#if defined(__linux__) && defined(STRATA_DS41_R2_CUDA)
        static const bool turn_trace=Dsv41Groups::enabled("STRATA_POLY_DS41_TURN_TRACE");
        if (adaptive_ && turn_trace) {
            // One line per layer of a real verification window. Positive
            // multiplicities ran on the CPU, negative ones on the GPU.
            std::string line;
            for (int u=0;u<b.groups;++u) {
                const auto id=adaptive_->ids.at(b.jobs[first(u)].gate);
                const int uses=b.starts[u+1]-b.starts[u];
                line+=" "+std::to_string(id)+"="+std::to_string(hit && hit->on_gpu[u] ? -uses : uses);
            }
            std::fprintf(stderr,"DS41_TURN %u %d %zu%s\n",unsigned(mem->request),b.rows,
                         2*b.gate_bytes+b.down_bytes,line.c_str());
        }
#endif
        if (hit || !Ds41Schedule::enabled() || seed_count_ ||
            ds41_sched.stall>.08 || ds41_sched.stage > 2*ds41_sched.copy) {
            ++clock_;
            ++stats.calls;
            if (!hit) readahead_.issue(b, nullptr);
            return hit;
        }
    }
    const bool allow_gu = gu_ && b.input_q8k && b.quantize && b.gate_bytes <= stride_;
    // Keep the resident region reserved even when this particular layer
    // or diagnostic request falls back to down-only.
    const size_t reserved = resident_.empty() ? (allow_gu ? max_gu : 0) : resident_.size();
    const size_t down_slots = ceiling_ ? slots_.size() : physical_slots_ - 2 * reserved;
    for (auto& r : resident_) r.busy = false;
    stats.gu_slots = int(resident_.size());
    if (frozen_)
        stats.gu_occupied = int(std::count_if(resident_.begin(), resident_.end(),
                                              [](const Resident& r) { return r.gate != nullptr; }));
    // A diagnostic sequence may switch back to down-only. Growing the
    // vector value-initializes the overwritten slots, never restoring keys.
    if (slots_.size() != down_slots) slots_.resize(down_slots);
    if (rd_trace_) rd_begin(stats.calls==0);
    ++stats.calls;
    ++clock_;
    std::array<Candidate, max_routes> queue;
    for (auto& s : slots_) s.busy = false;
    host_units_ = 0;
    for (int u = 0; u < b.groups; ++u) {
        const int m = b.starts[u + 1] - b.starts[u];
        if (m < 1 || m > b.rows) return nullptr;
        const auto& e = b.jobs[first(u)];
        queue[u] = {u, m, -1, 0};
        rank(queue[u], e);
        if (rd_trace_) { rd_records_[rd_start_+u].score=queue[u].score; }
        // The resident entry is published only after both uploads and all
        // kernels finish. The temporary area has no cross-batch keys.
        const int slot = triples_ ? queue[u].gu_slot : find(e.gate);
        queue[u].slot = slot;
        if (!allow_gu) queue[u].gu_slot = -1;
        if (!triples_ && slot >= 0) {
            // Reserve every hit before any eviction, including a hit later in the list.
            auto& s = slots_[slot];
            s.busy = true;
            s.stamp = clock_;
            s.heat = queue[u].heat;
        }
        host_units_ += units(m);
    }
    std::sort(queue.begin(), queue.begin() + b.groups, [](const Candidate& a, const Candidate& c) {
        if ((a.gu_slot >= 0) != (c.gu_slot >= 0)) return a.gu_slot >= 0;
        if ((a.slot >= 0) != (c.slot >= 0)) return a.slot >= 0;
        if (a.uses != c.uses) return a.uses > c.uses;
        if (a.heat != c.heat) return a.heat > c.heat;
        return a.group < c.group;
    });

    // Balance the two paths by predicted completion time. Each pair of
    // formats has its own moving average. Staging and PCIe may overlap
    // the previous group's kernels but the first miss pays all three.
    auto& cost = costs_[unsigned(b.gate_type) * 256u + unsigned(b.down_type)];
    cost_ = &cost;
    if (!cost.calls && down_only_) {
        // Stage just the down weights while every gate/up runs on the CPU.
        cost.gate = .21;
        cost.cpu = .11;
        cost.stage = .19;
        cost.copy = .28;
        cost.compute = .04;
    }
    ++cost.calls;
    all_units_ = host_units_;
    gate_units_ = all_units_;
    double gate = cost.gate * gate_units_, gu_finish = 0, activation = 0;
    double stage = 0, dma = 0, gpu = .05;
    count_ = routes_ = 0;
    split_ = {};
    split_.output = partial_.data();
    split_.down_only = down_only_;
    const int cap = std::min(Ds41Schedule::enabled() ? ds41_sched.cap : max_groups, b.groups - 1);
    for (int i = 0; i < cap; ++i) {
        const auto& a = queue[i];
        const bool hit = a.slot >= 0;
        // All misses stay on the CPU. Skip the adaptive transfer and
        // admission heuristics, including their periodic sampling pass.
        if (frozen_ && (!hit || !allow_gu || gu_count_ == gu_limit_)) break;
        // An uncached single use gets no reuse of the transferred weights.
        // Once these start, every remaining candidate is a singleton miss.
        if (!hit && a.gu_slot < 0 && a.uses == 1) break;
        const bool adaptive = Ds41Schedule::enabled();
        const double stage_cost = adaptive ? std::max(cost.stage,.5*ds41_sched.stage) : cost.stage;
        const double copy_cost = adaptive ? std::max(cost.copy,.5*ds41_sched.copy) : cost.copy;
        const double next_stage = stage + (hit ? 0. : stage_cost);
        const double next_dma = hit ? dma : std::max(next_stage, dma) + copy_cost;
        const double next_gpu = down_only_ ? gpu + cost.compute * a.uses
                                           : std::max(gpu, next_dma) + cost.compute * a.uses;
        const double finish = down_only_ ? std::max({gate, next_dma + activation, gu_finish}) + next_gpu : next_gpu;
        const bool sample = !count_ && (cost.calls == 1 || cost.calls % 32 == 0);
        // Moving this group also shortens the CPU path. Compare against
        // the work left AFTER the move and reserve the observed join delay.
        const double remaining = cost.cpu * (host_units_ - units(a.uses));
        if (!frozen_ && !sample && finish + cost.tail >= gate + remaining) break;
        const int slot = hit ? a.slot : (triples_ ? int(resident_.size()) + i : victim());
        if (slot < 0) break;
        const auto& e = b.jobs[first(a.group)];
        if (rd_trace_) rd_down(a,slot);
        if (!triples_) slots_[slot] = {e.gate, clock_, a.heat, true};
        auto& move = moves_[count_++];
        move.job = a;
        move.slot = slot;
        move.src[0] = e.gate;
        move.src[1] = e.up;
        move.src[2] = e.down;
        routes_ += a.uses;
        split_.on_gpu[a.group] = true;
        host_units_ -= units(a.uses);
        stage = next_stage;
        dma = next_dma;
        gpu = next_gpu;
        // Transfer gate/up only for a group already assigned to GPU down.
        // Price both matrices, their activation and the shorter CPU path.
        // Singleton and two-token groups rarely pay for another PCIe round.
        const bool reuse = a.gu_slot >= 0;
        if (allow_gu && gu_count_ < gu_limit_ && (reuse || a.uses >= 3)) {
            const double ratio = reuse ? 0. : double(b.gate_bytes) / double(b.down_bytes);
            const double new_gate = gate - cost.gate * units(a.uses);
            const double new_stage = stage + 2 * ratio * cost.stage;
            const double new_dma = std::max(new_stage, dma + ratio * cost.copy) + ratio * cost.copy;
            const double post = activation + a.uses * cost.gu_activation;
            const double kernels = std::max(gu_finish, new_dma) + a.uses * cost.gu_kernel;
            const int dst = frozen_ ? a.gu_slot :
                            kernels + post + gpu + cost.tail < new_gate + remaining ? admit(a) : -1;
            if (dst >= 0) {
                auto& pair = gu_->pairs[gu_count_++];
                pair.move = count_ - 1;
                pair.slot = dst;
                pair.resident = reuse;
                if (rd_trace_) rd_gu(a,dst,reuse);
                if (!resident_.empty() && !reuse) {
                    // Redirect this miss before dispatch. Gate/up and down
                    // now share one victim and one validity lifetime.
                    if (triples_) move.slot = dst;
                    // Invalidate before any write. Publish only after a successful
                    // stream join. An interrupted DMA cannot become a hit.
                    auto& r = resident_[dst];
                    stats.gu_evictions += int(r.gate != nullptr);
                    r = {};
                    r.busy = true;
                }
                gu_rows_ += a.uses;
                split_.gpu_gate[a.group] = true;
                gate_units_ -= units(a.uses);
                gate = new_gate;
                stage = new_stage;
                dma = new_dma;
                gu_finish = kernels;
                activation = post;
                ++stats.gu_groups;
                stats.gu_routes += a.uses;
                if (reuse) {
                    if (hit) {
                        ++stats.joint_hits;
                        stats.joint_routes += a.uses;
                    }
                    ++stats.gu_hits;
                    stats.gu_hit_routes += a.uses;
                    stats.gu_saved += 2 * b.gate_bytes;
                } else {
                    stats.gu_bytes += 2 * b.gate_bytes;
                    stats.bytes += 2 * b.gate_bytes;
                }
            }
        }
        if (hit) {
            ++stats.hits;
            stats.hit_routes += a.uses;
        } else stats.bytes += bytes();
    }
    if (!count_) {
        readahead_.issue(b, nullptr);
        return nullptr;
    }
    stats_ = &stats;
    ++stats.split;
    stats.groups += count_;
    stats.routes += routes_;
    if (gu_count_) {
        gu_->tiles = int((b.gate_bytes + tile_bytes - 1) / tile_bytes);
        gu_->upload_count = 0;
        for (int i = 0; i < gu_count_; ++i) {
            if (gu_->pairs[i].resident) continue;
            gu_->uploads[gu_->upload_count++] = i;
            for (auto& pending : gu_->pairs[i].pending)
                pending.store(gu_->tiles, std::memory_order_relaxed);
        }
        split_.copy_tasks = gu_->upload_count * 2 * gu_->tiles;
    }
    gate_ms_ = 0;
    gate_state_.store(0, std::memory_order_relaxed);
    running_ = true;
    worker_.start(launch_);
    return &split_;
}

#include "dsv41_prompt_gpu.inc"

void Ds41CudaExperts::queue_gu() {
    const auto& b = batch_;
    auto* h = reinterpret_cast<uint8_t*>(hx_);
    auto* d = reinterpret_cast<uint8_t*>(dx_);
    auto st = compute_.p;
    gu_->stage_ms = 0;
    int at = 0;
    for (int i = 0; i < gu_count_; ++i) {
        const auto& a = moves_[gu_->pairs[i].move].job;
        for (int k = 0; k < a.uses; ++k) {
            const int id = b.by[b.starts[a.group] + a.offset + k];
            std::memcpy(h + at++ * input_bytes, b.input_q8k + b.jobs[id].row * input_bytes, input_bytes);
        }
    }
    ck(cudaMemcpyAsync(d, h, at * input_bytes, cudaMemcpyHostToDevice, st), "DS41 GU Q8_K");
    at = 0;
    for (int i = 0; i < gu_count_; ++i) {
        const auto& pair = gu_->pairs[i];
        const auto& m = moves_[pair.move];
        uint8_t* w = pair_ptr(pair.slot);
        for (int j = 0; !pair.resident && j < 2; ++j) {
            // Count exposed staging time only. Most tile copies can now
            // overlap the transfer of the preceding matrix.
            const auto t = SparkClock::now();
            const auto& pending = pair.pending[j];
            int n = pending.load(std::memory_order_acquire);
            while (n > 0) {
                pending.wait(n, std::memory_order_acquire);
                n = pending.load(std::memory_order_acquire);
            }
            if (n < 0) throw std::runtime_error("DS41 GU staging cancelled");
            uint8_t* pin = pinned_gu(2 * i + j);
            gu_->stage_ms += spark_elapsed(t);
            pair.upload[j].record(upload_.p);
            ck(cudaMemcpyAsync(w + j * b.gate_bytes, pin, b.gate_bytes, cudaMemcpyHostToDevice, upload_.p),
               "DS41 GU weights");
            pair.ready[j].record(upload_.p);
        }
        // Both uploads share a stream so waiting for up covers gate too.
        if (!pair.resident) ck(cudaStreamWaitEvent(st, pair.ready[1].p, 0), "DS41 wait for GU");
        pair.start.record(st);
        if (!ordered_projection(ds41_gate_up_q8k,b.gate_type,w,d+at*input_bytes,dout_+at*2*hidden,
                                m.job.uses,input_bytes,2*hidden,!prompt_order() && ordered_,!prompt_order() && xs_exact_,st))
            throw std::logic_error("unsupported DS41 Q8_K gate/up");
        pair.done.record(st);
        at += m.job.uses;
    }
#ifdef STRATA_DS41_R2_CUDA
    if (device_activation()) {
        // All gate and up outputs precede the down products in this stream.
        // Reuse device input space after its last read. Return only final rows.
        if (at!=routes_ || gu_count_!=count_) throw std::logic_error("R2 resident rows");
        gu_->activation_ms = 0;
        activate_resident(at, d, st);
        at=0;
        for (int i=0; i<gu_count_; ++i) {
            const auto& m=moves_[i];
            m.start.record(st);
            if (!ordered_projection(ds41_down_q8k,b.down_type,down_ptr(m.slot),d+at*q8k_bytes,
                                    dout_+at*width,m.job.uses,q8k_bytes,width,ordered_,xs_exact_,st))
                throw std::logic_error("unsupported R2 resident down");
            m.done.record(st);
            at+=m.job.uses;
        }
        return;
    }
#endif
    ck(cudaMemcpyAsync(hout_, dout_, size_t(at) * 2 * hidden * sizeof(float), cudaMemcpyDeviceToHost, st),
       "DS41 GU outputs");
    gu_->returned.record(st);
}

void Ds41CudaExperts::finish_gu() {
    // Match cpu_experts.cpp even for activations near a quantization
    // boundary. The down stream can reuse the scratch only after this copy.
    ck(cudaEventSynchronize(gu_->returned.p), "DS41 GU result");
    const auto t = SparkClock::now();
    const auto& b = batch_;
    int at = 0;
    for (int i = 0; i < gu_count_; ++i) {
        const auto& a = moves_[gu_->pairs[i].move].job;
        for (int k = 0; k < a.uses; ++k) {
            const int id = b.by[b.starts[a.group] + a.offset + k];
            float* row = hout_ + at++ * 2 * hidden;
            for (int j = 0; j < hidden; ++j) {
                const float g = std::min(row[j], b.limit);
                const float u = std::clamp(row[j + hidden], -b.limit, b.limit);
                row[j] = g / (1.f + std::exp(-g)) * u;
            }
            b.quantize(row, b.down_q8k + id * q8k_bytes, hidden);
        }
    }
    gu_->activation_ms = spark_elapsed(t);
}

void Ds41CudaExperts::execute_down() {
    // All transfers for this layer have been queued. No activation is read
    // until the CPU pool has finished the last gate, up and quantization job.
    if (!prompt_running_) {
        readahead_.issue(batch_, &split_);
        gate_state_.wait(0, std::memory_order_acquire);
        if (gate_state_.load(std::memory_order_acquire) != 1)
            throw std::runtime_error("DS41 down cancelled");
    }
    int at = 0;
    auto* h = reinterpret_cast<uint8_t*>(hx_);
    auto* d = reinterpret_cast<uint8_t*>(dx_);
    for (int i = 0; i < count_; ++i) {
        const auto& job = moves_[i].job;
        for (int k = 0; k < job.uses; ++k) {
            const int id = batch_.by[batch_.starts[job.group] + job.offset + k];
            std::memcpy(h + at++ * q8k_bytes, batch_.down_q8k + id * q8k_bytes, q8k_bytes);
        }
    }
    auto st = compute_.p;
    ck(cudaMemcpyAsync(d, h, at * q8k_bytes, cudaMemcpyHostToDevice, st), "DS41 Q8_K activations");
    at = 0;
    for (int i = 0; i < count_; ++i) {
        const auto& m = moves_[i];
        m.start.record(st);
        const auto* w = down_ptr(m.slot);
        const auto* input = d + at * q8k_bytes;
        auto* output = dout_ + at * width;
        const int group = m.job.group;
        const int uses = batch_.starts[group+1] - batch_.starts[group];
        const bool ok = prompt_running_ && uses > prompt_tile
            ? ds41_prompt_down_q8k(batch_.down_type, w, input, output, m.job.uses, uses, st)
            : ordered_projection(ds41_down_q8k, batch_.down_type, w, input, output, m.job.uses,
                                 q8k_bytes, width, !prompt_order() && ordered_, !prompt_order() && xs_exact_, st);
        if (!ok)
            throw std::logic_error("unsupported DS41 Q8_K down");
        m.done.record(st);
        at += m.job.uses;
    }
}

void Ds41CudaExperts::return_rows() {
    const auto& b = batch_;
    auto st = compute_.p;
    ck(cudaMemcpyAsync(hout_, dout_, size_t(routes_) * width * sizeof(float), cudaMemcpyDeviceToHost, st),
       "DS41 expert outputs");
    ck(cudaStreamSynchronize(st), "DS41 join GPU experts");
    int at = 0;
    for (int i = 0; i < count_; ++i) {
        const auto& job = moves_[i].job;
        for (int k = 0; k < job.uses; ++k) {
            const int id = b.by[b.starts[job.group] + job.offset + k];
            std::memcpy(split_.output + id * width, hout_ + at++ * width, width * sizeof(float));
        }
    }
}

void Ds41CudaExperts::execute() {
    const auto t0 = SparkClock::now();
    if (!bound_) {
        ck(cudaSetDevice(device_), "DS41 expert worker device");
        bound_ = true;
    }
    auto st = compute_.p;
    const auto& b = batch_;
    stage_ms_ = 0;
    try {
        if (prompt_running_) {
            execute_prompt();
            worker_ms_ = spark_elapsed(t0);
            return;
        }
        if (!down_only_) {
            const size_t size = size_t(b.rows) * width * sizeof(float);
            std::memcpy(hx_, b.x, size);
            ck(cudaMemcpyAsync(dx_, hx_, size, cudaMemcpyHostToDevice, st), "DS41 expert input");
            kernels::native_quantize_q8_1(dx_, xq_, width, b.rows, st);
        }
        int at = 0;
        const Ds41Event* last[2]{};
        if (gu_count_) queue_gu();
        int next = 0;
        for (int i = 0; i < count_; ++i) {
            const auto& m = moves_[i];
            uint8_t* slot = down_ptr(m.slot);
            if (m.job.slot < 0) {
                // A pinned buffer can be reused after DMA, without waiting for
                // the corresponding kernels. Every selected GPU slot is distinct.
                const int idx = next++ & 1;
                if (last[idx]) ck(cudaEventSynchronize(last[idx]->p), "DS41 pinned buffer");
                const auto t = SparkClock::now();
                uint8_t* pin = h_ + size_t(idx) * stride_;
                if (down_only_) {
                    std::memcpy(pin, m.src[2], b.down_bytes);
                } else {
                    std::memcpy(pin, m.src[0], b.gate_bytes);
                    std::memcpy(pin + b.gate_bytes, m.src[1], b.gate_bytes);
                    std::memcpy(pin + 2 * b.gate_bytes, m.src[2], b.down_bytes);
                }
                stage_ms_ += spark_elapsed(t);
                m.upload.record(upload_.p);
                ck(cudaMemcpyAsync(slot, pin, bytes(), cudaMemcpyHostToDevice, upload_.p), "DS41 expert upload");
                m.ready.record(upload_.p);
                last[idx] = &m.ready;
                ck(cudaStreamWaitEvent(st, m.ready.p, 0), "DS41 wait for GGUF weights");
            }
            if (down_only_) continue;
            kernels::MmvqSlots gu{}, down{};
            gu.lanes = down.lanes = true;
            for (int k = 0; k < m.job.uses; ++k) {
                const int id = b.by[b.starts[m.job.group] + k];
                gu.w[k] = slot;
                gu.x[k] = xq_ + size_t(b.jobs[id].row) * kernels::native_q8_1_bytes(width);
                gu.y[k] = gate_ + k * 2 * hidden;
                down.w[k] = slot + 2 * b.gate_bytes;
                down.x[k] = hq_ + size_t(k) * kernels::native_q8_1_bytes(hidden);
                down.y[k] = dout_ + (at + k) * width;
            }
            m.start.record(st);
            if (!kernels::native_mmvq_slots(b.gate_type, gu, m.job.uses, width, 2 * hidden, st))
                throw std::logic_error("unsupported DS41 expert gate");
            swiglu_clamp_q8_rows(gate_, hq_, hidden, m.job.uses, b.limit, st);
            if (!kernels::native_mmvq_slots(b.down_type, down, m.job.uses, hidden, width, st))
                throw std::logic_error("unsupported DS41 expert down");
            m.done.record(st);
            at += m.job.uses;
        }
        if (gu_count_) finish_gu();
        if (down_only_) execute_down();
        return_rows();
        worker_ms_ = spark_elapsed(t0);
    } catch (...) {
        cudaStreamSynchronize(upload_.p);
        cudaStreamSynchronize(st);
        throw;
    }
}

void Ds41CudaExperts::join(double cpu_ms) {
    const auto t = SparkClock::now();
    worker_.finish();
    running_ = false;
    if (prompt_running_) {
        if (resident_verify_) {
            resident_verify_->wait_ms += spark_elapsed(t);
            resident_verify_->cpu_ms += cpu_ms;
            resident_verify_->worker_ms += worker_ms_;
            resident_verify_ = nullptr;
        }
        prompt_running_ = false;
#ifdef STRATA_DS41_R2_CUDA
        if (adaptive_ && adaptive_->ready) finish_prompt_cache();
#endif
        return;
    }
    auto& s = *stats_;
    const double wait = spark_elapsed(t);
    s.wait_ms += wait;
    if(rd_trace_) rd_records_[rd_start_].wait_us = 1000.*wait;
    cost_->tail += .2 * (std::min(wait, cost_->stage + cost_->copy) - cost_->tail);
    s.cpu_ms += cpu_ms;
    s.worker_ms += worker_ms_;
    s.stage_ms += stage_ms_;
    int uploads = 0;
    double dma = 0, kernels_ms = 0;
    for (int i = 0; i < count_; ++i) {
        const auto& m = moves_[i];
        kernels_ms += m.start.until(m.done);
        if (m.job.slot < 0) {
            dma += m.upload.until(m.ready);
            ++uploads;
        }
    }
    s.h2d_ms += dma;
    s.gpu_ms += kernels_ms;
    if (gu_count_) {
        double gu_dma = 0, gu_kernel = 0;
        for (int i = 0; i < gu_count_; ++i) {
            const auto& p = gu_->pairs[i];
            gu_kernel += p.start.until(p.done);
            if (p.resident) continue;
            for (int j = 0; j < 2; ++j) gu_dma += p.upload[j].until(p.ready[j]);
            if (!resident_.empty()) {
                const auto& m = moves_[p.move];
                resident_[p.slot] = {m.src[0], m.src[1], batch_.gate_bytes, clock_, m.job.score, true, m.src[2]};
            }
        }
        s.gu_stage_ms += gu_->stage_ms;
        s.gu_copy_ms += gu_dma;
        s.gu_kernel_ms += gu_kernel;
        s.gu_activation_ms += gu_->activation_ms;
        s.stage_ms += gu_->stage_ms;
        s.h2d_ms += gu_dma;
        s.gpu_ms += gu_kernel;
        update(cost_->gu_kernel, gu_kernel / gu_rows_);
        update(cost_->gu_activation, gu_->activation_ms / gu_rows_);
    }
    if (!resident_.empty())
        s.gu_occupied = int(std::count_if(resident_.begin(), resident_.end(),
                                         [](const Resident& r) { return r.gate != nullptr; }));
    if (down_only_) update(cost_->gate, gate_ms_ / gate_units_);
    update(cost_->cpu, (cpu_ms - gate_ms_) / host_units_);
    update(cost_->compute, kernels_ms / routes_);
    if (uploads) {
        update(cost_->copy, dma / uploads);
        update(cost_->stage, stage_ms_ / uploads);
    }
}
}  // namespace

void DeepSeek4::spark_hybrid() {
    using Lane = Ds41CudaExperts;
    spark_.plan_hybrid = false;
    // A cached pointer must name immutable GGUF bytes for the whole session.
    // In particular a read pool recycles the same address for different experts.
    if (!soft_mmap_ || pool_ || split_ || n_swap_ != 0 || opt_.gpu_experts || opt_.lock_experts ||
        !prior_.empty() || cold_lut_active() || !mirror_of_.empty() || n_used_ != 6 ||
        n_embd_ != Lane::width || n_ff_exp_ != Lane::hidden || n_layer_ != 40)
        throw std::invalid_argument("DS41 hybrid needs one GPU, mapped CPU experts, no pool, mirror, LUT or profile");
    const bool down_only = Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_DOWN");
    const size_t stride = Lane::cache_stride(layers_, down_only);
    if (!stride) throw std::runtime_error("DS41 hybrid has no supported routed tensors");
    size_t avail = 0, total = 0;
    ck(cudaMemGetInfo(&avail, &total), "DS41 expert budget");
    const size_t reserve = size_t(std::max({1024, opt_.vram_reserve_mib, asked_reserve_mib_})) << 20;
    const size_t floor = reserve + spark_.workspace_margin + Lane::extra;
    const size_t bytes = avail > floor ? std::min(avail - floor, size_t(4096) << 20) : 0;
    // Paired trials can hold target residency fixed across different
    // drafter footprints. A cap cannot spend the reserved headroom.
    size_t slots = bytes / stride;
    const char* bound = std::getenv("STRATA_POLY_DS41_EXPERT_SLOT_CAP");
    if (bound && *bound) {
        char* end = nullptr;
        const long cap = std::strtol(bound, &end, 10);
        if (*end || cap < 2 || cap > 4096) throw std::invalid_argument("bad DS41 expert slot cap");
        slots = std::min(slots, size_t(cap));
    }
    // Keep a small non-movable base. The two caches can subsequently
    // expand independently up to the explicit cap or one copy per expert.
    const bool automatic = ds41_budget::active && !opt_.graphs && down_only &&
        Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_GU_HOT") &&
        !Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID_TRIPLES") &&
        !Dsv41Groups::enabled("STRATA_POLY_DS41_RD09_TRACE") &&
        !std::getenv("STRATA_POLY_DS41_HOT_LIST");
    const size_t limit = bound && *bound ? size_t(std::strtol(bound, nullptr, 10)) :
                         3 * ds41_budget::max_entries;
    if (automatic) slots = ds41_budget::room(avail, floor, stride, std::min(limit, size_t(96)));
    if (Ds41Schedule::enabled()) {
        if (!automatic) throw std::invalid_argument("adaptive R2 requires elastic cache");
        ds41_sched.configure(ds41_budget::room(avail,floor,stride,limit),slots);
    }
    if (slots < 2) {
        std::fprintf(stderr, "strata-poly: DS41 hybrid inactive, too little VRAM above reserve\n");
        return;
    }
    // Isolate residency in the 12-pair experiment. Keep two simultaneous
    // gate/up groups and the usual one-third split between gate, up and down.
    const bool wide = !ds41_partial_attention() && (attn_stage_ || ds41_requant_) && Lane::can_widen(slots);
    void* host = hmalloc(Lane::pinned(stride, down_only, slots, wide), "DS41 expert staging");
    void* gpu = dmalloc(slots * stride + Lane::extra, "DS41 expert slots");
    auto lane = std::make_shared<Lane>(slots, stride, host, gpu, down_only, wide);
    lane->prepare_profile(layers_, n_expert_);

    size_t left = 0;
    ck(cudaMemGetInfo(&left, &total), "DS41 expert headroom");
    if (left < reserve) throw std::runtime_error("DS41 expert slots breached VRAM reserve");
    if (automatic) lane->enable_growth(limit, floor - Lane::extra + total / 32, left);
    if (Ds41Schedule::background() && ds41_sched.down_only) {
        const auto* path = std::getenv("STRATA_POLY_DS41_PRELOAD_PROFILE");
#ifdef __linux__
        // Filtered and idle queues accept complete triples only. A small
        // down-only device can still use the ordinary on-demand slots.
        if (Ds41Schedule::idle_only() || Dsv41Groups::enabled("STRATA_POLY_DS41_SEED_RESIDENT"))
            path = nullptr;
        if (!path) std::fprintf(stderr, "DS41_BG state=skip reason=down_only\n");
#endif
        if (path && *path) lane->seed(layers_, n_expert_, path, {});
    }
    spark_.hybrid = std::move(lane);
    std::fprintf(stderr, "strata-poly: DS41_HYBRID_INIT slots=%zu stride=%zu before=%zu after=%zu reserve=%zu down_only=%d\n",
                 slots, stride, avail, left, reserve, int(down_only));
}

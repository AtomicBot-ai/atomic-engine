// Included in nemochonk.cu's private namespace. The CPU reads the same
// rounded Q8_1 codes as CUDA. The final mixture reduction always stays on CUDA.
#ifdef STRATA_POLY_HAVE_CPU_IQ8
using CpuBlock = strata::poly::detail::IqQ81Block;
constexpr int MaxJobs = Top * (1 + strata::poly::NemoChonk::max_depth);
struct ColdRows { int row[MaxJobs]; };

__global__ void pack_cpu_input(const Byte* src, CpuBlock* dst) {
    // CUDA Q8_1 stores two halfs followed by 32 codes. IQ uses only the first scale.
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    const Byte* q = src + group * 36;
    CpuBlock& block = dst[group / 8];
    block.scale[group % 8] = __half2float(*reinterpret_cast<const half*>(q));
    for (int i = 0; i < 32; ++i) block.qs[(group % 8)*32+i] = static_cast<int8_t>(q[4+i]);
}

__global__ void scatter_cpu(const float* src, float* dst, ColdRows rows, int width) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    dst[rows.row[blockIdx.y]*width+i] = src[blockIdx.y*width+i];
}

// Time the whole overlap interval, including DMA and GPU execution, at
// the next existing router fence. No event or extra synchronization.
// Each miss count learns separately. Small probe sets include zero uploads
// so busy PCIe links can fall back to the CPU-only miss path.
struct NanoBalance {
    using Clock = std::chrono::steady_clock;
    struct Trial {
        int count = 0;
        double us = 0;
        void add(double elapsed) {
            // Limit the influence of a page fault or a descheduled worker.
            if (count >= 3) elapsed = std::clamp(elapsed, us*0.5, us*2);
            us += (elapsed-us) / std::min(++count, 16);
        }
    };
    struct Bucket {
        int visits = 0;
        Trial trial[4];
        int pick(int misses) {
            const int last = std::min(3, misses);
            // Interleave three observations per choice, then probe one
            // alternative every 32 decisions to track changing load.
            int turn = visits++;
            if (turn < 3*(last+1)) return turn % (last+1);
            if (turn % 32 == 0) return (turn/32) % (last+1);
            int best = 0;
            for (int i = 1; i <= last; ++i)
                if (trial[i].us < trial[best].us * 0.97) best = i;
            return best;
        }
    } buckets[Top+1];
    Clock::time_point start;
    Trial* pending = nullptr;
    int pending_misses = 0;
    long long kept = 0, split = 0, moved = 0, retained = 0;

    int begin(int misses, int total) {
        if (!misses) return 0;
        auto& b = buckets[misses];
        int i = b.pick(misses);
        int last = std::min(3, misses);
        int uploads = (misses*i + last/2)/last;
        if (!uploads) ++kept;
        else if (uploads == total) ++moved;
        else ++split;
        pending_misses = misses;
        pending = &b.trial[i];
        start = Clock::now();
        return uploads;
    }
    void finish() {
        if (pending) {
            pending->add(std::chrono::duration<double, std::micro>(Clock::now()-start).count());
            pending = nullptr;
        }
    }
    void cancel() {
        if (pending) {
            // A skipped measurement must not count towards initial coverage.
            --buckets[pending_misses].visits;
            pending = nullptr;
        }
    }
    void reset_counts() { kept = split = moved = retained = 0; }
    void report() const {
        std::fprintf(stderr, "Nano adaptive: cpu_only=%lld split=%lld gpu_only=%lld retained=%lld\n",
                     kept, split, moved, retained);
    }
};

struct ColdPool {
    strata::poly::Workers workers;
    CpuBlock* inputs = nullptr;
    float* results = nullptr;
    cudaStream_t stream;
    const int limit;
    const bool fused, vnni, skip_zero, adaptive;
    NanoBalance balance;
    bool demand_paged = false;
    int promote_id = -1;
    Byte* promote_buffer = nullptr;
    // Fully pinned MX weights can travel straight to the GPU, concurrently
    // with both the dense path and CPU experts. Borrow the second upload slot.
    Byte* direct = nullptr;
    cudaStream_t transfer = nullptr;
    cudaEvent_t transferred = nullptr;
    Byte* staging = nullptr;
    size_t stage_stride = 0;
    void allocate_staging(size_t stride) {
        stage_stride = stride;
        check(cudaMallocHost(&staging, 2 * Top * stride));
    }
    long long vnni_rows = 0, skipped8 = 0, total8 = 0;
    std::vector<CpuBlock> intermediate;
    long long joined = 0;
    bool profile = false;
    using Timer = std::chrono::steady_clock;
    double wait_ms = 0, cold_ms = 0;
    std::unique_ptr<strata::poly::Aside> aside;
    long long hits = 0, misses = 0, mixed = 0, uploaded = 0;

    ColdPool(strata::poly::NemoChonk::CpuOptions opts, cudaStream_t s)
        : workers(opts.threads), stream(s), limit(opts.limit), fused(opts.fused),
          vnni(opts.vnni), skip_zero(opts.skip_zero), adaptive(opts.adaptive),
          intermediate(fused ? MaxJobs*(Wide/256) : 0) {
        profile = opts.profile;
        if (limit || adaptive) aside = std::make_unique<strata::poly::Aside>();
        check(cudaMallocHost(&inputs, MaxJobs * (Wide/256) * sizeof(CpuBlock)));
        auto status = cudaMallocHost(&results, MaxJobs * Wide * sizeof(float));
        if (status != cudaSuccess) {
            cudaFreeHost(inputs);
            check(status);
        }
    }

    ~ColdPool() {
        cudaStreamSynchronize(stream);
        cudaFreeHost(inputs);
        if (staging) cudaFreeHost(staging);
        cudaFreeHost(results);
    }

    // Repeated selections of one expert in a verification window share a
    // weight read. Distribute output tiles even if just one expert missed.
    template<int Type, bool Fuse = false>
    void compute(const ExpertBank& bank, const Selection* cold, int jobs, int in, int out, bool down) {
        using namespace strata::poly::detail;
        int offsets[MaxJobs+1] = {0};
        int groups = 0;
        for (int i = 1; i <= jobs; ++i)
            if (i == jobs || cold[i].id != cold[i-1].id) offsets[++groups] = i;
        // One mask per distinct cold expert, reused by every output tile.
        // Skip a codebook entry only when all tokens sharing it have zero codes.
        NanoIq2sDot* dot = nullptr;
        uint8_t masks[MaxJobs][Wide/32];
        bool sparse[MaxJobs]{};
        if constexpr (Type == 22 && Fuse) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
            if (vnni) {
                dot = nano_iq2s_vnni;
                vnni_rows += static_cast<long long>(jobs)*out;
            }
#endif
            if (down && skip_zero) {
                if (!dot) dot = nano_iq2s_avx2;
                for (int g = 0; g < groups; ++g) {
                    const void* rows[MaxJobs/Top];
                    int first = offsets[g], count = offsets[g+1] - first;
                    for (int j = 0; j < count; ++j)
                        rows[j] = intermediate.data() + cold[first+j].row * (Wide/256);
                    int skipped = nano_iq2s_mask(in, count, rows, masks[g]);
                    sparse[g] = skipped != 0;
                    skipped8 += skipped;
                    total8 += in/8;
                }
            }
        }
        constexpr int tile = NanoIq2sTile;
        static_assert(MaxJobs/Top <= 5);
        const size_t stride = bank.stride / out;
        workers.run(groups * (out/tile), [&](int task) {
            int g = task % groups, first = offsets[g], count = offsets[g+1] - first;
            int base = task / groups * tile;
            const Byte* w = bank.host + cold[first].id * bank.stride + base * stride;
            const void* a[MaxJobs/Top];
            for (int j = 0; j < count; ++j) {
                int row = cold[first+j].row;
                const CpuBlock* source = Fuse && down ? intermediate.data() : inputs;
                a[j] = source + (down ? row : row/Top) * (in/256);
            }
            float* dst = results + first*out + base;
            if constexpr (Type == 12 || Type == 14) {
                nano_k_avx2(Type, in, count, dst, out, w, a);
            } else if constexpr (Type == 39) {
                nano_mxfp4_avx2(in, count, dst, out, w, a);
                if constexpr (Fuse) {
                    if (cold[first].id == promote_id)
                        std::memcpy(promote_buffer + (down ? bank.stride : 0) + base*stride, w, tile*stride);
                }
            } else if (dot) {
                dot(in, count, dst, out, w, a, sparse[g] ? masks[g] : nullptr);
            } else if (count == 1) {
                for (int k = 0; k < tile; ++k)
                    iq_q81_one<Type>(in, dst+k, w+k*stride, a[0]);
            } else {
                for (int k = 0; k < tile; ++k) {
                    float values[MaxJobs/Top];
                    iq_q81_rows<Type>(in, count, values, w+k*stride, a);
                    for (int j = 0; j < count; ++j) dst[j*out+k] = values[j];
                }
            }
            if constexpr (Fuse) {
                if (!down) {
                    // The worker still owns this 32-value up tile. Quantize it
                    // before leaving the task. The next worker batch reads it.
                    for (int j = 0; j < count; ++j) {
                        int row = cold[first+j].row;
                        nano_activate_q81(dst+j*out, intermediate[row*(Wide/256)+base/256], (base/32)%8);
                    }
                }
            }
        });
    }

    // One synchronization per routed layer. Copy the packed latent and
    // scores together, then let each device finish its own experts.
    void prepare(const float* latent, const float* skip, const float* router, int n,
                 Byte* quant, Byte* scratch, float* probabilities, cudaEvent_t ready = nullptr) {
        size_t bytes = n*(Latent/256)*sizeof(CpuBlock);
        static_assert((Latent/256)*sizeof(CpuBlock) + Experts*sizeof(float)
                      <= Top*(Wide/256)*sizeof(CpuBlock));
        route<<<dim3(Experts,n),256,0,stream>>>(skip, router, reinterpret_cast<float*>(scratch+bytes));
        quantize_q8_1_rows(latent, n, Latent, quant, stream);
        pack_cpu_input<<<n*Latent/256,8,0,stream>>>(quant, reinterpret_cast<CpuBlock*>(scratch));
        check(cudaMemcpyAsync(inputs, scratch, bytes+n*Experts*sizeof(float), cudaMemcpyDeviceToHost, stream));
        if (ready) check(cudaEventRecord(ready, stream));
        else finish_prepare(n, probabilities, nullptr);
    }

    void finish_prepare(int n, float* probabilities, cudaEvent_t ready) {
        size_t bytes = n*(Latent/256)*sizeof(CpuBlock);
        auto begin = profile ? Timer::now() : Timer::time_point{};
        if (ready) check(cudaEventSynchronize(ready));
        else check(cudaStreamSynchronize(stream));
        if (profile) wait_ms += std::chrono::duration<double, std::milli>(Timer::now()-begin).count();
        std::memcpy(probabilities, reinterpret_cast<const Byte*>(inputs)+bytes, n*Experts*sizeof(float));
        if (adaptive || direct) balance.finish();
        ++joined;
    }

    static const Byte* ready(const ExpertBank& bank, int id) {
        return bank.resident ? bank.resident + id*bank.stride :
               bank.cache ? bank.cache->ready[id] : nullptr;
    }

    // Cache only weights already being uploaded. Never evict another
    // selected expert (including one whose projection is still pending).
    static Byte* promote(ExpertCache& cache, int id, const Selection* selected) {
        Byte* slot;
        if (!cache.free.empty()) {
            slot = cache.free.back();
            cache.free.pop_back();
        } else {
            int victim = -1;
            float lowest = cache.frequency[id];
            for (int i = 0; i < Experts; ++i) {
                if (!cache.ready[i] || cache.frequency[i] >= lowest) continue;
                int j = 0;
                while (j < Top && selected[j].id != i) ++j;
                if (j != Top) continue;
                victim = i;
                lowest = cache.frequency[i];
            }
            if (victim < 0) return nullptr;
            slot = cache.ready[victim];
            cache.ready[victim] = nullptr;
        }
        cache.ready[id] = slot;
        return slot;
    }

    void evaluate(const ExpertBank& up, const ExpertBank& down, const Selection* selected, int n,
                  Byte* quant, float* hidden, float* output, Byte* scratch) {
        Selection hot[MaxJobs], cold[MaxJobs];
        ColdRows order{};
        int h = 0, c = 0, extra = 0;
        for (int i = 0; i < n*Top; ++i) {
            Selection job = selected[i];
            if (ready(up, job.id) && ready(down, job.id)) {
                hot[h++] = job;
            } else if (limit && n == 1 && c >= limit) {
                hot[h++] = job;
                ++extra;
            } else {
                cold[c] = job;
                order.row[c++] = job.row;
            }
        }
        if ((adaptive || direct) && n == 1) {
            // Discount old prompt counts. Use the same ranking for both
            // projections, even if only one of the banks needs an upload.
            auto* rank = up.cache ? up.cache.get() : down.cache.get();
            if (rank) {
                for (float& f : rank->frequency) f *= 0.9375f;
                for (int j = 0; j < Top; ++j) rank->frequency[selected[j].id] += 1.f;
                if (up.cache && down.cache) down.cache->frequency = rank->frequency;
            }
            // With a GGUF larger than available RAM, the first touch may
            // page in a whole matrix. Let the CPU workers share that work
            // instead of blocking the CUDA submitter on a staging memcpy.
            // A prior use within ten decode steps still contributes >= 0.5.
            int eligible = c;
            if (rank && demand_paged) {
                for (int j = 0; j < c; ++j)
                    if (rank->frequency[cold[j].id] < 1.5f) --eligible;
                if (c && !eligible) ++balance.kept;
            }
            const int move = balance.begin(eligible, c);
            if (move) {
                if (rank) std::sort(cold, cold+c, [&](Selection a, Selection b) {
                    return rank->frequency[a.id] < rank->frequency[b.id];
                });
                for (int j = 0; j < move; ++j) hot[h++] = cold[--c];
                for (int j = 0; j < c; ++j) order.row[j] = cold[j].row;
                extra = move;
            }
        }
        // Keep the original token/top-k order for the final CUDA reduction.
        // GPU intermediate rows are dense. CPU blocks use the original row.
        misses += 2*c;
        mixed += h && c ? 2 : 0;
        auto gpu_rows = [&](const ExpertBank& bank, bool second) {
            const int in = second ? Wide : Latent, out = second ? Latent : Wide;
            const size_t stride = native_q8_1_bytes(in);
            int copies = 0;
            for (int start = 0; start < h; start += kMmvqSlotsMax) {
                MmvqSlots slots{};
                int count = std::min(h-start, kMmvqSlotsMax);
                for (int j = 0; j < count; ++j) {
                    int i = start+j;
                    auto job = hot[i];
                    const Byte* w = ready(bank, job.id);
                    if (!w) {
                        // Staged copies reuse device scratch in stream order.
                        // The next prepare fence protects both host slices.
                        Byte* dst = scratch + copies*bank.stride;
                        const Byte* src = bank.host + job.id*bank.stride;
                        if (adaptive) {
                            Byte* buf = staging + (int(second)*Top + copies)*stage_stride;
                            std::memcpy(buf, src, bank.stride);
                            src = buf;
                        } else if (direct) {
                            // The preceding prepare fence retired the previous layer.
                            // The two products can be in flight together, so give
                            // them distinct temporary slots on a cache rejection.
                            dst = direct + (int(second)*Top + copies)*bank.stride;
                        }
                        if ((adaptive || direct) && bank.cache) {
                            if (auto* slot = promote(*bank.cache, job.id, selected)) {
                                dst = slot;
                                ++balance.retained;
                            }
                        }
                        ++copies;
                        check(cudaMemcpyAsync(dst, src, bank.stride, cudaMemcpyHostToDevice,
                                              direct ? transfer : stream));
                        w = dst;
                    }
                    slots.w[j] = w;
                    slots.x[j] = quant + (second ? i : job.row/Top)*stride;
                    slots.y[j] = second ? output + job.row*Latent : hidden + i*Wide;
                }
                if (direct && copies) {
                    check(cudaEventRecord(transferred, transfer));
                    check(cudaStreamWaitEvent(stream, transferred, 0));
                }
                require(native_mmvq_slots(bank.type, slots, count, in, out, stream),
                        "unsupported fused Nano projection");
            }
            uploaded += copies;
            hits += h-copies;
        };
        auto run_gpu = [&] {
            if (!h) return;
            gpu_rows(up, false);
            activate<<<h*Wide/256,256,0,stream>>>(hidden);
            quantize_q8_1_rows(hidden, h, Wide, quant, stream);
            gpu_rows(down, true);
        };
        auto run_cpu = [&] {
            auto begin = profile ? Timer::now() : Timer::time_point{};
            if (up.type == 12) compute<12, true>(up, cold, c, Latent, Wide, false);
            else if (up.type == 39) compute<39, true>(up, cold, c, Latent, Wide, false);
            else compute<22, true>(up, cold, c, Latent, Wide, false);
            if (down.type == 12) compute<12, true>(down, cold, c, Wide, Latent, true);
            else if (down.type == 14) compute<14, true>(down, cold, c, Wide, Latent, true);
            else if (down.type == 39) compute<39, true>(down, cold, c, Wide, Latent, true);
            else if (down.type == 22) compute<22, true>(down, cold, c, Wide, Latent, true);
            else compute<21, true>(down, cold, c, Wide, Latent, true);
            if (profile) cold_ms += std::chrono::duration<double, std::milli>(Timer::now()-begin).count();
        };
        if (extra && c && !direct) {
            const std::function<void()> task = run_cpu;
            aside->start(task);
            try { run_gpu(); }
            catch (...) { aside->finish(); throw; }
            aside->finish();
        } else {
            run_gpu();
            if (c) run_cpu();
        }
        if (!c) return;
        // The next layer's input fence protects this pinned output buffer.
        check(cudaMemcpyAsync(scratch, results, c*Latent*sizeof(float), cudaMemcpyHostToDevice, stream));
        scatter_cpu<<<dim3(Latent/256,c),256,0,stream>>>(reinterpret_cast<float*>(scratch), output, order, Latent);
    }

    void split(const ExpertBank& bank, const Selection* selected, int n, bool down,
               const float* x, Byte* quant, float* y, Byte* scratch) {
        const int in = down ? Wide : Latent, out = down ? Latent : Wide;
        const int rows = down ? n*Top : n;
        const auto stride = native_q8_1_bytes(in);
        Selection cold[MaxJobs];
        ColdRows order{};
        MmvqSlots hot[2]{};
        static_assert(MaxJobs <= 2*kMmvqSlotsMax);
        int h = 0, c = 0;
        // Hold cache membership fixed during decode. A slot used by a
        // pending GPU job cannot be evicted.
        for (int i = 0; i < n*Top; ++i) {
            auto job = selected[i];
            const Byte* w = bank.cache ? bank.cache->ready[job.id] : nullptr;
            if (!w) {
                order.row[c] = job.row;
                cold[c++] = job;
            } else {
                auto& slot = hot[h / kMmvqSlotsMax];
                int j = h++ % kMmvqSlotsMax;
                slot.w[j] = w;
                slot.x[j] = quant + (down ? job.row : job.row/Top)*stride;
                slot.y[j] = y + job.row*out;
            }
        }
        hits += h;
        // Limit only the single-token case. Batched verification may reuse
        // one CPU weight across several rows and has its own cost balance.
        const int to_gpu = n == 1 && limit ? std::max(0, c - limit) : 0;
        c -= to_gpu;
        misses += c;
        uploaded += to_gpu;
        mixed += (h + to_gpu) && c;
        quantize_q8_1_rows(x, rows, in, quant, stream);
        if (c) {
            // Both widths are multiples of 256. Eight threads convert one block.
            pack_cpu_input<<<rows*in/256,8,0,stream>>>(quant, reinterpret_cast<CpuBlock*>(scratch));
            check(cudaMemcpyAsync(inputs, scratch, rows*(in/256)*sizeof(CpuBlock), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
        }
        auto run_cpu = [&] {
            if (bank.type == 12) compute<12>(bank, cold, c, in, out, down);
            else if (bank.type == 14) compute<14>(bank, cold, c, in, out, down);
            else if (bank.type == 39) compute<39>(bank, cold, c, in, out, down);
            else if (bank.type == 22) compute<22>(bank, cold, c, in, out, down);
            else compute<21>(bank, cold, c, in, out, down);
        };
        auto launch = [&](const MmvqSlots& slots, int count) {
            require(native_mmvq_slots(bank.type, slots, count, in, out, stream),
                    "unsupported Nano hot projection");
        };
        // Hot weights can run immediately. The same stream consumes the
        // input pack before any uploads, then consumes the uploaded weights
        // before scratch is reused for CPU results.
        for (int i = 0; i < h; i += kMmvqSlotsMax)
            launch(hot[i/kMmvqSlotsMax], std::min(h-i,kMmvqSlotsMax));
        if (!c) return;
        if (to_gpu) {
            // Pageable host transfers can block the launching thread. Let
            // the pool run independently and join before stack data expires.
            const std::function<void()> task = run_cpu;
            aside->start(task);
            try {
                MmvqSlots extra{};
                for (int j = 0; j < to_gpu; ++j) {
                    const auto job = cold[c+j];
                    Byte* w = scratch + j * bank.stride;
                    check(cudaMemcpyAsync(w, bank.host + job.id * bank.stride, bank.stride,
                                          cudaMemcpyHostToDevice, stream));
                    extra.w[j] = w;
                    extra.x[j] = quant + (down ? job.row : 0)*stride;
                    extra.y[j] = y + job.row*out;
                }
                launch(extra, to_gpu);
            } catch (...) {
                aside->finish();
                throw;
            }
            aside->finish();
        } else run_cpu();
        check(cudaMemcpyAsync(scratch, results, c*out*sizeof(float), cudaMemcpyHostToDevice, stream));
        scatter_cpu<<<dim3(out/256,c),256,0,stream>>>(reinterpret_cast<float*>(scratch), y, order, out);
    }
};
#endif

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

struct ColdPool {
    strata::poly::Workers workers;
    CpuBlock* inputs = nullptr;
    float* results = nullptr;
    cudaStream_t stream;
    const int limit;
    const bool fused, vnni, skip_zero;
    long long vnni_rows = 0, skipped8 = 0, total8 = 0;
    std::vector<CpuBlock> intermediate;
    long long joined = 0;
    std::unique_ptr<strata::poly::Aside> aside;
    long long hits = 0, misses = 0, mixed = 0, uploaded = 0;

    ColdPool(strata::poly::NemoChonk::CpuOptions opts, cudaStream_t s)
        : workers(opts.threads), stream(s), limit(opts.limit), fused(opts.fused),
          vnni(opts.vnni), skip_zero(opts.skip_zero), intermediate(fused ? MaxJobs*(Wide/256) : 0) {
        if (limit) aside = std::make_unique<strata::poly::Aside>();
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
            if (dot) {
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
                 Byte* quant, Byte* scratch, float* probabilities) {
        size_t bytes = n*(Latent/256)*sizeof(CpuBlock);
        static_assert((Latent/256)*sizeof(CpuBlock) + Experts*sizeof(float)
                      <= Top*(Wide/256)*sizeof(CpuBlock));
        route<<<dim3(Experts,n),256,0,stream>>>(skip, router, reinterpret_cast<float*>(scratch+bytes));
        quantize_q8_1_rows(latent, n, Latent, quant, stream);
        pack_cpu_input<<<n*Latent/256,8,0,stream>>>(quant, reinterpret_cast<CpuBlock*>(scratch));
        check(cudaMemcpyAsync(inputs, scratch, bytes+n*Experts*sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        std::memcpy(probabilities, reinterpret_cast<const Byte*>(inputs)+bytes, n*Experts*sizeof(float));
        ++joined;
    }

    static const Byte* ready(const ExpertBank& bank, int id) {
        return bank.resident ? bank.resident + id*bank.stride :
               bank.cache ? bank.cache->ready[id] : nullptr;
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
                        // Only the capped single-token path uploads. The previous
                        // projection consumes these slots before their next use.
                        Byte* dst = scratch + copies++*bank.stride;
                        check(cudaMemcpyAsync(dst, bank.host + job.id*bank.stride, bank.stride,
                                              cudaMemcpyHostToDevice, stream));
                        w = dst;
                    }
                    slots.w[j] = w;
                    slots.x[j] = quant + (second ? i : job.row/Top)*stride;
                    slots.y[j] = second ? output + job.row*Latent : hidden + i*Wide;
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
            compute<22, true>(up, cold, c, Latent, Wide, false);
            if (down.type == 22) compute<22, true>(down, cold, c, Wide, Latent, true);
            else compute<21, true>(down, cold, c, Wide, Latent, true);
        };
        if (extra) {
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
            if (bank.type == 22) compute<22>(bank, cold, c, in, out, down);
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

// Included in nemochonk.cu's private namespace. The CPU reads the same
// rounded Q8_1 codes as CUDA. Keep activation and mixture reduction on CUDA.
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
    std::unique_ptr<strata::poly::Aside> aside;
    long long hits = 0, misses = 0, mixed = 0, uploaded = 0;

    ColdPool(int threads, int cap, cudaStream_t s) : workers(threads), stream(s), limit(cap) {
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
    template<int Type>
    void compute(const ExpertBank& bank, const Selection* cold, int jobs, int in, int out, bool down) {
        using namespace strata::poly::detail;
        int offsets[MaxJobs+1] = {0};
        int groups = 0;
        for (int i = 1; i <= jobs; ++i)
            if (i == jobs || cold[i].id != cold[i-1].id) offsets[++groups] = i;
        constexpr int tile = 32;
        const size_t stride = bank.stride / out;
        workers.run(groups * (out/tile), [&](int task) {
            int g = task % groups, first = offsets[g], count = offsets[g+1] - first;
            int base = task / groups * tile;
            const Byte* w = bank.host + cold[first].id * bank.stride + base * stride;
            const void* a[MaxJobs/Top];
            for (int j = 0; j < count; ++j) {
                int row = cold[first+j].row;
                a[j] = inputs + (down ? row : row/Top) * (in/256);
            }
            float* dst = results + first*out + base;
            if (count == 1) {
                for (int k = 0; k < tile; ++k)
                    iq_q81_one<Type>(in, dst+k, w+k*stride, a[0]);
            } else {
                for (int k = 0; k < tile; ++k) {
                    float values[MaxJobs/Top];
                    iq_q81_rows<Type>(in, count, values, w+k*stride, a);
                    for (int j = 0; j < count; ++j) dst[j*out+k] = values[j];
                }
            }
        });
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

#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__) && defined(MADV_POPULATE_READ)
// The Linux engine sampler includes MemAvailable, cgroup ancestors (high
// and max) and the operator's memory limit. Do not spend the limiting
// group's reclaimable file cache on another pass over the same files.
static uint64_t ds41_prefault_free() noexcept {
    try {
        const auto sample = strata::core::sample_host_memory();
        if (sample) return sample->available - std::min(sample->available,sample->credit);
    } catch (...) {}
    return 0;
}

static size_t ds41_expert_page(Engine& owner, const std::vector<Layer>& layers) {
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size<=0) return 0;
    const size_t page = size_t(page_size);
    const auto views = owner.model_views();
    if (views.size()!=7 || layers.size()<40) return 0;
    // Require every matrix, including its last expert, to be contained
    // in the expert shards. The separate sparse Engram mapping is excluded.
    auto valid = [&](const uint8_t* src,size_t stride,size_t bytes) {
        if (!src || !bytes || stride<bytes) return false;
        const auto addr = reinterpret_cast<uintptr_t>(src);
        for (size_t i=3;i<views.size();++i) {
            const auto base = reinterpret_cast<uintptr_t>(views[i].first);
            const size_t n = views[i].second;
            if (base && base%page==0 && addr>=base && bytes<=n && addr-base<=n-bytes &&
                stride<=(n-bytes-(addr-base))/383) return true;
        }
        return false;
    };
    for (size_t i=0;i<40;++i) {
        const auto& l=layers[i];
        if (!l.moe || l.mixed() || !valid(l.exp_gate,l.gu_stride,l.gu_bytes) ||
            !valid(l.exp_up,l.u_stride,l.u_bytes) || !valid(l.exp_down,l.d_bytes,l.d_bytes))
            return 0;
    }

    return page;
}

// Like Nano's uploaded sources, these clean GGUF pages are disposable
// after DMA. Keep both shared boundary pages. Reuse the mapping if the
// cache later evicts an expert. Only credit observed headroom, never the
// size of a successful advice call alone.
static bool ds41_reclaim_seed(Ds41CpuPrior& cpu, const std::vector<Layer>& layers, Workers* pool) {
#ifdef MADV_PAGEOUT
    if (cpu.uploaded.empty() || !pool || !Dsv41Groups::enabled("STRATA_POLY_DS41_RECLAIM_SEED"))
        return false;
    const auto start = SparkClock::now();
    const auto before = ds41_prefault_free();
    if (!before) return false;
    const auto page = cpu.page;
    std::atomic<uint64_t> advised{0};
    std::atomic<bool> failed{false};
    const auto drop = [&](const uint8_t* src, size_t bytes) noexcept {
        const auto skip = (page - uintptr_t(src)%page)%page;
        if (bytes <= skip) return;
        const size_t len = (bytes-skip)/page*page;
        if (len && ::madvise(const_cast<uint8_t*>(src+skip),len,MADV_PAGEOUT))
            failed.store(true,std::memory_order_relaxed);
        else advised.fetch_add(len,std::memory_order_relaxed);
    };
    pool->run(int(cpu.uploaded.size()),[&](int i) noexcept {
        if (failed.load(std::memory_order_relaxed)) return;
        const auto id = cpu.uploaded[i], e = id%384;
        const auto& l = layers[id/384];
        drop(l.exp_gate+e*l.gu_stride,l.gu_bytes);
        drop(l.exp_up+e*l.u_stride,l.u_bytes);
        drop(l.exp_down+e*l.d_bytes,l.d_bytes);
    });
    cpu.uploaded.clear();
    const auto after = ds41_prefault_free();
    const auto gained = std::min(advised.load(),after-std::min(after,before));
    cpu.reclaimed += gained;
    std::fprintf(stderr,"DS41_RECLAIM_SEED advised=%llu gained=%llu failed=%d ms=%.2f\n",
                 (unsigned long long)advised.load(),(unsigned long long)gained,int(failed.load()),spark_elapsed(start));
    return gained != 0;
#else
    (void)cpu; (void)layers; (void)pool;
    return false;
#endif
}
#endif

// Optional seed for the elastic cache. The input is a read-only table
// of little-endian uint32 route counts, not a trace from the live prompt.
void Ds41CudaExperts::seed(const std::vector<Layer>& layers, int experts, const char* path,
                           const std::function<bool(size_t)>& host_ready, [[maybe_unused]] Workers* pool,
                           Ds41CpuPrior* cpu) {
    const bool down_fill = Ds41Schedule::background() && ds41_sched.down_only &&
                           !ceiling_ && resident_.empty() && down_only_;
    if ((!ceiling_ && !down_fill) || running_ || clock_ || filling_ || completed_fill_ || compact_end_ ||
        layers.size() < 40 || experts != 384)
        throw std::invalid_argument("DS41 preload requires an empty elastic 40x384 cache");
    const auto start = SparkClock::now();
    std::vector<uint32_t> freq(40 * experts);
    if (!std::strcmp(path, ":builtin:")) {
        static constexpr uint32_t prior[] = {
#include "dsv41_prior.inc"
        };
        static_assert(sizeof(prior) == 40 * 384 * sizeof(uint32_t));
        std::copy_n(prior, freq.size(), freq.begin());
    } else {
        std::ifstream in(path, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(freq.data()), freq.size() * sizeof(uint32_t)) ||
            in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("DS41 preload expects a 40x384 uint32 expert profile");
    }
    std::vector<size_t> rank;
    for (size_t i = 0; i < freq.size(); ++i)
        if (freq[i]) rank.push_back(i);
    if (rank.empty()) throw std::invalid_argument("DS41 empty expert profile");
    std::stable_sort(rank.begin(), rank.end(), [&](size_t i, size_t j) { return freq[i] > freq[j]; });

    if (down_fill) {
        // Keep at least three quarters of this small cache evictable.
        launch_seed(layers,experts,rank,std::min(rank.size(),slots_.size()/4),false);
        return;
    }
    // NEW_PROMPT and VERIFY_SWAP can install experts from any layer, even
    // one absent from the prior. Validate their immutable sources and both
    // destination sizes before allocating or publishing any seed entries.
    for (int il = 0; il < 40; ++il) {
        if (!cacheable_triple(layers[il]))
            throw std::runtime_error("DS41 unsupported preload layout at layer " + std::to_string(il));
    }
    // Leave room for cold misses, late allocations and the next prompt.
    // Allocate complete sets only when both sides can grow. An incomplete
    // seed reserves even its holes until the corresponding blocks are trimmed.
    size_t avail = 0, total = 0;
    ck(cudaMemGetInfo(&avail, &total), "DS41 preload capacity");
    const size_t start_free = avail;
    const size_t margin = size_t(512) << 20;
    const size_t step = ds41_budget::block;
    const size_t min_free = floor_ + margin;
    std::vector<SeedSize> packed;
    // A successful synchronous ordered seed enables direct below. Background
    // producers, asymmetric arenas and explicit slot-limited trials keep the
    // original layout when packing cannot buy another complete block.
    if (Dsv41Groups::enabled("STRATA_POLY_DS41_COMPACT") && Ds41Schedule::enabled() &&
        !Ds41Schedule::background() && !ds41_sched.down_only && ordered_ && gu_ &&
        base_down_ == step && base_gu_ == step && chunks_.empty()) {
        const size_t limit = std::min(rank.size(),ceiling_/3);
        const size_t block_bytes = 3*step*stride_;
        const size_t ordinary = step + ds41_budget::room(avail,min_free,block_bytes,limit/step)*step;
        // Reserve at least a third of normal capacity for unrestricted
        // replacement. All extra capacity from packing also goes to this tail.
        const size_t end = (ordinary*2/3/step)*step;
        if (end > step && ordinary+step <= limit) {
            packed.resize(end);
            size_t saved = 0;
            for (size_t i=step; i<end; ++i) {
                const auto& l = layers[rank[i]/experts];
                const size_t g = ds41_budget::slot_stride(l.gu_bytes);
                const size_t d = ds41_budget::slot_stride(l.d_bytes);
                if (g > stride_ || d > stride_) { saved = 0; break; }
                packed[i] = {g,d};
                saved += 3*stride_ - (2*g+d);
            }
            if (!ds41_budget::compact_adds_block(avail,min_free,block_bytes,saved)) packed.clear();
        }
    }
    while (std::min(resident_.size(), slots_.size()) < rank.size() &&
           ds41_budget::room(avail, min_free, stride_, 3*step) == 3*step &&
           ceiling_ - allocated() >= 3*step && host_ready(0)) {
        // WDDM can charge host commit for CUDA allocations. A VRAM-only
        // check can leave no commit for the next input, even on a 24 GiB GPU.
        if (Ds41Schedule::enabled() && !host_ready(3*step*stride_ + 2*ds41_budget::GiB)) {
            ceiling_ = allocated();
            report_size("host_limit", avail);
            break;
        }
        if (!packed.empty()) {
            if (!expand_seed(packed,avail,min_free)) break;
            continue;
        }
        const auto old_pairs = resident_.size(), old_down = slots_.size();
        expand(true, avail);
        if (resident_.size() == old_pairs || avail < min_free + step*stride_) break;
        expand(false, avail);
        if (slots_.size() == old_down) break;
    }
    const size_t count = std::min({rank.size(), resident_.size(), slots_.size()});
    if (Ds41Schedule::background()) {
        launch_seed(layers,experts,rank,count,true);
        return;
    }
    // Seed in file order within each matrix. Keep the highest ranked
    // entries at the bottom of the arena so they survive a later trim.
    struct Pick { size_t id, slot; };
    std::vector<Pick> picks;
    for (size_t i=0; i<count; ++i) picks.push_back({rank[i],i});
    std::sort(picks.begin(),picks.end(),[](Pick a, Pick b){return a.id < b.id;});
    size_t bytes = 0, loaded = 0;
    uint64_t covered = 0, sum = 0;
    for (auto n : freq) sum += n;
#if defined(__linux__) && defined(STRATA_DS41_R2_CUDA)
    const int readers = pool && Ds41Schedule::enabled() &&
        Dsv41Groups::enabled("STRATA_POLY_DS41_SEED_READAHEAD") ? std::min(8,pool->threads()) : 0;
    if (readers)
        std::fprintf(stderr,"DS41_SEED_READAHEAD readers=%d block=%zu\n",readers,step);
#endif
    for (size_t begin = 0; begin < picks.size();) {
        // Leave headroom for pages faulted in by a whole mapped block.
        const size_t need = Ds41Schedule::enabled() ? 3*step*stride_ + ds41_budget::GiB : 0;
        if (!host_ready(need)) {
#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__) && defined(MADV_POPULATE_READ)
            // Retry only after retiring completed copies and rechecking RAM.
            if (!cpu || !ds41_reclaim_seed(*cpu,layers,pool) || !host_ready(need)) break;
#else
            break;
#endif
        }
        const size_t il = picks[begin].id / experts;
        const auto& l = layers[il];
        size_t end = begin+1;
        while (end < picks.size() && picks[end].id / experts == il && end-begin < step) ++end;
        const auto source = [&](int matrix, size_t i) noexcept {
            const size_t e = picks[i].id % experts;
            const auto* src = matrix == 0 ? l.exp_gate + e*l.gu_stride :
                              matrix == 1 ? l.exp_up + e*l.u_stride : l.exp_down + e*l.d_bytes;
            return std::pair{src, matrix == 2 ? l.d_bytes : l.gu_bytes};
        };
        const auto upload = [&] {
            for (int matrix = 0; matrix < 3; ++matrix) {
                for (size_t i=begin; i<end; ++i) {
                    const size_t slot = picks[i].slot;
                    const auto [src, size] = source(matrix,i);
                    auto* dst = matrix == 2 ? down_ptr(slot) : pair_ptr(slot) + matrix*l.gu_bytes;
                    ck(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice), "DS41 seed matrix");
                    bytes += size;
                }
            }
        };
#if defined(__linux__) && defined(STRATA_DS41_R2_CUDA)
        if (readers) {
            // The caller starts the first DMA immediately. Reuse the idle
            // hybrid thread and CPU pool to fault in only the remaining
            // immutable spans of this RAM-checked block. No CUDA on readers.
            const size_t batch_size = end-begin;
            std::atomic<size_t> next{1};
            const std::function<void()> read_ahead = [&] {
                pool->run(readers,[&](int) noexcept {
                    for (;;) {
                        const size_t k = next.fetch_add(1,std::memory_order_relaxed);
                        if (k >= 3*batch_size) return;
                        const auto [src, size] = source(int(k/batch_size),begin+k%batch_size);
                        // Like engine.cpp touch_pages, include a partial last page.
                        const volatile uint8_t* p = src;
                        for (size_t j=0; j<size; j+=4096) (void)p[j];
                        (void)p[size-1];
                    }
                });
            };
            // Aside borrows the function. Join before it or any captured
            // state expires, including when cudaMemcpy throws.
            worker_.start(read_ahead);
            try { upload(); }
            catch (...) {
                try { worker_.finish(); } catch (...) {}
                throw;
            }
            worker_.finish();
        } else
#endif
        {
            upload();
        }
        ck(cudaStreamSynchronize(nullptr), "DS41 seed visibility");
        for (size_t i=begin; i<end; ++i) {
            const auto [id, slot] = picks[i];
            const size_t e = id % experts;
            const auto* gate = l.exp_gate + e*l.gu_stride;
            const auto* down = l.exp_down + e*l.d_bytes;
            // Small prior. Online demand still determines admission and eviction.
            resident_[slot] = {gate, l.exp_up + e*l.u_stride, l.gu_bytes, 0, 1., false, down};
            slots_[slot] = {gate,0,1,false};
            covered += freq[id];
            if (cpu) cpu->uploaded.push_back(id);
            ++loaded;
        }
        begin = end;
    }
    // File order may leave holes anywhere. Never admit ordinary misses to a
    // small slot, even when host pressure prevented the very first upload.
    if (!loaded && compact_end_) {
        while (!chunks_.empty()) trim_chunk();
    }
    if (Ds41Schedule::enabled()) {
        ds41_sched.seeded = loaded>0;
        ds41_sched.direct = loaded>0;
        // File order can populate non-contiguous ranked slots on a partial seed.
        seed_count_ = loaded ? count : 0;
    }
#ifdef STRATA_DS41_R2_CUDA
    const bool fresh = new_prompt() && ordered_ && ds41_sched.direct;
    if ((fresh || Ds41Schedule::adapt()) && loaded && loaded==count) {
        adaptive_=std::make_unique<Adaptive>(freq);
        if (fresh) adaptive_->prompt_layers=&layers;
        else if (const char* path_net=std::getenv("STRATA_POLY_DS41_TURN_NET"))
            adaptive_->scores.load_net(path_net);
        adaptive_->ids.reserve(freq.size());
        for (size_t il=0;il<40;++il) {
            const auto& l=layers[il];
            for (size_t i=0;i<384;++i)
                adaptive_->ids.emplace(l.exp_gate+i*l.gu_stride,il*384+i);
        }
    }
#endif
    ck(cudaMemGetInfo(&avail, &total), "DS41 preload final");
    if (compact_end_) {
        const auto occupied = [&](size_t first,size_t end) {
            return size_t(std::count_if(resident_.begin()+first,resident_.begin()+end,
                                        [](const Resident& r){return r.gate != nullptr;}));
        };
        std::fprintf(stderr,"DS41_COMPACT active=1 packed=%zu base=%zu replaceable=%zu "
                     "planned=%zu loaded=%zu bytes=%zu payload=%zu saved=%zu\n",
                     occupied(base_gu_,compact_end_),occupied(0,base_gu_),loaded==count ? count-compact_end_ : 0,
                     count,loaded,allocated_bytes(),bytes,allocated()*stride_-allocated_bytes());
    }
    std::fprintf(stderr, "DS41_PRELOAD planned=%zu loaded=%zu bytes=%zu allocated=%zu before=%zu after=%zu "
                 "floor=%zu hits_prior=%llu total_prior=%llu ms=%.3f\n",
                 count,loaded,bytes,allocated_bytes(),start_free,avail,floor_,
                 (unsigned long long)covered,(unsigned long long)sum,spark_elapsed(start));
    if (cpu) {
        // A seed stopped by memory pressure may have filled non-contiguous slots.
        for (size_t i=0; i<loaded; ++i) rank[picks[i].slot] = ds41_budget::max_entries;
        rank.erase(std::remove(rank.begin(),rank.end(),ds41_budget::max_entries),rank.end());
        cpu->rank = std::move(rank);
        cpu->gpu = loaded;
        cpu->seed_bytes = bytes;
    }
}

#ifdef STRATA_DS41_R2_CUDA
// A trim may leave a gate/up pair without its corresponding down slot.
// Only the paired seed prefix can be replaced by either policy.
size_t Ds41CudaExperts::seed_id(size_t slot, const std::vector<Layer>& layers) const {
    constexpr auto invalid = ds41_budget::max_entries;
    if (slot >= seed_count_ || slot >= resident_.size() || slot >= slots_.size()) return invalid;
    const auto& r = resident_[slot];
    if (!r.gate || r.gate != slots_[slot].key || !r.up || !r.down) return invalid;
    const auto it = adaptive_->ids.find(r.gate);
    if (it == adaptive_->ids.end()) return invalid;
    const auto& l = layers[it->second / 384];
    const auto e = it->second % 384;
    if (r.up != l.exp_up + e*l.u_stride || r.down != l.exp_down + e*l.d_bytes ||
        r.bytes != l.gu_bytes) return invalid;
    return it->second;
}

// Called only when the last prefill split has no outstanding GPU work.
void Ds41CudaExperts::finish_prompt_cache() {
    auto& a=*adaptive_;
    a.ready=false;
    const auto* mem=Dsv41Memory::active;
    if (!mem || mem->owner!=a.owner || mem->phase!=0 || mem->request!=a.prompt_request ||
        running_ || filling_) return;
    while (adapt_idle(*a.prompt_layers,mem->request,false,a.owner->effective_host_avail_bytes().value_or(0))) {}
}

// Inference owns this queue. The command loop polls stdin between triples.
// Never resize VRAM here and never read a candidate known to be cold.
bool Ds41CudaExperts::adapt_idle(const std::vector<Layer>& layers,unsigned request,bool resume,uint64_t available) {
    if (!adaptive_ || !seed_count_) return false;
    if (running_ || filling_) throw std::logic_error("DS41 adaptation overlaps compute or seed");
    auto& a=*adaptive_;
    // Longer gaps can accommodate more hot triples. Poll the command
    // stream and check the host reserve between every two copies as usual.
    static const bool extended = Dsv41Groups::enabled("STRATA_POLY_DS41_EXTENDED_IDLE");
    if (a.request!=request) {
        a.request=request;
        a.done=false;
        a.start=SparkClock::now();
        a.cursor=a.copied=a.bytes=0;
        std::vector<size_t> slots;
        for (size_t i=0;i<seed_count_;++i) {
            const auto id=seed_id(i,layers);
            if (id==ds41_budget::max_entries) {
                a.plan.clear();
                std::fprintf(stderr,"DS41_PRELOAD request=%u copied=0 reason=unpaired\n",request);
                return false;
            }
            slots.push_back(id);
        }
        // Keep the same command polling, memory guard and 450 ms timeout.
        // A small VRAM seed can otherwise stop far before the time limit.
        static const bool steady = Dsv41Groups::enabled("STRATA_POLY_DS41_STEADY");
        const size_t limit = extended ? (steady ? std::min<size_t>(slots.size()/2,768)
                                               : std::min<size_t>(slots.size()/4,512)) : 128;
        a.plan=a.prompt_layers ? a.scores.prompt_plan(request,slots,compact_end_)
                               : a.scores.finish(request,slots,limit,extended && steady,compact_end_);
    }
    if (a.done) return false;
    auto finish=[&](const char* reason) {
        a.done=true;
        std::fprintf(stderr,"%s request=%u planned=%zu scanned=%zu copied=%zu bytes=%zu ms=%.3f reason=%s\n",
            a.prompt_layers ? "DS41_NEW_PROMPT" : "DS41_ADAPT",
            request,a.plan.size(),a.cursor,a.copied,a.bytes,spark_elapsed(a.start),reason);
        return false;
    };
    if (resume) return finish("command");
    if (a.cursor==a.plan.size()) return finish("complete");
    if (Dsv41Memory::cache_available(available) < ds41_budget::active.reserve + (64ull<<20))
        return finish("ram");
    if (spark_elapsed(a.start)>(a.prompt_layers ? 400. : (extended ? 450. : 250.))) return finish("timeout");
    const auto [slot,id]=a.plan[a.cursor++];
    const auto& l=layers[id/384];
    const auto i=id%384;
    const auto* gate=l.exp_gate+i*l.gu_stride;
    const auto* up=l.exp_up+i*l.u_stride;
    const auto* down=l.exp_down+i*l.d_bytes;
    if (slot<compact_end_ || slot>=seed_count_ || resident_[slot].busy || slots_[slot].busy || cached_matrix(gate) ||
        !Dsv41Memory::in_working_set(gate,l.gu_bytes) ||
        !Dsv41Memory::in_working_set(up,l.u_bytes) || !Dsv41Memory::in_working_set(down,l.d_bytes))
        return true;
    // Leave 100 ms for one in-flight triple. Never publish a partial transfer.
    if (a.prompt_layers && spark_elapsed(a.start)>=400.) return finish("timeout");
    upload_triple(slot,l,gate,up,down);
    ++a.copied;
    a.bytes+=2*l.gu_bytes+l.d_bytes;
    return true;
}

void Ds41CudaExperts::upload_triple(size_t slot, const Layer& l, const uint8_t* gate,
                                    const uint8_t* up, const uint8_t* down) {
    if (slot < compact_end_ || slot >= seed_count_)
        throw std::logic_error("DS41 replacement outside mutable seed");
    auto* pair=pair_ptr(slot);
    // Drop both old keys before touching either destination. Publish only
    // after the nonblocking upload stream has finished all three writes.
    resident_[slot]={};
    slots_[slot]={};
    ck(cudaMemcpyAsync(pair,gate,l.gu_bytes,cudaMemcpyHostToDevice,upload_.p),"DS41 adaptive gate");
    ck(cudaMemcpyAsync(pair+l.gu_bytes,up,l.u_bytes,cudaMemcpyHostToDevice,upload_.p),"DS41 adaptive up");
    ck(cudaMemcpyAsync(down_ptr(slot),down,l.d_bytes,cudaMemcpyHostToDevice,upload_.p),"DS41 adaptive down");
    ck(cudaStreamSynchronize(upload_.p),"DS41 adaptive triple");
    slots_[slot]={gate,clock_,1,false};
    resident_[slot]={gate,up,l.gu_bytes,clock_,1.,false,down};
}
#endif

#ifdef STRATA_DS41_R2_CUDA
bool DeepSeek4::service_idle_seed(bool resume) {
    auto* mem=Dsv41Memory::active;
    if (!spark_.hybrid || !mem || mem->owner!=this || mem->phase!=2 || !mem->request) return false;
    auto& lane=static_cast<Ds41CudaExperts&>(*spark_.hybrid);
#ifdef __linux__
    if (lane.prompt_cache_active()) return false;
    if (Ds41Schedule::adapt())
        return lane.adapt_idle(layers_,mem->request,resume,effective_host_avail_bytes().value_or(0));
#endif
    return lane.service_idle(mem->request,resume);
}
#endif

#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__) && defined(MADV_POPULATE_READ)
static void ds41_partial_prefault(Engine& owner, const std::vector<Layer>& layers,
                                 Ds41CpuPrior& cpu, uint64_t cap, uint64_t floor, Workers* pool) {
    const auto start = SparkClock::now();
    auto before = ds41_prefault_free();
    // The CUDA seed reads these pages through the same mapping. Charge
    // them against the expert cap only, as free RAM is sampled after DMA.
    const auto available_budget = [&] {
        return std::min(cap - std::min<uint64_t>(cap,cpu.seed_bytes-cpu.reclaimed),
                        before - std::min(before,floor));
    };
    auto budget = available_budget();
    size_t cursor = 0, loaded = 0, planned = 0, mapped = 0, errors = 0;
    auto finish = [&](const char* reason) {
        std::fprintf(stderr,"DS41_PARTIAL_PREFAULT free=%llu floor=%llu cap=%llu budget=%llu "
                     "gpu=%zu seed_bytes=%zu candidates=%zu planned=%zu mapped=%zu loaded=%zu "
                     "errors=%zu after=%llu reason=%s ms=%.2f\n",
                     (unsigned long long)before,(unsigned long long)floor,(unsigned long long)cap,
                     (unsigned long long)budget,cpu.gpu,cpu.seed_bytes,cpu.rank.size(),planned,mapped,
                     loaded,errors,(unsigned long long)ds41_prefault_free(),reason,spark_elapsed(start));
    };
    if (!cap || !before || cpu.rank.empty()) return finish(!before ? "ram" : !cap ? "cap" : "complete");
    const auto page = cpu.page;
    uint64_t demand = 0;
    for (const auto id : cpu.rank) {
        const auto& l = layers[id/384];
        demand += l.gu_bytes + l.u_bytes + l.d_bytes + 6*page;
    }
    if (budget < demand && ds41_reclaim_seed(cpu,layers,pool)) {
        before = ds41_prefault_free();
        budget = available_budget();
    }
    if (!budget) return finish(before<=floor ? "ram" : "cap");
    // Admit whole expert triples in prior order. Join all readers before
    // sampling RAM again. Page-rounded charges include both boundary pages.
    struct Span { uint8_t* base; size_t bytes; };
    const auto span = [page](const uint8_t* src,size_t bytes) {
        const auto at = reinterpret_cast<uintptr_t>(src);
        const size_t offset = at%page;
        return Span{reinterpret_cast<uint8_t*>(at-offset),((offset+bytes+page-1)/page)*page};
    };
    struct Triple { Span spans[3]; size_t done; };
    while (cursor<cpu.rank.size()) {
        const auto free = ds41_prefault_free();
        const auto room = std::min(budget-planned,free-std::min(free,floor));
        std::array<Triple,16> tasks{};
        size_t count = 0, batch = 0;
        while (count<tasks.size() && cursor<cpu.rank.size()) {
            const size_t id=cpu.rank[cursor], e=id%384;
            const auto& l=layers[id/384];
            auto& t=tasks[count];
            t.spans[0]=span(l.exp_gate+e*l.gu_stride,l.gu_bytes);
            t.spans[1]=span(l.exp_up+e*l.u_stride,l.u_bytes);
            t.spans[2]=span(l.exp_down+e*l.d_bytes,l.d_bytes);
            const size_t bytes=t.spans[0].bytes+t.spans[1].bytes+t.spans[2].bytes;
            if (bytes>room-batch) break;
            batch+=bytes;
            ++count;
            ++cursor;
        }
        if (!count) return finish(room<budget-planned ? "ram" : "budget");
        planned+=batch;
        owner.on_threads(int(count),[&](int i) noexcept {
            auto& t=tasks[i];
            for (const auto& s:t.spans) {
                if (::madvise(s.base,s.bytes,MADV_POPULATE_READ)) break;
                ++t.done;
            }
        });
        for (size_t i=0;i<count;++i) {
            const auto& t=tasks[i];
            for (size_t j=0;j<t.done;++j) mapped+=t.spans[j].bytes;
            if (t.done==3) ++loaded;
            else ++errors;
        }
        if (errors) return finish("madvise");
    }
    finish("complete");
}
#endif

void DeepSeek4::on_loaded() {
    const char* path = std::getenv("STRATA_POLY_DS41_PRELOAD_PROFILE");
    if (!path || !*path) {
        if (Ds41Schedule::background()) throw std::invalid_argument("DS41 background fill needs a profile");
        return;
    }
    if (!ds41_budget::active || !spark_.file || !spark_.plan_hybrid || !spark_.plan_cache ||
        !Ds41PrefillBatch::long_spark(opt_.max_context) || split_ || opt_.graphs)
        throw std::invalid_argument("DS41 preload needs one dynamic R2 DSpark worker");
    if (Ds41Schedule::enabled()) {
        size_t free=0,total=0;
        ck(cudaMemGetInfo(&free,&total),"adaptive preload plan");
        const size_t reserve=size_t(std::max({1024,opt_.vram_reserve_mib,asked_reserve_mib_}))<<20;
        // An optional profile should not consume prompt headroom or force
        // a GU lane when only the ordinary down cache fits.
        // Keep the original 4 MiB allowance for smaller matrices, but a
        // mixed K-quant pack can require more than that in every slot.
        const size_t slot = std::max<size_t>(4 * ds41_budget::MiB, Ds41CudaExperts::cache_stride(layers_, true));
        if (free < reserve + total/32 + 128*ds41_budget::MiB + 512*ds41_budget::MiB +
                   Ds41Schedule::full_min * slot) return;
        ds41_sched.workspace(free,reserve);
    }
    // Run after the KV and prompt allocations and before serving READY.
    // The usual first-draft hooks check these same one-shot plan flags.
    spark_cache();
    spark_hybrid();
    if (!spark_.hybrid || (Ds41Schedule::enabled() && ds41_sched.down_only)) return;
    const auto target = ds41_budget::active.reserve + ds41_budget::GiB;
    const auto host_ready = [&](size_t headroom) {
        auto free = effective_host_avail_bytes().value_or(0);
        if (free && free < target) {
            trim_mapped_experts(false, target);
            trim_mapped_experts(true, target);
            free = effective_host_avail_bytes().value_or(0);
        }
#ifdef STRATA_DS41_R2_CUDA
        if (headroom) free = Dsv41Memory::cache_available(free);
#endif
        return free >= ds41_budget::active.reserve + headroom;
    };
    Ds41CpuPrior* partial = nullptr;
#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__) && defined(MADV_POPULATE_READ)
    Ds41CpuPrior remainder;
    uint64_t cap = ds41_budget::active.experts;
    if (Dsv41Groups::enabled("STRATA_POLY_DS41_PARTIAL_PREFAULT")) {
        if (!Ds41Schedule::enabled() || Ds41Schedule::background() || !Dsv41Memory::linux_requested())
            std::fprintf(stderr,"DS41_PARTIAL_PREFAULT mapped=0 reason=schedule\n");
        else if (!eg_table_ || gg_->place(eg_table_).first!=2 || !(remainder.page=ds41_expert_page(*this,layers_)))
            std::fprintf(stderr,"DS41_PARTIAL_PREFAULT mapped=0 reason=layout\n");
        else {
            if (opt_.ram_experts_mib>=0)
                cap=std::min(cap/ds41_budget::MiB,uint64_t(opt_.ram_experts_mib))*ds41_budget::MiB;
            if (cap) partial = &remainder;
        }
    }
#elif defined(STRATA_DS41_R2_CUDA)
    if (Dsv41Groups::enabled("STRATA_POLY_DS41_PARTIAL_PREFAULT"))
        std::fprintf(stderr,"DS41_PARTIAL_PREFAULT mapped=0 reason=unsupported\n");
#endif
#ifdef MADV_POPULATE_READ
    // Optional on a dedicated Linux host. The 110 GB hashed Engram table
    // must stay sparse. Populate only mapped experts and the small draft.
    if (Dsv41Groups::enabled("STRATA_POLY_DS41_PREFAULT") && spark_.file) {
        const auto started = SparkClock::now();
        const auto views = gg_->views();
        const auto draft_views = spark_.file->views();
        size_t bytes = 0;
        std::atomic<size_t> ok{0};
        if (views.size()==7 && gg_->place(eg_table_).first==2 && draft_views.size()==1) {
            for (size_t i=3;i<7;++i) bytes += views[i].second;
#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__)
            // When both options are set, prefer a full warmup only if
            // it also fits the expert cap and the post-load RAM margin.
            const bool fits = !partial || (bytes<=cap && ds41_prefault_free()>=target+bytes+draft_views.front().second);
#else
            constexpr bool fits = true;
#endif
            bytes += draft_views.front().second;
            if (fits && host_ready(bytes)) {
                std::vector<std::jthread> pool;
                auto populate = [&](auto v) {
                    const size_t block = size_t(256)<<20;
                    for (size_t at=0;at<v.second;at+=block) {
                        if (strata::core::available_host_bytes().value_or(0) < target) break;
                        const size_t count = std::min<size_t>(block, v.second-at);
                        auto* base=reinterpret_cast<const uint8_t*>(v.first);
                        if (::madvise(const_cast<uint8_t*>(base+at), count, MADV_POPULATE_READ)) break;
                        ok.fetch_add(count,std::memory_order_relaxed);
                    }
                };
                for (size_t i=3;i<7;++i) pool.emplace_back(populate,views[i]);
                pool.emplace_back(populate,draft_views.front());
            }
        }
        std::fprintf(stderr,"DS41_PREFAULT planned=%zu mapped=%zu ms=%.2f\n",bytes,ok.load(),spark_elapsed(started));
#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__)
        if (partial && ok.load()) {
            partial = nullptr;
            std::fprintf(stderr,"DS41_PARTIAL_PREFAULT mapped=0 reason=full_started\n");
        }
#endif
    }
#endif
    static_cast<Ds41CudaExperts&>(*spark_.hybrid).seed(layers_, n_expert_, path, host_ready, workers_.get(), partial);
#if defined(STRATA_DS41_R2_CUDA) && defined(__linux__) && defined(MADV_POPULATE_READ)
    if (partial) {
        try { ds41_partial_prefault(*this,layers_,*partial,cap,target,workers_.get()); }
        catch (...) { std::fprintf(stderr,"DS41_PARTIAL_PREFAULT reason=interrupted\n"); }
    }
#endif
#ifdef STRATA_DS41_R2_CUDA
    static_cast<Ds41CudaExperts&>(*spark_.hybrid).bind_prompt(this);
#endif
    if (!host_ready(0)) throw std::runtime_error("DS41 preload RAM reserve");
}

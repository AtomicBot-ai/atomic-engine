// Optional seed for the elastic cache. The input is a read-only table
// of little-endian uint32 route counts, not a trace from the live prompt.
void Ds41CudaExperts::seed(const std::vector<Layer>& layers, int experts, const char* path,
                           const std::function<bool(size_t)>& host_ready) {
    const bool down_fill = Ds41Schedule::background() && ds41_sched.down_only &&
                           !ceiling_ && resident_.empty() && down_only_;
    if ((!ceiling_ && !down_fill) || running_ || clock_ || filling_ || completed_fill_ ||
        layers.size() < 40 || experts != 384)
        throw std::invalid_argument("DS41 preload requires an empty elastic 40x384 cache");
    const auto start = SparkClock::now();
    std::vector<uint32_t> freq(40 * experts);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(freq.data()), freq.size() * sizeof(uint32_t)) ||
        in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("DS41 preload expects a 40x384 uint32 expert profile");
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
    // Leave room for cold misses, late allocations and the next prompt.
    // Allocate complete sets only when both sides can grow. Unfilled
    // slots are ordinary cache capacity and can be reclaimed later.
    size_t avail = 0, total = 0;
    ck(cudaMemGetInfo(&avail, &total), "DS41 preload capacity");
    const size_t start_free = avail;
    const size_t margin = size_t(512) << 20;
    const size_t step = ds41_budget::block;
    const size_t min_free = floor_ + margin;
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
    for (size_t begin = 0; begin < picks.size();) {
        // Leave headroom for pages faulted in by a whole mapped block.
        if (!host_ready(Ds41Schedule::enabled() ? 3*step*stride_ + ds41_budget::GiB : 0)) break;
        const size_t il = picks[begin].id / experts;
        const auto& l = layers[il];
        if (!l.moe || l.mixed() || !l.exp_gate || !l.exp_up || !l.exp_down ||
            !supported(int(l.gu_type)) || !supported(int(l.d_type)) ||
            l.gu_bytes != l.u_bytes || l.gu_bytes > stride_ || l.d_bytes > stride_ ||
            !l.gu_bytes || !l.d_bytes)
            throw std::runtime_error("DS41 unsupported preload layout");
        size_t end = begin+1;
        while (end < picks.size() && picks[end].id / experts == il && end-begin < step) ++end;
        for (int matrix = 0; matrix < 3; ++matrix) {
            for (size_t i=begin; i<end; ++i) {
                const auto [id, slot] = picks[i];
                const size_t e = id % experts;
                const auto* src = matrix == 0 ? l.exp_gate + e*l.gu_stride :
                                  matrix == 1 ? l.exp_up + e*l.u_stride : l.exp_down + e*l.d_bytes;
                auto* dst = matrix == 2 ? down_ptr(slot) : pair_ptr(slot) + matrix*l.gu_bytes;
                const size_t size = matrix == 2 ? l.d_bytes : l.gu_bytes;
                ck(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice), "DS41 seed matrix");
                bytes += size;
            }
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
            ++loaded;
        }
        begin = end;
    }
    if (Ds41Schedule::enabled()) {
        ds41_sched.seeded = loaded>0;
        ds41_sched.direct = loaded>0;
        // File order can populate non-contiguous ranked slots on a partial seed.
        seed_count_ = loaded ? count : 0;
    }
    if (Ds41Schedule::adapt() && loaded) {
        adaptive_=std::make_unique<Adaptive>(freq);
        if (const char* path_net=std::getenv("STRATA_POLY_DS41_TURN_NET"))
            adaptive_->scores.load_net(path_net, Dsv41Groups::enabled("STRATA_POLY_DS41_TURN_AUTO"));
        adaptive_->ids.reserve(freq.size());
        for (size_t il=0;il<40;++il) {
            const auto& l=layers[il];
            if (!l.moe || l.mixed() || !l.exp_gate || !l.exp_up || !l.exp_down ||
                !l.gu_stride || !l.u_stride || !l.gu_bytes || !l.d_bytes || l.gu_bytes!=l.u_bytes ||
                l.gu_bytes>stride_ || l.d_bytes>stride_ || !supported(int(l.gu_type)) || !supported(int(l.d_type)))
                throw std::invalid_argument("DS41 adaptive profile needs mapped expert triples");
            for (size_t i=0;i<384;++i)
                if (!adaptive_->ids.emplace(l.exp_gate+i*l.gu_stride,il*384+i).second)
                    throw std::invalid_argument("DS41 adaptive profile needs distinct expert addresses");
        }
    }
    ck(cudaMemGetInfo(&avail, &total), "DS41 preload final");
    std::fprintf(stderr, "DS41_PRELOAD planned=%zu loaded=%zu bytes=%zu allocated=%zu before=%zu after=%zu "
                 "floor=%zu hits_prior=%llu total_prior=%llu ms=%.3f\n",
                 count,loaded,bytes,allocated()*stride_,start_free,avail,floor_,
                 (unsigned long long)covered,(unsigned long long)sum,spark_elapsed(start));
}

// Inference owns this queue. The command loop polls stdin between triples.
// Never resize VRAM here and never read a candidate known to be cold.
bool Ds41CudaExperts::adapt_idle(const std::vector<Layer>& layers,unsigned request,bool resume,uint64_t available) {
    if (!adaptive_ || !seed_count_ || !ds41_sched.direct || ds41_sched.down_only) return false;
    if (running_ || filling_) throw std::logic_error("DS41 adaptation overlaps compute or seed");
    auto& a=*adaptive_;
    if (a.request!=request) {
        a.request=request;
        a.done=false;
        a.start=SparkClock::now();
        a.cursor=a.copied=a.bytes=0;
        // A command already queued must not wait for either ranking.
        if (resume) {
            a.plan.clear();
            a.done=true;
            return false;
        }
        // A partial, file-ordered preload has holes. Rank occupied
        // triples only and map compact victim indices back to physical slots.
        std::vector<size_t> slots, physical;
        const size_t count = std::min({seed_count_, resident_.size(), slots_.size()});
        for (size_t i = 0; i < count; ++i) {
            const auto* gate = resident_[i].gate;
            if (!gate || gate != slots_[i].key) continue;
            const auto it = a.ids.find(gate);
            if (it == a.ids.end()) continue;
            slots.push_back(it->second);
            physical.push_back(i);
        }
        a.plan = a.scores.finish(request, slots, 128);
        for (auto& move : a.plan) move.slot = physical.at(move.slot);
    }
    if (a.done) return false;
    auto finish=[&](const char* reason) {
        a.done=true;
        std::fprintf(stderr,"DS41_ADAPT request=%u planned=%zu scanned=%zu copied=%zu bytes=%zu ms=%.3f reason=%s "
            "policy=%s compared=%d shadow_net=%lld shadow_frequency=%lld\n",
            request,a.plan.size(),a.cursor,a.copied,a.bytes,spark_elapsed(a.start),reason,
            a.scores.policy(),int(a.scores.compared()),static_cast<long long>(a.scores.network_gain()),
            static_cast<long long>(a.scores.frequency_gain()));
        return false;
    };
    if (resume) return finish("command");
    if (a.cursor==a.plan.size()) return finish("complete");
    if (available < ds41_budget::active.reserve + (64ull<<20)) return finish("ram");
    if (spark_elapsed(a.start)>250.) return finish("timeout");
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "DS41 idle VRAM");
    if (free < ds41_sched.reserve_bytes) return finish("vram");
    const auto [slot,id]=a.plan[a.cursor++];
    if (slot >= seed_count_ || slot >= resident_.size() || slot >= slots_.size() ||
        !resident_[slot].gate || resident_[slot].gate != slots_[slot].key)
        return finish("changed");
    const auto& l=layers[id/384];
    const auto i=id%384;
    const auto* gate=l.exp_gate+i*l.gu_stride;
    const auto* up=l.exp_up+i*l.u_stride;
    const auto* down=l.exp_down+i*l.d_bytes;
    if (find(gate)>=0 || !Dsv41Memory::in_working_set(gate,l.gu_bytes) ||
        !Dsv41Memory::in_working_set(up,l.gu_bytes) || !Dsv41Memory::in_working_set(down,l.d_bytes))
        return true;
    if (spark_elapsed(a.start)>250.) return finish("timeout");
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
    ++a.copied;
    a.bytes+=2*l.gu_bytes+l.d_bytes;
    return true;
}

bool DeepSeek4::service_idle_seed(bool resume) {
    auto* mem=Dsv41Memory::active;
    if (!spark_.hybrid || !mem || mem->owner!=this || mem->phase!=2 || !mem->request) return false;
    if (Ds41Schedule::adapt()) {
        auto& lane = static_cast<Ds41CudaExperts&>(*spark_.hybrid);
        return lane.adapt_idle(layers_, mem->request, resume, effective_host_avail_bytes().value_or(0));
    }
    return static_cast<Ds41CudaExperts&>(*spark_.hybrid).service_idle(mem->request,resume);
}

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
        if (!ds41_budget::can_seed(free, total, reserve, Ds41Schedule::full_min)) return;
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
        return free >= ds41_budget::active.reserve + headroom;
    };
    static_cast<Ds41CudaExperts&>(*spark_.hybrid).seed(layers_, n_expert_, path, host_ready);
    if (!host_ready(0)) throw std::runtime_error("DS41 preload RAM reserve");
}

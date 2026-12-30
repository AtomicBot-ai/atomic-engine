    // The engine owns the small base allocation, including scratch. New
    // chunks belong to this lane. Only resize between completed submissions.
    struct FreeChunk {
        void operator()(uint8_t* p) const noexcept { cudaFree(p); }
    };
    struct Chunk {
        std::unique_ptr<uint8_t, FreeChunk> ptr;
        size_t count;
        bool pair;
        size_t triple_bytes = 0; // nonzero owns both tables, retired as a unit
    };
    std::vector<Chunk> chunks_;
    std::vector<uint8_t*> extra_down_, extra_gu_;
    size_t base_down_ = 0, base_gu_ = 0, ceiling_ = 0, floor_ = 0;
    // The base and the dense prefix are immutable. Every slot from this
    // boundary onwards still fits the largest matrix in any layer.
    size_t compact_end_ = 0;
    uint64_t retry_at_ = 0;

    uint8_t* down_ptr(size_t i) const {
        return !ceiling_ || i < base_down_ ? d_ + i * stride_ : extra_down_[i - base_down_];
    }
    uint8_t* pair_ptr(size_t i) const {
        if (!ceiling_) return d_ + (slots_.size() + 2 * i) * stride_;
        return i < base_gu_ ? d_ + (base_down_ + 2 * i) * stride_ : extra_gu_[i - base_gu_];
    }
    size_t allocated() const { return slots_.size() + 2 * resident_.size(); }
    size_t allocated_bytes() const {
        if (!compact_end_) return allocated()*stride_;
        size_t bytes = physical_slots_*stride_;
        for (const auto& c : chunks_)
            bytes += c.triple_bytes ? c.triple_bytes : (c.pair ? 2 : 1)*c.count*stride_;
        return bytes;
    }
    void report_size(const char* event, size_t free) const {
        std::fprintf(stderr, "DS41_ELASTIC event=%s gu=%zu down=%zu bytes=%zu free=%zu floor=%zu limit=%zu\n",
                     event, resident_.size(), slots_.size(), allocated_bytes(), free, floor_, ceiling_);
    }
    // Synchronous preload only. Keep the fixed-stride base and scratch intact.
    // Each entry stores the capacity of one GU matrix and of its down matrix.
    using SeedSize = std::pair<size_t,size_t>;
    bool expand_seed(const std::vector<SeedSize>& packed, size_t& free, size_t min_free) {
        constexpr size_t n = ds41_budget::block;
        const size_t first = slots_.size();
        const bool dense = first < packed.size();
        if (first != resident_.size() || (dense && first+n > packed.size()) ||
            first+n > ds41_budget::max_entries || allocated()+3*n > ceiling_) return false;
        const auto capacity = [&](size_t i) { return dense ? packed[i] : SeedSize{stride_,stride_}; };
        size_t bytes = 0;
        for (size_t i=first; i<first+n; ++i) {
            const auto [g,d] = capacity(i);
            bytes += 2*g+d;
        }
        if (free < min_free || free-min_free < bytes) return false;
        extra_gu_.reserve(extra_gu_.size()+n);
        extra_down_.reserve(extra_down_.size()+n);
        resident_.reserve(first+n);
        slots_.reserve(first+n);
        void* p = nullptr;
        const auto rc = cudaMalloc(&p,bytes);
        if (rc == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            retry_at_ = clock_+40;
            return false;
        }
        ck(rc,"DS41 grow seed triples");
        auto* ptr = static_cast<uint8_t*>(p);
        Chunk c{std::unique_ptr<uint8_t, FreeChunk>(ptr),n,false,bytes};
        size_t total = 0;
        ck(cudaMemGetInfo(&free,&total),"DS41 after seed growth");
        if (free < min_free) { retry_at_ = clock_+40; return false; }
        chunks_.push_back(std::move(c));
        for (size_t i=first; i<first+n; ++i) {
            const auto [g,d] = capacity(i);
            extra_gu_.push_back(ptr);
            // The kernel expects up immediately after the actual gate.
            // Padding belongs after the pair, never between its matrices.
            extra_down_.push_back(ptr+2*g);
            ptr += 2*g+d;
        }
        resident_.resize(first+n);
        slots_.resize(first+n);
        if (dense) compact_end_ = first+n;
        report_size(dense ? "grow_compact" : "grow_tail",free);
        return true;
    }
    void trim_chunk() {
        auto& c = chunks_.back();
        if (c.pair || c.triple_bytes) {
            resident_.resize(resident_.size()-c.count);
            extra_gu_.resize(extra_gu_.size()-c.count);
        }
        if (!c.pair) {
            slots_.resize(slots_.size()-c.count);
            extra_down_.resize(extra_down_.size()-c.count);
        }
        const size_t paired = std::min(resident_.size(),slots_.size());
        seed_count_ = std::min(seed_count_,paired);
        compact_end_ = paired <= base_gu_ ? 0 : std::min(compact_end_,paired);
        ck(cudaFree(c.ptr.release()), "DS41 shrink expert cache");
        chunks_.pop_back();
    }
    void expand(bool pair, size_t& free) {
        auto& table = pair ? extra_gu_ : extra_down_;
        const size_t lanes = pair ? 2 : 1;
        const size_t count = pair ? resident_.size() : slots_.size();
        const size_t add = ds41_budget::grow(allocated(), ceiling_, free, floor_, stride_, lanes, count);
        if (!add) return;
        const size_t bytes = lanes * add * stride_;
        // Prepare the host tables before allocating. Never publish a slot
        // unless its entire matrix (both matrices for GU) fits.
        table.reserve(table.size() + add);
        if (pair) resident_.reserve(count + add);
        else slots_.reserve(count + add);
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes), "DS41 grow expert cache");
        Chunk c{std::unique_ptr<uint8_t, FreeChunk>(static_cast<uint8_t*>(p)), add, pair};
        size_t total = 0;
        ck(cudaMemGetInfo(&free, &total), "DS41 after cache growth");
        if (free < floor_) { retry_at_ = clock_ + 40; return; }
        chunks_.push_back(std::move(c));
        for (size_t j = 0; j < add; ++j)
            table.push_back(static_cast<uint8_t*>(p) + j * lanes * stride_);
        if (pair) resident_.resize(count + add);
        else slots_.resize(count + add);
        report_size(pair ? "grow_gu" : "grow_down", free);
    }
    void adjust_cache() {
        if (!ceiling_ || clock_ % 8) return;
        const bool can_grow = clock_ >= retry_at_ && allocated() < ceiling_;
        const bool down = can_grow && slots_.back().key;
        const bool gu = can_grow && !resident_.empty() && resident_.back().gate;
        if (!down && !gu && (chunks_.empty() || clock_ % 40)) return;
        size_t free = 0, total = 0;
        ck(cudaMemGetInfo(&free, &total), "DS41 cache pressure");
        if (free < floor_) {
            // The producer has raw addresses in the newest chunks.
            publish_seed(true);
            // Retire newest chunks first. Discard both the key and its
            // pointer. No live worker, stream or capture refers to them.
            while (!chunks_.empty() && free < floor_) {
                trim_chunk();
                ck(cudaMemGetInfo(&free, &total), "DS41 after cache shrink");
                report_size("shrink", free);
            }
            retry_at_ = clock_ + 40;
            return;
        }
        const auto before = allocated();
        if (gu) expand(true, free);
        if (down && clock_ >= retry_at_) expand(false, free);
        if (before == allocated()) retry_at_ = clock_ + 40;
    }

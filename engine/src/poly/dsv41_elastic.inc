    // The engine owns the small base allocation, including scratch. New
    // chunks belong to this lane. Only resize between completed submissions.
    struct FreeChunk {
        void operator()(uint8_t* p) const noexcept { cudaFree(p); }
    };
    struct Chunk {
        std::unique_ptr<uint8_t, FreeChunk> ptr;
        size_t count;
        bool pair;
    };
    std::vector<Chunk> chunks_;
    std::vector<uint8_t*> extra_down_, extra_gu_;
    size_t base_down_ = 0, base_gu_ = 0, ceiling_ = 0, floor_ = 0;
    uint64_t retry_at_ = 0;

    uint8_t* down_ptr(size_t i) const {
        return !ceiling_ || i < base_down_ ? d_ + i * stride_ : extra_down_[i - base_down_];
    }
    uint8_t* pair_ptr(size_t i) const {
        if (!ceiling_) return d_ + (slots_.size() + 2 * i) * stride_;
        return i < base_gu_ ? d_ + (base_down_ + 2 * i) * stride_ : extra_gu_[i - base_gu_];
    }
    size_t allocated() const { return slots_.size() + 2 * resident_.size(); }
    void report_size(const char* event, size_t free) const {
        std::fprintf(stderr, "DS41_ELASTIC event=%s gu=%zu down=%zu bytes=%zu free=%zu floor=%zu limit=%zu\n",
                     event, resident_.size(), slots_.size(), allocated()*stride_, free, floor_, ceiling_);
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
                auto& c = chunks_.back();
                auto& table = c.pair ? extra_gu_ : extra_down_;
                if (c.pair) resident_.resize(resident_.size() - c.count);
                else slots_.resize(slots_.size() - c.count);
                table.resize(table.size() - c.count);
                ck(cudaFree(c.ptr.release()), "DS41 shrink expert cache");
                chunks_.pop_back();
                seed_count_ = std::min(seed_count_, std::min(resident_.size(), slots_.size()));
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

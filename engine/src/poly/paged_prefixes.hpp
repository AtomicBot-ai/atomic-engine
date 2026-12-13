// Metal's paged BasinKV keeps compressed blocks in the live store. A prefix also
// needs the recurrent state (including Inkling's sliding windows) at the same token.
#pragma once

#include "basinkv.hpp"
#include "conversations.hpp"
#include "engine.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

namespace strata::poly {

class PagedPrefixes {
    struct Entry {
        std::weak_ptr<BasinKvBlockStore> store;
        uint64_t id = 0;
        std::vector<int32_t> ids;
        std::vector<uint8_t> state;
        std::shared_ptr<HostBudget> budget;
        size_t bytes = 0;
        ~Entry() {
            if (budget) budget->release(HostUse::conversations, bytes);
        }
    };
    std::vector<std::unique_ptr<Entry>> entries_;  // least recently used first

    // RESTORE may replace the whole store. Snapshot ids are local to a store.
    void prune(const std::shared_ptr<BasinKvBlockStore>& store) {
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const auto& entry) {
            return entry->store.lock() != store || !store->has_prefix(entry->id);
        }), entries_.end());
    }

    size_t bytes() const {
        size_t n = 0;
        for (const auto& entry : entries_) n += entry->bytes;
        return n;
    }

    void evict(Engine& e) {
        const auto& entry = entries_.front();
        if (auto store = entry->store.lock()) store->release_prefix(entry->id, e.st_);
        entries_.erase(entries_.begin());
    }

public:
    void clear(Engine& e) {
        while (!entries_.empty()) evict(e);
    }

    void mount(Engine& e, Conversations<Engine>& kept, const std::vector<int32_t>& ids) {
        if (entries_.empty()) return;
        auto& pool = *e.packed_session_pool();
        prune(pool.store());
        size_t best = entries_.size(), n = size_t(kept.max_reach(ids));
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& prefix = entries_[i]->ids;
            if (prefix.size() > n && prefix.size() < ids.size() &&
                std::equal(prefix.begin(), prefix.end(), ids.begin())) {
                best = i;
                n = prefix.size();
            }
        }
        if (best == entries_.size()) return;
        const auto& entry = entries_[best];
        auto seq = entry->ids;
        if (!pool.mount_prefix_cow(entry->id, int32_t(n), e.st_)) return;
        e.load_state(entry->state.data(), int64_t(n));
        kept.adopt(std::move(seq));
        std::rotate(entries_.begin() + best, entries_.begin() + best + 1, entries_.end());
        std::fprintf(stderr, "strata-poly: shared prefix cache: mounted %zu tokens (CoW)\n", n);
    }

    // Stop the read at exactly n. Cutting a later snapshot back to n would
    // temporarily duplicate the hot rows and would not rewind recurrent state.
    void capture(Engine& e, const CacheOptions& o, const std::vector<int32_t>& ids, size_t n) {
        auto& pool = *e.packed_session_pool();
        const auto& store = pool.store();
        prune(store);
        if (o.auto_prefix_slots < 1 || e.pos() != int64_t(n)) return;
        for (const auto& p : entries_)
            if (p->ids.size() == n && std::equal(p->ids.begin(), p->ids.end(), ids.begin())) return;

        // Bound capture_raw_cow's payload before it allocates. The two FP16
        // slabs and Quest extrema also cover Q8_0 and Sphere respectively.
        const auto& c = pool.config();
        const size_t h = c.n_head_kv, d = c.head_dim, w = c.resident_blocks(), m = c.max_blocks();
        const size_t blocks = (n + c.block_size - 1) / c.block_size;
        const size_t hot = std::min(w, blocks) * c.block_size * h * d * 4;
        const size_t index = blocks * h * (2 * d + 8);
        const size_t tables = blocks * 4 + h * (12 * w + 4 * m + 8 * d);
        const size_t need = e.state_bytes() + n * sizeof(int32_t) + c.n_layers * (hot + index + tables);
        const size_t limit = size_t(o.auto_prefix_mib) << 20;
        if (need > limit || (o.admit && !o.admit(need))) return;
        auto entry = std::make_unique<Entry>();
        entry->bytes = need;
        auto budget = e.host_budget();
        if (budget && !budget->acquire(HostUse::conversations, need)) return;
        entry->budget = budget;
        entry->store = store;
        entries_.reserve(entries_.size() + 1);
        entry->ids.assign(ids.begin(), ids.begin() + n);
        entry->state.resize(e.state_bytes());
        e.save_state(entry->state.data());
        try {
            entry->id = pool.capture_prefix_cow(int32_t(n), e.st_);
        } catch (const BasinKvPoolExhausted&) {
            return;
        }
        if (!entry->id) return;
        prune(store);
        while (entries_.size() >= size_t(o.auto_prefix_slots) || bytes() > limit - need) evict(e);
        entries_.push_back(std::move(entry));
        std::fprintf(stderr, "strata-poly: shared prefix cache: captured %zu tokens (CoW, %zu MiB); slots=%zu bytes=%zu MiB\n",
                     n, need >> 20, entries_.size(), bytes() >> 20);
    }
};

} // namespace strata::poly

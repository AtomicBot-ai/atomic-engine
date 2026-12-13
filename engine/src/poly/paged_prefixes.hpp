// Metal's paged BasinKV keeps compressed blocks in the live store. A prefix also
// needs the recurrent state (including Inkling's sliding windows) at the same token.
#pragma once

#include "basinkv.hpp"
#include "conversations.hpp"
#include "engine.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace strata::poly {

class PagedPrefixes {
    friend struct PagedPrefixDisk;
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

    void prune(Engine& e) { prune(e.packed_session_pool()->store()); }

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
    bool capture(Engine& e, const CacheOptions& o, const std::vector<int32_t>& ids, size_t n) {
        auto& pool = *e.packed_session_pool();
        const auto& store = pool.store();
        prune(store);
        if (o.auto_prefix_slots < 1 || e.pos() != int64_t(n)) return false;
        for (const auto& p : entries_)
            if (p->ids.size() == n && std::equal(p->ids.begin(), p->ids.end(), ids.begin())) return false;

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
        if (need > limit || (o.admit && !o.admit(need))) return false;
        auto entry = std::make_unique<Entry>();
        entry->bytes = need;
        auto budget = e.host_budget();
        if (budget && !budget->acquire(HostUse::conversations, need)) return false;
        entry->budget = budget;
        entry->store = store;
        entries_.reserve(entries_.size() + 1);
        entry->ids.assign(ids.begin(), ids.begin() + n);
        entry->state.resize(e.state_bytes());
        e.save_state(entry->state.data());
        try {
            entry->id = pool.capture_prefix_cow(int32_t(n), e.st_);
        } catch (const BasinKvPoolExhausted&) {
            return false;
        }
        if (!entry->id) return false;
        prune(store);
        while (entries_.size() >= size_t(o.auto_prefix_slots) || bytes() > limit - need) evict(e);
        entries_.push_back(std::move(entry));
        std::fprintf(stderr, "strata-poly: shared prefix cache: captured %zu tokens (CoW, %zu MiB); slots=%zu bytes=%zu MiB\n",
                     n, need >> 20, entries_.size(), bytes() >> 20);
        return true;
    }
};

// The file worker only sees immutable host buffers. Pool access, staging
// and publication stay on the serving thread, at an exact prompt boundary.
struct PagedPrefixDisk {
    using Restored = Conversations<Engine>::Restored;
    struct PrefixSnapshot {
        struct Header { uint64_t tokens, state, archive; } head{};
        std::vector<int32_t> tokens;
        Spill::ReadPin state, rows;
    };
    Engine& engine;
    Conversations<Engine>& kept;
    PagedPrefixes& prefixes;
    const CacheOptions& options;

    int64_t max_reach(const std::vector<int32_t>& ids) const { return kept.max_reach(ids); }

    bool fits(size_t tokens, size_t state, uint64_t archive, bool saving) const {
        const size_t limit = size_t(options.auto_prefix_mib) << 20;
        const size_t used = prefixes.bytes();
        if (used > limit || state > limit - used || tokens > (limit - used - state) / 4) return false;
        const size_t fixed = state + tokens * 4;
        return archive && archive <= limit - used - fixed &&
               (!options.admit || options.admit(fixed + (saving ? size_t(archive) : 0)));
    }

    bool capture_prefix_snapshot(int64_t at, PrefixSnapshot& snap) {
        if (prefixes.entries_.empty() || engine.pos() != at) return false;
        const auto& entry = *prefixes.entries_.back();
        if (int64_t(entry.ids.size()) != at) return false;
        const size_t bytes = engine.packed_session_bytes();
        if (!fits(entry.ids.size(), entry.state.size(), bytes, true)) return false;
        auto state = std::make_shared<Spill>(entry.state.size(), engine.host_budget());
        auto rows = std::make_shared<Spill>(bytes, engine.host_budget());
        if (!state->data() || !rows->data()) return false;
        std::memcpy(state->data(), entry.state.data(), entry.state.size());
        size_t offset = 0;
        auto* dst = rows->data();
        if (!engine.save_packed_session([&](const void* src, size_t n) {
                if (n > bytes - offset) return false;
                std::memcpy(dst + offset, src, n);
                offset += n;
                return true;
            }) || offset != bytes) return false;
        snap.head = {entry.ids.size(), entry.state.size(), bytes};
        snap.tokens = entry.ids;
        snap.state = Spill::ReadPin(state);
        snap.rows = Spill::ReadPin(rows);
        return snap.state && snap.rows;
    }

    template<class Get, class Finish>
    Restored load_auto_prefix(const std::vector<int32_t>& ids, int64_t at, uint64_t bytes, Get&& get, Finish&& finish) {
        PrefixSnapshot::Header head{};
        if (!get(&head, sizeof head) || head.tokens != uint64_t(at) || head.state != engine.state_bytes() ||
            at > engine.max_context() || !fits(size_t(at), engine.state_bytes(), head.archive, false) ||
            bytes != sizeof head + 4 * head.tokens + 8 + head.state + head.archive) return Restored::other;
        std::vector<int32_t> seq(head.tokens);
        int64_t pos = 0;
        if (!get(seq.data(), seq.size() * 4) || !std::equal(seq.begin(), seq.end(), ids.begin()) ||
            !get(&pos, sizeof pos) || pos != at) return Restored::other;
        Spill state(head.state, engine.host_budget());
        if (!state.data()) return Restored::memory;
        if (!get(state.data(), state.bytes())) return Restored::other;
        size_t left = head.archive;
        // The native reader swaps pools only after this callback accepts the
        // final archive word. Check the outer file checksum before that swap.
        auto checked = [&](void* dst, size_t n) {
            if (n > left || !get(dst, n)) return false;
            left -= n;
            return left || finish();
        };
        try {
            if (!engine.restore_packed_session(head.archive, int32_t(at), checked)) return Restored::other;
        } catch (const KvFull&) {
            return Restored::memory;
        }
        try {
            engine.load_state(state.data(), at);
            kept.adopt(std::move(seq));
            // Single-worker restores replace the store. A batch import
            // keeps neighbouring snapshots and their block references.
            prefixes.prune(engine);
        } catch (...) {
            // A post-swap error cannot be treated as an ordinary cache miss.
            throw std::runtime_error("cannot commit the restored BasinKV prefix");
        }
        return Restored::ok;
    }
};

} // namespace strata::poly

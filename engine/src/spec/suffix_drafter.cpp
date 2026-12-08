// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
template<class At>
uint64_t suffix_key(At at, size_t end, int length) {
    const uint64_t a = (uint32_t) at(end - 2), b = (uint32_t) at(end - 1), c = (uint32_t) at(end);
    uint64_t key = mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1));
    for (int j = 3; j < length; ++j) key = mix(key ^ uint32_t(at(end - j)));
    return key | 1ull;
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens, bool index_min_match, bool extensions)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)),
      key_length_(index_min_match ? min_match_ : 3) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    if (extensions && key_length_ > 4) short_.resize(std::min<size_t>(cap, 1u << 16));
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    std::fill(short_.begin(), short_.end(), Ends{});
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    return suffix_key([this](size_t i) { return hist_[i]; }, end, key_length_);
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (!short_.empty() && end >= 3) {
            const auto key = suffix_key([this](size_t j) { return hist_[j]; }, end, 4);
            auto& pos = short_[key & (short_.size() - 1)].pos;
            for (int w = WAYS - 1; w > 0; --w) pos[w] = pos[w - 1];
            pos[0] = (uint32_t) (end + 1);
        }
        if (hist_.size() < size_t(key_length_)) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n <= size_t(key_length_) || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::extend(const int32_t* prefix, int n, int limit, int32_t* out) const {
    if (n <= 0 || limit <= 0 || hist_.empty() || max_match_ < 4) return 0;
    const size_t base = hist_.size(), cur = base + size_t(n) - 1;
    if (cur < 4) return 0;
    const auto at = [&](size_t i) { return i < base ? hist_[i] : prefix[i - base]; };
    int best = 3, count = 0;
    const auto consider = [&](size_t end) {
        int len = 0;
        while (len < max_match_ && size_t(len) <= end && at(end - len) == at(cur - len)) ++len;
        if (len < 4 || len < best) return;
        const size_t period = cur - end;
        // Only cycle beyond the known text when the match proves a full period.
        const int available = period <= size_t(len) ? limit : int(std::min<size_t>(period, limit));
        if (len > best) {
            best = len;
            count = available;
            for (int j = 0; j < count; ++j) out[j] = at(end + 1 + j % period);
        } else {
            count = std::min(count, available);
            for (int j = 0; j < count; ++j)
                if (out[j] != at(end + 1 + j % period)) { count = j; break; }
        }
    };
    if (cur + 1 >= size_t(key_length_)) {
        const auto key = suffix_key(at, cur, key_length_);
        for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            const Slot& s = table_[i];
            if (!s.key) break;
            if (s.key != key) continue;
            for (int w = 0; w < s.n; ++w) consider(s.pos[w]);
            break;
        }
    }
    if (!short_.empty()) {
        const auto key = suffix_key(at, cur, 4);
        for (uint32_t pos : short_[key & (short_.size() - 1)].pos)
            if (pos) consider(pos - 1);
    }
    // Earlier occurrences ending inside the uncommitted prefix are absent
    // from both indexes. Check them directly for overlapping repetitions.
    for (size_t end = base; end < cur; ++end) consider(end);
    return count;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's suffixes only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly::nano_auto {

// A short lookahead at sentence boundaries for greedy, single-line
// continuations. Keep the lookahead private until we can rule out an echo.
// All positions refer to the current ids vector, which can reallocate.
struct ContinuationEcho {
    using IDs = std::vector<int32_t>;
    static constexpr int32_t inst = 3, end_inst = 4, close = 35;
    // Nano Tekken standalone sentence terminators and line breaks.
    static bool end(int32_t t) { return t == 1046 || t == 1033 || t == 1063 || t == 1362; }
    static bool line(int32_t t) { return t == 1010 || t == 1266; }
    static constexpr size_t lookahead = 16, history = 512;
    size_t answer = 0, instruction = 0, words = 0, pending = 0;
    bool matched = false;

    ContinuationEcho(const IDs& ids, bool enabled) {
        if (!enabled || ids.empty()) return;
        size_t i = ids.size();
        while (i && ids[i-1] != close) {
            if (ids[i-1] < 1000 || line(ids[i-1])) return;
            --i;
        }
        if (!i || i == ids.size()) return;
        answer = i;
        while (i && ids[i-1] != end_inst) {
            if (ids[i-1] == 2 || ids[i-1] == inst) return;
            --i;
        }
        if (i < 3 || !end(ids[i-2])) return;
        // Last instruction sentence, excluding the terminal punctuation.
        const size_t last = i-2;
        size_t start = last;
        while (start && last-start <= lookahead && ids[start-1] != inst &&
               !end(ids[start-1]) && !line(ids[start-1])) --start;
        if (last-start >= 7 && last-start <= lookahead) {
            instruction = start;
            words = last-start;
        }
    }

    // Called after appending a token. Return how many trailing tokens to
    // withhold. On a match, the caller finishes before the copied sentence.
    size_t observe(const IDs& ids) {
        if (!answer) return 0;
        const size_t n = ids.size();
        if (ids.back() < 1000 || line(ids.back())) {
            answer = 0;
            return pending = 0;
        }
        if (!pending && (n-answer <= 20 || !end(ids[n-2]))) return 0;
        ++pending;
        const size_t start = n - pending;
        // A rephrased or dropped initial verb can also change the case of
        // the next token. In the latter case require the same punctuation
        // too, keeping the minimum number of identical tokens unchanged.
        auto matches = [&](size_t offset) {
            return std::equal(ids.begin()+start+1, ids.end(), ids.begin()+instruction+offset);
        };
        const bool echo = words && pending <= words && (matches(1) || matches(2));
        if (echo && pending == words) matched = true;
        bool repeat = false;
        if (pending <= lookahead) {
            const size_t first = start > history ? std::max(answer, start-history) : answer;
            for (size_t j = first; j+pending <= start; ++j) {
                if (j != answer && !end(ids[j-1])) continue;
                if (!std::equal(ids.begin()+start, ids.end(), ids.begin()+j)) continue;
                repeat = true;
                if (pending >= 8 && end(ids.back())) matched = true;
                break;
            }
        }
        if (!matched && ((!echo && !repeat) || end(ids.back()) || pending >= lookahead)) pending = 0;
        return pending;
    }
};

} // namespace strata::poly::nano_auto

#ifdef NDEBUG
#undef NDEBUG
#endif
#include "nemochonk_auto.hpp"
#include "nemochonk_echo.hpp"
#include <cassert>

using strata::poly::nano_auto::AnswerBudget;

using strata::poly::nano_auto::ContinuationEcho;

static void check_echo() {
    using IDs = ContinuationEcho::IDs;
    IDs prompt{1,3,2000,1046,2001,2002,2003,2004,2005,2006,2007,1046,4,34,2140,35,3040};
    const IDs tail{4040,2002,2003,2004,2005,2006,2007};
    const IDs sentence{3000,3001,3002,3003,3004,3005,3006,1046};
    auto trial = [&](IDs ids, bool enabled, const IDs& suffix, bool expected) {
        ContinuationEcho guard(ids, enabled);
        size_t sent = ids.size();
        auto push = [&](int32_t id) {
            ids.push_back(id);
            auto until = ids.size() - guard.observe(ids);
            assert(until >= sent && ids.size()-until <= guard.lookahead);
            sent = until;
        };
        for (int i = 0; i < 24; ++i) push(5000+i);
        push(1046);
        for (auto id : sentence) push(id);
        const size_t boundary = ids.size();
        assert(!guard.matched && sent == boundary);
        for (auto id : suffix) push(id);
        assert(guard.matched == expected);
        if (expected) assert(sent == boundary);
        else assert(sent == ids.size());
    };
    trial(prompt, true, tail, true);
    trial(prompt, true, {4050,2003,2004,2005,2006,2007,1046}, true);
    trial(prompt, true, {4050,2003,2004,2005,2006,2007,2070}, false);
    trial(prompt, true, sentence, true);
    auto changed = tail;
    changed.back()++;
    trial(prompt, true, changed, false);
    changed = sentence;
    changed[5]++;
    trial(prompt, true, changed, false);
    trial(prompt, false, tail, false);
    auto multiline = prompt;
    multiline.push_back(1010);
    trial(multiline, true, tail, false);
    trial({1,3,2000,4,34,35}, true, sentence, false);
    trial({1,3,2000,4,34,35,3020,2,3,2001,4,34,2048}, true, sentence, false);
    trial({1,3,2000,4}, true, sentence, false);
}

int main() {
    check_echo();
    const int32_t prompt[] = {1, 3, 500, 4};
    auto reserve = [](int limit) { return AnswerBudget::reserve_for(limit, true, std::nullopt); };
    assert(reserve(512) == 127 && reserve(256) == 63 && reserve(1536) == 383);
    assert(reserve(1) == 0 && reserve(7) == 0 && reserve(8) == 1 && reserve(9) == 1);
    assert(AnswerBudget::reserve_for(512, false, std::nullopt) == 0);
    assert(AnswerBudget::reserve_for(512, true, 0) == 0);
    assert(AnswerBudget::reserve_for(512, false, 17) == 17);
    assert(AnswerBudget::reserve_for(512, true, 17) == 17);
    AnswerBudget off(512, 0, prompt, 4);
    off.observe(34);
    assert(!off.force_close(384) && off.proposals(383, 3) == 3);

    AnswerBudget answer(512, reserve(512), prompt, 4);
    assert(!answer.force_close(384));
    answer.observe(34);
    for (int count = 378; count < 384; ++count) {
        for (int depth = 1; depth <= 4; ++depth) {
            int n = answer.proposals(count, depth);
            assert(n >= 0 && n <= depth && count + n + 1 <= 384);
        }
    }
    assert(answer.force_close(384));
    answer.observe(35);
    assert(!answer.force_close(384) && answer.proposals(385, 4) == 4);

    const int32_t continued[] = {4, 34, 900, 35, 901, 2, 3, 902, 4, 34, 903};
    assert(AnswerBudget(10, 4, continued, 11).force_close(5));
    assert(!AnswerBudget(10, 4, continued, 9).force_close(5));
    assert(!AnswerBudget(10, 4, continued, 5).force_close(5));
    assert(AnswerBudget(3, 999, continued, 11).force_close(1));
    assert(!AnswerBudget(2, 999, continued, 11).force_close(1));
}

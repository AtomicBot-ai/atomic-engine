#ifdef NDEBUG
#undef NDEBUG
#endif
#include "nemochonk_auto.hpp"
#include <cassert>

using strata::poly::nano_auto::AnswerBudget;

int main() {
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

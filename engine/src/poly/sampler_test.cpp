// PolyStrata #436 sampler regression cases, independent of model files.
#include "sampler.hpp"
#include <cstdio>

int main() {
    using namespace strata::poly;
    int checks = 0, failed = 0;
    const auto expect = [&](bool ok, const char* message) {
        ++checks;
        if (!ok) {
            std::fprintf(stderr, "%s\n", message);
            ++failed;
        }
    };
    // #436: logit_bias parsing, Sampler::greedy() opt-out, hard exclusion (<= -100), soft bias, and penalty ordering.
    {
        std::vector<std::pair<int32_t, float>> lb;
        expect(parse_logit_bias("", lb) && lb.empty(), "#436: empty logit_bias parses cleanly");
        expect(parse_logit_bias("9419:-100,42:2.5,0:-3.25", lb) && lb.size() == 3 &&
                   lb[0].first == 9419 && lb[0].second == -100.f &&
                   lb[1].first == 42 && lb[1].second == 2.5f &&
                   lb[2].first == 0 && lb[2].second == -3.25f,
               "#436: valid logit_bias list parses exact (id, bias) pairs");
        expect(!parse_logit_bias("9419", lb) && !parse_logit_bias("-1:1.0", lb) &&
                   !parse_logit_bias("10:nan", lb) && !parse_logit_bias("10:1.0,", lb) &&
                   !parse_logit_bias("abc:1.0", lb),
               "#436: malformed logit_bias strings are rejected");

        Sampling s;
        expect(Sampler::greedy(s), "#436: Sampler::greedy() stays true when logit_bias is empty (zero overhead)");
        s.logit_bias = {{2, -100.f}};
        expect(!Sampler::greedy(s), "#436: Sampler::greedy() turns off card_picks when logit_bias is non-empty");

        Sampler sampler;
        std::mt19937_64 rng(7);
        const std::vector<float> logits = {1.0f, 3.0f, 5.0f, 2.0f};
        std::vector<float> orig = logits;
        const std::vector<int32_t> hist = {};

        // Unbiased greedy picks token 2 (logit 5.0)
        Sampling s0;
        expect(sampler.pick(logits.data(), 4, s0, hist, rng) == 2, "#436: unbiased greedy picks token 2");
        // Hard ban token 2 (-100 -> -INFINITY) picks token 1 (logit 3.0)
        expect(sampler.pick(logits.data(), 4, s, hist, rng) == 1, "#436: -100 hard exclusion bans token 2 -> picks 1");
        // Soft positive bias (+4.5 on token 0 -> 5.5 > 5.0) picks token 0, raw logits untouched
        Sampling s_pos;
        s_pos.logit_bias = {{0, 4.5f}};
        expect(sampler.pick(logits.data(), 4, s_pos, hist, rng) == 0 && logits == orig,
               "#436: positive bias boosts token 0 without mutating raw logits");
        // Temperature > 0 sampling respects -100 ban (never draws banned token across 64 draws)
        Sampling s_temp;
        s_temp.temperature = 1.0f;
        s_temp.top_k = 0;
        s_temp.logit_bias = {{2, -100.f}, {1, -100.f}};
        bool banned_drawn = false;
        for (int i = 0; i < 64; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_temp, hist, rng);
            if (tok == 1 || tok == 2) banned_drawn = true;
        }
        expect(!banned_drawn, "#436: temperature sampling never draws -100 excluded tokens");
        // Out-of-range token ID in logit_bias is safely ignored
        Sampling s_oob;
        s_oob.logit_bias = {{999999, -100.f}, {2, -3.5f}};
        expect(sampler.pick(logits.data(), 4, s_oob, hist, rng) == 1,
               "#436: out-of-range bias ID ignored and soft negative bias (-3.5) demotes token 2 below token 1");
        // All-banned top_k subset with temperature > 0 must fall back cleanly (no NaN/UB in softmax)
        Sampling s_all_ban;
        s_all_ban.temperature = 1.0f;
        s_all_ban.top_k = 2;
        s_all_ban.logit_bias = {{0, -100.f}, {1, -100.f}, {2, -100.f}, {3, -100.f}};
        bool valid_all_ban = true;
        for (int i = 0; i < 16; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_all_ban, hist, rng);
            if (tok < 0 || tok >= 4) valid_all_ban = false;
        }
        expect(valid_all_ban, "#436: all-banned softmax falls back cleanly without NaN/UB");
        expect(!valid_logit_bias(s_all_ban, 4) && !valid_logit_bias(s_oob, 4) && valid_logit_bias(s, 4),
               "wire requests reject all-banned and out-of-vocabulary IDs");
        expect(!parse_logit_bias("3:1,3:-1", lb) && lb.empty() && !parse_logit_bias("1:101", lb) &&
                   !parse_logit_bias("0:1,3:-101", lb) && lb.empty(), "duplicate and invalid biases clear partial state");
        Sampling repeated;
        repeated.logit_bias = {{1, 6.f}};
        repeated.penalty_last_n = -1;
        repeated.penalty_repeat = 2.f;
        expect(sampler.pick(logits.data(), 4, repeated, {1}, rng) == 2, "repeat penalty follows the bias");
        expect(sampler.pick(logits.data(), 4, s0, hist, rng) == 2 && orig == logits,
               "next request sees the original logits");
    }
    std::printf("%d sampler checks, %d failed\n", checks, failed);
    return failed != 0;
}

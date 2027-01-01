// Standalone host test. Supply the original calibrated MICRO file as argv[1].
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "dsv41_auto.hpp"
#include "dsv41_micro_predictor.hpp"
#include <cassert>
#include <memory>
#include <random>

using Head = strata::poly::Ds41MicroPredictor;
using Auto = strata::poly::Ds41Auto;

static void check_cli(const char* file, const std::string& mode) {
    std::vector<std::string> args{"worker", "--serve", "--auto", "--model", "first.gguf", "--ds41-draft", file};
    if (mode != "missing") args.insert(args.end(), {"--ds41-micro", file});
    if (mode != "auto" && mode != "missing") args.insert(args.end(), {"--ds41-mode", mode});
    std::vector<char*> raw;
    for (auto& a : args) raw.push_back(a.data());
    int argc = int(raw.size());
    auto argv = raw.data();
    Auto config;
    config.configure(argc, argv);
    assert(Auto::rl40_candidate == (mode == "auto"));
    if (mode == "missing" || mode == "full") {
        assert(std::getenv("STRATA_POLY_DS41_FULL_SIX"));
    } else {
        assert(std::string(std::getenv("STRATA_POLY_DS41_MICRO_CAP")) == (mode == "b35" ? "35" : "40"));
    }
}

static void check_history(Head& head) {
    struct Row {
        int ids[6];
        float weights[6], sketch[256];
        Head::Candidates choices;
    };
    Row rows[64]{};
    auto history = std::make_unique<Head::History>();
    std::mt19937 rng(121401);
    for (int i = 63; i >= 0; --i) {
        auto& r = rows[i];
        float sum = 0;
        for (int j = 0; j < 6; ++j) {
            r.ids[j] = i + j;
            sum += r.weights[j] = float(1 + rng() % 30);
        }
        for (float& w : r.weights) w /= sum;
        for (float& v : r.sketch) v = float(int(rng() % 2000) - 1000) / 1000;
        const auto baseline = head.omit(r.sketch, 0, r.ids, r.weights);
        assert(head.omit(r.sketch, 0, r.ids, r.weights, nullptr, &r.choices) == baseline);
    }
    auto tile = [&](int pos, int n, unsigned* masks, int accepted = 64, int req = 1) {
        Head::Record prev{};
        auto* records = history->begin(&head, req, 0, pos, n, prev);
        for (int i = 0; i < n; ++i) {
            // The rejected suffix must have no effect on the next accepted row.
            const auto& r = rows[i < accepted ? pos + i : 63 - i];
            masks[pos + i] = head.adjust(r.choices, 0, r.ids, r.weights,
                                         i ? records[i-1] : prev, records[i], *history);
        }
        return prev.k;
    };
    unsigned reference[64], actual[64];
    assert(tile(0, 64, reference) == -1);
    assert(history->reads == 63 && history->changed > 0);
    for (int keep = 1; keep <= 6; ++keep) {
        tile(0, 8, actual);
        tile(8, 6, actual, keep);
        tile(8 + keep, 56 - keep, actual);
        assert(std::equal(reference, reference + 64, actual));
        assert(history->rewinds == unsigned(keep < 6));
    }
    Head::Record prev{};
    history->begin(&head, 1, 1, 64, 1, prev);
    assert(prev.k == -1);
    history->begin(&head, 2, 0, 64, 1, prev);
    assert(prev.k == -1 && history->reads == 0);
}

int main(int argc, char** argv) {
    assert(argc == 3);
    check_cli(argv[1], argv[2]);
    if (std::string(argv[2]) != "auto") return 0;
    struct Layer { int gu_type, u_type, d_type; };
    Layer layers[40];
    for (int i = 0; i < 40; ++i) layers[i] = {29, i < 20 ? 29 : 16, i < 18 ? 17 : 16};
    assert(Head::rl40_layout(layers));
    layers[39].d_type = 10;
    assert(!Head::rl40_layout(layers));
    auto h = std::make_unique<Head>(argv[1], "35");
    assert(!h->select_builtin_rl40());
    h = std::make_unique<Head>(argv[1], "40");
    assert(!h->rl40() && h->select_builtin_rl40() && h->rl40());
    check_history(*h);
}

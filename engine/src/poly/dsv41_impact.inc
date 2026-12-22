// stdin protocol for a local, diagnostic-only build. Each evaluation starts
// at position zero and consumes fixed tokens. Never feed an ablated pick back.
#include "dsv41_impact.hpp"

namespace {
using Impact = strata::poly::Dsv41Impact;

double impact_lse(const float* x, int vocab, int& best) {
    best = 0;
    for (int j = 0; j < vocab; ++j) {
        if (!std::isfinite(x[j])) throw std::runtime_error("nonfinite DS41 logits");
        if (x[j] > x[best]) best = j;
    }
    const double m = x[best];
    double s = 0.;
    for (int j = 0; j < vocab; ++j) s += std::exp(x[j] - m);
    return m + std::log(s);
}

// KL(P_full || P_probe) in nats, total variation and reference-token NLL.
void impact_score(int at, int token, const float* p, const float* q, int vocab) {
    int a, b;
    const double u = impact_lse(p, vocab, a), v = impact_lse(q, vocab, b);
    double kl = 0., tv = 0., peak = 0.;
    for (int k = 0; k < vocab; ++k) {
        const double lp = p[k] - u, lq = q[k] - v, prob = std::exp(lp);
        kl += prob * (lp - lq);
        tv += std::abs(prob - std::exp(lq));
        peak = std::max(peak, std::abs(double(p[k]) - q[k]));
    }
    if (!std::isfinite(kl) || !std::isfinite(tv) || kl < -1e-8)
        throw std::runtime_error("invalid DS41 distribution");
    std::printf("ROW %d %d %d %d %.11g %.11g %.11g %.11g %.11g %.11g %.11g\n", at, token,
                a, b, std::max(0., kl), .5 * tv, u - p[token], v - q[token],
                std::exp(p[a] - u), std::exp(q[a] - v), peak);
}

int impact_serve(strata::poly::Engine& e) {
    if (e.meta_u("deepseek41.block_count", 0) != 40 || e.n_vocab() != 129280 ||
        e.n_embd() != Impact::width || e.stage_count() != 1 || e.sequences() != 1 ||
        e.has_own_blocks() || e.drafts() || e.max_rows() < Impact::chunk || e.cached_experts())
        throw std::runtime_error("DS41 diagnostic needs an unmixed 1214 CUDA target with mapped experts");
    Impact t;
    std::vector<std::int32_t> ids;
    std::vector<float> control;
    int first = -1;
    const int vocab = e.n_vocab();
    bool sealed = false;
    std::printf("IMPACT_READY %d %d\n", e.max_context(), vocab);
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string op, extra;
        input >> op;
        if (op == "QUIT" && !(input >> extra)) return 0;
        if (op == "SEAL" && !sealed && !(input >> extra)) {
            t.seal();
            sealed = true;
            for (int l = 0; l < Impact::layers; ++l) {
                double d2 = 0.;
                int clipped = 0;
                for (int j = 0; j < Impact::width; ++j) {
                    const double g = t.gain[l * Impact::width + j];
                    d2 += (g - 1.) * (g - 1.);
                    clipped += g == 0. || g == 2.;
                }
                std::printf("GAIN %d %d %.9g %d\n", l, t.trained[l], std::sqrt(d2 / Impact::width), clipped);
            }
            std::printf("END SEAL 0 0 0\n");
            std::fflush(stdout);
            continue;
        }
        t.mask = 0;
        t.fitting = op == "CAL";
        t.scaled = op == "SCALE";
        if (t.fitting || op == "BASE") {
            int length, score;
            if (t.fitting == sealed || !(input >> length >> score) || length < 2 ||
                length > e.max_context() || (t.fitting ? score != 0 : (score <= 0 || score >= length)))
                throw std::runtime_error("invalid DS41 diagnostic sequence");
            ids.resize(length);
            for (auto& id : ids) {
                if (!(input >> id) || id < 0 || id >= vocab) throw std::runtime_error("invalid DS41 token");
            }
            first = length - score;
            control.assign(size_t(score) * vocab, 0.f);
        } else if (t.scaled || op == "SHARED") {
            if (!(input >> t.mask) || !t.mask || t.mask >= (std::uint64_t(1) << Impact::layers))
                throw std::runtime_error("invalid DS41 layer mask");
        } else if (op != "CHECK") {
            throw std::runtime_error("unknown DS41 diagnostic operation");
        }
        if ((input >> extra) || (!t.fitting && control.empty()))
            throw std::runtime_error("missing control or trailing input");
        t.visited.fill(0);
        t.omitted.fill(0);
        e.reset();
        const int rows = int(ids.size()) - (t.fitting ? 0 : 1);
        int next = 0, scored = 0;
        for (int offset = 0; offset < rows; offset += Impact::chunk) {
            const int count = std::min(Impact::chunk, rows - offset);
            strata::poly::Dsv41Groups group;
            e.eval_all_logits(ids.data() + offset, count, [&](int start, int n, const float* x) {
                if (offset + start != next || n <= 0 || start + n > count)
                    throw std::logic_error("noncontiguous DS41 scores");
                next += n;
                for (int r = 0; r < n; ++r) {
                    const int target = offset + start + r + 1;
                    if (t.fitting || target < first) continue;
                    const float* q = x + size_t(r) * vocab;
                    float* p = control.data() + size_t(target - first) * vocab;
                    if (op == "BASE") std::copy_n(q, vocab, p);
                    impact_score(target, ids[target], p, q, vocab);
                    ++scored;
                }
            });
            std::printf("PROGRESS %d %d\n", next, rows);
            std::fflush(stdout);
            e.trim();
        }
        t.check(rows);
        if (next != rows || scored != int(ids.size()) - first || e.pos() != rows)
            throw std::logic_error("wrong DS41 sequence coverage");
        std::printf("END %s %llu %d %d\n", op.c_str(), (unsigned long long)t.mask, rows, scored);
        std::fflush(stdout);
    }
    throw std::runtime_error("premature EOF in DS41 diagnostic");
}
}  // namespace

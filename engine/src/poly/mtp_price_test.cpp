// Standalone host test. Link with src/spec/draft_policy.cpp.
#include "guesses.hpp"
#include <cstdio>

int main() {
    using strata::poly::Guesses;
    using Price = Guesses::MtpPrice;
    if (Guesses::mtp_price(nullptr, false) != Price::Default ||
        Guesses::mtp_price("0", true) != Price::Default ||
        Guesses::mtp_price("", true) != Price::Default ||
        Guesses::mtp_price("10", true) != Price::Default) return 1;
    if (Guesses::mtp_price("auto", false) != Price::Measured ||
        Guesses::mtp_price(nullptr, true) != Price::Measured ||
        Guesses::mtp_price("1", true) != Price::Fixed) return 2;

    strata::spec::DraftPolicy policy(4);
    Guesses g;
    // The usual price rejects a 59% acceptance bin at an 80% increment.
    g.begin(false, policy);
    g.end(1, 1, 10., false);
    g.begin(false, policy);
    g.end(2, 1, 18., false);
    strata::spec::DraftPolicy reply(policy.max_t());
    reply.set_fixed_costs(nullptr, 0);
    if (!g.begin(true, reply) || !g.mtp_takes(0, .85, 0.)) return 3;
    g.end(2, 2, 1., false);
    // The next ordinary round still sees the original observations.
    if (policy.fixed() || !g.begin(true, policy) || g.mtp_takes(0, .85, 0.)) return 4;
    g.begin(true, reply);
    if (g.mtp_takes(0, .01, 0.)) return 5; // low confidence still vetoes
    policy.set_fixed_costs(nullptr, 0);
    if (!g.begin(true, policy) || !g.mtp_takes(0, .85, 0.)) return 6;
    strata::spec::DraftPolicy local(4);
    local.set_measured_prices();
    if (local.cost_ms(1) != local.cost_ms(3)) return 7;
    local.observe(false, 1, 0, 0, 10.);
    local.observe(false, 3, 0, 0, 16.);
    if (local.cost_ms(2) != 13. || local.cost_ms(4) != 16.) return 8;
    // A single slow observation or graph recording cannot stop a width.
    Guesses live;
    auto sample = [&](int t, double ms, bool graph = false) {
        live.begin(false, local, false, true);
        live.end(t, 1, ms, graph);
    };
    auto accepts = [&]() {
        live.begin(true, local, false, true);
        return live.mtp_takes(0, .85, 0.);
    };
    sample(1, 10.);
    sample(2, 18.);
    sample(1, 10.);
    sample(2, 30., true);
    if (live.gate.seen[0] != 2 || live.gate.seen[1] != 0) return 13;
    if (!accepts()) return 9;
    sample(2, 18.);
    if (accepts()) return 10;
    for (int i = 0; i <= Guesses::kFresh; ++i) sample(1, 10.);
    if (!accepts()) return 11;
    sample(2, 11.);
    sample(2, 11.);
    if (!accepts()) return 12;
    std::puts("MTP manual and measured costs OK");
}

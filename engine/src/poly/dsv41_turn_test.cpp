#include "dsv41_adapt.hpp"
#include "dsv41_turn_options.hpp"

#include <cassert>
#include <initializer_list>

using namespace strata::poly;

static Ds41TurnOptions opts(std::initializer_list<const char*> args) {
    return Ds41TurnOptions::parse(static_cast<int>(args.size()), args.begin());
}

static void rejected(std::initializer_list<const char*> args) {
    try { (void)opts(args); }
    catch (const std::invalid_argument&) { return; }
    assert(false);
}

int main(int argc, char** argv) {
    assert(argc == 3);
    const auto normal = opts({});
    assert(normal.automatic() && normal.last_checkpoint() && !normal.profile);
    assert(opts({"freq"}).automatic());
    assert(normal.workers(32, 16, 32) == 15);
    assert(normal.workers(10, 5, 16) == 4);
    assert(normal.workers(2, 1, 2) == 1);
    assert(normal.workers(24, 24, 24) == 20);
    assert(normal.workers(0, 0, 8) == 8);
    const auto baseline = opts({"freq", "--baseline"});
    assert(!baseline.automatic() && !baseline.last_checkpoint());
    assert(baseline.workers(32, 16, 32) == 20);
    rejected({"--baseline","--turn-net","net"});
    rejected({"freq","--baseline","--turn-profile"});
    rejected({"--baseline","--snapshot-last"});
    const auto by_core = opts({"--physical-workers"});
    assert(!by_core.automatic() && by_core.workers(24, 24, 24) == 23);
    assert(by_core.workers(32, 16, 32) == 15);
    assert(by_core.workers(8, 8, 4) == 4);
    assert(opts({"--snapshot-last"}).snapshot);
    assert(opts({"freq", "--turn-profile"}).adapt);
    const auto learned = opts({"freq", "--snapshot-last", "--turn-net", "net"});
    assert(learned.snapshot && learned.adapt && learned.profile && learned.net);
    rejected({"--turn-profile"});
    rejected({"freq","--turn-net"});
    rejected({"freq","--turn-net","--snapshot-last"});
    rejected({"freq","--turn-profile","--turn-net","net"});
    rejected({"--snapshot-last","--snapshot-last"});

    std::vector<uint32_t> seed(40 * 384);
    Ds41TurnProfile scores(seed);
    scores.observe(1, 23);
    scores.observe(1, 23);
    scores.observe(2, 4);  // Request one was cancelled.
    assert(scores.finish(2, {0, 1}, 128).empty());
    for (int i = 0; i < 4; ++i) scores.observe(3, 5);
    scores.observe(3, 8);
    scores.observe(3, 8);
    auto plan = scores.finish(3, {0, 1}, 1);
    assert(plan.size() == 1 && plan[0].id == 5 && plan[0].slot == 0);
    assert(scores.finish(3, {0, 1}, 1).empty());

    std::ifstream in(argv[1], std::ios::binary);
    assert(in.read(reinterpret_cast<char*>(seed.data()), seed.size() * sizeof(uint32_t)));
    Ds41TurnProfile net(seed);
    bool invalid = false;
    try { net.load_net(argv[1]); }
    catch (const std::runtime_error&) { invalid = true; }
    assert(invalid);
    net.load_net(argv[2]);
    for (unsigned w = 0; w < 32; ++w) {
        for (size_t layer = 0; layer < 40; ++layer) {
            net.observe(1, layer * 384 + 2, 6, true);
            net.observe(1, layer * 384 + 3, 5);
        }
    }
    const auto moves = net.finish(1, {0, 1, 4, 5, 6}, 4);
    assert(!moves.empty() && moves.size() <= 4);
    for (const auto& m : moves)
        assert(m.slot < 5 && (m.id % 384 == 2 || m.id % 384 == 3));

    // Replay the same turn through Auto and the two independent rankers.
    Ds41TurnProfile automatic(seed), frequency(seed);
    automatic.load_net(argv[2], true);
    for (unsigned w = 0; w < 32; ++w) {
        for (size_t layer = 0; layer < 40; ++layer) {
            for (auto* ranker : {&automatic, &frequency}) {
                ranker->observe(1, layer * 384 + 2, 6, true);
                ranker->observe(1, layer * 384 + 3, 5);
            }
        }
    }
    const std::vector<size_t> slots{0, 1, 4, 5, 6};
    const auto first = automatic.finish(1, slots, 4);
    const auto control = frequency.finish(1, slots, 4);
    assert(!automatic.using_net() && !automatic.compared() && first.size() == control.size());
    for (size_t i = 0; i < first.size(); ++i)
        assert(first[i].id == control[i].id && first[i].slot == control[i].slot);
    auto unique = std::find_if(moves.begin(), moves.end(), [&](const auto& m) {
        return std::none_of(control.begin(), control.end(), [&](const auto& f) {return f.id == m.id;});
    });
    assert(unique != moves.end());
    automatic.observe(2, unique->id);
    automatic.finish(2, slots, 4);
    assert(automatic.compared() && automatic.using_net());
    assert(automatic.network_gain() == 1 && automatic.frequency_gain() == 0);
    automatic.observe(3, 1000);
    automatic.finish(3, slots, 4);
    assert(automatic.compared() && !automatic.using_net());
    automatic.observe(4, unique->id);  // Cancelled request.
    automatic.observe(5, unique->id);
    automatic.finish(5, slots, 4);
    assert(!automatic.compared() && !automatic.using_net());
}

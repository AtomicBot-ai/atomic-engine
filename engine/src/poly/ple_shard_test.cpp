// Dedicated Windows PLE shards can relinquish their view without changing cache identities.
#include "runtime.hpp"

#include <filesystem>
#include <fstream>

namespace {
constexpr auto ple = "per_layer_token_embd.weight";

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Minimal GGUF v3 with F32[8] tensors and distinct bytes at each end of the file.
struct Fixture {
    std::string path;
    Fixture(const char* label, std::initializer_list<std::string> names) {
        path = "ple-shard-" + std::to_string(GetCurrentProcessId()) + "-" + label + ".gguf";
        std::ofstream out(path, std::ios::binary);
        auto put = [&](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        put(uint32_t{0x46554747});
        put(uint32_t{3});
        put(uint64_t(names.size()));
        put(uint64_t{0});
        uint64_t offset = 0;
        for (const auto& name : names) {
            put(uint64_t(name.size()));
            out.write(name.data(), name.size());
            put(uint32_t{1});
            put(uint64_t{8});
            put(uint32_t{0});
            put(offset);
            offset += 32;
        }
        out.seekp(3 * 1024 * 1024 - 1);
        out.put('Z');
        check(out.good(), "write fixture");
    }
    ~Fixture() { std::remove(path.c_str()); }
};
}  // namespace

int main() {
    using strata::poly::Shards;
    Fixture first("first", {"token_embd.weight"}), only("only", {ple});
    Fixture mixed("mixed", {ple, "output.weight"}), other("other", {"output.weight"});
    Shards gg(first.path, {only.path});
    const auto* tensor = gg.find(ple);
    check(tensor && gg.place(gg.data(*tensor)).first == 1, "find the PLE shard");
    const auto views = gg.views();
    const auto [base, size] = views.at(1);
    const size_t edge = 1u << 20;
    std::vector<uint8_t> head(base, base + edge), tail(base + size - edge, base + size);
    check(gg.release_ple_mapping(1), "release PLE-only view");
    check(!gg.release_ple_mapping(1), "do not close twice");
    check(gg.views()[0] == views[0] && !gg.views()[1].first && !gg.views()[1].second, "preserve shard indices");
    const auto saved = gg.edges().at(1);
    check(saved.size == size && saved.edge == edge && !std::memcmp(head.data(), saved.head, edge) &&
          !std::memcmp(tail.data(), saved.tail, edge), "keep the session and conversation fingerprint");
    check(gg.find(ple) == tensor && gg.payload(*tensor) == 32, "keep parsed metadata");
    bool refused = false;
    try { (void) gg.data(*tensor); } catch (const std::logic_error&) { refused = true; }
    check(refused, "guard released data");
    check(std::filesystem::remove(only.path), "release the Windows file handle");
    for (const auto& path : {mixed.path, other.path}) {
        Shards keep(first.path, {path});
        check(!keep.release_ple_mapping(1) && keep.data(*keep.find("output.weight")), "retain unrelated tensors");
    }
    Fixture primary("primary", {ple});
    Shards keep(primary.path);
    check(!keep.release_ple_mapping(0) && keep.data(*keep.find(ple)), "retain the primary shard");
    std::puts("poly_ple_shard_test passed");
}

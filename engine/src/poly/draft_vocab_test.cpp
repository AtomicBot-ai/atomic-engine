// Host-only subset of the PolyStrata Qwen4 draft vocabulary checks.
// Pass terminal/data/draft_vocab.bin as the first argument.
#include "draft_vocab.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

static void draft_options() {
    const auto check = [](const char* path, bool cli, int prefix, const char* env_file, const char* flag,
                          bool screen, const char* expected_file, bool expected_q4) {
        std::string file = path;
        bool q4 = cli;
        try {
            strata::poly::resolve_draft_head(file, q4, prefix, env_file, flag, screen);
        } catch (const std::invalid_argument&) {
            if (!expected_file) return;
            throw;
        }
        if (!expected_file || file != expected_file || q4 != expected_q4)
            throw std::runtime_error("incorrect Qwen4 draft option resolution");
    };
    check("", false, -1, nullptr, nullptr, false, "", false);
    check("", false, -1, "env", "1", false, "env", true);
    check("cli", true, -1, "env", "0", false, "cli", true);
    check("", false, 16, "", "", true, "", false);
    check("", false, 0, "env", nullptr, false, nullptr, false);
    check("cli", false, 16, nullptr, nullptr, false, nullptr, false);
    check("", false, -1, "env", nullptr, true, nullptr, false);
    check("", false, -1, nullptr, "1", true, nullptr, false);
    check("", true, -1, nullptr, "01", false, nullptr, false);
    check("", false, -1, nullptr, "yes", false, nullptr, false);
}

static void dflash_prefix_options() {
    using strata::poly::dflash_vocab_prefix;
    if (dflash_vocab_prefix(-1, true, "", nullptr) != -1 ||
        dflash_vocab_prefix(-1, true, "file", "") != -1 ||
        dflash_vocab_prefix(16, false, "", "128") != 16 ||
        dflash_vocab_prefix(16, true, "", "32769") != 32769 ||
        dflash_vocab_prefix(-1, true, "", "16") != 16 ||
        dflash_vocab_prefix(16, true, "", "0") != 0 ||
        dflash_vocab_prefix(-1, true, "", "248320") != 0 ||
        dflash_vocab_prefix(128, true, "", "300000") != 0)
        throw std::runtime_error("DFlash2 prefix precedence");
    const auto reject = [](bool native, const char* file, const char* env) {
        try {
            dflash_vocab_prefix(-1, native, file, env);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("ambiguous or invalid DFlash2 prefix accepted");
    };
    reject(false, "file", "128");
    reject(true, "file", "0");
    for (const char* value : {"-1", "15", "16x", "abc", "4294967296"}) reject(true, "", value);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--df-prefix") {
        dflash_prefix_options();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--options") {
        draft_options();
        return 0;
    }
    if (argc != 2) throw std::invalid_argument("expected the packaged draft vocabulary path");
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("qwen4-vocab-" + std::to_string(id));
    if (!fs::create_directory(dir)) throw std::runtime_error("cannot create temporary directory");
    const auto file = dir / "ids.bin";
    struct Cleanup {
        fs::path file;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(file, ec);
            fs::remove(file.parent_path(), ec);
        }
    } cleanup{file};
    std::vector<int32_t> ids;
    std::string error;
    auto reject = [&](const char* reason) {
        ids.assign(1, 0);
        if (strata::poly::load_draft_vocab_file(file.string(), 512, ids, error) ||
            !ids.empty() || error.find(reason) == std::string::npos)
            throw std::runtime_error(std::string("expected ") + reason + ", got " + error);
    };
    auto write = [&](std::initializer_list<uint32_t> rows, bool trailing = false) {
        std::ofstream out(file, std::ios::binary);
        for (auto v : rows)
            for (int shift = 0; shift < 32; shift += 8) out.put(char((v >> shift) & 255));
        if (trailing) out.put(0);
        out.close();
        if (!out) throw std::runtime_error("cannot write vocabulary fixture");
    };
    reject("cannot open");
    write({});
    reject("empty");
    write({5}, true);
    reject("multiple of 4");
    write({0, 0xffffffffu});
    reject("out-of-range token id -1");
    write({0, 5, 512});
    reject("out-of-range token id 512");
    write({0, 5, 411, 5});
    reject("duplicate token id 5");
    write({411, 0, 5});
    if (!strata::poly::load_draft_vocab_file(file.string(), 512, ids, error) ||
        ids != std::vector<int32_t>{411, 0, 5})
        throw std::runtime_error("proposal row order changed");
    if (!strata::poly::load_draft_vocab_file(argv[1], 248320, ids, error))
        throw std::runtime_error(error);
    if (ids.size() != 106299 || std::find(ids.begin(), ids.end(), 248044) == ids.end())
        throw std::runtime_error("incomplete packaged draft vocabulary");
}

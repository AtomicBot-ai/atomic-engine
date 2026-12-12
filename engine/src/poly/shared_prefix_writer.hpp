// Adapted from PolyStrata #655. A request looks up only its exact system/tool
// boundary. The worker holds immutable Spill pins, never the engine or cache.
#pragma once

#include "conversations.hpp"
#include "strata/core/conversation_file.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::poly {

template<class E>
class SharedPrefixStore {
    using Cache = Conversations<E>;
    using Snapshot = typename Cache::PrefixSnapshot;
    using Path = std::filesystem::path;
    // One complete block per file. Keep this format separate from SAVE and
    // named pins, which may have a different piece size and more checkpoints.
    static constexpr char magic[8] = {'A','T','O','M','S','P','0','1'};
    static constexpr size_t frame = sizeof magic + 2 * sizeof(uint64_t);
    Path dir_;
    uint64_t binds_, floor_;
    int slots_;
    std::future<void> pending_;

    Path path(const std::vector<int32_t>& ids, int64_t at) const {
        strata::core::SessionHasher h(0x5052454649583031ull);
        h.update(&binds_, sizeof binds_);
        h.update(&at, sizeof at);
        h.update(ids.data(), (size_t) at * sizeof(int32_t));
        char name[32];
        std::snprintf(name, sizeof name, "prefix-%016llx.bin", (unsigned long long) h.digest());
        return dir_ / name;
    }

    void prune(const Path& keep) const {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::vector<std::pair<fs::file_time_type, Path>> old;
        for (fs::directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
            const Path& p = it->path();
            if (p == keep || !fs::is_regular_file(it->symlink_status(ec))) continue;
            const auto s = p.filename().u8string();
            if (s.size() != 27 || !s.starts_with(u8"prefix-") || !s.ends_with(u8".bin") ||
                s.find_first_not_of(u8"0123456789abcdef", 7) != 23) continue;
            char tag[8];
            uint64_t bound;
            std::ifstream in(p, std::ios::binary);
            if (!in.read(tag, 8) || std::memcmp(tag, magic, 8) ||
                !in.read(reinterpret_cast<char*>(&bound), 8) || bound != binds_) continue;
            auto time = it->last_write_time(ec);
            if (!ec) old.emplace_back(time, p);
        }
        if (ec) return;
        std::sort(old.begin(), old.end(), std::greater<>());
        for (size_t i = (size_t) slots_ - 1; i < old.size(); ++i)
            std::filesystem::remove(old[i].second, ec);
    }

    bool write(const Path& file, const Snapshot& snap) const {
        namespace fs = std::filesystem;
        std::error_code ec;
        const bool created = fs::create_directories(dir_, ec);
        if (ec || !fs::is_directory(fs::symlink_status(dir_, ec))) return false;
#ifndef _WIN32
        if (created) fs::permissions(dir_, fs::perms::owner_all, ec);
        if (ec) return false;
#else
        (void) created;
#endif
        const auto status = fs::symlink_status(file, ec);
        if (status.type() != fs::file_type::not_found) {
            if (ec || !fs::is_regular_file(status)) return false;
            std::ifstream previous(file, std::ios::binary);
            char tag[8];
            uint64_t bound;
            if (!previous.read(tag, 8) || std::memcmp(tag, magic, 8) ||
                !previous.read(reinterpret_cast<char*>(&bound), 8) || bound != binds_) return false;
        }
        const uint64_t total = frame + sizeof snap.head + snap.tokens.size() * 4 + 8 +
                               snap.state.bytes() + snap.rows.bytes();
        const auto room = fs::space(dir_, ec);
        if (ec || room.available < floor_ || room.available - floor_ < total) return false;
        // An exclusive temporary file avoids truncating another worker's save.
        Path part = file;
#ifdef _WIN32
        part += "." + std::to_string(_getpid()) + ".part";
        FILE* out = _wfopen(part.c_str(), L"wbx");
#else
        part += "." + std::to_string(::getpid()) + ".part";
        const int fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return false;
        FILE* out = ::fdopen(fd, "wb");
        if (!out) { ::close(fd); fs::remove(part, ec); }
#endif
        if (!out) return false;
        strata::core::SessionHasher hash;
        auto put = [&](const void* data, size_t n) {
            if (std::fwrite(data, 1, n, out) != n) return false;
            hash.update(data, n);
            return true;
        };
        const int64_t at = (int64_t) snap.tokens.size();
        bool ok = put(magic, 8) && put(&binds_, 8) && put(&snap.head, sizeof snap.head) &&
                  put(snap.tokens.data(), snap.tokens.size() * 4) && put(&at, 8) &&
                  put(snap.state.data(), snap.state.bytes()) && put(snap.rows.data(), snap.rows.bytes());
        const uint64_t digest = hash.digest();
        ok = ok && std::fwrite(&digest, 1, 8, out) == 8 && std::fflush(out) == 0;
#ifdef _WIN32
        ok = ok && _commit(_fileno(out)) == 0;
#else
        ok = ok && ::fsync(fd) == 0;
#endif
        if (std::fclose(out)) ok = false;
        if (ok) fs::rename(part, file, ec);
        if (!ok || ec) { fs::remove(part, ec); return false; }
        prune(file);
        return true;
    }

public:
    SharedPrefixStore(Path dir, uint64_t binds, uint64_t floor, int slots)
        : dir_(std::move(dir)), binds_(binds), floor_(floor), slots_(std::max(slots, 1)) {}
    ~SharedPrefixStore() { if (pending_.valid()) pending_.wait(); }

    void load(Cache& cache, const std::vector<int32_t>& ids, int64_t at) const {
        namespace fs = std::filesystem;
        if (at < 1 || at >= (int64_t) ids.size() || cache.max_reach(ids) >= at) return;
        try {
            const Path file = path(ids, at);
            std::error_code ec;
            if (!fs::is_directory(fs::symlink_status(dir_, ec)) ||
                !fs::is_regular_file(fs::symlink_status(file, ec))) return;
            const uint64_t total = fs::file_size(file, ec);
            if (ec || total < frame) return;
            std::ifstream in(file, std::ios::binary);
            strata::core::SessionHasher hash;
            auto get = [&](void* p, size_t n) {
                if (!in.read(static_cast<char*>(p), (std::streamsize) n)) return false;
                hash.update(p, n);
                return true;
            };
            auto finish = [&] {
                uint64_t digest;
                return in.read(reinterpret_cast<char*>(&digest), 8) && digest == hash.digest() && in.peek() == EOF;
            };
            char tag[8];
            uint64_t bound;
            if (!get(tag, 8) || std::memcmp(magic, tag, 8) || !get(&bound, 8) || bound != binds_ ||
                cache.load_auto_prefix(ids, at, total - frame, get, finish) != Cache::Restored::ok) {
                std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk reload (invalid or over budget)\n");
                return;
            }
            fs::last_write_time(file, fs::file_time_type::clock::now(), ec);
            std::fprintf(stderr, "strata-poly: shared prefix cache: loaded %lld tokens from disk (verified)\n",
                         (long long) at);
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk reload (allocation)\n");
        }
    }

    void save(Cache& cache, int64_t at) {
        try {
            // One outstanding snapshot per worker. Inference never waits for a flush.
            if (pending_.valid() && pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk save (busy)\n");
                return;
            }
            Snapshot snap;
            if (!cache.capture_prefix_snapshot(at, snap)) return;
            pending_ = std::async(std::launch::async, [this, s = std::move(snap), at]() mutable {
                bool ok = false;
                try { ok = write(path(s.tokens, at), s); } catch (const std::exception&) {}
                // Some futures retain their callable after completion.
                s = Snapshot{};
                if (ok) std::fprintf(stderr, "strata-poly: shared prefix cache: saved %lld tokens to disk (async)\n",
                                     (long long) at);
                else std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk save (I/O or free space)\n");
            });
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk save (allocation)\n");
        } catch (const std::system_error& e) {
            std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk save (%s)\n", e.what());
        }
    }
};

}  // namespace strata::poly

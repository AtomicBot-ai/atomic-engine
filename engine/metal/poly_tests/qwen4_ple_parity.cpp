// Qwen4 PLE parity adapted from upstream #656.
#include "test_utils.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include <cstdint>
#include <cstring>
#include <sys/mman.h>

static int check_ple(ggml_type type, g::Stream stream) {
    constexpr int heads = 16, dim = 128, table_rows = 256, rows = 4;
    const uint64_t mult[] = {0xd339c7f35ac4e829ULL, 0xabcdef01234567ULL, 3000017ULL};
    uint64_t vocab[heads], offsets[heads];
    for (int h = 0; h < heads; ++h) {
        vocab[h] = 11 + h % 5;
        offsets[h] = h * 16;
    }
    const int32_t ctx[][3] = {{0, 248044, 248044}, {42, 248044, 197}, {248319, 42, 248044}, {7, 248319, 42}};
    const auto src = values(table_rows * dim, 0.8f);
    const auto stride = ggml_row_size(type, dim);
    std::vector<uint8_t> table(table_rows * stride);
    std::vector<float> importance(dim, 1.f);
    if (ggml_quantize_chunk(type, src.data(), table.data(), 0, table_rows, dim, importance.data()) != table.size())
        throw std::runtime_error("PLE quantization size");
    Buffer d_tab(table.size()), d_ctx(sizeof(ctx)), out(rows * heads * dim * sizeof(float));
    d_tab.put(table.data(), table.size());
    d_ctx.put(ctx, sizeof(ctx));
    strata::poly::q4_ple_gather_dequant(d_tab.ptr, type, stride, table_rows, d_ctx.as<int32_t>(),
                                        mult, offsets, vocab, out.as<float>(), rows, stream);
    ck(g::stream_synchronize(stream));
    std::vector<float> ref(rows * heads * dim);
    for (int t = 0; t < rows; ++t) {
        uint64_t mixed = uint64_t(ctx[t][0]) * mult[0];
        bool cut = false;
        for (int k = 1; k <= 2; ++k) {
            cut = cut || ctx[t][k] == 248044;
            mixed ^= uint64_t(cut ? 248044 : ctx[t][k]) * mult[k];
            for (int h = (k - 1) * 8; h < k * 8; ++h) {
                const auto row = mixed % vocab[h] + offsets[h];
                ggml_get_type_traits(type)->to_float(table.data() + row * stride,
                                                      ref.data() + (t * heads + h) * dim, dim);
            }
        }
    }
    return compare(out.read<float>(ref.size()), ref, ggml_type_name(type), 1e-4f);
}

// A following GGUF tensor can start inside the last page and extend beyond it.
// Its upload must remain an ordinary CPU copy, not a Metal blit past the view.
static int check_mapping() {
    constexpr size_t page = 16384, edge = page - 64;
    auto* data = static_cast<uint8_t*>(mmap(nullptr, page * 2, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANON, -1, 0));
    if (data == MAP_FAILED) return 1;
    for (size_t i = 0; i < 128; ++i) data[edge + i] = uint8_t(i + 1);
    void* view = nullptr;
    ck(g::metal::register_file_view(&view, data, page));
    bool ok = g::host_view(static_cast<uint8_t*>(view) + edge) == data + edge &&
              g::host_view(data + edge) == nullptr;
    if (ok) {
        Buffer next(128);
        next.put(data + edge, 128);
        const auto copied = next.read<uint8_t>(128);
        ok = std::memcmp(data + edge, copied.data(), 128) == 0;
    }
    ck(g::host_unregister(view));
    ok = ok && data[edge] == 1 && data[edge + 127] == 128;
    std::printf("Metal PLE shared boundary page: %s\n", ok ? "ok" : "failed");
    return munmap(data, page * 2) != 0 || !ok;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--mapped-only") == 0) return check_mapping();
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));
    int bad = check_mapping();
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL})
        bad += check_ple(type, stream);
    ck(g::stream_destroy(stream));
    return bad != 0;
}

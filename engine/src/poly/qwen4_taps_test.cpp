// Run with a fresh temporary output path. No GPU or model required.
#include "qwen4_taps.hpp"
#include <fstream>

using strata::poly::Qwen4Taps;

template<class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid capture accepted");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    {
        Qwen4Taps taps(argv[1]);
        rejects([&] { Qwen4Taps duplicate(argv[1]); });
        auto unexpected = [](float*, size_t) { throw std::logic_error("unexpected read"); };
        rejects([&] { taps.capture(20, 0, 1, unexpected); });
        rejects([&] { taps.capture(19, 0, 257, unexpected); });
        for (int pos : {0, 2, 3}) {
            for (int layer = 0; layer < 40; ++layer) {
                taps.capture(layer, pos, pos == 3 ? 1 : 3, [&](float* p, size_t count) {
                    for (size_t i = 0; i < count; ++i)
                        p[i] = float((pos < 3 && i / 2048 >= size_t(2 - pos / 2)) ? -1 : (pos + i / 2048) * 100000 + layer * 2048 + i % 2048);
                }, pos != 3);
            }
            if (pos != 3) {
                if (taps.positions() != pos) return 1;
                rejects([&] { taps.capture(19, pos, 1, unexpected); });
                taps.commit(pos == 0 ? 2 : 1);
            }
        }
        rejects([&] { taps.capture(19, 2, 1, unexpected); });
    }
    std::ifstream in(argv[1], std::ios::binary);
    for (int pos = 0; pos < 4; ++pos)
        for (int layer : {19, 20, 23, 24, 27, 28, 31, 32, 35, 36})
            for (int i = 0; i < 2048; ++i) {
                float v;
                if (!in.read(reinterpret_cast<char*>(&v), sizeof(v)) || v != pos * 100000 + layer * 2048 + i)
                    return 1;
            }
    return in.peek() == EOF ? 0 : 1;
}

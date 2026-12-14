// PNG/JPEG to little-endian width, height and packed RGB. Runs separately from inference.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384
#include "stb_image.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
int orientation(const unsigned char* p, size_t n) {
    if (n < 8 || (memcmp(p, "II", 2) && memcmp(p, "MM", 2))) return 1;
    const bool le = p[0] == 'I';
    auto word = [&](size_t i) { return unsigned(p[i + !le]) | (unsigned(p[i + le]) << 8); };
    if (word(2) != 42) return 1;
    size_t off = word(le ? 4 : 6) | (word(le ? 6 : 4) << 16);
    if (off + 2 > n) return 1;
    unsigned count = word(off);
    for (off += 2; count && off + 12 <= n; --count, off += 12)
        if (word(off) == 274 && word(off + 2) == 3 && word(off + 8) >= 1 && word(off + 8) <= 8)
            return int(word(off + 8));
    return 1;
}

int exif(const std::vector<unsigned char>& b) {
    const bool jpeg = b.size() >= 2 && b[0] == 255 && b[1] == 216;
    for (size_t i = jpeg ? 2 : 8; i + 12 <= b.size();) {
        if (jpeg) {
            if (b[i] != 255 || b[i+1] == 218) break;
            size_t len = size_t(b[i+2])*256 + b[i+3];
            if (len < 2 || i + 2 + len > b.size()) break;
            if (b[i+1] == 225 && len >= 8 && !memcmp(&b[i+4], "Exif\0\0", 6))
                return orientation(b.data()+i+10, len-8);
            i += len + 2;
        } else {
            size_t len = 0;
            for (int j = 0; j < 4; ++j) len = len*256 + b[i+j];
            if (i + 12 + len > b.size()) break;
            if (!memcmp(&b[i+4], "eXIf", 4)) return orientation(&b[i+8], len);
            i += len + 12;
        }
    }
    return 1;
}
}

int atomic_decode_image() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::vector<unsigned char> data;
    unsigned char chunk[65536];
    while (size_t n = fread(chunk, 1, sizeof(chunk), stdin)) {
        if (data.size() + n > 16 * 1024 * 1024) return 2;
        data.insert(data.end(), chunk, chunk+n);
    }
    int w, h, c;
    if (data.empty() || !stbi_info_from_memory(data.data(), int(data.size()), &w, &h, &c)
        || w <= 0 || h <= 0 || int64_t(w)*h > 24000000) return 2;
    auto* rgba = stbi_load_from_memory(data.data(), int(data.size()), &w, &h, &c, 4);
    if (!rgba) return 2;
    const int o = exif(data);
    const int dims[2] = { o >= 5 ? h : w, o >= 5 ? w : h };
    std::vector<unsigned char> rgb(size_t(w)*h*3);
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
        const int u = (o==2 || o==3 || o==7 || o==8) ? w-1-x : x;
        const int v = (o==3 || o==4 || o==6 || o==7) ? h-1-y : y;
        const int dst = o>=5 ? u*h+v : v*w+u;
        const auto* src = rgba + (y*w+x)*4;
        for (int k=0; k<3; ++k)
            rgb[3*dst+k] = static_cast<unsigned char>((src[k]*src[3]+255*(255-src[3])+127)/255);
    }
    stbi_image_free(rgba);
    return fwrite(dims, sizeof(int), 2, stdout)==2 && fwrite(rgb.data(), 1, rgb.size(), stdout)==rgb.size() ? 0 : 3;
}

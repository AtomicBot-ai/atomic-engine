#pragma once
#include "launch.hpp"

namespace strata::poly::nano_metal {
struct Args {
    const void* p[8]{};
    int n = 0, pos = 0;
    float scale = 0;
    // Five bits per verification row, including the anchor and the row itself.
    uint32_t paths = 0;
};
inline void launch(gpu::Stream stream, const char* name, Args args, int gx, int gy = 1, int threads = 32) {
    static const auto source = metal_detail::read_source(STRATA_POLY_NANO_SOURCE);
    metal_detail::dispatch("poly_nano",source,name,args,stream,{uint32_t(gx),uint32_t(gy),1},threads);
}
}

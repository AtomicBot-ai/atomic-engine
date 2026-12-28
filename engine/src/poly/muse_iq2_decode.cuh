// Included by muse_glimmer.cu inside strata::poly::muse. A tile contains
// 64 GGUF blocks. Store 512 aligned uint2 groups, then 64 half scales,
// then the optional planes of high bits and local scales. The IQ2_S
// index and sign halves become adjacent in each group. Size is unchanged.
namespace {
template<bool Pack>
__global__ void iq2_layout_kernel(unsigned short* gate, unsigned short* up, unsigned short* down,
                                  Iq2Types types) {
    const unsigned type = blockIdx.y == 0 ? types.gate : blockIdx.y == 1 ? types.up : types.down;
    const int stride = type == 16 ? 33 : type == 17 ? 37 : 41;
    const int words = 64 * stride;
    __shared__ unsigned short tile[64 * 41];
    auto* p = (blockIdx.y == 0 ? gate : blockIdx.y == 1 ? up : down) + blockIdx.x * words;
    const int lane = threadIdx.x;
    for (int i = lane; i < words; i += 256) tile[i] = p[i];
    __syncthreads();
#pragma unroll
    for (int i = lane; i < 2048; i += 256) {
        const int k = i & 31;
        const int pos = type == 22 ? ((k & 2) << 3) + (k >> 2) * 2 + (k & 1) : k;
        const int raw = (i >> 5) * stride + 1 + pos;
        if constexpr (Pack) p[i] = tile[raw];
        else p[raw] = tile[i];
    }
    if (lane < 64) {
        if constexpr (Pack) p[2048 + lane] = tile[stride * lane];
        else p[stride * lane] = tile[2048 + lane];
    }
    for (int j = 33; j < stride; j += 4) {
        const int raw = (lane >> 2) * stride + j + (lane & 3);
        const int dst = 2112 + (j - 33) * 64 + lane;
        if constexpr (Pack) p[dst] = tile[raw];
        else p[raw] = tile[dst];
    }
}

// The four selected bits move to the byte sign positions. PRMT replicates
// each sign bit through its byte in one instruction.
__device__ __forceinline__ unsigned repeat_mask(unsigned bits) {
    unsigned mask;
    const unsigned spread = (bits & 15u) * 0x10204080u;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(spread));
    return mask;
}

// One warp per output row. Keep the GGUF lane order and the integer
// truncation before FP32 accumulation, including the 16-lane final turn.
template<unsigned Type, int Groups, int Warps, int N>
__global__ void __launch_bounds__(Warps*32) iq2_decode_rows(
        const uint2* __restrict__ gate, const uint2* __restrict__ up,
        const int4* __restrict__ x, float* y, float* y2) {
    const int row = blockIdx.x * Warps + threadIdx.y;
    const uint2* w = blockIdx.y ? up : gate;
    const float* scale = reinterpret_cast<const float*>(x + 2 * Groups * N);
    float sums[N] = {};
#pragma unroll 2
    for (int i = threadIdx.x; i < Groups; i += 32) {
        const int idx = row * Groups + i;
        const int tile = idx >> 9;
        constexpr int pitch = Type == 16 ? 528 : Type == 17 ? 592 : 656;
        const auto* data = w + tile * pitch;
        const uint2 code = w[idx + tile * (pitch - 512)];
        const auto* d = reinterpret_cast<const unsigned short*>(data + 512);
        const auto* extra = reinterpret_cast<const unsigned char*>(data + 528);
        const unsigned high = Type == 22 ? extra[idx & 511] : 0;
        const float base = __half2float(__ushort_as_half(d[(idx >> 3) & 63]));
        int weights[8];
#pragma unroll
        for (int j=0; j<4; ++j) {
            uint64_t v;
            unsigned signs;
            if constexpr (Type == 22) {
                v = iq2s_grid[((code.x >> (8*j)) & 255u) | (((high >> (2*j)) & 3u) << 8)];
                signs = code.y >> (8*j);
            } else {
                unsigned bits;
                if constexpr (Type == 17) {
                    const unsigned q = (j < 2 ? code.x : code.y) >> (16 * (j & 1));
                    v = iq2xs_grid[q & 511u];
                    bits = (q >> 9) & 127u;
                } else {
                    v = iq2xxs_grid[(code.x >> (8*j)) & 255u];
                    bits = (code.y >> (7*j)) & 127u;
                }
                signs = bits | ((__popc(bits) & 1u) << 7);
            }
            const int a0 = signed_bytes(unsigned(v), repeat_mask(signs));
            const int a1 = signed_bytes(unsigned(v >> 32), repeat_mask(signs >> 4));
            weights[2*j] = a0;
            weights[2*j+1] = a1;
        }
        // All rows use the same decoded weights, with an independent
        // accumulator and the same reduction order as scalar generation.
#pragma unroll
        for (int r = 0; r < N; ++r) {
            const int ix = r * Groups + i;
            const int4 a = x[ix], b = x[ix + Groups*N];
            int lo = STRATA_DP4A(weights[0], a.x, 0);
            int hi = STRATA_DP4A(weights[4], b.x, 0);
            lo = STRATA_DP4A(weights[1], a.y, lo);
            hi = STRATA_DP4A(weights[5], b.y, hi);
            lo = STRATA_DP4A(weights[2], a.z, lo);
            hi = STRATA_DP4A(weights[6], b.z, hi);
            lo = STRATA_DP4A(weights[3], a.w, lo);
            hi = STRATA_DP4A(weights[7], b.w, hi);
            int dot;
            if constexpr (Type == 16) {
                dot = (lo + hi) * int((code.y >> 27) | 1) / 8;
            } else {
                const int sc = extra[(Type == 22 ? 512 : 0) + (idx & 511)];
                dot = (lo * (sc & 15) + hi * (sc >> 4) + (lo + hi)/2) / 4;
            }
            sums[r] += (base * scale[ix]) * dot;
        }
    }
#pragma unroll
    for (int r = 0; r < N; ++r) {
        float sum = warp_sum(sums[r]);
        if (!threadIdx.x) (blockIdx.y ? y2 : y)[r * gridDim.x * Warps + row] = sum;
    }
}
} // namespace

void iq2_layout(void* gate, void* up, void* down, Iq2Types types, int hidden, bool pack, void* stream) {
    if (hidden != 4096 && hidden != 19968) throw std::invalid_argument("Muse IQ2 layout shape");
    const int blocks = 6656 * hidden / 256;
    const dim3 grid(blocks/64, down ? 3 : 2);
    auto* g = static_cast<unsigned short*>(gate);
    auto* u = static_cast<unsigned short*>(up);
    auto* d = static_cast<unsigned short*>(down);
    auto s = static_cast<cudaStream_t>(stream);
    if (pack) iq2_layout_kernel<true><<<grid,256,0,s>>>(g,u,d,types);
    else iq2_layout_kernel<false><<<grid,256,0,s>>>(g,u,d,types);
    launched("Muse IQ2 layout");
}

void iq2_decode(const void* gate, const void* up, const void* q81, void* scratch,
                float* y, float* y2, unsigned type, unsigned other, int hidden, void* stream, int rows) {
    if (hidden != 4096 && hidden != 19968) throw std::invalid_argument("Muse IQ2 decode shape");
    const int groups = rows * ((up ? 6656 : hidden) / 32);
    auto s = static_cast<cudaStream_t>(stream);
    auto* x = static_cast<int4*>(scratch);
    iq_inputs<<<(groups+127)/128,128,0,s>>>(static_cast<const int*>(q81), x, groups);
    launched("Muse IQ2 input");
    // Always reuse the activation packing, even if the projections need
    // different codebooks. Only matching types share the same launch.
    auto run = [&](auto format, auto width, const void* first, const void* second, float* out) {
        constexpr int n = decltype(width)::value;
        constexpr unsigned t = decltype(format)::value;
        constexpr int warps = 2;
        const dim3 block(32, warps);
        const auto* g = static_cast<const uint2*>(first);
        const auto* u = static_cast<const uint2*>(second);
        if (up)
            iq2_decode_rows<t,208,warps,n><<<dim3(hidden/warps,second ? 2 : 1),block,0,s>>>(g,u,x,out,y2);
        else if (hidden == 19968)
            iq2_decode_rows<t,624,warps,n><<<6656/warps,block,0,s>>>(g,nullptr,x,out,nullptr);
        else
            iq2_decode_rows<t,128,warps,n><<<6656/warps,block,0,s>>>(g,nullptr,x,out,nullptr);
        launched("Muse IQ2 decode");
    };
    auto launch = [&](auto format, const void* first, const void* second, float* out) {
        switch (rows) {
            case 1: return run(format, std::integral_constant<int,1>{}, first, second, out);
            case 2: return run(format, std::integral_constant<int,2>{}, first, second, out);
            case 3: return run(format, std::integral_constant<int,3>{}, first, second, out);
            case 4: return run(format, std::integral_constant<int,4>{}, first, second, out);
            case 8: return run(format, std::integral_constant<int,8>{}, first, second, out);
            default: throw std::invalid_argument("Muse IQ2 decode rows");
        }
    };
    auto dispatch = [&](unsigned t, const void* first, const void* second, float* out) {
        switch (t) {
            case 16: return launch(std::integral_constant<int,16>{}, first, second, out);
            case 17: return launch(std::integral_constant<int,17>{}, first, second, out);
            case 22: return launch(std::integral_constant<int,22>{}, first, second, out);
            default: throw std::invalid_argument("Muse IQ2 decode type");
        }
    };
    dispatch(type, gate, type == other ? up : nullptr, y);
    if (up && type != other) dispatch(other, up, nullptr, y2);
}

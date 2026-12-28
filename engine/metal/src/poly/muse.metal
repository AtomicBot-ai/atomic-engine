// Both nibbles of each packed byte are consumed by the same lane.
#define MUSE_PAIR(i,j) half2(kvalues_iq4nl_f[i], kvalues_iq4nl_f[j])
#define MUSE_ROW(j) MUSE_PAIR(0,j), MUSE_PAIR(1,j), MUSE_PAIR(2,j), MUSE_PAIR(3,j), \
                    MUSE_PAIR(4,j), MUSE_PAIR(5,j), MUSE_PAIR(6,j), MUSE_PAIR(7,j), \
                    MUSE_PAIR(8,j), MUSE_PAIR(9,j), MUSE_PAIR(10,j), MUSE_PAIR(11,j), \
                    MUSE_PAIR(12,j), MUSE_PAIR(13,j), MUSE_PAIR(14,j), MUSE_PAIR(15,j)
constant half2 muse_lut[256] = {
    MUSE_ROW(0), MUSE_ROW(1), MUSE_ROW(2), MUSE_ROW(3), MUSE_ROW(4), MUSE_ROW(5), MUSE_ROW(6), MUSE_ROW(7),
    MUSE_ROW(8), MUSE_ROW(9), MUSE_ROW(10), MUSE_ROW(11), MUSE_ROW(12), MUSE_ROW(13), MUSE_ROW(14), MUSE_ROW(15)
};
#undef MUSE_PAIR
#undef MUSE_ROW


// Expand the two fixed IQ2_XXS codebooks at shader compile time. Each lane
// needs one 16-byte magnitude vector and one 16-byte mask for eight weights.
struct MuseBits { ushort4 lo, hi; };
#define MUSE_8(F, I) F(I), F(I+1), F(I+2), F(I+3), F(I+4), F(I+5), F(I+6), F(I+7)
#define MUSE_64(F, I) MUSE_8(F,I), MUSE_8(F,I+8), MUSE_8(F,I+16), MUSE_8(F,I+24), MUSE_8(F,I+32), MUSE_8(F,I+40), MUSE_8(F,I+48), MUSE_8(F,I+56)
#define MUSE_MAG4(I,N) as_type<ushort4>(half4(as_type<uchar4>(as_type<uint2>(iq2xxs_grid[I])[N])))
#define MUSE_MAG(I) {MUSE_MAG4(I,0), MUSE_MAG4(I,1)}
#define MUSE_SIGN4(I,N) ((ushort4(ksigns_iq2xs[I]>>N)*ushort4(0x8000,0x4000,0x2000,0x1000)) & ushort4(0x8000))
#define MUSE_SIGN(I) {MUSE_SIGN4(I,0), MUSE_SIGN4(I,4)}
constant MuseBits muse_mag[256] = {MUSE_64(MUSE_MAG,0), MUSE_64(MUSE_MAG,64), MUSE_64(MUSE_MAG,128), MUSE_64(MUSE_MAG,192)};
constant MuseBits muse_sign[128] = {MUSE_64(MUSE_SIGN,0), MUSE_64(MUSE_SIGN,64)};
#undef MUSE_SIGN
#undef MUSE_SIGN4
#undef MUSE_MAG
#undef MUSE_MAG4
#undef MUSE_64
#undef MUSE_8

// The GGML types and dequantization tables precede this file in the Metal library.
struct MuseArgs {
    device void* p[4];
    uint blocks, outputs, rows;
};

// One 32-value Q8_1 block across the eight rows of a verification window.
// The first two matrix fragments use the low nibbles and the last two use
// the high nibbles of the same four IQ4_XS bytes.
struct MuseTile {
    char4 lo[32], hi[32];
    half2 dx[4];
};
static_assert(sizeof(MuseTile) == 272);

kernel void muse_pack(constant MuseArgs& a [[buffer(0)]], uint i [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint m = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint n = (lane & 1) + ((lane >> 2) & 2);
    const uint k = (m / 2) * 4 + (m & 1);
    device const uchar* x = static_cast<device const uchar*>(a.p[0]);
    device MuseTile& t = static_cast<device MuseTile*>(a.p[1])[i];
    char4 lo = 0, hi = 0;
    half2 dx = 0;
    for (uint col = 0; col < 2; ++col) {
        const uint row = n * 2 + col;
        if (row >= a.rows) continue;
        device const uchar* q = x + (row * a.blocks * 8 + i) * 36;
        device const char* codes = reinterpret_cast<device const char*>(q + 4);
        dx[col] = *reinterpret_cast<device const half*>(q);
        // IQ2_XXS assigns a whole codeword to a lane. Permute the input once
        // per window instead of decoding each eight-value code in two lanes.
        const uint base = a.outputs ? (m / 2) * 8 + (m & 1) : k;
        const uint high = base + (a.outputs ? 4 : 16);
        lo[col] = codes[base]; lo[col+2] = codes[base+2];
        hi[col] = codes[high]; hi[col+2] = codes[high+2];
    }
    t.lo[lane] = lo;
    t.hi[lane] = hi;
    if (!m) t.dx[n] = dx;
}

// A SIMD group packs 32 columns of two rows. Match poly_quantize's
// float scale for rounding and its FP16 scale for reconstruction.
kernel void muse_pack8(constant MuseArgs& a [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    device const float* x=static_cast<device const float*>(a.p[0]);
    device const float* up=static_cast<device const float*>(a.p[1]);
    device MuseTile& tile=static_cast<device MuseTile*>(a.p[2])[g.x];
    char4 codes;
    half2 scales;
    for (uint i=0;i<2;++i) {
        uint index=((2*g.y+i)*a.blocks+g.x)*32+lane;
        float v=x[index];
        if (a.outputs) v/=1.0f+exp(-up[index]);
        else if (up) v=v/(1.0f+exp(-v))*up[index];
        float d=simd_max(abs(v))/127.0f;
        const int code=d ? int(round(v/d)) : 0;
        codes[i]=char(code);
        codes[i+2]=char(simd_shuffle_xor(code,2));
        scales[i]=half(d);
    }
    if (!lane) tile.dx[g.y]=scales;
    if ((lane&2)==0) {
        // Invert muse_pack's lane mapping. The two adjacent columns in
        // a fragment correspond to input offsets k and k+2.
        const uint m=((lane>>1)&6)+(lane&1);
        const uint dst=(m&4)*4+(m&3)*2+(g.y&1)+(g.y&2)*4;
        if (lane<16) tile.lo[dst]=codes;
        else tile.hi[dst]=codes;
    }
}

inline void muse_pair(thread simdgroup_half8x8& f, half2 v) {
    f.thread_elements()[0] = v.x;
    f.thread_elements()[1] = v.y;
}

// Each lookup yields weights (k, k+16). Put their two input rows in
// adjacent MMA lanes once, leaving the IQ4_XS weight bytes untouched.
struct MuseFragments {
    half4 lo[32], hi[32];
    half2 dx[4];
};
static_assert(sizeof(MuseFragments)==528);

template<bool Draft, bool Share=false>
kernel void muse_pack_fragments_t(constant MuseArgs& a [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    device MuseFragments& tile=static_cast<device MuseFragments*>(a.p[2])[g.x];
    half4 codes;
    half2 scales;
    for (uint i=0;i<2;++i) {
        uint block=(2*g.y+i)*a.blocks+g.x;
        int code;
        if (a.outputs==3) { // existing Q8_1 input shared with K/V
            device const uchar* q=static_cast<device const uchar*>(a.p[0])+block*36;
            code=reinterpret_cast<device const char*>(q+4)[lane];
            scales[i]=*reinterpret_cast<device const half*>(q);
        } else {
            uint index=block*32+lane;
            float v=static_cast<device const float*>(a.p[0])[index];
            device const float* aux=static_cast<device const float*>(a.p[1]);
            if (a.outputs==1) v/=1.f+exp(-aux[index]);
            if (a.outputs==2) v=v/(1.f+exp(-v))*aux[index];
            float d=simd_max(abs(v))/127.f;
            code=d ? int(round(v/d)) : 0;
            scales[i]=half(d);
            if (Share) {
                // Emit the same Q8_1 block consumed by the two KV products.
                device uchar* q=static_cast<device uchar*>(a.p[3])+block*36;
                float sum=v;
                for (uint k=16;k;k>>=1) sum+=simd_shuffle_xor(sum,k);
                reinterpret_cast<device char*>(q+4)[lane]=char(code);
                if (!lane) *reinterpret_cast<device half2*>(q)=half2(d,sum);
            }
        }
        codes[i]=half(code);
        codes[i+2]=half(simd_shuffle_xor(code,Draft?2:1));
    }
    if (!lane) tile.dx[g.y]=scales;
    // Q4_0 consumes two low pairs first and then two high pairs.
    // IQ4_XS consumes the low and high pair together in each MMA.
    if (!(lane&(Draft?2:1))) {
        const uint m=((lane>>1)&6)+(Draft?(lane&1):(lane>>4));
        const uint dst=(m&4)*4+(m&3)*2+(g.y&1)+(g.y&2)*4;
        if (!(lane&(Draft?16:2))) tile.lo[dst]=codes;
        else tile.hi[dst]=codes;
    }
}

template [[host_name("muse_pack_fragments")]] kernel decltype(muse_pack_fragments_t<false>) muse_pack_fragments_t<false>;
template [[host_name("muse_pack_shared")]] kernel decltype(muse_pack_fragments_t<false,true>) muse_pack_fragments_t<false,true>;
template [[host_name("muse_pack_draft")]] kernel decltype(muse_pack_fragments_t<true>) muse_pack_fragments_t<true>;
struct MusePairArgs { device void* p[5]; uint blocks, outputs, rows; };

template<int NT, bool Draft = false, int IQ = 0, bool Split = false, bool Pair = false, typename Params = MuseArgs, typename Tile = MuseTile>
kernel void muse_iq4_t(constant Params& a [[buffer(0)]], uint g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // One SIMD group in the original path. IQ4 Split-K assigns complete
    // superblocks to eight groups and reduces their FP32 sums once.
    constexpr uint groups=Split ? 8 : 1;
    threadgroup float2 partial[Split ? 8*32*NT : 1];
    const uint m = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint n = (lane & 1) + ((lane >> 2) & 2);
    const bool second=Pair && (g&1);
    const uint first = (Pair ? g/2 : g) * (NT * 8) + m;
    device const Tile* x = static_cast<device const Tile*>(a.p[1]);
    device const block_q4_0* draft = static_cast<device const block_q4_0*>(a.p[second?3:0]);
    device const block_iq4_xs* w = static_cast<device const block_iq4_xs*>(a.p[second?3:0]);
    device float* y = static_cast<device float*>(a.p[second?4:2]);
    uint src[NT];
    for (uint r = 0; r < NT; ++r) {
        const uint col = first + r * 8;
        src[r] = col;
    }
    float2 sum[NT] = {};
    for (uint i=(Split ? sg : 0); i<a.blocks; i+=groups) {
        const uint ib=i;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            device const Tile& t = x[ib * 8 + j];
            const half4 l = half4(t.lo[lane]), h = half4(t.hi[lane]);
            const float2 dx = float2(t.dx[n]);
            simdgroup_half8x8 b0,b1,b2,b3;
            muse_pair(b0,l.xy); muse_pair(b1,l.zw);
            muse_pair(b2,h.xy); muse_pair(b3,h.zw);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NT; ++r) {
                float d, dh;
                half4 vl, vh;
                if (IQ == 16) {
                    device const block_iq2_xxs& blk =
                        static_cast<device const block_iq2_xxs*>(a.p[0])[src[r]*a.blocks+ib];
                    device const ushort* q = blk.qs+4*j;
                    const uint signs = uint(q[2]) | (uint(q[3])<<16);
                    const uint index = reinterpret_cast<device const uchar*>(q)[n];
                    const MuseBits mag = muse_mag[index];
                    const MuseBits sign = muse_sign[(signs >> (7*n)) & 127];
                    vl = as_type<half4>(mag.lo | sign.lo);
                    vh = as_type<half4>(mag.hi | sign.hi);
                    d=float(blk.d)*(0.5f+float(signs>>28))*0.25f;
                } else if (IQ == 17 || IQ == 22 || IQ == 21) {
                    const uint row = src[r]*a.blocks + ib;
                    const uint group = n >> 1, shift = 4*(n & 1);
                    uchar4 lo, hi;
                    uint signLo, signHi;
                    if (IQ == 21) {
                        device const block_iq3_s& b = static_cast<device const block_iq3_s*>(a.p[0])[row];
                        const uint qh = uint(b.qh[j]) >> n;
                        lo = as_type<uchar4>(iq3s_grid[uint(b.qs[8*j+n]) | ((qh&1)<<8)]);
                        hi = as_type<uchar4>(iq3s_grid[uint(b.qs[8*j+n+4]) | ((qh&16)<<4)]);
                        signLo = b.signs[4*j+group];
                        signHi = b.signs[4*j+group+2];
                        d = float(b.d)*float(1+2*((b.scales[j/2]>>(4*(j&1)))&15));
                    } else {
                        uint scales;
                        float scale;
                        if (IQ == 17) {
                            device const block_iq2_xs& b = static_cast<device const block_iq2_xs*>(a.p[0])[row];
                            uint c0=b.qs[j*4+group], c1=b.qs[j*4+group+2];
                            lo = as_type<uchar4>(as_type<uint2>(iq2xs_grid[c0&511])[n&1]);
                            hi = as_type<uchar4>(as_type<uint2>(iq2xs_grid[c1&511])[n&1]);
                            signLo=ksigns_iq2xs[c0>>9]; signHi=ksigns_iq2xs[c1>>9];
                            scales=b.scales[j]; scale=float(b.d);
                        } else {
                            device const block_iq2_s& b = static_cast<device const block_iq2_s*>(a.p[0])[row];
                            uint qh=uint(b.qh[j])>>(group*2);
                            uint c0=uint(b.qs[j*4+group])|((qh&3)<<8);
                            uint c1=uint(b.qs[j*4+group+2])|((qh&48)<<4);
                            lo=as_type<uchar4>(as_type<uint2>(iq2s_grid[c0])[n&1]);
                            hi=as_type<uchar4>(as_type<uint2>(iq2s_grid[c1])[n&1]);
                            signLo=b.qs[32+4*j+group]; signHi=b.qs[34+4*j+group];
                            scales=b.scales[j]; scale=float(b.d);
                        }
                        d  = scale*(0.5f+float(scales&15))*0.25f;
                        dh = scale*(0.5f+float(scales>>4))*0.25f;
                    }
                    const ushort4 bits=ushort4(1,2,4,8);
                    vl=half4(lo)*select(half4(1),half4(-1),(ushort4(signLo>>shift)&bits)!=0);
                    vh=half4(hi)*select(half4(1),half4(-1),(ushort4(signHi>>shift)&bits)!=0);
                } else if (Draft) {
                    device const block_q4_0& b = draft[(src[r]*a.blocks + ib)*8 + j];
                    device const ushort* q = reinterpret_cast<device const ushort*>(b.qs) + n*2;
                    const uint raw = uint(q[0]) | (uint(q[1]) << 16);
                    vl = half4(as_type<uchar4>(raw & 0x0f0f0f0fu)) - 8.0h;
                    vh = half4(as_type<uchar4>((raw >> 4) & 0x0f0f0f0fu)) - 8.0h;
                    d = float(b.d);
                } else {
                    device const block_iq4_xs& blk = w[src[r] * a.blocks + ib];
                    const uint low = (blk.scales_l[j/2] >> (4 * (j & 1))) & 15;
                    const uint high = (blk.scales_h >> (j*2)) & 3;
                    d = float(blk.d) * float(int(low | (high << 4)) - 32);
                    const uchar4 q = reinterpret_cast<device const uchar4*>(blk.qs)[j * 4 + n];
                    // Each 32-element dot is an exact integer sum in FP32
                    // (32*127*127 < 2^24). Keep the scaled FMA order intact.
                    if (sizeof(Tile)==sizeof(MuseFragments)) {
                        vl=half4(muse_lut[q.x],muse_lut[q.y]);
                        vh=half4(muse_lut[q.z],muse_lut[q.w]);
                    } else for (uint k = 0; k < 4; ++k) {
                        const half2 pair = muse_lut[q[k]];
                        vl[k] = pair.x;
                        vh[k] = pair.y;
                    }
                }
                simdgroup_half8x8 a0,a1,a2,a3;
                muse_pair(a0,vl.xy); muse_pair(a1,vl.zw);
                muse_pair(a2,vh.xy); muse_pair(a3,vh.zw);
                simdgroup_float8x8 c;
                simdgroup_multiply(c, a0, b0);
                simdgroup_multiply_accumulate(c, a1, b1, c);
                if (IQ == 17 || IQ == 22) {
                    // The two 16-value halves have independent scales.
                    sum[r] = fma(dx*d,float2(c.thread_elements()[0],c.thread_elements()[1]),sum[r]);
                    d=dh;
                    simdgroup_multiply(c,a2,b2);
                } else simdgroup_multiply_accumulate(c, a2, b2, c);
                simdgroup_multiply_accumulate(c, a3, b3, c);
                sum[r] = fma(dx*d, float2(c.thread_elements()[0], c.thread_elements()[1]), sum[r]);
            }
        }
    }
    if (Split) {
        for (uint r=0;r<NT;++r) partial[(sg*NT+r)*32+lane]=sum[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg<NT) {
            float2 val=0;
            for (uint i=0;i<groups;++i) val+=partial[(i*NT+sg)*32+lane];
            const uint offset=2*n*a.outputs+first+8*sg;
            if (2*n<a.rows) y[offset]=val.x;
            if (2*n+1<a.rows) y[offset+a.outputs]=val.y;
        }
        return;
    }
    for (uint r = 0; r < NT; ++r) {
        const uint offset = 2*n*a.outputs + src[r];
        if (2*n < a.rows) y[offset] = sum[r].x;
        if (2*n+1 < a.rows) y[offset+a.outputs] = sum[r].y;
    }
}
template [[host_name("muse_iq2_xxs")]] kernel decltype(muse_iq4_t<1,false,16>) muse_iq4_t<1,false,16>;
template [[host_name("muse_iq2_xxs_wide")]] kernel decltype(muse_iq4_t<2,false,16>) muse_iq4_t<2,false,16>;
template [[host_name("muse_iq2_xs")]] kernel decltype(muse_iq4_t<1,false,17>) muse_iq4_t<1,false,17>;
template [[host_name("muse_iq2_xs_wide")]] kernel decltype(muse_iq4_t<2,false,17>) muse_iq4_t<2,false,17>;
template [[host_name("muse_iq2_s")]] kernel decltype(muse_iq4_t<1,false,22>) muse_iq4_t<1,false,22>;
template [[host_name("muse_iq2_s_wide")]] kernel decltype(muse_iq4_t<2,false,22>) muse_iq4_t<2,false,22>;
template [[host_name("muse_iq3_s")]] kernel decltype(muse_iq4_t<1,false,21>) muse_iq4_t<1,false,21>;
template [[host_name("muse_iq3_s_wide")]] kernel decltype(muse_iq4_t<2,false,21>) muse_iq4_t<2,false,21>;
template [[host_name("muse_draft_single1")]] kernel decltype(muse_iq4_t<1,true,0,true,false,MusePairArgs,MuseFragments>) muse_iq4_t<1,true,0,true,false,MusePairArgs,MuseFragments>;
template [[host_name("muse_draft_pair1")]] kernel decltype(muse_iq4_t<1,true,0,true,true,MusePairArgs,MuseFragments>) muse_iq4_t<1,true,0,true,true,MusePairArgs,MuseFragments>;
template [[host_name("muse_draft_single2")]] kernel decltype(muse_iq4_t<2,true,0,true,false,MusePairArgs,MuseFragments>) muse_iq4_t<2,true,0,true,false,MusePairArgs,MuseFragments>;
template [[host_name("muse_draft_pair2")]] kernel decltype(muse_iq4_t<2,true,0,true,true,MusePairArgs,MuseFragments>) muse_iq4_t<2,true,0,true,true,MusePairArgs,MuseFragments>;
template [[host_name("muse_fragments_pair")]] kernel decltype(muse_iq4_t<2,false,0,true,true,MusePairArgs,MuseFragments>) muse_iq4_t<2,false,0,true,true,MusePairArgs,MuseFragments>;
template [[host_name("muse_fragments_single")]] kernel decltype(muse_iq4_t<2,false,0,true,false,MusePairArgs,MuseFragments>) muse_iq4_t<2,false,0,true,false,MusePairArgs,MuseFragments>;
template [[host_name("muse_pair8")]] kernel decltype(muse_iq4_t<2,false,0,true,true,MusePairArgs>) muse_iq4_t<2,false,0,true,true,MusePairArgs>;
template [[host_name("muse_iq4_split8")]] kernel decltype(muse_iq4_t<2,false,0,true>) muse_iq4_t<2,false,0,true>;
template [[host_name("muse_iq4")]] kernel decltype(muse_iq4_t<1>) muse_iq4_t<1>;
template [[host_name("muse_iq4_wide")]] kernel decltype(muse_iq4_t<2>) muse_iq4_t<2>;
template [[host_name("muse_draft_split")]] kernel decltype(muse_iq4_t<1,true,0,true>) muse_iq4_t<1,true,0,true>;
template [[host_name("muse_draft_split_wide")]] kernel decltype(muse_iq4_t<2,true,0,true>) muse_iq4_t<2,true,0,true>;
template [[host_name("muse_draft")]] kernel decltype(muse_iq4_t<1,true>) muse_iq4_t<1,true>;
template [[host_name("muse_draft_wide")]] kernel decltype(muse_iq4_t<2,true>) muse_iq4_t<2,true>;

// Few-row FP32 MMA for Muse, adapted from ggml Metal mul_mv_mma.metal
// (llama.cpp 2a4cdcced, MIT, Copyright the ggml authors, third_party/ggml/LICENSE).
// Each lane decodes 16 adjacent weights. Different simdgroups handle disjoint
// 64-column slices of the dot product and reduce once per output tile.
template<typename Block, uint Pieces,
         void (*decode)(device const Block*, short, thread float4x4&), uint NT>
kernel void muse_mma16(constant MuseArgs& a [[buffer(0)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint ns [[simdgroups_per_threadgroup]]) {
    const uint m = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint n = (lane & 1) + ((lane >> 2) & 2);
    const uint first = group*NT*8;
    const uint width = a.blocks*256;
    device const Block* w = static_cast<device const Block*>(a.p[0]);
    device const float4* x = static_cast<device const float4*>(a.p[1]);
    device float* y = static_cast<device float*>(a.p[2]);
    simdgroup_float8x8 accum[NT];
    for (uint t=0;t<NT;++t) accum[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=sg; k<width/64; k+=ns) {
        // Mask the tail without fetching an invalid input row.
        const uint x0 = min(2*n,a.rows-1)*(width/4) + k*16 + 2*m;
        const uint x1 = min(2*n+1,a.rows-1)*(width/4) + k*16 + 2*m;
        const float4 lo0=x[x0], hi0=x[x0+1], lo1=x[x1], hi1=x[x1+1];
        const uint piece = k*4+n;
        #pragma clang loop unroll(full)
        for (uint t=0;t<NT;++t) {
            float4x4 v;
            const uint row = first+8*t+m;
            decode(w+row*((width/16)/Pieces)+piece/Pieces, short(piece%Pieces), v);
            #pragma clang loop unroll(full)
            for (uint s=0;s<8;++s) {
                simdgroup_float8x8 wa, xb;
                wa.thread_elements()[0]=v[s/4][s%4];
                wa.thread_elements()[1]=v[s/4+2][s%4];
                xb.thread_elements()[0]=(s<4?lo0:hi0)[s%4];
                xb.thread_elements()[1]=(s<4?lo1:hi1)[s%4];
                simdgroup_multiply_accumulate(accum[t],wa,xb,accum[t]);
            }
        }
    }
    threadgroup float2 partial[16*NT*32];
    for (uint t=0;t<NT;++t)
        partial[(sg*NT+t)*32+lane]=float2(accum[t].thread_elements()[0],accum[t].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg<NT) {
        float2 sum=0;
        for (uint i=0;i<ns;++i) sum+=partial[(i*NT+sg)*32+lane];
        const uint out=first+sg*8+m;
        if (2*n<a.rows) y[2*n*a.outputs+out]=sum.x;
        if (2*n+1<a.rows) y[(2*n+1)*a.outputs+out]=sum.y;
    }
}
// Shift the high nibble before scaling. Scaling a tiny block multiplier
// by 1/16 in half precision can lose significant bits (Q4_K and Q4_0).
inline void muse_q4k(device const block_q4_K* b, short j, thread float4x4& v) {
    const uchar2 sc=get_scale_min_k4_just2(2*(j/4), (j/2)&1, b->scales);
    const float scale=float(b->d)*sc.x, bias=float(b->dmin)*sc.y;
    device const uchar* q=b->qs+32*(j/4)+16*(j&1);
    for (uint i=0;i<16;++i) v[i/4][i%4]=scale*((q[i]>>(2*(j&2)))&15)-bias;
}
inline void muse_q40(device const block_q4_0* b, short j, thread float4x4& v) {
    for (uint i=0;i<16;++i) v[i/4][i%4]=float(b->d)*(int((b->qs[i]>>(j*4))&15)-8);
}
#define MUSE_MMA(T,P,N,D) template [[host_name("muse_mma_" #T "_" #N)]] kernel decltype(muse_mma16<block_##T,P,D,N>) muse_mma16<block_##T,P,D,N>;
#define MUSE_MMA_BOTH(T,P) MUSE_MMA(T,P,1,dequantize_##T<float4x4>) MUSE_MMA(T,P,2,dequantize_##T<float4x4>)
MUSE_MMA_BOTH(iq2_xxs,16)
MUSE_MMA_BOTH(iq2_xs,16)
MUSE_MMA_BOTH(iq2_s,16)
MUSE_MMA_BOTH(iq3_s,16)
MUSE_MMA_BOTH(iq4_xs,16)
MUSE_MMA(q4_0,2,1,muse_q40) MUSE_MMA(q4_0,2,2,muse_q40)
MUSE_MMA(q4_K,16,1,muse_q4k) MUSE_MMA(q4_K,16,2,muse_q4k)
MUSE_MMA_BOTH(q5_K,16)
MUSE_MMA_BOTH(q6_K,16)
#undef MUSE_MMA_BOTH
#undef MUSE_MMA

// Convert the compact draft head's top-16 back to real vocabulary IDs before
// either the transition scores or the neural selector accesses a codebook.
kernel void muse_remap_top16(constant MuseArgs& a [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    if (i >= a.outputs) return;
    device int* ids = static_cast<device int*>(a.p[0]);
    device const int* map = static_cast<device int*>(a.p[1]);
    uint id = uint(ids[i]);
    ids[i] = id < a.blocks ? map[id] : 0;
}

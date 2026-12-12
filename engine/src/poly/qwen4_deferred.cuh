// CUDA arithmetic adapted from PolyStrata c297bf19, engine/src/poly/qwen4.cu.
// Match its reduction order, grouping, and attention accumulation together.
// Only the opt-in single-sequence QSA path dispatches these kernels.
#include <stdexcept>
namespace strata::poly::q4_device {
__global__ void reference_mix(Q4Args a) {
    const int i=threadIdx.x,b=blockIdx.x;
    if(a.op==0 || a.op==4){
        __shared__ float sums[8];
        float sum=0;
        for(int j=i;j<2048;j+=256){
            float x=a.x[b*2048+j];sum=fmaf(x,a.op==0?x:a.y[b*2048+j],sum);
        }
        sum=warp_sum(sum);
        if(!(i%32)) sums[i/32]=sum;
        __syncthreads();
        if(i<32){
            sum=warp_sum(i<8?sums[i]:0.f);
            if(!i)sums[0]=sum;
        }
        __syncthreads();
        if(a.op==4){
            float x=sums[0]/sqrtf(2048.f);
            float g=x==0?0:copysignf(sqrtf(fmaxf(fabsf(x),1.e-6f)),x);
            for(int j=i;j<2048;j+=256)a.z[b*2048+j]=a.w[(b/4)*2048+j]*(1.f/(1.f+expf(-g)));
            return;
        }
        float inv=rsqrtf(sums[0]/2048.f+1.e-6f);
        for(int j=i;j<2048;j+=256)a.z[b*2048+j]=a.x[b*2048+j]*inv*a.y[(b%4)*2048+j];
    }else if(a.op==1){
        float v=a.x[b*256+i]*.25f;
        a.x[b*256+i]=v*(1.f/(1.f+expf(-v)));
    }else{
        for(int j=i;j<2048;j+=256){
            float v=0;
            for(int c=0;c<4;c++){
                int p=b*8192+c*2048+j;
                v=fmaf(a.x[p],1.f/(1.f+expf(-a.y[p])),v);
            }
            a.z[b*2048+j]=v*.25f;
        }
    }
}
__global__ void prompt_ple_rows(Q4Args a) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned t = i / 8192, j = i % 8192;
    if(a.n<9){
        for(int r=0;r<a.n;r++){
            float sum=0;
            for(int k=0;k<3;k++) sum=fmaf(a.u[3*k*8192+j],a.w[4*j+k],sum);
            sum=fmaf(a.y[r*8192+j],a.w[4*j+3],sum);
            for(int k=0;k<8;k++)a.u[k*8192+j]=a.u[(k+1)*8192+j];
            a.u[8*8192+j]=a.y[r*8192+j];
            a.x[r*8192+j]+=a.z[r*8192+j]+sum*(1.f/(1.f+expf(-sum)));
        }
        return;
    }
    float sum=0;
    for(unsigned k=0;k<4;k++){
        unsigned r=t+3*k;
        float x=r<9?a.u[r*8192+j]:a.y[(r-9)*8192+j];
        sum=fmaf(x,a.w[4*j+k],sum);
    }
    a.x[i]+=a.z[i]+sum*(1.f/(1.f+expf(-sum)));
}


}
namespace strata::poly {
void deferred_run(void* stream, unsigned groups, Q4Args a) {
    q4_device::Q4Args args;
    std::memcpy(&args, &a, sizeof(a));
    auto st = static_cast<cudaStream_t>(stream);
    if (a.op == Q4Op::PleConv)
        q4_device::prompt_ple_rows<<<groups, 256, 0, st>>>(args);
    else if (a.op == Q4Op::StreamNorm || a.op == Q4Op::LowSilu ||
             a.op == Q4Op::MixStreams || a.op == Q4Op::PleGate)
        q4_device::reference_mix<<<groups, 256, 0, st>>>(args);
    else
        q4_run(stream, groups, a);
}
namespace nativeidx {
constexpr int WARP=32,kIdxRawRing=4;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}
__device__ __forceinline__ void pool_and_rope_block(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, float* __restrict__ dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

// Pool before updating the four-slot ring, including on single-row calls.
__global__ void q4_idx_pool_only_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, pos, turn_first, ax, eps, s_vec, s_part);
}

__global__ void q4_idx_save_tail_kernel(
        const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
        int idx_dim, int idx_block, long long pos, int rows) {
    const int d = threadIdx.x;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = pos + t;
        idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
    }
}
__global__ void __launch_bounds__(256)
q4_qsa_score_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                    float* __restrict__ score, int score_stride, int max_blocks,
                    int idx_heads, int idx_dim, int idx_block, long long pos,
                    const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
        return;
    }

    const float* kb = idx_pool + (size_t) b * idx_dim;
    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 4-pass 8-bit radix top-k over complete blocks [0, nv), emitting selected cells in ascending order + tail cells.
__global__ void __launch_bounds__(256)
q4_qsa_topk_kernel(const float* __restrict__ score, int score_stride,
                   int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                   int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[4*qi+3] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();
    int my_eq = eq_budget - s_b[tid];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel_blocks = gt + my_eq;
    __syncthreads();
    s_a[tid] = sel_blocks;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    __syncthreads();
    int wpos = s_a[tid] * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[4*qi+3] = top_blocks * idx_block + n_tail;
}

}
void deferred_q4_index_append(void* stream,const float* raw,const float* norm,float* index,int pos,int n,float theta,float eps){
 auto st=static_cast<cudaStream_t>(stream);
 nativeidx::q4_idx_pool_only_kernel<<<n,128,0,st>>>(raw,norm,index,index+512,128,4,64,theta,0,pos,pos,eps,nullptr);
 nativeidx::q4_idx_save_tail_kernel<<<1,128,0,st>>>(raw,index,128,4,pos,n);
}
void deferred_q4_index_score(void* stream,float* query,float* index,float* scores,int pos,int n,int pools){
 nativeidx::q4_qsa_score_kernel<<<dim3((pools+7)/8,n),256,0,static_cast<cudaStream_t>(stream)>>>(query,index+512,scores,pools,pools,4,128,4,pos,nullptr);
}
void deferred_q4_cells(void* stream,const float* scores,int stride,const long long* live,int pos,int n,int* ids,int* steps,bool complete){
 if(!complete)throw std::runtime_error("deferred attention requires QSA");
 nativeidx::q4_qsa_topk_kernel<<<n,256,0,static_cast<cudaStream_t>(stream)>>>(scores,stride,ids,2052,steps,512,4,pos,live);
}
}
#include <cfloat>
// PolyStrata c297bf19 engine/src/poly/qwen4.cu
namespace strata::poly {
namespace {
constexpr int WARP=32,kQsaChunk=64;
struct Kvq8 {const signed char* codes;const unsigned short* scales;size_t rs;};
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
}

template <bool IS_Q8>
__device__ __forceinline__ void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv,
                                        int dim, int d0, float* out8) {
    if constexpr (IS_Q8) {
        const size_t cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + (size_t) kvh * dim + d0;
        const float sc = __half2float(__ushort_as_half(kq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    }
}

template <bool IS_Q8>
__device__ __forceinline__ float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv,
                                         int dim, int d) {
    if constexpr (IS_Q8) {
        const size_t cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + (size_t) kvh * dim + d];
        const float sc = __half2float(__ushort_as_half(vq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]));
        return float(code) * sc;
    } else {
        return __half2float(__ushort_as_half(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]));
    }
}

// Split-K chunked sparse GQA decode kernel: grid = (n_chunks, n_kv, rows), block = 256.
template <bool IS_Q8, int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                           int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[4*qi+3];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    // Phase 1: scores (8 warps across cells; 32 lanes read 8 consecutive dims = 256 dims coalesced).
    for (int c = warp; c < n_here; c += 8) {
        const size_t row = (size_t) scell[c];
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    // Phase 2: chunk softmax (1 warp per query head), writing transposed spt[c][h] for float4 broadcast in Phase 3.
    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    // Phase 3: weighted V sum (1 thread per output dim d, float4 broadcast of probabilities across heads).
    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Merge partial chunks: grid = (n_head, rows), block = 256.
__global__ void __launch_bounds__(256)
q4_qsa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, float* __restrict__ out,
                    int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = ((size_t) qi * n_head + h) * n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    out[((size_t) qi * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched sparse GQA kernel for prefill (rows > 16): grid = (n_kv, rows), block = 256.
// G8: exactly eight query heads a KV head (Qwen4), the instance with the register path below.
template <bool IS_Q8, int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_batch_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];  // the chunk's weights by key, for float4 reads in the V sum
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[4*qi+3];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    // Eight query heads a KV head (Qwen4): each lane keeps its eight dimensions of the eight queries in registers
    // instead of reading them from shared memory for every key, and the eight dot products are summed across the warp
    // in one transposed reduction (9 shuffles instead of 40). The pairs added are the ones warp_sum() adds (xor 16, 8,
    // 4, 2, 1), so every score has the same bits.
    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    constexpr bool g8 = G8;
    float qr[8][8];
    if constexpr (g8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (g8) {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = (size_t) scell[c];
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (g8) {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}
}
#ifdef STRATA_Q4_CELLS_TEST
// Instantiate the general batch kernel only in the parity test.
void q4_g8_reference(const float* q, const void* keys, const void* vals,
                     const int* ids, const int* steps, float* out, int n) {
    q4_qsa_attend_batch_kernel<false, 8, false><<<dim3(2, n), 256>>>(
        q, static_cast<const uint16_t*>(keys), static_cast<const uint16_t*>(vals),
        {}, {}, ids, 2052, steps, out, 256, 16, 2, 0.0625f, 0);
}
#endif
void deferred_attention(void* stream,const float* q,const void* k,const void* v,const int* ids,const int* counts,float* out,float* scratch,int rows,size_t capacity){
    auto st=static_cast<cudaStream_t>(stream);
    auto keys=static_cast<const uint16_t*>(k);
    auto vals=static_cast<const uint16_t*>(v);
    if(rows<=16 && size_t(rows)*16*33*258<=capacity){
        constexpr int chunks=33;
        float* m=scratch+rows*16*chunks*256;
        float* l=m+rows*16*chunks;
        q4_qsa_attend_split_kernel<false,8><<<dim3(chunks,2,rows),256,0,st>>>(
            q,keys,vals,{},{},ids,2052,counts,scratch,m,l,chunks,256,16,2,0.0625f,0);
        q4_qsa_merge_kernel<<<dim3(16,rows),256,0,st>>>(scratch,m,l,out,chunks,256,16);
    }else{
        q4_qsa_attend_batch_kernel<false,8,true><<<dim3(2,rows),256,0,st>>>(
            q,keys,vals,{},{},ids,2052,counts,out,256,16,2,0.0625f,0);
    }
}
}

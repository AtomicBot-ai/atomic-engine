// TensorFold/NemoChonk-Nano-95B-A7B-DFlash2, revision 58774b4a.
// Included inside nemochonk.cu's private namespace.
// The drafter shares the target embedding and output head. Nothing here samples
// the target or commits unverified context.
namespace draft {
constexpr int Block = 16, KV = 1024, FF = 12288, Dyn = 1536, Taps = 5, Rank = 256;
constexpr int Mask = 999, Span = Context + Block;
// Keep a full draft block beyond the local window. Rejected proposals
// must never overwrite a key needed by the next draft.
constexpr int Window = 4096, Ring = Window + Block;
constexpr int LayersTapped[Taps] = {0, 10, 19, 29, 39};

__global__ void capture(const float* streams, const float* read, float* features, int slot) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const float* r = streams + t*3*D + i;
    features[(t*Taps+slot)*D+i] = r[0]*read[0] + r[D]*read[1] + r[2*D]*read[2];
}

__global__ void norm(const float* in, const float* weight, float* out) {
    int base = blockIdx.x * D;
    float sum = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = in[base+i];
        sum += v*v;
    }
    float inv = rsqrtf(block_sum(sum)/D + 1e-6f);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        out[base+i] = in[base+i] * inv * weight[i];
}

// Both sides use the same dynamic projection. Only the second side adds
// the result to the residual. Convolution stops at the start of this block.
__global__ void conv(const float* x, const float* dyn, const float* base, float* dst, int side) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    for (int k = 0; k < 4 && k <= t; ++k) {
        int f = side*4 + k;
        float w = base[f*D+i] + dyn[t*Dyn + f*(D/16) + i/16];
        sum += w * x[(t-k)*D+i];
    }
    dst[t*D+i] = sum + (side ? dst[t*D+i] : 0.f);
}

__global__ void prepare(float* rows, const float* weight, int pos, bool rope) {
    int i = threadIdx.x;
    float* row = rows + (blockIdx.y*gridDim.x + blockIdx.x)*128;
    float x = row[i];
    float v = x * rsqrtf(block_sum(x*x)/128 + 1e-6f) * weight[i];
    if (rope) {
        __shared__ float r[128];
        r[i] = v;
        __syncthreads();
        float theta = (pos + blockIdx.y)*powf(10000.f, -float(i%64)/64.f);
        v = v*cosf(theta) + (i < 64 ? -1.f : 1.f)*r[i^64]*sinf(theta);
    }
    row[i] = v;
}

// All 16 draft positions see each other and the committed target context.
// Four local layers use the most recent 4096 committed tokens. The final
// layer can see the full history. Use global scratch beyond the short path.
__global__ void attend_block(const float* q, const float* k, const float* v, int end, float* out,
                             float* scratch, bool local) {
    __shared__ float short_scores[Span];
    const int first = local ? max(0, end-Ring) : 0;
    end -= first;
    const int start = first % Ring;
    auto slot = [&](int j) {
        int p = start + j;
        return local && p >= Ring ? p-Ring : p;
    };
    float* a = end <= Span ? short_scores : scratch + size_t(blockIdx.y*24 + blockIdx.x)*end;
    int i = threadIdx.x, head = blockIdx.x, row = blockIdx.y;
    int offset = row*D + head*128;
    k += (head/3)*128;
    v += (head/3)*128;
    float peak = -INFINITY;
    for (int j = i/32; j < end; j += 4) {
        float dot = 0;
        for (int d = i%32; d < 128; d += 32) dot += q[offset+d]*k[size_t(slot(j))*KV+d];
        float score = warp_sum(dot)*rsqrtf(128.f);
        if (!(i%32)) a[j] = score;
        peak = fmaxf(peak, score);
    }
    __shared__ float peaks[4];
    if (!(i%32)) peaks[i/32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    float sum = 0;
    for (int j = i; j < end; j += 128) {
        a[j] = expf(a[j]-peak);
        sum += a[j];
    }
    float denom = block_sum(sum);
    float acc = 0;
    for (int j = 0; j < end; ++j) acc += a[j]*v[size_t(slot(j))*KV+i];
    out[offset+i] = acc/denom;
}

__global__ void swiglu(float* gate, const float* up) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = gate[i];
    gate[i] = (x*sigmoid(x))*up[i];
}

float bf16(uint16_t word) {
    uint32_t bits = uint32_t(word) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

struct Loader {
    Device& gpu;
    std::string file;
    strata::image::StFile info;

    Loader(Device& gpu, const std::string& path) : gpu(gpu), file(path) {
        auto error = strata::image::st_read_header(file, info);
        require(error.empty(), error);
    }

    std::vector<uint16_t> read(const std::string& name, std::vector<int64_t> shape) {
        auto it = info.tensors.find(name);
        require(it != info.tensors.end(), "missing TensorFold tensor " + name);
        const auto& t = it->second;
        size_t count = 1;
        for (auto v : shape) count *= v;
        require(t.dtype == "BF16" && t.shape == shape && t.end-t.begin == count*2 &&
                t.end <= INT64_MAX-info.data_start, "invalid TensorFold tensor " + name);
        std::vector<uint16_t> words(count);
        std::ifstream input(file, std::ios::binary);
        input.seekg(info.data_start + t.begin);
        require(bool(input.read(reinterpret_cast<char*>(words.data()), count*2)), "short read " + name);
        return words;
    }

    float* vector(const std::string& name, std::vector<int64_t> shape) {
        auto words = read(name, shape);
        std::vector<float> data(words.size());
        std::transform(words.begin(), words.end(), data.begin(), bf16);
        auto dst = gpu.alloc<float>(data.size(), data.data());
        check(cudaStreamSynchronize(gpu.stream));
        return dst;
    }

    Matrix matrix(const std::string& name, int in, int out) {
        auto words = read(name, {out, in});
        // GGUF Q4_0: signed extremum maps to -8, low/high nibbles
        // encode the first/second half of each group of 32.
        std::vector<Byte> packed(words.size()/32*18);
        for (size_t j = 0; j < words.size(); j += 32) {
            float x[32], peak = 0;
            for (int i = 0; i < 32; ++i) {
                x[i] = bf16(words[j+i]);
                if (!std::isfinite(x[i])) throw std::runtime_error("invalid draft weight");
                if (std::abs(x[i]) > std::abs(peak)) peak = x[i];
            }
            float scale = peak * -0.125f;
            float inv = scale ? 1.f/scale : 0.f;
            half d = __float2half(scale);
            auto dst = packed.data() + j/32*18;
            std::memcpy(dst, &d, 2);
            for (int i = 0; i < 16; ++i) {
                int lo = std::min(15, int(x[i]*inv + 8.5f));
                int hi = std::min(15, int(x[i+16]*inv + 8.5f));
                dst[2+i] = Byte(lo | hi << 4);
            }
        }
        auto dst = gpu.alloc<Byte>(packed.size(), packed.data());
        check(cudaStreamSynchronize(gpu.stream));
        return {in, out, dst, 2};
    }
};

struct BlockWeights {
    Matrix q, k, v, out, gate, up, down, dyn[2];
    float *qnorm, *knorm, *input, *post, *base[2], *keys, *values;
};

class TensorFold {
    cudaStream_t stream;
    Matrix fc, selector;
    std::array<BlockWeights,5> layers;
    std::vector<uint16_t> prev, next;
    std::vector<float> host_logits, host_rank;
    float *hidden_norm, *final_norm, *res, *x, *tmp, *q, *y, *dynamic, *gate, *up, *logits, *rank;
    Byte* quant;
    float* scratch = nullptr;

    void project4(const Matrix& w, const float* src, float* dst, int n) {
        native_quantize_q8_1(src, quant, n*w.in, 1, stream);
        for (int t = 0; t < n; t += 8)
            native_q4_0_mmvq(w.data, quant + t*native_q8_1_bytes(w.in), dst + t*w.out,
                              w.in, w.out, std::min(n-t, 8), stream);
    }

    void kv(BlockWeights& l, const float* src, int n, int pos, bool local) {
        // Only the four local layers use RoPE. Rotate with absolute
        // positions even if the storage wraps inside this batch.
        while (n > 0) {
            int slot = local ? pos % Ring : pos;
            int rows = local ? std::min(n, Ring-slot) : n;
            auto k = l.keys + size_t(slot)*KV;
            project4(l.k, src, k, rows);
            project4(l.v, src, l.values + size_t(slot)*KV, rows);
            prepare<<<dim3(8,rows),128,0,stream>>>(k, l.knorm, pos, local);
            n -= rows;
            src += rows*D;
            pos += rows;
        }
    }

public:
    float* features;
    TensorFold(Device& gpu, const std::string& path, int capacity, int depth, int context_limit)
        : stream(gpu.stream), host_logits(depth*Vocab), host_rank(depth*Rank) {
        const int span = context_limit + Block;
        if (span > Span) scratch = gpu.alloc<float>(size_t(Block)*24*span);
        Loader load(gpu, path);
        fc = load.matrix("fc.weight", Taps*D, D);
        selector = load.matrix("candidate_selector.hidden_projection.weight", D, Rank);
        // Only 32 candidate rows per position are needed here. Keep the two
        // full BF16 codebooks in system RAM to preserve VRAM for experts.
        prev = load.read("candidate_selector.predecessor_codebook", {Vocab,Rank});
        next = load.read("candidate_selector.successor_codebook", {Vocab,Rank});
        hidden_norm = load.vector("hidden_norm.weight", {D});
        final_norm = load.vector("norm.weight", {D});
        for (int i = 0; i < 5; ++i) {
            auto& l = layers[i];
            std::string p = "layers." + std::to_string(i) + ".";
            l.input = load.vector(p+"input_layernorm.weight", {D});
            l.post = load.vector(p+"post_attention_layernorm.weight", {D});
            l.qnorm = load.vector(p+"self_attn.q_norm.weight", {128});
            l.knorm = load.vector(p+"self_attn.k_norm.weight", {128});
            l.q = load.matrix(p+"self_attn.q_proj.weight", D, D);
            l.k = load.matrix(p+"self_attn.k_proj.weight", D, KV);
            l.v = load.matrix(p+"self_attn.v_proj.weight", D, KV);
            l.out = load.matrix(p+"self_attn.o_proj.weight", D, D);
            l.up = load.matrix(p+"mlp.up_proj.weight", D, FF);
            l.gate = load.matrix(p+"mlp.gate_proj.weight", D, FF);
            l.down = load.matrix(p+"mlp.down_proj.weight", FF, D);
            for (int side = 0; side < 2; ++side) {
                auto name = p + (side ? "mlp_conv." : "attention_conv.");
                l.base[side] = load.vector(name+"base_kernel", {2,4,D});
                l.dyn[side] = load.matrix(name+"kernel_projection.weight", D, Dyn);
            }
            const int slots = i == 4 ? span : std::min(span, Ring);
            l.keys = gpu.alloc<float>(size_t(slots)*KV);
            l.values = gpu.alloc<float>(size_t(slots)*KV);
        }
        int rows = std::max(capacity, Block);
        features = gpu.alloc<float>(capacity*Taps*D);
        quant = gpu.alloc<Byte>(rows*native_q8_1_bytes(Taps*D));
        res = gpu.alloc<float>(rows*D);
        x = gpu.alloc<float>(rows*D);
        tmp = gpu.alloc<float>(Block*D);
        q = gpu.alloc<float>(Block*D);
        y = gpu.alloc<float>(Block*D);
        dynamic = gpu.alloc<float>(Block*Dyn);
        gate = gpu.alloc<float>(Block*FF);
        up = gpu.alloc<float>(Block*FF);
        logits = gpu.alloc<float>(depth*Vocab);
        rank = gpu.alloc<float>(depth*Rank);
    }

    void commit(int pos, int n) {
        project4(fc, features, res, n);
        norm<<<n,256,0,stream>>>(res, hidden_norm, x);
        for (int i = 0; i < 5; ++i) kv(layers[i], x, n, pos, i != 4);
    }

    void propose(int anchor, int pos, const Embedding& embedding, const Matrix& head, int count, int* ids,
                 strata::poly::NemoChonk::DraftTree* tree, GpuPicks* picks) {
        const size_t row = embedding.stride;
        check(cudaMemcpyAsync(quant, embedding.data + row*anchor, row, cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(quant + row, embedding.data + row*Mask, row, cudaMemcpyHostToDevice, stream));
        for (int i = 2; i < Block; ++i)
            check(cudaMemcpyAsync(quant + i*row, quant + row, row, cudaMemcpyDeviceToDevice, stream));
        iq_dequant_f32(embedding.type, quant, Block*D, res, stream);
        dim3 grid(D/256, Block);
        for (int i = 0; i < 5; ++i) {
            auto& l = layers[i];
            norm<<<Block,256,0,stream>>>(res, l.input, x);
            project4(l.dyn[0], x, dynamic, Block);
            conv<<<grid,256,0,stream>>>(x, dynamic, l.base[0], tmp, 0);
            project4(l.q, tmp, q, Block);
            prepare<<<dim3(24,Block),128,0,stream>>>(q, l.qnorm, pos, i != 4);
            kv(l, tmp, Block, pos, i != 4);
            attend_block<<<dim3(24,Block),128,0,stream>>>(q, l.keys, l.values, pos+Block, x, scratch, i != 4);
            project4(l.out, x, y, Block);
            conv<<<grid,256,0,stream>>>(y, dynamic, l.base[0], res, 1);
            norm<<<Block,256,0,stream>>>(res, l.post, x);
            project4(l.dyn[1], x, dynamic, Block);
            conv<<<grid,256,0,stream>>>(x, dynamic, l.base[1], tmp, 0);
            project4(l.gate, tmp, gate, Block);
            project4(l.up, tmp, up, Block);
            swiglu<<<Block*FF/256,256,0,stream>>>(gate, up);
            project4(l.down, gate, y, Block);
            conv<<<grid,256,0,stream>>>(y, dynamic, l.base[1], res, 1);
        }
        norm<<<count,256,0,stream>>>(res+D, final_norm, x);
        project4(selector, x, rank, count);
        native_quantize_q8_1(x, quant, count*D, 1, stream);
        project_quantized(head, quant, logits, count, stream);
        check(cudaMemcpyAsync(host_rank.data(), rank, count*Rank*sizeof(float), cudaMemcpyDeviceToHost, stream));
        if (picks) picks->collect(logits, count, stream);
        else check(cudaMemcpyAsync(host_logits.data(), logits, count*Vocab*sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));

        // Each masked position has one shared shortlist. The transition
        // score inside it depends on the token at the parent node.
        auto shortlist = [&](int t) {
            const float* scores = host_logits.data() + t*Vocab;
            std::array<int,32> top;
            if (picks) {
                const Pick* row = picks->row(t);
                for (int j = 0; j < 32; ++j) {
                    top[j] = row[j].id;
                    host_logits[t*Vocab+top[j]] = row[j].score;
                }
                return top;
            }
            auto better = [&](int a, int b) { return scores[a] > scores[b]; };
            std::iota(top.begin(), top.end(), 0);
            std::make_heap(top.begin(), top.end(), better);
            for (int j = 32; j < Vocab; ++j) {
                if (!better(j, top[0])) continue;
                std::pop_heap(top.begin(), top.end(), better);
                top.back() = j;
                std::push_heap(top.begin(), top.end(), better);
            }
            return top;
        };
        auto transition = [&](int t, int from, int j) {
            float score = host_logits[t*Vocab+j];
            for (int k = 0; k < Rank; ++k)
                score += host_rank[t*Rank+k] * bf16(prev[from*Rank+k]) * bf16(next[j*Rank+k]);
            return score;
        };
        if (tree) {
            // Best-first expansion by cumulative log probability, inspired by
            // TensorFold's tree_draft.zig. One expansion per output slot.
            // Children can never outrank an unexpanded ancestor.
            constexpr int N = strata::poly::NemoChonk::max_depth;
            struct Candidate { float logp; int id, parent; };
            Candidate frontier[32*N];
            std::array<int,32> top[N];
            int levels[N+1]{}, used = 0, computed = 0;
            float prefix[N+1]{};
            for (int row = 0; row < count; ++row) {
                const int t = levels[row], from = row ? ids[row-1] : anchor;
                if (from != strata::poly::NemoChonk::eos) {
                    if (t == computed) top[computed++] = shortlist(t);
                    float peak = -INFINITY;
                    const int start = used;
                    for (int id : top[t]) {
                        float score = transition(t, from, id);
                        require(std::isfinite(score), "non-finite TensorFold tree score");
                        peak = std::max(peak, score);
                        frontier[used++] = {score, id, row};
                    }
                    float sum = 0;
                    for (int j = start; j < used; ++j) sum += std::exp(frontier[j].logp-peak);
                    float offset = prefix[row] - std::log(sum);
                    for (int j = start; j < used; ++j) frontier[j].logp = (frontier[j].logp-peak) + offset;
                }
                int best = 0;
                for (int j = 1; j < used; ++j)
                    if (frontier[j].logp > frontier[best].logp) best = j;
                auto chosen = frontier[best];
                frontier[best] = frontier[--used];
                ids[row] = chosen.id;
                tree->parent[row+1] = chosen.parent;
                levels[row+1] = levels[chosen.parent]+1;
                prefix[row+1] = chosen.logp;
                tree->branches += chosen.parent != row;
            }
            return;
        }
        for (int t = 0; t < count; ++t) {
            int pick = -1;
            float best = -INFINITY;
            for (int j : shortlist(t)) {
                float score = transition(t, anchor, j);
                if (score > best) { best = score; pick = j; }
            }
            require(pick >= 0 && std::isfinite(best), "non-finite TensorFold score");
            ids[t] = anchor = pick;
        }
    }
};
}  // namespace draft

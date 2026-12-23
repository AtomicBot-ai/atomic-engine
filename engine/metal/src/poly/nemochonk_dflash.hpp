// TensorFold Nano DFlash2, same weights, selector and chain as the CUDA
// worker in src/poly/nemochonk_dflash.cuh. Private to nemochonk.cpp.
namespace draft {
constexpr int Block = 16, KV = 1024, FF = 12288, Dyn = 1536, Taps = 5, Rank = 256;
constexpr int Mask = 999;
// Keep a full draft block beyond the local window. Rejected proposals
// must never overwrite a key needed by the next draft.
constexpr int Window = 4096, Ring = Window + Block;
constexpr int LayersTapped[Taps] = {0, 10, 19, 29, 39};

float bf16(uint16_t word) {
    uint32_t bits = uint32_t(word) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

struct Loader {
    Memory& gpu;
    std::string file;
    strata::image::StFile info;

    Loader(Memory& gpu, const std::string& path) : gpu(gpu), file(path) {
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
        auto dst = gpu.alloc<float>(data.size());
        std::memcpy(gpu::host_view(dst),data.data(),data.size()*sizeof(float));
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
            _Float16 d = _Float16(scale);
            auto dst = packed.data() + j/32*18;
            std::memcpy(dst, &d, 2);
            for (int i = 0; i < 16; ++i) {
                int lo = std::min(15, int(x[i]*inv + 8.5f));
                int hi = std::min(15, int(x[i+16]*inv + 8.5f));
                dst[2+i] = Byte(lo | hi << 4);
            }
        }
        auto dst = gpu.alloc<Byte>(packed.size());
        std::memcpy(gpu::host_view(dst),packed.data(),packed.size());
        return {in, out, dst, 2};
    }
};

struct BlockWeights {
    Matrix q, k, v, out, gate, up, down, dyn[2];
    float *qnorm, *knorm, *input, *post, *base[2], *keys, *values;
};

class TensorFold {
    gpu::Stream stream;
    Matrix fc, selector;
    std::array<BlockWeights,5> layers;
    std::vector<uint16_t> prev, next;
    float *hidden_norm, *final_norm, *res, *x, *tmp, *q, *y, *dynamic, *gate, *up, *logits, *rank;
    Byte* quant;
    Byte* input_rows;

    void run(const char* name, Args args, int gx, int gy = 1, int threads = 32) {
        nano_metal::launch(stream,name,args,gx,gy,threads);
    }

    void project4(const Matrix& w, const float* src, float* dst, int n) {
        native_quantize_q8_1(src, quant, n*w.in, 1, stream);
        // The verifier and output head keep their normal Q8_0 kernels.
        // Only the drafter's full Q4_0 blocks use this 16-position tile.
        if (w.type == 2 && n == 16 && w.out % 16 == 0) {
            run("nano_dproject16",{{w.data,quant,dst},w.in/32,w.out},w.out/16,1,64);
            return;
        }
        for (int t = 0; t < n; t += 8)
            native_mmvq(w.type,w.data, quant + t*native_q8_1_bytes(w.in), dst + t*w.out,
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
            run("nano_prepare",{{k,l.knorm},local ? 8 : -8,pos},8,rows);
            n -= rows;
            src += rows*D;
            pos += rows;
        }
    }

public:
    float* features;
    TensorFold(Memory& gpu, const std::string& path, int capacity, int depth, int context_limit)
        : stream(gpu.stream) {
        const int span = context_limit + Block;
        input_rows = gpu.alloc<Byte>(Block*EmbeddingRow);
        Loader load(gpu, path);
        fc = load.matrix("fc.weight", Taps*D, D);
        selector = load.matrix("candidate_selector.hidden_projection.weight", D, Rank);
        // Only 32 candidate rows per position are needed here. Keep both
        // selector tables in BF16 on the CPU.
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
        run("nano_dnorm",{{res,hidden_norm,x}},n);
        for (int i = 0; i < 5; ++i) kv(layers[i], x, n, pos, i != 4);
    }

    void propose(int anchor, int pos, const Byte* embedding, const Matrix& head, int count, int* ids) {
        auto rows = static_cast<Byte*>(gpu::host_view(input_rows));
        for (int i = 0; i < Block; ++i)
            std::memcpy(rows+i*EmbeddingRow,embedding+(i ? Mask : anchor)*EmbeddingRow,EmbeddingRow);
        run("nano_start",{{input_rows,res},1},D/256,Block,256);
        for (int i = 0; i < 5; ++i) {
            auto& l = layers[i];
            run("nano_dnorm",{{res,l.input,x}},Block);
            project4(l.dyn[0],x,dynamic,Block);
            run("nano_dconv",{{x,dynamic,l.base[0],tmp},0},D/256,Block,256);
            // All keys and values remain visible. In the last layer the
            // causal convolutions need only the anchor and requested prefix.
            const int rows = i == 4 ? count+1 : Block;
            project4(l.q,tmp,q,rows);
            run("nano_prepare",{{q,l.qnorm},i != 4 ? 24 : -24,pos},24,rows);
            kv(l,tmp,Block,pos,i != 4);
            run("nano_dattn",{{q,l.keys,l.values,x},i != 4,pos+Block},24,rows,256);
            project4(l.out,x,y,rows);
            run("nano_dconv",{{y,dynamic,l.base[0],res},1},D/256,rows,256);
            run("nano_dnorm",{{res,l.post,x}},rows);
            project4(l.dyn[1],x,dynamic,rows);
            run("nano_dconv",{{x,dynamic,l.base[1],tmp},0},D/256,rows,256);
            project4(l.gate,tmp,gate,rows);
            project4(l.up,tmp,up,rows);
            run("nano_swiglu",{{gate,up}},rows*FF/256,1,256);
            project4(l.down,gate,y,rows);
            run("nano_dconv",{{y,dynamic,l.base[1],res},1},D/256,rows,256);
        }
        run("nano_dnorm",{{res+D,final_norm,x}},count);
        project4(selector,x,rank,count);
        project4(head,x,logits,count);
        check(gpu::stream_synchronize(stream));
        auto host_logits = static_cast<const float*>(gpu::host_view(logits));
        auto host_rank = static_cast<const float*>(gpu::host_view(rank));
        // Each masked position has one shared shortlist. The transition
        // score inside it depends on the token at the parent node.
        auto shortlist = [&](int t) {
            const float* scores = host_logits + t*Vocab;
            std::array<int,32> top;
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

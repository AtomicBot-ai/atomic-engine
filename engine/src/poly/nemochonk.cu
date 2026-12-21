// Experimental single-sequence CUDA path for AtomicChat NemoChonk Nano.
// Math reference: ggml-org/llama.cpp, src/models/nemochonk.cpp (80ca635e13fe).
// The indexer retains every position up through 2048. Never extend this limit
// without implementing its sparse mask. Prefill uses exactly the decode step.
#include "nemochonk.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace strata::kernels;
using Byte = unsigned char;
constexpr int D = 3072, Vocab = strata::poly::NemoChonk::vocab, Layers = 40;
constexpr int Context = strata::poly::NemoChonk::context;
constexpr int Groups = 24, Key = 128, Value = 64, Steps = 3;
constexpr int Inner = Groups * Value, Channels = D + Steps * (D + Inner);
constexpr int Experts = 512, Top = 10, Latent = 768, Wide = 4096;
constexpr float Eps = 1e-5f;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

__device__ float warp_sum(float v) {
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

// All blocks using this reduction have a whole number of warps.
__device__ float block_sum(float v) {
    __shared__ float sums[32];
    int i = threadIdx.x;
    v = warp_sum(v);
    if (!(i % 32)) sums[i / 32] = v;
    __syncthreads();
    float result = warp_sum(i % 32 < blockDim.x / 32 ? sums[i % 32] : 0.f);
    __syncthreads();
    return result;
}

__global__ void start_streams(float* streams, const float* row) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    streams[i] = streams[D + i] = streams[2 * D + i] = row[i];
}

__global__ void read_norm(const float* streams, const float* read, const float* norm, float* x) {
    float sum = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float a = streams[i] * read[0] + streams[D+i] * read[1] + streams[2*D+i] * read[2];
        x[i] = a;
        sum += a * a;
    }
    float inv = rsqrtf(block_sum(sum) / D + Eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] *= inv * norm[i];
}

__global__ void write_streams(float* streams, const half* mix, const float* write,
                              const float* update, const float* extra) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    float a = streams[i], b = streams[D+i], c = streams[2*D+i];
    float u = update[i] + (extra ? extra[i] : 0.f);
    for (int j = 0; j < 3; ++j) {
        const half* m = mix + 3*j;
        streams[j*D+i] = a * __half2float(m[0]) + b * __half2float(m[1])
                       + c * __half2float(m[2]) + u * write[j];
    }
}

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// A causal four-tap convolution over the concatenated Q, three K and three V projections.
__global__ void convolve(float* qkv, float* history, const float* taps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float* h = history + i * 3;
    const float* w = taps + i * 4;
    float a = h[0]*w[0] + h[1]*w[1] + h[2]*w[2] + qkv[i]*w[3];
    h[0] = h[1];
    h[1] = h[2];
    h[2] = qkv[i];
    qkv[i] = a * sigmoid(a);
}

__global__ void normalize_keys(float* qkv) {
    float* p = qkv + blockIdx.x * Key + threadIdx.x;
    float x = *p;
    *p = x * rsqrtf(block_sum(x*x) + 1e-6f);
}

// One block owns a value row of a head's 64 x 128 recurrent state.
// Decay once per token, apply the three rank-one corrections in order,
// and only then read the updated state with the token's query.
__global__ void delta(float* state, const float* qkv, const float* alpha, const float* beta,
                      const float* a, const float* dt, float* gated) {
    int h = blockIdx.x / Value, k = threadIdx.x;
    int col = h * Key + k, idx = blockIdx.x * Key + k;
    float z = alpha[h] + dt[h];
    float softplus = fmaxf(z, 0.f) + log1pf(expf(-fabsf(z)));
    float s = state[idx] * expf(a[h] * softplus);
    for (int step = 0; step < Steps; ++step) {
        float key = qkv[D + step * D + col];
        float v = qkv[(1 + Steps) * D + step * Inner + blockIdx.x];
        float error = v - block_sum(s * key);
        s += key * (error * sigmoid(beta[step * Groups + h]));
    }
    state[idx] = s;
    float out = block_sum(s * qkv[col]) * rsqrtf(float(Key));
    if (!k) {
        float g = gated[blockIdx.x];
        gated[blockIdx.x] = out * (g * sigmoid(g));
    }
}

__global__ void norm_groups(float* gated, const float* norm) {
    int i = blockIdx.x * Value + threadIdx.x;
    float a = gated[i];
    gated[i] = a * rsqrtf(block_sum(a*a) / Value + Eps) * norm[i];
}

// 16 queries share one unrotated K/V head. One warp scores one position.
__global__ void attention(const float* q, const float* keys, const float* values, int n, float* result) {
    __shared__ float scores[Context];
    int t = threadIdx.x, head = blockIdx.x, lane = t % 32;
    for (int p = t / 32; p < n; p += 8) {
        float dot = 0;
        for (int i = lane; i < 256; i += 32) dot += q[head*256+i] * keys[p*256+i];
        dot = warp_sum(dot);
        if (!lane) scores[p] = dot / 16.f;
    }
    __syncthreads();
    __shared__ float peak;
    if (!t) {
        float m = scores[0];
        for (int p = 1; p < n; ++p) m = fmaxf(m, scores[p]);
        peak = m;
    }
    __syncthreads();
    float sum = 0;
    for (int p = t; p < n; p += 256) {
        scores[p] = expf(scores[p] - peak);
        sum += scores[p];
    }
    float denom = block_sum(sum);
    float a = 0;
    for (int p = 0; p < n; ++p) a += scores[p] * values[p*256+t];
    result[head*256+t] = a / denom;
}

__global__ void activate(float* x) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    float a = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
    x[i] = a * a;
}

__global__ void route(const float* x, const float* router, float* scores) {
    float a = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) a += x[i] * router[blockIdx.x*D+i];
    float p = sigmoid(block_sum(a));
    if (!threadIdx.x) scores[blockIdx.x] = p;
}

struct Weights { float p[Top]; };

__global__ void combine(const float* rows, Weights weights, const float* norm, float* latent) {
    int i = threadIdx.x;
    float a = 0;
    for (int j = 0; j < Top; ++j) a += weights.p[j] * rows[j*Latent+i];
    latent[i] = a * rsqrtf(block_sum(a*a) / Latent + Eps) * norm[i];
}

struct Device {
    cudaStream_t stream = nullptr;
    std::vector<void*> allocations;
    size_t available = 0;
    static constexpr size_t Reserve = size_t(1536) << 20;

    Device() {
        size_t free, total;
        check(cudaMemGetInfo(&free, &total));
        require(free > Reserve, "insufficient free VRAM");
        available = free - Reserve;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    Device(const Device&) = delete;
    ~Device() {
        cudaStreamSynchronize(stream);
        for (auto p : allocations) cudaFree(p);
        cudaStreamDestroy(stream);
    }

    template<class T> T* alloc(size_t count, const void* src = nullptr) {
        size_t bytes = count * sizeof(T);
        require(bytes <= available, "allocation would exceed the VRAM budget");
        T* p = nullptr;
        check(cudaMalloc(&p, bytes));
        allocations.push_back(p);
        available -= bytes;
        if (src) check(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream));
        else check(cudaMemsetAsync(p, 0, bytes, stream));
        return p;
    }
};

struct Matrix {
    int in = 0, out = 0;
    const Byte* data = nullptr;
};

struct ExpertBank {
    int type = 0;
    size_t stride = 0;
    const Byte* host = nullptr;
    const Byte* resident = nullptr;
};

struct Connection {
    const float *read = nullptr, *write = nullptr, *norm = nullptr;
    const half* mix = nullptr;
};

struct Layer {
    Connection attn, ffn;
    Matrix q, k, v, out, gate, alpha, beta;
    const float *conv = nullptr, *decay = nullptr, *dt = nullptr, *scale = nullptr;
    float *state = nullptr, *history = nullptr, *keys = nullptr, *values = nullptr;
    Matrix up, down, compress, expand;
    ExpertBank up_experts, down_experts;
    const float *router = nullptr, *shortcut = nullptr;
    std::array<float, Experts> bias{};
    const float *pre_norm = nullptr, *routed_norm = nullptr;
};

class Nano final : public strata::poly::NemoChonk {
    strata::GgufFile file;
    Device gpu;
    cudaStream_t stream = gpu.stream;
    std::array<Layer, Layers> layers{};
    Matrix head;
    const Byte* embedding = nullptr;
    const float *read_head = nullptr, *norm_head = nullptr;
    float *streams, *x, *skip, *qkv, *gated, *alpha, *beta, *update, *shared;
    float *scores, *latent, *hidden, *expert_out, *device_logits;
    std::vector<float> host_logits;
    Byte *quant, *stage;
    float expert_scale = 0;

    const strata::MetaValue& meta(const std::string& key) const {
        auto p = file.get("nemochonk." + key);
        require(p != nullptr, "missing nemochonk." + key);
        return *p;
    }

    void validate() {
        auto arch = file.get("general.architecture");
        require(arch && arch->s == "nemochonk", "expected a NemoChonk GGUF");
        const auto* eos_id = file.get("tokenizer.ggml.eos_token_id");
        const auto* pre = file.get("tokenizer.ggml.pre");
        require(eos_id && eos_id->u == eos && pre && pre->s == "tekken-num3", "unsupported Nano tokenizer");
        auto expect = [&](const char* key, int value) {
            require(meta(key).num() == value, std::string("unsupported nemochonk.") + key);
        };
        expect("block_count", Layers);
        expect("embedding_length", D);
        expect("vocab_size", Vocab);
        expect("hyper_connection.count", 3);
        expect("attention.head_count", 16);
        expect("attention.key_length", 256);
        expect("attention.value_length", 256);
        expect("ssm.group_count", Groups);
        expect("ssm.time_step_rank", Groups);
        expect("ssm.state_size", Key);
        expect("ssm.inner_size", Inner);
        expect("ssm.conv_kernel", 4);
        expect("expert_count", Experts);
        expect("expert_used_count", Top);
        expect("expert_shared_count", 1);
        expect("expert_weights_norm", 1);
        expect("expert_gating_func", 2);
        expect("moe_latent_size", Latent);
        expert_scale = float(meta("expert_weights_scale").num());
        require(std::isfinite(expert_scale) && expert_scale > 0 && meta("router_bias_space").s == "score",
                "unsupported routing");
        require(meta("attention.indexer.top_k").num() >= Context && meta("context_length").num() >= Context &&
                float(meta("attention.layer_norm_rms_epsilon").num()) == Eps &&
                !file.get("nemochonk.ssm.decay_min") && !file.get("nemochonk.nextn_predict_layers"),
                "unsupported attention, decay or draft configuration");
        for (auto key : {"attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length"}) {
            auto& field = meta(key);
            require((field.elem == strata::MetaType::I32 || field.elem == strata::MetaType::U32) && field.items.size() == Layers,
                    std::string("invalid layer array: ") + key);
        }
    }

    const strata::TensorInfo& tensor(const std::string& name, int a, int b, int c, int type) const {
        auto t = file.find(name);
        require(t != nullptr, "missing " + name);
        auto dim = [&](size_t i) { return i < t->shape.size() ? t->shape[i] : uint64_t(1); };
        size_t bytes = strata::tensor_payload_bytes(*t);
        size_t span = file.file_size() - file.data_start();
        require(dim(0) == a && dim(1) == b && dim(2) == c && dim(3) == 1 &&
                (type < 0 || t->type == type) && bytes && t->offset <= span && bytes <= span - t->offset,
                "bad shape, type or payload for " + name);
        return *t;
    }
    const float* vector_f32(const std::string& name, int a, int b = 1) {
        auto& t = tensor(name, a, b, 1, 0);
        return gpu.alloc<float>(size_t(a)*b, file.tensor_data(t));
    }
    Matrix matrix(const std::string& name, int in, int out) {
        auto& t = tensor(name, in, out, 1, 8);
        return {in, out, gpu.alloc<Byte>(strata::tensor_payload_bytes(t), file.tensor_data(t))};
    }
    ExpertBank bank(const std::string& name, int in, int out) {
        auto& t = tensor(name, in, out, Experts, -1);
        require(t.type == 16 || t.type == 17 || t.type == 21 || t.type == 22,
                "expected IQ2_XXS, IQ2_XS, IQ2_S or IQ3_S experts in " + name);
        return {int(t.type), strata::tensor_payload_bytes(t) / Experts, file.tensor_data(t)};
    }

    void load(int i) {
        Layer& l = layers[i];
        std::string prefix = "blk." + std::to_string(i) + ".";
        auto connection = [&](std::string kind) {
            std::string hc = prefix + "hc_" + kind;
            auto& mix = tensor(hc + "_mix.weight", 3, 3, 1, 1);
            return Connection{vector_f32(hc + "_read.weight", 3), vector_f32(hc + "_write.weight", 3),
                              vector_f32(prefix + kind + "_norm.weight", D), gpu.alloc<half>(9, file.tensor_data(mix))};
        };
        l.attn = connection("attn");
        auto kv = meta("attention.head_count_kv").items[i].u;
        require(kv <= 1, "invalid KV head count");
        l.q = matrix(prefix + "attn_q.weight", D, kv ? 4096 : D);
        l.k = matrix(prefix + "attn_k.weight", D, kv ? 256 : Steps*D);
        l.v = matrix(prefix + "attn_v.weight", D, kv ? 256 : Steps*Inner);
        l.out = matrix(prefix + "attn_output.weight", kv ? 4096 : Inner, D);
        if (kv) {
            l.keys = gpu.alloc<float>(Context*256);
            l.values = gpu.alloc<float>(Context*256);
        } else {
            l.gate = matrix(prefix + "attn_gate.weight", D, Inner);
            l.alpha = matrix(prefix + "ssm_alpha.weight", D, Groups);
            l.beta = matrix(prefix + "ssm_beta.weight", D, Groups*Steps);
            l.conv = vector_f32(prefix + "ssm_conv1d.weight", 4, Channels);
            l.decay = vector_f32(prefix + "ssm_a.weight", Groups);
            l.dt = vector_f32(prefix + "ssm_dt.bias", Groups);
            l.scale = vector_f32(prefix + "ssm_norm.weight", Inner);
            l.history = gpu.alloc<float>(3*Channels);
            l.state = gpu.alloc<float>(Inner*Key);
        }
        auto dense = meta("feed_forward_length").items[i].u;
        auto expert = meta("expert_feed_forward_length").items[i].u;
        if (!dense && !expert) return;
        require((dense == 12288 && !expert) || (!dense && expert == Wide), "invalid feed-forward widths");
        l.ffn = connection("ffn");
        if (dense) {
            l.up = matrix(prefix + "ffn_up.weight", D, 12288);
            l.down = matrix(prefix + "ffn_down.weight", 12288, D);
            return;
        }
        l.shortcut = vector_f32(prefix + "hc_moe_read.weight", 3);
        l.pre_norm = vector_f32(prefix + "ffn_pre_exp_norm.weight", D);
        l.router = vector_f32(prefix + "ffn_gate_inp.weight", D, Experts);
        auto& bias = tensor(prefix + "exp_probs_b.bias", Experts, 1, 1, 0);
        std::memcpy(l.bias.data(), file.tensor_data(bias), sizeof(float)*Experts);
        l.compress = matrix(prefix + "ffn_latent_down.weight", D, Latent);
        l.expand = matrix(prefix + "ffn_latent_up.weight", Latent, D);
        l.routed_norm = vector_f32(prefix + "ffn_routed_norm.weight", Latent);
        l.up_experts = bank(prefix + "ffn_up_exps.weight", Latent, Wide);
        l.down_experts = bank(prefix + "ffn_down_exps.weight", Wide, Latent);
        l.up = matrix(prefix + "ffn_up_shexp.weight", D, Wide);
        l.down = matrix(prefix + "ffn_down_shexp.weight", Wide, D);
    }

    void place_experts() {
        size_t max_stride = 0;
        for (const auto& l : layers)
            max_stride = std::max({max_stride, l.up_experts.stride, l.down_experts.stride});
        require(max_stride > 0, "no routed layers");
        stage = gpu.alloc<Byte>(Top*max_stride);
        // On Windows a large upload out of the mapped view can keep most of
        // the GPU weights in the process working set as well. If the file
        // exceeds available RAM, read resident banks into a reusable buffer.
        // Leave the untouched expert ranges mapped for demand paging.
        std::ifstream reader;
        std::vector<char> buffer;
#ifdef _WIN32
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        if (!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys < file.file_size()) {
            reader.open(file.path(), std::ios::binary);
            require(reader.is_open(), "cannot open Nano expert stream");
            buffer.resize(8 << 20);
            std::fprintf(stderr, "NemoChonk: buffered expert upload (8 MiB)\n");
        }
#endif
        size_t cached = 0, mapped = 0;
        for (auto& l : layers) {
            for (auto bank : {&l.up_experts, &l.down_experts}) {
                size_t bytes = bank->stride * Experts;
                if (!bytes) continue;
                if (bytes <= gpu.available) {
                    if (buffer.empty()) {
                        bank->resident = gpu.alloc<Byte>(bytes, bank->host);
                    } else {
                        Byte* dst = gpu.alloc<Byte>(bytes);
                        reader.seekg(bank->host - file.mapped_base());
                        for (size_t offset = 0; offset < bytes; offset += buffer.size()) {
                            size_t n = std::min(buffer.size(), bytes - offset);
                            if (!reader.read(buffer.data(), n))
                                throw std::runtime_error("short read of Nano expert weights");
                            check(cudaMemcpyAsync(dst + offset, buffer.data(), n, cudaMemcpyHostToDevice, stream));
                            check(cudaStreamSynchronize(stream));
                        }
                        bank->resident = dst;
                    }
                    cached += bytes;
                } else mapped += bytes;
            }
        }
        check(cudaStreamSynchronize(stream));
        std::fprintf(stderr, "NemoChonk CUDA: expert weights %zu MiB resident, %zu MiB mapped\n",
                     cached >> 20, mapped >> 20);
    }

    void project(const Matrix& w, const float* src, float* dst) {
        native_quantize_q8_1(src, quant, w.in, 1, stream);
        native_q8_0_mmvq(w.data, quant, dst, w.in, w.out, 1, stream);
    }

    void attend(const Layer& l, int pos) {
        project(l.q, x, qkv);
        if (l.keys) {
            project(l.k, x, l.keys + 256*pos);
            project(l.v, x, l.values + 256*pos);
            attention<<<16,256,0,stream>>>(qkv, l.keys, l.values, pos+1, gated);
        } else {
            project(l.k, x, qkv + D);
            project(l.v, x, qkv + D*(Steps+1));
            project(l.gate, x, gated);
            project(l.alpha, x, alpha);
            project(l.beta, x, beta);
            convolve<<<Channels/256,256,0,stream>>>(qkv, l.history, l.conv);
            normalize_keys<<<Groups*(1+Steps),Key,0,stream>>>(qkv);
            delta<<<Inner,Key,0,stream>>>(l.state, qkv, alpha, beta, l.decay, l.dt, gated);
            norm_groups<<<Groups,Value,0,stream>>>(gated, l.scale);
        }
        project(l.out, gated, update);
    }

    // Only the selected rows cross PCIe. Both projections reuse the staging
    // area in stream order, with a separate activation column on the way down.
    void experts(const ExpertBank& bank, const int* ids, bool down) {
        const int in = down ? Wide : Latent, out = down ? Latent : Wide;
        quantize_q8_1_rows(down ? hidden : latent, down ? Top : 1, in, quant, stream);
        MmvqSlots slots{};
        for (int j = 0; j < Top; ++j) {
            size_t offset = ids[j] * bank.stride;
            if (bank.resident) slots.w[j] = bank.resident + offset;
            else {
                Byte* dst = stage + j*bank.stride;
                check(cudaMemcpyAsync(dst, bank.host + offset, bank.stride, cudaMemcpyHostToDevice, stream));
                slots.w[j] = dst;
            }
            slots.x[j] = quant + (down ? j * native_q8_1_bytes(in) : 0);
            slots.y[j] = (down ? expert_out : hidden) + j*out;
        }
        require(native_mmvq_slots(bank.type, slots, Top, in, out, stream), "unsupported expert product");
    }

    void moe(const Layer& l) {
        // Use the pre-attention shortcut for routing and the latent branch.
        // Bias affects selection only, the mixture uses the original sigmoid.
        route<<<Experts,256,0,stream>>>(skip, l.router, scores);
        std::array<float, Experts> p;
        check(cudaMemcpyAsync(p.data(), scores, sizeof(p), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        project(l.compress, skip, latent);
        std::array<int, Experts> ids;
        std::iota(ids.begin(), ids.end(), 0);
        for (int i = 0; i < Experts; ++i)
            require(std::isfinite(p[i] + l.bias[i]), "non-finite expert score");
        std::partial_sort(ids.begin(), ids.begin()+Top, ids.end(), [&](int a, int b) {
            float x = p[a] + l.bias[a], y = p[b] + l.bias[b];
            return x == y ? a < b : x > y;
        });
        Weights weights;
        float sum = 0;
        for (int j = 0; j < Top; ++j) sum += p[ids[j]];
        for (int j = 0; j < Top; ++j)
            weights.p[j] = expert_scale * p[ids[j]] / std::max(sum, 6.103515625e-5f);
        experts(l.up_experts, ids.data(), false);
        activate<<<Top*Wide/256,256,0,stream>>>(hidden);
        experts(l.down_experts, ids.data(), true);
        combine<<<1,Latent,0,stream>>>(expert_out, weights, l.routed_norm, latent);
        project(l.expand, latent, update);
    }

public:
    explicit Nano(const std::string& path) : file(path), host_logits(Vocab) {
        validate();
        embedding = file.tensor_data(tensor("token_embd.weight", D, Vocab, 1, 8));
        head = matrix("output.weight", D, Vocab);
        norm_head = vector_f32("output_norm.weight", D);
        read_head = vector_f32("hc_head_read.weight", 3);
        for (int i = 0; i < Layers; ++i) load(i);
        streams = gpu.alloc<float>(3*D);
        x = gpu.alloc<float>(D);
        skip = gpu.alloc<float>(D);
        qkv = gpu.alloc<float>(Channels);
        gated = gpu.alloc<float>(4096);
        alpha = gpu.alloc<float>(Groups);
        beta = gpu.alloc<float>(Groups*Steps);
        update = gpu.alloc<float>(D);
        shared = gpu.alloc<float>(D);
        scores = gpu.alloc<float>(Experts);
        latent = gpu.alloc<float>(Latent);
        hidden = gpu.alloc<float>(Top*Wide);
        expert_out = gpu.alloc<float>(Top*Latent);
        device_logits = gpu.alloc<float>(Vocab);
        quant = gpu.alloc<Byte>(Top*native_q8_1_bytes(Wide));
        place_experts();
    }

    void reset() override {
        // MQA only reads rows 0..pos, which the new request overwrites before use.
        for (const auto& l : layers) {
            if (!l.state) continue;
            check(cudaMemsetAsync(l.state, 0, Inner*Key*sizeof(float), stream));
            check(cudaMemsetAsync(l.history, 0, 3*Channels*sizeof(float), stream));
        }
    }

    void step(int id, int pos) override {
        require(id >= 0 && id < Vocab && pos >= 0 && pos < Context, "token or position out of range");
        constexpr size_t row = D / 32 * 34;
        check(cudaMemcpyAsync(quant, embedding + id*row, row, cudaMemcpyHostToDevice, stream));
        iq_dequant_f32(8, quant, D, x, stream);
        start_streams<<<D/256,256,0,stream>>>(streams, x);
        for (const auto& l : layers) {
            const auto& a = l.attn;
            read_norm<<<1,256,0,stream>>>(streams, a.read, a.norm, x);
            if (l.shortcut) read_norm<<<1,256,0,stream>>>(streams, l.shortcut, l.pre_norm, skip);
            attend(l, pos);
            write_streams<<<D/256,256,0,stream>>>(streams, a.mix, a.write, update, nullptr);
            const auto& f = l.ffn;
            if (!f.read) continue;
            read_norm<<<1,256,0,stream>>>(streams, f.read, f.norm, x);
            project(l.up, x, hidden);
            activate<<<l.up.out/256,256,0,stream>>>(hidden);
            project(l.down, hidden, shared);
            if (l.shortcut) moe(l);
            write_streams<<<D/256,256,0,stream>>>(streams, f.mix, f.write, shared, l.shortcut ? update : nullptr);
        }
        check(cudaGetLastError());
    }

    const float* logits() override {
        read_norm<<<1,256,0,stream>>>(streams, read_head, norm_head, x);
        project(head, x, device_logits);
        check(cudaMemcpyAsync(host_logits.data(), device_logits, Vocab*sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (float v : host_logits) if (!std::isfinite(v)) throw std::runtime_error("non-finite output");
        return host_logits.data();
    }
};

}  // namespace

std::unique_ptr<strata::poly::NemoChonk> strata::poly::NemoChonk::open(const std::string& path) {
    return std::make_unique<Nano>(path);
}

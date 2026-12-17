#import "Inkling.h"
#import <TargetConditionals.h>
#include "llama-atomic.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#ifdef ATOMIC_QWEN4_CHAT
#include "QwenMetrics.h"
#endif

@implementation Inkling {
    ggml_backend_dev_t _devices[2];
    llama_model *_model;
    llama_context *_context;
#ifdef ATOMIC_QWEN4_CHAT
    llama_sampler_seq_config _graphSampler;
    NSString *_testQuestion, *_testAnswer;
    std::vector<llama_token> _evaluated;
    bool _startedTest;
#endif
}

- (NSString *)loadFromPath:(NSString *)path {
    static dispatch_once_t once;
    dispatch_once(&once, ^{ llama_backend_init(); });
    _devices[0] = ggml_backend_dev_by_name("MTL0");
    if (!_devices[0]) return @"Metal is unavailable";
    if (![NSFileManager.defaultManager isReadableFileAtPath:path]) return @"Cannot read the model file in Documents";
    auto params = llama_model_default_params();
    params.devices = _devices;
    params.memory_budget_size = size_t{4096} << 20;
    params.n_gpu_layers = -1;
#ifdef ATOMIC_QWEN4_CHAT
    NSUserDefaults *options = NSUserDefaults.standardUserDefaults;
    const bool mobile = [options boolForKey:@"QwenChatProfile"];
    if (mobile) {
        params.n_gpu_layers = -2;
        const NSInteger mib = [options integerForKey:@"QwenBudgetMiB"];
        if (mib && (mib < 4096 || mib > 6144)) return @"Budget must be between 4096 and 6144 MiB";
        if (mib) params.memory_budget_size = size_t(mib) << 20;
    }
#endif
    _model = llama_model_load_from_file(path.fileSystemRepresentation, params);
    if (!_model) return @"Could not load the model";

    auto ctx = llama_context_default_params();
    ctx.n_ctx = ctx.n_batch = 1024;
#ifdef ATOMIC_QWEN4_CHAT
    // Larger prompt groups can reuse a routed expert across more tokens.
    ctx.n_ubatch = mobile ? 64 : 32;
    if (mobile) {
        ctx.n_ctx = ctx.n_batch = 2048;
        const NSInteger width = [options integerForKey:@"QwenMicrobatch"];
        if (width == 128 || width == 256) ctx.n_ubatch = uint32_t(width);
    }
#else
    ctx.n_ubatch = 256;
#endif
    ctx.n_seq_max = 1;
    ctx.n_threads = ctx.n_threads_batch = 8;
    ctx.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    ctx.type_k = ctx.type_v = GGML_TYPE_Q4_0;
#if defined(ATOMIC_QWEN4_CHAT) && !TARGET_OS_SIMULATOR
    // The simulator lacks Metal argmax. On device the chain can fall back to
    // host sampling. Only one row per batch needs an output in this app.
    _graphSampler.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(_graphSampler.sampler, llama_sampler_init_greedy());
    ctx.samplers = &_graphSampler;
    ctx.n_samplers = 1;
    ctx.n_outputs_max = ctx.n_outputs_max_per_seq = 1;
#endif
    _context = llama_init_from_model(_model, ctx);
#ifdef ATOMIC_QWEN4_CHAT
    if (!_context && ctx.samplers) {
        ctx.samplers = nullptr;
        ctx.n_samplers = 0;
        ctx.n_outputs_max = ctx.n_outputs_max_per_seq = 0;
        llama_sampler_free(_graphSampler.sampler);
        _graphSampler.sampler = nullptr;
        _context = llama_init_from_model(_model, ctx);
    }
    // Retry before any prompt is submitted, keeping the same model and budget.
    if (!_context && ctx.n_ubatch > 8) {
        NSLog(@"Qwen4 could not initialize with %u tokens per microbatch. Retrying with 8.", ctx.n_ubatch);
        ctx.n_ubatch = 8;
        _context = llama_init_from_model(_model, ctx);
    }
#endif
    return _context ? nil : @"Could not create the model context";
}

- (void)dealloc {
    if (_context) llama_free(_context);
#ifdef ATOMIC_QWEN4_CHAT
    if (_graphSampler.sampler) llama_sampler_free(_graphSampler.sampler);
#endif
    if (_model) llama_model_free(_model);
}

static bool add(llama_batch_ext *batch, llama_token tok, llama_pos pos, bool logits) {
    int i = llama_batch_ext_add_token(batch, 0, tok);
    if (i < 0) return false;
    llama_batch_ext_set_pos(batch, i, &pos);
    llama_batch_ext_set_output_logits(batch, i, logits);
    return true;
}

- (NSString *)replyTo:(NSString *)message
                since:(NSTimeInterval)start
               update:(void (^)(NSString *, NSString *))update {
    const llama_vocab *vocab = llama_model_get_vocab(_model);
    const int capacity = llama_n_ctx(_context);
    std::vector<llama_token> tokens(capacity);
    int count = 0;
    auto append = [&](NSString *s, bool special) {
        NSData *data = [s dataUsingEncoding:NSUTF8StringEncoding];
        if (!data || data.length > INT32_MAX) return false;
        int n = llama_tokenize(vocab, (const char *)data.bytes, (int)data.length, tokens.data() + count,
                               capacity - count, count == 0, special);
        if (n < 0) return false;
        count += n;
        return true;
    };
    // Parse role markers only in fixed template fragments.
#ifdef ATOMIC_QWEN4_CHAT
    // Qwen4-35B-A3B.jinja, reasoning_effort=off, no tools.
    NSUserDefaults *options = NSUserDefaults.standardUserDefaults;
    const bool measure = [options boolForKey:@"QwenMeasurePrompt"];
    const bool mobile = [options boolForKey:@"QwenChatProfile"];
    const bool follow = _testQuestion && _testAnswer && [message isEqualToString:[options stringForKey:@"QwenFollowUp"]];
    const bool remember = mobile && !_startedTest && [options stringForKey:@"QwenFollowUp"].length &&
        [message isEqualToString:[options stringForKey:@"SmokePrompt"]];
    _startedTest = true;
    NSString *prefix = @"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n";
    NSString *suffix = @"<|im_end|>\n<|im_start|>assistant\n<think></think>";
    if (follow) {
        if (!append(prefix, true) || !append(_testQuestion, false) || !append(suffix, true) ||
            !append(_testAnswer, false)) return @"The test conversation exceeds the context limit";
        prefix = @"<|im_end|>\n<|im_start|>user\n";
    }
    _testQuestion = _testAnswer = nil;
#else
    NSString *prefix = @"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>";
    NSString *suffix = @"<|end_message|><|message_model|><|content_text|>";
#endif
    if (!append(prefix, true) || !append(message, false)) return capacity == 2048 ?
        @"Your message exceeds the 2,048-token context limit" : @"Your message exceeds the 1,024-token context limit";
    int endIndex = count;
    if (!append(suffix, true) || count >= capacity) {
        return @"Shorten your message to leave room for a reply";
    }
#ifdef ATOMIC_QWEN4_CHAT
    int reused = 0;
    // Retain a whole live sequence only on a strict token extension. No
    // partial KV truncation or rewind of the model's recurrent/index state.
    if (follow && [options boolForKey:@"QwenReuse"] && !_evaluated.empty() &&
        _evaluated.size() < size_t(count) && std::equal(_evaluated.begin(), _evaluated.end(), tokens.begin()) &&
        llama_memory_seq_pos_max(llama_get_memory(_context), 0) == llama_pos(_evaluated.size() - 1)) {
        reused = int(_evaluated.size());
    }
    _evaluated.clear();
    if (measure) fprintf(stderr, "Qwen4 input total=%d reused=%d\n", count, reused);
    if (!reused) llama_memory_clear(llama_get_memory(_context), false);
#else
    llama_memory_clear(llama_get_memory(_context), false);
#endif
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(_context), llama_batch_ext_free);
    if (!batch) return @"Could not prepare the prompt";
#ifdef ATOMIC_QWEN4_CHAT
    QwenMetrics stats(_context, measure, [options boolForKey:@"QwenProfile"]);
    if (mobile) {
        const int slice = int(llama_n_ubatch(_context));
        for (int begin = reused; begin < count; begin += slice) {
            for (int i = begin; i < std::min(count, begin + slice); ++i) {
                if (!add(batch.get(), tokens[i], i, i + 1 == count)) return @"Could not prepare the prompt";
            }
            if (llama_process(_context, LLAMA_PROCESS_TYPE_DECODE, batch.get())) return @"Could not process the prompt";
            llama_batch_ext_clear(batch.get());
        }
    } else
#endif
    {
        for (int i = 0; i < count; ++i) {
            if (!add(batch.get(), tokens[i], i, i + 1 == count)) return @"Could not prepare the prompt";
        }
        if (llama_process(_context, LLAMA_PROCESS_TYPE_DECODE, batch.get())) return @"Could not process the prompt";
    }

    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    std::string bytes;
    NSString *answer = @"";
    NSTimeInterval first = 0;
    int limit = std::min(128, capacity - count);
#ifdef ATOMIC_QWEN4_CHAT
    if (remember) _evaluated.assign(tokens.begin(), tokens.begin() + count);
    const NSInteger maxOutput = [options integerForKey:@"QwenOutput"];
    if (maxOutput > 0 && maxOutput < limit) limit = int(maxOutput);
#endif
    for (int i = 0; i < limit; ++i) {
        llama_token tok = llama_sampler_sample(sampler.get(), _context, -1);
#ifdef ATOMIC_QWEN4_CHAT
        if (measure && i == 0) {
            stats.snapshot("prompt", count - reused);
            fprintf(stderr, "Qwen4 graph token=%d\n", llama_get_sampled_token_ith(_context, -1) != LLAMA_TOKEN_NULL);
        }
#endif
        if (tok == tokens[endIndex] || llama_vocab_is_eog(vocab, tok) ||
            (llama_vocab_get_attr(vocab, tok) & LLAMA_TOKEN_ATTR_CONTROL)) {
#ifdef ATOMIC_QWEN4_CHAT
            if (measure && i > 0) stats.snapshot("decode", i);
            if (remember && i > 0) { _testQuestion = [message copy]; _testAnswer = answer; }
#endif
            return i == 0 ? @"The model returned an empty reply" : nil;
        }
        NSTimeInterval now = NSProcessInfo.processInfo.systemUptime;
        if (i == 0) first = now;
        char local[256];
        int size = llama_token_to_piece(vocab, tok, local, sizeof(local), 0, false);
        if (size < 0) {
            std::vector<char> piece(-size);
            size = llama_token_to_piece(vocab, tok, piece.data(), piece.size(), 0, false);
            if (size < 0) return @"Could not read the token";
            bytes.append(piece.data(), size);
        } else {
            bytes.append(local, size);
        }
        // A UTF-8 character can span multiple tokens.
        NSString *decoded = [[NSString alloc] initWithBytes:bytes.data() length:bytes.size() encoding:NSUTF8StringEncoding];
        if (decoded) answer = decoded;
        NSString *rate = i && now > first ? [NSString stringWithFormat:@"%.2f tok/s", i / (now - first)] : @"— tok/s";
        NSString *metrics = [NSString stringWithFormat:@"%@   ·   TTFT %.2f s   ·   %d %@", rate, first - start, i + 1, i == 0 ? @"token" : @"tokens"];
        update(answer, metrics);
        if (i + 1 == limit) {
#ifdef ATOMIC_QWEN4_CHAT
            if (measure) stats.snapshot("decode", i);
            if (remember) { _testQuestion = [message copy]; _testAnswer = answer; }
#endif
            return @"Reply length limit reached";
        }
        llama_batch_ext_clear(batch.get());
        if (!add(batch.get(), tok, count + i, true) ||
            llama_process(_context, LLAMA_PROCESS_TYPE_DECODE, batch.get())) return @"Could not generate the reply";
#ifdef ATOMIC_QWEN4_CHAT
        if (remember) _evaluated.push_back(tok);
#endif
    }
    return nil;
}
@end

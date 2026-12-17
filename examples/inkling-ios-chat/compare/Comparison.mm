#import "Inkling.h"
#import <mach/mach.h>
#import <os/proc.h>
#include <exception>
#ifdef ATOMIC_COMPARE_MILLIE
#import "Session.h"
#else
#import "AtomicInkling.h"
#endif

// Use the same UI and timers as Qwen4Chat, with exactly one external runtime.
@implementation Inkling {
#ifdef ATOMIC_COMPARE_MILLIE
    MillieFlashSession *_model;
#else
    AtomicInklingRuntime *_model;
#endif
    NSMutableArray *_turns;
}

- (NSString *)loadFromPath:(NSString *)path {
    _turns = [NSMutableArray array];
    try {
#ifdef ATOMIC_COMPARE_MILLIE
        NSURL *dir = [NSURL fileURLWithPath:path.stringByDeletingLastPathComponent isDirectory:YES];
        NSURL *entry = [dir URLByAppendingPathComponent:@"Millie-Qwen4-35B-A3B-Q4-00001-of-00008.gguf"];
        NSBundle *bundle = [NSBundle bundleForClass:MillieFlashSession.class];
        NSURL *profile = [bundle URLForResource:@"metal-profile" withExtension:@"json"];
        NSURL *cache = [NSFileManager.defaultManager URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject;
        cache = [cache URLByAppendingPathComponent:@"Qwen4Comparison" isDirectory:YES];
        NSError *error = nil;
        if (![NSFileManager.defaultManager createDirectoryAtURL:cache withIntermediateDirectories:YES
                                                   attributes:nil error:&error]) return error.localizedDescription;
        const BOOL noDraft = [NSUserDefaults.standardUserDefaults boolForKey:@"QwenNoDraft"];
        NSURL *draft = noDraft ? nil : [dir URLByAppendingPathComponent:@"radix-q8.gguf"];
        if (noDraft) {
            unsetenv("DF_MODEL");
            fprintf(stderr, "Millie draft disabled\n");
        }
        _model = [[MillieFlashSession alloc] initWithPath:entry.path profile:profile cache:cache
                               hyperconnectionPrecision:@"q8" draftModel:draft];
        return _model ? nil : @"Could not load Millie";
#else
        _model = [AtomicInklingRuntime new];
        return [_model loadQwen4FromPath:path];
#endif
    } catch (const std::exception &e) {
        return @(e.what());
    }
}

- (NSString *)replyTo:(NSString *)question
                since:(NSTimeInterval)start
               update:(void (^)(NSString *, NSString *))update {
    NSUserDefaults *settings = NSUserDefaults.standardUserDefaults;
    NSInteger limit = [settings integerForKey:@"QwenOutput"];
    if (limit < 1 || limit > 128) limit = 128;
    const BOOL follow = [settings stringForKey:@"QwenFollowUp"].length > 0;
    const BOOL smoke = [settings stringForKey:@"SmokePrompt"].length > 0;
    if (!follow || _turns.count >= 4) [_turns removeAllObjects];
    __block NSTimeInterval first = 0, last = 0;
    __block NSString *answer = @"";
    __block NSInteger n = 0;
    NSString *(^metrics)(void) = ^NSString *{
        const double rate = first && last > first ? (n - 1) / (last - first) : 0;
        return [NSString stringWithFormat:@"%.2f tok/s   ·   TTFT %.2f s   ·   %ld tokens",
                rate, first ? first - start : 0, (long)n];
    };
    try {
#ifdef ATOMIC_COMPARE_MILLIE
        [_turns addObject:@{@"role": @"user", @"text": question}];
        NSDictionary *request = @{
            @"promptTemplate": @{@"systemPrompt": @"", @"thinkingBudgetTokens": @0, @"reasoningEffort": @"off"},
            @"messages": [_turns copy], @"toolSchemas": @[], @"cacheTurn": @YES, @"streamThinking": @NO,
            @"conversationId": follow ? @"qwen-comparison" : @"", @"cacheMode": follow ? @"auto" : @"off",
            @"max_tokens": @(limit), @"seed": @17, @"temperature": @0, @"top_k": @1,
            @"top_p": @1, @"presence_penalty": @0
        };
        NSDictionary *stats = [_model reply:request delta:^(NSString *delta) {
            if (!delta.length) return;
            last = NSProcessInfo.processInfo.systemUptime;
            if (!first) first = last;
            answer = [answer stringByAppendingString:delta];
            update(answer, @"Generating…");
        }];
        n = [stats[@"visibleTokens"] integerValue];
        if (smoke) {
            NSData *json = [NSJSONSerialization dataWithJSONObject:stats options:0 error:nil];
            if (json) fprintf(stderr, "Millie stats %.*s\n", (int)json.length, (const char *)json.bytes);
        }
        if (![stats[@"completed"] boolValue] || n == 0) return @"Incomplete Millie reply";
        [_turns addObject:@{@"role": @"assistant", @"text": answer}];
#else
        if (!_turns.count) [_turns addObject:@{@"role": @"system", @"content": @""}];
        [_turns addObject:@{@"role": @"user", @"content": question}];
        NSString *error = [_model generate:_turns limit:limit thinking:NO cancelled:^BOOL { return NO; }
                                update:^(NSString *text, NSInteger tokens, BOOL limited) {
            last = NSProcessInfo.processInfo.systemUptime;
            if (!first) first = last;
            n = tokens;
            answer = text;
            update(text, metrics());
        }];
        if (error) return error;
        [_turns addObject:@{@"role": @"assistant", @"content": answer}];
#endif
    } catch (const std::exception &e) {
        return @(e.what());
    }
    if (smoke) {
        task_vm_info_data_t vm{};
        mach_msg_type_number_t size = TASK_VM_INFO_COUNT;
        task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &size);
        fprintf(stderr, "Qwen4 summary footprint=%llu available=%zu tokens=%ld ttft=%.4f last=%.4f total=%.4f\n",
                vm.phys_footprint, os_proc_available_memory(), (long)n, first - start, last - start,
                NSProcessInfo.processInfo.systemUptime - start);
    }
    update(answer, metrics());
    return n >= limit ? @"Reply length limit reached" : nil;
}
@end

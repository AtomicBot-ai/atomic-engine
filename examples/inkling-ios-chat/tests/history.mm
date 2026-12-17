// Foundation-only test for the working transcript. No model or device needed.
#import "AtomicHistory.h"
#include <cassert>

namespace {
NSDictionary *row(NSString *role, NSString *text) {
    return @{@"role": role, @"text": text};
}
NSString *pad(NSUInteger length) {
    return [@"" stringByPaddingToLength:length withString:@"x" startingAtIndex:0];
}
NSUInteger measure(NSArray *turns) {
    NSUInteger n = 16;
    for (NSDictionary *t in turns) n += 4 + [t[@"text"] length] + (t[@"parts"] ? 60 : 0);
    return n;
}
AtomicHistoryPlan *plan(NSArray *raw, AtomicHistoryPlan *previous = nil, AtomicSummarize summarize = nil,
                        NSString *scope = @"chat") {
    return [AtomicHistoryPlan plan:raw scope:@[scope] previous:previous.checkpoint window:1024 reserve:64
        measure:^NSUInteger(NSArray *candidate) { return measure(candidate); }
        textCount:^NSUInteger(NSString *s) { return s.length; } summarize:summarize];
}
}

int main() {
    @autoreleasepool {
        NSDictionary *user = row(@"user", @"remember A-37");
        NSDictionary *answer = row(@"assistant", @"recorded");
        NSDictionary *large = row(@"user", pad(680));
        NSDictionary *query = row(@"user", pad(300));
        NSDictionary *call = @{@"role": @"assistant", @"text": @"", @"callBodies": @[@"search"]};
        NSDictionary *tool = row(@"tool", pad(400));
        NSArray *raw = @[user, call, tool, answer, query, call, tool];
        auto cleaned = plan(raw);
        assert([cleaned.metrics[@"historyAction"] isEqual:@"tools"]);
        NSArray *expected = @[user, answer, query, call, tool];
        assert([cleaned.turns isEqual:expected] && raw.count == 7);
        assert([plan(@[user, tool, answer, large]).turns isEqual:(@[user, answer, large])]);
        assert([plan(@[large, call, tool]).turns isEqual:(@[large, call, tool])]);
        assert([plan(@[user, answer, row(@"user", pad(1100))]).metrics[@"historyAction"] isEqual:@"current"]);

        NSDictionary *photo = @{@"role": @"user", @"text": @"picture", @"parts": @[@{@"image": @"blue"}]};
        NSArray *chat = @[photo, answer, user, answer, large, answer, query];
        auto trim = plan(chat);
        assert([trim.metrics[@"historyAction"] isEqual:@"trim"]);
        assert([trim.metrics[@"historyPhotoPinned"] boolValue] && [trim.turns containsObject:photo]);
        assert([trim.turns[1][@"text"] containsString:@"A-37"] && measure(trim.turns) <= 960);
        NSMutableArray *retry = [chat mutableCopy];
        retry[retry.count - 1] = row(@"user", pad(900));
        assert([plan(retry, trim).metrics[@"historyAction"] isEqual:@"current"]);
        auto follow = [chat arrayByAddingObjectsFromArray:@[answer, user]];
        auto next = plan(follow, trim);
        assert([next.metrics[@"historyAction"] isEqual:@"reuse"]);
        assert([next.turns isEqual:[trim.turns arrayByAddingObjectsFromArray:(@[answer, user])]]);
        assert(![plan(follow, trim, nil, @"another").metrics[@"historyAction"] isEqual:@"reuse"]);
        NSMutableArray *edit = [follow mutableCopy];
        edit[0] = @{@"role": @"user", @"text": @"picture", @"parts": @[@{@"image": @"red"}]};
        assert(![plan(edit, trim).metrics[@"historyAction"] isEqual:@"reuse"]);
        edit[2] = row(@"user", @"code B-91");
        assert(![plan(edit, trim).turns[1][@"text"] containsString:@"A-37"]);

        auto s = plan(chat, nil, ^NSString *(NSString *source) {
            assert([source containsString:@"A-37"] && ![source containsString:@"blue"]);
            return @"verified note";
        });
        assert([s.metrics[@"historyAction"] isEqual:@"summary"]);
        assert([s.turns[1][@"text"] containsString:@"verified note"]);
        for (NSString *bad in @[@"", @"<tool_call>", @"<think>", pad(99)]) {
            auto fallback = plan(chat, nil, ^NSString *(NSString *source) { return bad; });
            assert([fallback.metrics[@"historyAction"] isEqual:@"fallback"]);
            assert([fallback.turns isEqual:trim.turns]);
        }
        auto more = [follow arrayByAddingObjectsFromArray:@[answer, large, answer, query]];
        auto again = plan(more, trim);
        assert([again.metrics[@"historyAction"] isEqual:@"trim"]);
        assert([again.turns.lastObject isEqual:query] && measure(again.turns) <= 960);
        assert([again.turns[1][@"text"] containsString:@"A-37"]);
        auto corrected = row(@"user", [@"Destination changed to Lyon. " stringByAppendingString:pad(380)]);
        auto changed = [follow arrayByAddingObjectsFromArray:@[answer, corrected, answer,
            row(@"user", @"Which city?"), answer, large, answer, query]];
        NSString *notes = plan(changed, trim).turns[1][@"text"];
        assert([notes containsString:@"Lyon"] && [notes containsString:@"A-37"]);
        puts("History projection, tool grouping, reuse, edits, photos, fallback and repeated reduction passed");
    }
}

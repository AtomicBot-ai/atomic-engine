#import <Foundation/Foundation.h>

// Internal, session-local working context. Only the checkpoint survives a
// reply. Do not retain the transient plan or the original image payloads.
@class AtomicHistoryCheckpoint;
typedef NSUInteger (^AtomicPromptCount)(NSArray<NSDictionary *> *turns);
typedef NSUInteger (^AtomicTextCount)(NSString *text);
typedef NSString *(^AtomicSummarize)(NSString *text);

@interface AtomicHistoryPlan : NSObject
@property(nonatomic, readonly) AtomicHistoryCheckpoint *checkpoint;
@property(nonatomic, readonly) NSArray<NSDictionary *> *turns;
@property(nonatomic, readonly) NSDictionary *metrics;
// Input is a validated Flash transcript starting with user, ending with
// user/tool. Count includes the exact chat template, tools and image rows.
+ (instancetype)plan:(NSArray<NSDictionary *> *)turns
               scope:(NSArray *)scope
            previous:(AtomicHistoryCheckpoint *)previous
              window:(NSUInteger)window
             reserve:(NSUInteger)reserve
             measure:(AtomicPromptCount)measure
           textCount:(AtomicTextCount)textCount
           summarize:(AtomicSummarize)summarize;
@end

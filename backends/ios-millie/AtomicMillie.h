#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

// Model files are managed by the host. Invoke all methods except cancel on
// one serial queue. Only one Millie session may own the runtime at a time.
typedef NS_ENUM(NSInteger, AtomicMillieProfile) {
    AtomicMillieProfileDefault,
    AtomicMillieProfileOverlap,
};

typedef NS_ENUM(NSInteger, AtomicMillieHistoryMode) {
    AtomicMillieHistoryOff,
    AtomicMillieHistoryTrim,
    AtomicMillieHistorySummary,
};

@interface AtomicMillie : NSObject
@property(nonatomic, readonly) AtomicMillieProfile profile;
// Total prompt and output budget. Zero delegates to the model's limit.
@property(nonatomic) NSUInteger contextTokens;
// Part of the output budget. The runtime keeps reasoning out of text deltas.
@property(nonatomic) NSUInteger thinkingTokens;
// Opt in to session-scoped visual reuse on patched Flash runtimes.
@property(nonatomic) BOOL reuseImages;
// Opt-in bounded Q8 prefill experiment for plain 8 GB iPhones. Zero disables it.
@property(nonatomic) NSUInteger prefillRows;
// Optional diagnostics for scripted long-context trials on a device.
@property(nonatomic) BOOL historyProbe;
// Requires a stable conversation ID and an explicit token window. The host
// still supplies its complete transcript on every turn. Defaults to off.
// On 8 GB phones, leave eight tokens for finalization below the 16384 boundary.
@property(nonatomic) AtomicMillieHistoryMode historyMode;
- (void)resetHistory;
// Optional foreground idle work on the same serial queue, after a completed
// assistant answer. Return YES from shouldStop when a new message arrives.
- (nullable NSDictionary *)prepareIdleHistory:(NSArray<NSDictionary<NSString *, id> *> *)messages
                               conversationID:(NSString *)conversationID
                                   shouldStop:(BOOL (^)(void))shouldStop
                                        error:(NSError *_Nullable *_Nullable)error;
// Optional function definitions. The host validates and executes calls.
@property(nonatomic, copy, nullable) NSArray<NSDictionary *> *toolSchemas;
- (instancetype)init NS_UNAVAILABLE;
- (nullable instancetype)initWithDirectory:(NSURL *)directory
                                     cache:(NSURL *)cache
                                   profile:(AtomicMillieProfile)profile
                                  useDraft:(BOOL)useDraft
                                     error:(NSError *_Nullable *_Nullable)error;

// Verify the matching projector before accepting an image. Load it lazily.
- (BOOL)setVisionProjector:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;

// Format ranked title/url/snippet records once, then retain the returned
// string as searchEvidence. Numbering refers to the host's original list.
- (nullable NSString *)searchEvidenceForSources:(NSArray<NSDictionary *> *)sources
                                     maxTokens:(NSUInteger)maxTokens
                                         error:(NSError *_Nullable *_Nullable)error;

// The host supplies the complete transcript. User messages may include
// encoded imageData (NSData) and host-provided searchEvidence (NSString).
// Preserve searchEvidence verbatim with that user turn on subsequent calls.
// An assistant callBody precedes its tool result for model-directed tools.
// A nil conversation ID disables prefix persistence.
- (nullable NSDictionary *)generate:(NSArray<NSDictionary<NSString *, id> *> *)messages
                     conversationID:(nullable NSString *)conversationID
                              limit:(NSUInteger)limit
                              delta:(void (^)(NSString *piece))delta
                              error:(NSError *_Nullable *_Nullable)error;
// Call while the host is fetching results for the last user turn. Finish
// this call before generate, then add searchEvidence to that same turn.
- (nullable NSDictionary *)prepareForSearch:(NSArray<NSDictionary<NSString *, id> *> *)messages
                              conversationID:(NSString *)conversationID
                                       limit:(NSUInteger)limit
                                       error:(NSError *_Nullable *_Nullable)error;
- (void)cancel;
@end
NS_ASSUME_NONNULL_END

#import <Foundation/Foundation.h>

@protocol ChatBackend <NSObject>
// Call on a single worker queue. The update block runs on that queue.
- (NSString *)loadFromPath:(NSString *)path;
- (NSString *)replyTo:(NSString *)message
                since:(NSTimeInterval)start
               update:(void (^)(NSString *text, NSString *metrics))update;
@end

@interface Inkling : NSObject <ChatBackend>
@end

#ifdef ATOMIC_QWEN4_MILLIE
@class UIViewController;
@interface MillieChat : NSObject <ChatBackend>
@property(atomic) NSUInteger interactiveContext;
@property(atomic) NSUInteger interactiveHistory;
@property(atomic, readonly) BOOL needsIdleHistory;
- (void)prepareIdleHistoryUnless:(BOOL (^)(void))stop;
@property(atomic) BOOL interactiveThinking;
@property(atomic) BOOL searchNextQuestion;
@property(atomic) BOOL prepareDuringSearch;
@property(atomic) BOOL fastTextPrefill;
- (void)configurePhotoButton:(UIViewController *)controller;
- (instancetype)initWithProfile:(NSString *)profile;
- (NSString *)nextTestPromptAfter:(NSString *)status;
@end
#endif

#import <Foundation/Foundation.h>

// One explicitly requested search. No access to the transcript or model.
@interface MillieSearch : NSObject
- (instancetype)initWithQuery:(NSString *)query;
// Wait only on the serial inference worker, never on the main queue.
- (NSArray<NSDictionary *> *)finish;
@property(nonatomic, readonly) NSTimeInterval elapsed;
@end

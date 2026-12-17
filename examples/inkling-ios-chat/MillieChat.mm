#import "Inkling.h"
#import "AtomicMillie.h"
#import "MillieSearch.h"
#import <mach/mach.h>
#import <os/proc.h>
#import <UIKit/UIKit.h>
#import <PhotosUI/PhotosUI.h>
#import <ImageIO/ImageIO.h>

// Two control images with identical prompts. No photo library access.
static NSData *fixture(NSString *kind) {
    BOOL red = [kind isEqual:@"red-circle"];
    if (!red && ![kind isEqual:@"blue-square"]) return nil;
    UIGraphicsImageRendererFormat *format = [UIGraphicsImageRendererFormat defaultFormat];
    format.scale = 1;
    UIGraphicsImageRenderer *renderer = [[UIGraphicsImageRenderer alloc] initWithSize:CGSizeMake(336, 336)
                                                                              format:format];
    return [renderer JPEGDataWithCompressionQuality:0.98 actions:^(UIGraphicsImageRendererContext *ctx) {
        [UIColor.whiteColor setFill];
        [ctx fillRect:CGRectMake(0, 0, 336, 336)];
        CGRect rect = CGRectMake(56, 56, 224, 224);
        [(red ? UIColor.redColor : UIColor.blueColor) setFill];
        if (red) [[UIBezierPath bezierPathWithOvalInRect:rect] fill];
        else [ctx fillRect:rect];
    }];
}

@interface MillieChat () <PHPickerViewControllerDelegate>
@property(atomic, copy) NSData *attachment;
@property(atomic) BOOL needsIdleHistory;
@end

// Compact synthetic QA fixtures keep long, previously completed text
// exchanges out of the launch argument size limit.
static NSString *expandedPrompt(NSDictionary *step) {
    NSString *question = step[@"prompt"];
    if (![question isKindOfClass:NSString.class] || !question.length) return nil;
    NSString *text = step[@"repeatText"];
    if (!text) return question;
    NSUInteger count = [step[@"repeatCount"] unsignedIntegerValue];
    if (![text isKindOfClass:NSString.class] || !text.length || !count || count > 100000 / text.length ||
        [step[@"liveSearch"] boolValue] || ![question containsString:@"{padding}"]) return nil;
    NSString *padding = [@"" stringByPaddingToLength:count * text.length withString:text startingAtIndex:0];
    return [question stringByReplacingOccurrencesOfString:@"{padding}" withString:padding];
}

@implementation MillieChat {
    AtomicMillie *_model;
    NSString *_profile, *_conversation;
    NSMutableArray *_turns;
    BOOL _smoke, _vision;
    NSArray<NSDictionary *> *_script;
    NSUInteger _index;
    NSURL *_projector;
    __weak UIViewController *_controller;
}

- (void)configurePhotoButton:(UIViewController *)controller {
    _controller = controller;
    UIBarButtonItem *button = [[UIBarButtonItem alloc] initWithImage:[UIImage systemImageNamed:@"photo"]
        style:UIBarButtonItemStylePlain target:self action:@selector(choosePhoto)];
    button.accessibilityLabel = @"Attach photo";
    controller.navigationItem.leftBarButtonItem = button;
}

- (void)photoError:(NSString *)message {
    UIAlertController *alert = [UIAlertController alertControllerWithTitle:@"Photo unavailable" message:message
        preferredStyle:UIAlertControllerStyleAlert];
    [alert addAction:[UIAlertAction actionWithTitle:@"OK" style:UIAlertActionStyleDefault handler:nil]];
    [_controller presentViewController:alert animated:YES completion:nil];
}

- (void)choosePhoto {
    if (self.attachment) {
        self.attachment = nil;
        [self configurePhotoButton:_controller];
        return;
    }
    if (![NSFileManager.defaultManager fileExistsAtPath:_projector.path]) {
        [self photoError:@"Install the Millie Flash vision projector in Documents before attaching a photo."];
        return;
    }
    PHPickerConfiguration *config = [PHPickerConfiguration new];
    config.filter = PHPickerFilter.imagesFilter;
    config.selectionLimit = 1;
    PHPickerViewController *picker = [[PHPickerViewController alloc] initWithConfiguration:config];
    picker.delegate = self;
    [_controller presentViewController:picker animated:YES completion:nil];
}

- (void)picker:(PHPickerViewController *)picker didFinishPicking:(NSArray<PHPickerResult *> *)results {
    NSItemProvider *provider = results.firstObject.itemProvider;
    if (!provider) {
        [picker dismissViewControllerAnimated:YES completion:nil];
        return;
    }
    // Downsample the one user-selected file before decoding it into memory.
    [provider loadFileRepresentationForTypeIdentifier:@"public.image" completionHandler:^(NSURL *url, NSError *error) {
        CGImageSourceRef src = url ? CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL) : NULL;
        NSDictionary *options = @{(__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                                  (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform: @YES,
                                  (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize: @512};
        CGImageRef image = src ? CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)options) : NULL;
        NSData *jpeg = image ? UIImageJPEGRepresentation([UIImage imageWithCGImage:image], 0.94) : nil;
        if (image) CGImageRelease(image);
        if (src) CFRelease(src);
        dispatch_async(dispatch_get_main_queue(), ^{
            [picker dismissViewControllerAnimated:YES completion:^{
                if (!jpeg) {
                    [self photoError:error.localizedDescription ?: @"Could not open this image."];
                    return;
                }
                self.attachment = jpeg;
                UIBarButtonItem *button = self->_controller.navigationItem.leftBarButtonItem;
                button.image = [UIImage systemImageNamed:@"checkmark.circle.fill"];
                button.accessibilityLabel = @"Remove attached photo";
            }];
        });
    }];
}

- (instancetype)initWithProfile:(NSString *)profile {
    if ((self = [super init])) _profile = [profile copy];
    return self;
}

- (NSString *)loadFromPath:(NSString *)path {
    NSArray<NSString *> *profiles = @[@"stock", @"overlap"];
    BOOL plain = [_profile isEqual:@"plain"];
    NSUInteger selected = [profiles indexOfObject:plain ? @"stock" : _profile];
    if (selected == NSNotFound) return @"Unknown Millie profile";
    NSUserDefaults *settings = NSUserDefaults.standardUserDefaults;
    _smoke = [settings stringForKey:@"SmokePrompt"].length > 0;
    NSString *encoded = _smoke ? [settings stringForKey:@"QwenScript"] : nil;
    if (encoded.length) {
        NSData *data = [[NSData alloc] initWithBase64EncodedString:encoded options:0];
        id script = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr] : nil;
        if (![script isKindOfClass:NSArray.class] || ![script count]) return @"Invalid QA script";
        _script = script;
    }
    _projector = [NSURL fileURLWithPath:[path stringByAppendingPathComponent:@"Millie-2-Flash-preview-vision-Q4_0.gguf"]];
    if (!_smoke || _script.count > 1 || _script.firstObject[@"history"] || [_script.firstObject[@"liveSearch"] boolValue] ||
        _script.firstObject[@"delayMs"] || [settings stringForKey:@"QwenFollowUp"].length) {
        _turns = [NSMutableArray array];
        _conversation = NSUUID.UUID.UUIDString;
    }
    BOOL draft = !plain && ![settings boolForKey:@"QwenNoDraft"];
    AtomicMillieProfile profile = static_cast<AtomicMillieProfile>(selected);
    NSURL *cache = [NSFileManager.defaultManager URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject;
    NSError *issue = nil;
    _model = [[AtomicMillie alloc] initWithDirectory:[NSURL fileURLWithPath:path isDirectory:YES]
                                              cache:[cache URLByAppendingPathComponent:@"AtomicMillie" isDirectory:YES]
                                            profile:profile useDraft:draft error:&issue];
    if (!_model) return issue.localizedDescription ?: @"Could not open Millie";
    if (_smoke) {
        fprintf(stderr, "Qwen4 backend Millie profile=%s\n", draft ? profiles[_model.profile].UTF8String : "plain");
        if (!draft) fprintf(stderr, "Millie draft disabled\n");
    }
    return nil;
}

- (NSString *)nextTestPromptAfter:(NSString *)status {
    if (!_index || _index >= _script.count) return nil;
    BOOL overflow = [status hasPrefix:@"Context full ("];
    if (overflow != [_script[_index - 1][@"expectFull"] boolValue]) return nil;
    if (status && !overflow && ![status isEqual:@"Reply length limit reached"]) return nil;
    return _script[_index][@"prompt"];
}

- (void)prepareIdleHistoryUnless:(BOOL (^)(void))stop {
    if (!self.needsIdleHistory || stop()) return;
    self.needsIdleHistory = NO;
    NSTimeInterval start = NSProcessInfo.processInfo.systemUptime;
    NSDictionary *step = _smoke ? _script[_index - 1] : nil;
    double abort = [step[@"idleAbortMs"] doubleValue] / 1000;
    BOOL (^cancelled)(void) = ^BOOL{
        return stop() || (abort > 0 && NSProcessInfo.processInfo.systemUptime - start >= abort);
    };
    NSError *issue = nil;
    NSDictionary *stats = [_model prepareIdleHistory:_turns conversationID:_conversation
                                         shouldStop:cancelled error:&issue];
    if (_smoke) {
        fprintf(stderr, "Qwen4 idle action=%s seconds=%.3f summaryMs=%.0f prefix=%lu cancelled=%d\n",
                [stats[@"historyAction"] UTF8String] ?: "none", NSProcessInfo.processInfo.systemUptime - start,
                [stats[@"historySummaryMillis"] doubleValue], (unsigned long)[stats[@"promptTokens"] unsignedIntegerValue],
                cancelled());
    }
}

- (NSString *)replyTo:(NSString *)question since:(NSTimeInterval)start
               update:(void (^)(NSString *, NSString *))update {
    NSInteger limit = [NSUserDefaults.standardUserDefaults integerForKey:@"QwenOutput"];
    if (limit < 1 || limit > 128) limit = _smoke ? 128 : 512;
    NSDictionary *step = _index < _script.count ? _script[_index++] : nil;
    BOOL live = _smoke ? [step[@"liveSearch"] boolValue] : self.searchNextQuestion;
    self.searchNextQuestion = NO;
    if (step && ![question isEqual:step[@"prompt"]]) return @"QA prompt changed";
    _model.historyProbe = [step[@"historyProbe"] boolValue];
    self.needsIdleHistory = NO;
    _model.historyMode = _smoke ? ([step[@"history"] isEqual:@"summary"] ? AtomicMillieHistorySummary :
        [step[@"history"] isEqual:@"trim"] ? AtomicMillieHistoryTrim : AtomicMillieHistoryOff) :
        static_cast<AtomicMillieHistoryMode>(self.interactiveHistory);
    if (step[@"restore"]) {
        NSArray *prior = step[@"restore"];
        if (_index != 1 || !_turns || live || ![prior isKindOfClass:NSArray.class]) return @"Invalid QA history";
        for (NSDictionary *row in prior) {
            if (![row isKindOfClass:NSDictionary.class]) return @"Invalid QA exchange";
            NSString *prompt = expandedPrompt(row), *answer = row[@"answer"];
            if (!prompt || ![answer isKindOfClass:NSString.class] || !answer.length) return @"Invalid QA text";
            NSMutableDictionary *user = [@{@"role": @"user", @"content": prompt} mutableCopy];
            if (row[@"searchEvidence"]) user[@"searchEvidence"] = row[@"searchEvidence"];
            [_turns addObject:user];
            [_turns addObject:@{@"role": @"assistant", @"content": answer}];
        }
    }
    if (step) question = expandedPrompt(step);
    if (!question) return @"Invalid QA padding";
    if (step[@"tokens"]) limit = [step[@"tokens"] integerValue];
    _model.contextTokens = _smoke ? [step[@"context"] unsignedIntegerValue] : self.interactiveContext;
    if (_model.historyMode && !_model.contextTokens) _model.contextTokens = 8192;
    _model.thinkingTokens = _smoke ? [step[@"thinking"] unsignedIntegerValue] : (self.interactiveThinking ? 128 : 0);
    _model.toolSchemas = step[@"tools"];
    _model.prefillRows = _smoke ? [step[@"prefillRows"] unsignedIntegerValue] : (self.fastTextPrefill ? 256 : 0);
    _model.reuseImages = !step[@"visionCache"] || [step[@"visionCache"] boolValue];
    if (step[@"replaceImage"]) {
        NSMutableDictionary *edited = [_turns.firstObject mutableCopy];
        NSData *replacement = fixture(step[@"replaceImage"]);
        if (!edited[@"imageData"] || !replacement) return @"Missing image fixture";
        edited[@"imageData"] = replacement;
        _turns[0] = edited;
    }
    NSMutableArray *messages = _turns.mutableCopy ?: [NSMutableArray array];
    if (step[@"system"]) [messages insertObject:@{@"role": @"system", @"content": step[@"system"]} atIndex:0];
    NSMutableDictionary *user = [@{@"role": @"user", @"content": question} mutableCopy];
    if (step[@"searchEvidence"]) user[@"searchEvidence"] = step[@"searchEvidence"];
    NSError *issue = nil;
    NSData *attached = _smoke ? nil : self.attachment;
    if (step[@"image"] || attached) {
        if (!_vision && ![_model setVisionProjector:_projector error:&issue]) return issue.localizedDescription;
        _vision = YES;
        NSData *data = attached ?: fixture(step[@"image"]);
        if (!data) return @"Unknown fixture";
        user[@"imageData"] = data;
    }
    [messages addObject:user];
    NSArray *sources = step[@"search"];
    if (live || sources) {
        // Networking owns no session state. Only this serial worker may
        // touch the model, including tokenization of the resulting extracts.
        NSTimeInterval begin = NSProcessInfo.processInfo.systemUptime;
        MillieSearch *fetch = live ? [[MillieSearch alloc] initWithQuery:question] : nil;
        NSTimeInterval delay = live ? 0 : MIN(10000u, [step[@"delayMs"] unsignedIntValue]) / 1000.0;
        NSDictionary *prepared = nil;
        BOOL overlap = _smoke ? [step[@"overlap"] boolValue] : self.prepareDuringSearch;
        if (_model.thinkingTokens) overlap = NO;
        for (NSDictionary *turn in messages) if (turn[@"imageData"]) overlap = NO;
        if (overlap && (live || delay > 0)) {
            prepared = [_model prepareForSearch:messages conversationID:_conversation limit:limit error:&issue];
            if (!prepared) return issue.localizedDescription;
        }
        NSTimeInterval elapsed = NSProcessInfo.processInfo.systemUptime - begin;
        if (fetch) sources = [fetch finish];
        else if (delay > elapsed) [NSThread sleepForTimeInterval:delay - elapsed];
        if (_smoke) fprintf(stderr, "Qwen4 search live=%d count=%lu network=%.3f prepare=%.3f prefix=%lu\n",
            live, (unsigned long)sources.count, fetch ? fetch.elapsed : delay, prepared ? elapsed : 0,
            (unsigned long)[prepared[@"promptTokens"] unsignedIntegerValue]);
        if (live && !sources.count) return @"No web results. Retry search or send locally.";
        NSUInteger budget = step[@"evidenceTokens"] ? [step[@"evidenceTokens"] unsignedIntegerValue] : 68;
        NSString *evidence = [_model searchEvidenceForSources:sources maxTokens:budget error:&issue];
        if (!evidence) return issue.localizedDescription;
        user[@"searchEvidence"] = evidence;
        if (live) update(@"", @"Reading sources…");
    }
    if (step[@"callBody"] && step[@"toolResult"]) {
        [messages addObject:@{@"role": @"assistant", @"content": @"", @"callBody": step[@"callBody"]}];
        [messages addObject:@{@"role": @"tool", @"content": step[@"toolResult"]}];
    }
    if (step) fprintf(stderr, "Qwen4 script turn=%lu context=%lu thinking=%lu image=%d tools=%lu\n",
        (unsigned long)_index, (unsigned long)_model.contextTokens, (unsigned long)_model.thinkingTokens,
        user[@"imageData"] != nil, (unsigned long)_model.toolSchemas.count);
    __block NSTimeInterval first = 0, last = 0;
    __block NSString *answer = @"";
    NSDictionary *stats = [_model generate:messages conversationID:_conversation limit:limit
                                     delta:^(NSString *piece) {
        if (!piece.length) return;
        last = NSProcessInfo.processInfo.systemUptime;
        if (!first) first = last;
        answer = [answer stringByAppendingString:piece];
        update(answer, @"Generating…");
    } error:&issue];
    if (!stats) return issue.localizedDescription ?: @"Millie generation failed";
    NSInteger n = [stats[@"visibleTokens"] integerValue];
    if (_smoke) {
        NSData *json = [NSJSONSerialization dataWithJSONObject:stats options:0 error:nullptr];
        if (json) fprintf(stderr, "Millie stats %.*s\n", (int)json.length, (const char *)json.bytes);
        task_vm_info_data_t vm{};
        mach_msg_type_number_t size = TASK_VM_INFO_COUNT;
        task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &size);
        fprintf(stderr, "Qwen4 summary footprint=%llu available=%zu tokens=%ld ttft=%.4f last=%.4f total=%.4f\n",
                vm.phys_footprint, os_proc_available_memory(), (long)n, first - start, last - start,
                NSProcessInfo.processInfo.systemUptime - start);
    }
    if (![stats[@"completed"] boolValue] || n < 1 || !answer.length) return @"Incomplete Millie reply";
    [_turns addObject:user];
    if (attached) {
        self.attachment = nil;
        dispatch_async(dispatch_get_main_queue(), ^{ [self configurePhotoButton:self->_controller]; });
    }
    if (step[@"callBody"] && step[@"toolResult"]) [_turns addObjectsFromArray:[messages subarrayWithRange:
        NSMakeRange(messages.count - 2, 2)]];
    [_turns addObject:@{@"role": @"assistant", @"content": answer}];
    const double rate = last > first ? (n - 1) / (last - first) : 0;
    NSString *metrics = [NSString stringWithFormat:@"%.2f tok/s   ·   TTFT %.2f s   ·   %ld tokens",
                         rate, first - start, (long)n];
    if (!_smoke) {
        metrics = [metrics stringByAppendingFormat:@"\nInput %@   ·   Reused %@   ·   Thinking %@   ·   %@",
                   stats[@"promptTokens"], stats[@"promptTokensReused"], stats[@"thinkingTokens"], stats[@"prefillMode"]];
        if (stats[@"historyAction"]) metrics = [metrics stringByAppendingFormat:
            @"\nHistory %@   ·   %@ older turns outside context", stats[@"historyAction"], stats[@"historyDropped"]];
    }
    if (!_smoke && sources.count) {
        NSMutableString *display = [answer mutableCopy];
        [display appendString:@"\n"];
        for (NSUInteger i = 0; i < sources.count; ++i) {
            [display appendFormat:@"\n[%lu] %@\n%@", (unsigned long)i + 1, sources[i][@"title"], sources[i][@"url"]];
        }
        update(display, metrics);
    } else update(answer, metrics);
    NSUInteger window = _model.contextTokens;
    NSUInteger used = [stats[@"estimatedTokens"] unsignedIntegerValue];
    if (_model.historyMode == AtomicMillieHistorySummary && !_model.thinkingTokens && !_vision &&
        !step[@"system"] && !step[@"tools"] && [stats[@"promptTokens"] unsignedIntegerValue] + used >= window * 3 / 4) {
        self.needsIdleHistory = !_smoke || [step[@"idle"] boolValue];
    }
    BOOL full = window && [stats[@"promptTokens"] unsignedIntegerValue] + used >= window;
    return full || used >= (NSUInteger)limit ? @"Reply length limit reached" : nil;
}
@end

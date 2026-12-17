#import <UIKit/UIKit.h>
#import <TargetConditionals.h>
#import "Inkling.h"
#ifdef ATOMIC_QWEN4_CHAT
#import <os/proc.h>
#endif

static UILabel *label(UIFontTextStyle style, UIColor *color) {
    UILabel *view = [UILabel new];
    view.font = [UIFont preferredFontForTextStyle:style];
    view.adjustsFontForContentSizeCategory = YES;
    view.textColor = color;
    view.numberOfLines = 0;
    return view;
}

@interface ChatController : UIViewController <UITextViewDelegate>
@end

@implementation ChatController {
    UITextView *_input, *_answer;
    UIButton *_send;
    UILabel *_status, *_metrics;
    id<ChatBackend> _engine;
    dispatch_queue_t _worker;
    BOOL _ready, _busy;
#ifdef ATOMIC_QWEN4_MILLIE
    NSProgress *_idleHistory;
#endif
#ifdef ATOMIC_QWEN4_CHAT
    BOOL _measuringSmoke, _repeatSmoke;
    NSString *_followUp;
#endif
}

#ifdef ATOMIC_QWEN4_MILLIE
- (void)cancelIdleHistory {
    [_idleHistory cancel];
    _idleHistory = nil;
}

- (void)scheduleIdleHistory:(MillieChat *)chat {
    NSProgress *task = [NSProgress discreteProgressWithTotalUnitCount:1];
    _idleHistory = task;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 1500 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        if (task.cancelled || self->_busy || UIApplication.sharedApplication.applicationState != UIApplicationStateActive)
            return;
        dispatch_async(self->_worker, ^{
            [chat prepareIdleHistoryUnless:^BOOL{ return task.cancelled; }];
        });
    });
}

- (void)configureMillieMenu {
    MillieChat *chat = (MillieChat *)_engine;
    NSMutableArray *options = [NSMutableArray array];
    __weak ChatController *owner = self;
    for (NSNumber *size in @[@0, @1024, @2048, @4096, @8192, @16384]) {
        NSString *title = size.intValue ? size.stringValue : (chat.interactiveHistory ? @"Automatic (8192)" : @"Automatic");
        UIAction *item = [UIAction actionWithTitle:title
              image:nil identifier:nil handler:^(UIAction *action) {
            [owner cancelIdleHistory];
            chat.interactiveContext = size.unsignedIntegerValue;
            [owner configureMillieMenu];
        }];
        item.state = chat.interactiveContext == size.unsignedIntegerValue ? UIMenuElementStateOn : UIMenuElementStateOff;
        [options addObject:item];
    }
    UIAction *think = [UIAction actionWithTitle:@"Thinking" image:nil identifier:nil handler:^(UIAction *action) {
        [owner cancelIdleHistory];
        chat.interactiveThinking = !chat.interactiveThinking;
        [owner configureMillieMenu];
    }];
    think.state = chat.interactiveThinking ? UIMenuElementStateOn : UIMenuElementStateOff;
    UIAction *search = [UIAction actionWithTitle:@"Web search next question (DuckDuckGo, Exa)"
        image:[UIImage systemImageNamed:@"globe"] identifier:nil handler:^(UIAction *action) {
            chat.searchNextQuestion = !chat.searchNextQuestion;
            [owner configureMillieMenu];
        }];
    search.state = chat.searchNextQuestion ? UIMenuElementStateOn : UIMenuElementStateOff;
    UIAction *prepare = [UIAction actionWithTitle:@"Prepare chat during search" image:nil identifier:nil
        handler:^(UIAction *action) {
            chat.prepareDuringSearch = !chat.prepareDuringSearch;
            [owner configureMillieMenu];
        }];
    prepare.state = chat.prepareDuringSearch ? UIMenuElementStateOn : UIMenuElementStateOff;
    UIAction *fast = [UIAction actionWithTitle:@"Fast long input" image:nil identifier:nil
        handler:^(UIAction *action) {
            chat.fastTextPrefill = !chat.fastTextPrefill;
            [owner configureMillieMenu];
        }];
    fast.state = chat.fastTextPrefill ? UIMenuElementStateOn : UIMenuElementStateOff;
    NSMutableArray *history = [NSMutableArray array];
    [@[@"Keep all", @"Trim older turns", @"Local summary"] enumerateObjectsUsingBlock:
        ^(NSString *title, NSUInteger mode, BOOL *stop) {
            UIAction *item = [UIAction actionWithTitle:title image:nil identifier:nil handler:^(UIAction *action) {
                [owner cancelIdleHistory];
                chat.interactiveHistory = mode;
                [owner configureMillieMenu];
            }];
            item.state = chat.interactiveHistory == mode ? UIMenuElementStateOn : UIMenuElementStateOff;
            [history addObject:item];
        }];
    UIMenu *policy = [UIMenu menuWithTitle:@"History" children:history];
    UIMenu *experiments = [UIMenu menuWithTitle:@"Experimental" children:@[policy, prepare, fast]];
    UIMenu *windows = [UIMenu menuWithTitle:@"Context (tokens)" image:nil identifier:nil
                                   options:UIMenuOptionsDisplayInline children:options];
    UIMenu *settings = [UIMenu menuWithTitle:@"" children:@[search, think, windows, experiments]];
    self.navigationItem.rightBarButtonItem = [[UIBarButtonItem alloc]
        initWithImage:[UIImage systemImageNamed:chat.searchNextQuestion ? @"globe" : @"slider.horizontal.3"] menu:settings];
    self.navigationItem.rightBarButtonItem.accessibilityLabel = @"Conversation settings";
}
#endif

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.systemBackgroundColor;
#ifdef ATOMIC_QWEN4_CHAT
    self.title = @"Qwen4";
    NSString *name = @"Qwen4 35B-A3B";
#ifdef ATOMIC_COMPARE_MILLIE
    self.title = @"Qwen4 · Millie";
#elif defined(ATOMIC_COMPARE_FRAMEWORK)
    self.title = @"Qwen4 · Mobile";
#endif
    NSString *filename = @"Qwen4-35B-A3B-AD-IQ2_XS.gguf";
    if ([NSUserDefaults.standardUserDefaults boolForKey:@"QwenSplitPLE"]) {
        filename = @"Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf";
    }
#else
    self.title = @"Inkling";
    NSString *name = @"Inkling IQ2_M";
    NSString *filename = @"Inkling-2-Mini-AD-IQ2_M.gguf";
#endif
#ifdef ATOMIC_QWEN4_MILLIE
    NSString *backend = [NSUserDefaults.standardUserDefaults stringForKey:@"QwenMillieProfile"]
                        ?: @ATOMIC_QWEN4_MILLIE_DEFAULT;
    if (![backend isEqual:@"atomic"]) {
        self.title = @"Qwen4 · Atomic + Millie";
        filename = @""; // Load a manifest from the bundle and the shards from Documents.
        _engine = [[MillieChat alloc] initWithProfile:backend];
        if (![NSUserDefaults.standardUserDefaults stringForKey:@"SmokePrompt"].length) {
            [self configureMillieMenu];
            [(MillieChat *)_engine configurePhotoButton:self];
            [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(resigningActive:)
                name:UIApplicationWillResignActiveNotification object:nil];
        }
    }
#endif
    if (!_engine) _engine = [Inkling new];
    _worker = dispatch_queue_create("inkling.inference", DISPATCH_QUEUE_SERIAL);
    _status = label(UIFontTextStyleSubheadline, UIColor.secondaryLabelColor);
    _status.text = [NSString stringWithFormat:@"Loading %@…", name];
    _answer = [UITextView new];
    _answer.editable = NO;
    _answer.accessibilityLabel = @"Reply";
    _answer.accessibilityIdentifier = @"answer";
    _answer.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    _answer.adjustsFontForContentSizeCategory = YES;
    _answer.textContainerInset = UIEdgeInsetsZero;
    _answer.textContainer.lineFragmentPadding = 0;
    _metrics = label(UIFontTextStyleFootnote, UIColor.secondaryLabelColor);
    _metrics.accessibilityIdentifier = @"metrics";

    UILabel *inputLabel = label(UIFontTextStyleHeadline, UIColor.labelColor);
    inputLabel.text = @"Your question";
    _input = [UITextView new];
    _input.accessibilityLabel = inputLabel.text;
    _input.accessibilityIdentifier = @"prompt";
    _input.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    _input.adjustsFontForContentSizeCategory = YES;
    _input.backgroundColor = UIColor.secondarySystemBackgroundColor;
    _input.layer.cornerRadius = 12;
    _input.textContainerInset = UIEdgeInsetsMake(10, 8, 10, 8);
    _input.delegate = self;
    _send = [UIButton buttonWithType:UIButtonTypeSystem];
    UIButtonConfiguration *config = UIButtonConfiguration.filledButtonConfiguration;
    config.title = @"Send";
    config.cornerStyle = UIButtonConfigurationCornerStyleMedium;
    _send.configuration = config;
    _send.accessibilityIdentifier = @"send";
    [_send addTarget:self action:@selector(sendQuestion) forControlEvents:UIControlEventTouchUpInside];
    [self refreshButton];

    UIStackView *stack = [[UIStackView alloc] initWithArrangedSubviews:@[_status, _answer, _metrics, inputLabel, _input, _send]];
    stack.axis = UILayoutConstraintAxisVertical;
    stack.spacing = 10;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:stack];
    UILayoutGuide *safe = self.view.safeAreaLayoutGuide;
    NSLayoutConstraint *inputHeight = [_input.heightAnchor constraintEqualToConstant:76];
    inputHeight.priority = UILayoutPriorityDefaultHigh;
    [NSLayoutConstraint activateConstraints:@[
        [stack.topAnchor constraintEqualToAnchor:safe.topAnchor constant:12],
        [stack.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:20],
        [stack.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-20],
        [stack.bottomAnchor constraintEqualToAnchor:self.view.keyboardLayoutGuide.topAnchor constant:-12],
        inputHeight, [_send.heightAnchor constraintGreaterThanOrEqualToConstant:44]
    ]];
    [_answer setContentHuggingPriority:UILayoutPriorityDefaultLow - 1 forAxis:UILayoutConstraintAxisVertical];
#ifdef ATOMIC_QWEN4_CHAT
    NSString *prompt = [NSUserDefaults.standardUserDefaults stringForKey:@"SmokePrompt"];
    const BOOL cool = prompt.length && [NSUserDefaults.standardUserDefaults boolForKey:@"QwenWaitForCool"];
    const BOOL previousIdle = cool && UIApplication.sharedApplication.idleTimerDisabled;
    if (cool) {
        UIApplication.sharedApplication.idleTimerDisabled = YES;
        _status.text = @"Waiting for the phone to cool…";
    }
#endif
    dispatch_async(_worker, ^{
        NSString *dir = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
#ifdef ATOMIC_QWEN4_CHAT
        if (cool) {
            const NSTimeInterval begin = NSProcessInfo.processInfo.systemUptime;
            while (NSProcessInfo.processInfo.thermalState > NSProcessInfoThermalStateFair &&
                   NSProcessInfo.processInfo.systemUptime - begin < 240) {
                [NSThread sleepForTimeInterval:5];
            }
            const auto state = NSProcessInfo.processInfo.thermalState;
            fprintf(stderr, "Qwen4 cooldown elapsed=%.2f thermal=%ld\n",
                    NSProcessInfo.processInfo.systemUptime - begin, (long)state);
            dispatch_async(dispatch_get_main_queue(), ^{
                UIApplication.sharedApplication.idleTimerDisabled = previousIdle;
                self->_status.text = state > NSProcessInfoThermalStateFair ? @"Phone still too warm" : @"Loading…";
            });
            if (state > NSProcessInfoThermalStateFair) {
                fprintf(stderr, "Qwen4 load skipped due to thermal state\n");
                return;
            }
        }
        const NSTimeInterval loadStart = prompt.length ? NSProcessInfo.processInfo.systemUptime : 0;
#endif
        NSString *error = [self->_engine loadFromPath:[dir stringByAppendingPathComponent:filename]];
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_ready = !error;
            self->_status.text = error ?: [name stringByAppendingString:@" · Ready"];
            [self refreshButton];
#ifdef ATOMIC_QWEN4_CHAT
            if (prompt.length) {
                fprintf(stderr, "Qwen4 load %s available=%zu model_s=%.4f thermal=%ld\n",
                        self->_status.text.UTF8String, os_proc_available_memory(),
                        NSProcessInfo.processInfo.systemUptime - loadStart,
                        (long)NSProcessInfo.processInfo.thermalState);
                self->_measuringSmoke = self->_ready;
                self->_followUp = [NSUserDefaults.standardUserDefaults stringForKey:@"QwenFollowUp"];
                self->_repeatSmoke = !self->_followUp.length && [NSUserDefaults.standardUserDefaults boolForKey:@"QwenRepeatPrompt"];
                self->_input.text = prompt;
                [self refreshButton];
                [self sendQuestion];
            }
#endif
        });
    });
}

- (NSString *)question {
    return [_input.text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

- (void)refreshButton {
    _send.enabled = _ready && !_busy && self.question.length > 0;
#ifdef ATOMIC_QWEN4_MILLIE
    self.navigationItem.rightBarButtonItem.enabled = !_busy;
    self.navigationItem.leftBarButtonItem.enabled = !_busy && _ready;
#endif
}

- (void)textViewDidChange:(UITextView *)textView {
    [self refreshButton];
}

#ifdef ATOMIC_QWEN4_MILLIE
- (void)resigningActive:(NSNotification *)notification { [self cancelIdleHistory]; }
#endif

- (void)sendQuestion {
    if (!_send.enabled) return;
    NSTimeInterval start = NSProcessInfo.processInfo.systemUptime;
    NSString *question = self.question;
    _busy = YES;
    [self refreshButton];
    [_input resignFirstResponder];
    _answer.text = @"";
    _metrics.text = @"";
    _status.text = @"Generating…";
#ifdef ATOMIC_QWEN4_CHAT
    const BOOL smoke = _measuringSmoke;
#ifdef ATOMIC_QWEN4_MILLIE
    [self cancelIdleHistory];
    if (!smoke && [self->_engine isKindOfClass:MillieChat.class] && ((MillieChat *)self->_engine).interactiveThinking) {
        self->_status.text = @"Thinking…";
    }
    if (!smoke && [self->_engine isKindOfClass:MillieChat.class] && ((MillieChat *)self->_engine).searchNextQuestion) {
        self->_status.text = @"Searching the web…";
    }
#endif
    const BOOL idleDisabled = UIApplication.sharedApplication.idleTimerDisabled;
    if (smoke) UIApplication.sharedApplication.idleTimerDisabled = YES;
    __block unsigned updates = 0;
    __block NSTimeInterval firstVisible = 0;
    __block NSTimeInterval lastVisible = 0;
    __block NSTimeInterval longestGap = 0;
#endif
    dispatch_async(_worker, ^{
        NSString *status = [self->_engine replyTo:question since:start update:^(NSString *text, NSString *metrics) {
#ifdef ATOMIC_QWEN4_CHAT
            if (smoke && updates++ % 16 == 0) {
                fprintf(stderr, "Qwen4 progress %s available=%zu\n", metrics.UTF8String, os_proc_available_memory());
            }
#endif
            dispatch_async(dispatch_get_main_queue(), ^{
#ifdef ATOMIC_QWEN4_CHAT
                if (smoke && text.length && ![text isEqualToString:self->_answer.text]) {
                    const NSTimeInterval now = NSProcessInfo.processInfo.systemUptime;
                    if (!firstVisible) firstVisible = now;
                    if (lastVisible) longestGap = MAX(longestGap, now - lastVisible);
                    lastVisible = now;
                }
#endif
                self->_answer.text = text;
                if (text.length) [self->_answer scrollRangeToVisible:NSMakeRange(text.length - 1, 1)];
                self->_metrics.text = metrics;
            });
        }];
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_status.text = status ?: @"Reply complete";
#ifdef ATOMIC_QWEN4_CHAT
            if (smoke) {
                self->_measuringSmoke = NO;
                UIApplication.sharedApplication.idleTimerDisabled = idleDisabled;
                NSDictionary *result = @{@"status": self->_status.text, @"text": self->_answer.text,
                                         @"first_text_s": @(firstVisible ? firstVisible - start : -1),
                                         @"last_text_s": @(lastVisible ? lastVisible - start : -1),
                                         @"max_gap_s": @(longestGap),
                                         @"total_s": @(NSProcessInfo.processInfo.systemUptime - start),
                                         @"metrics": self->_metrics.text, @"thermal": @(NSProcessInfo.processInfo.thermalState)};
                NSData *json = [NSJSONSerialization dataWithJSONObject:result options:0 error:nil];
                fprintf(stderr, "Qwen4 result %.*s\n", (int)json.length, (const char *)json.bytes);
            }
#endif
            self->_busy = NO;
#ifdef ATOMIC_QWEN4_MILLIE
            if ([self->_engine isKindOfClass:MillieChat.class]) {
                [self configureMillieMenu];
                MillieChat *chat = (MillieChat *)self->_engine;
                if (!smoke && chat.needsIdleHistory) [self scheduleIdleHistory:chat];
            }
#endif
            [self refreshButton];
#ifdef ATOMIC_QWEN4_CHAT
            // Only submit launch arguments. Never send an edited question.
#ifdef ATOMIC_QWEN4_MILLIE
            if (smoke && [self->_engine isKindOfClass:MillieChat.class] && [question isEqualToString:self.question]) {
                NSString *next = [(MillieChat *)self->_engine nextTestPromptAfter:status];
                if (next.length) {
                    self->_input.text = next;
                    self->_measuringSmoke = YES;
                    [self refreshButton];
                    MillieChat *chat = (MillieChat *)self->_engine;
                    if (chat.needsIdleHistory) {
                        self->_busy = YES;
                        [self refreshButton];
                        UIApplication.sharedApplication.idleTimerDisabled = YES;
                        dispatch_async(self->_worker, ^{
                            [chat prepareIdleHistoryUnless:^BOOL{ return NO; }];
                            dispatch_async(dispatch_get_main_queue(), ^{
                                UIApplication.sharedApplication.idleTimerDisabled = idleDisabled;
                                self->_busy = NO;
                                [self refreshButton];
                                if ([next isEqualToString:self.question]) [self sendQuestion];
                            });
                        });
                        return;
                    }
                    [self sendQuestion];
                    return;
                }
            }
#endif
            if (smoke && self->_followUp.length && (!status || [status isEqualToString:@"Reply length limit reached"]) &&
                [question isEqualToString:self.question]) {
                self->_input.text = self->_followUp;
                self->_followUp = nil;
                self->_measuringSmoke = YES;
                [self refreshButton];
                [self sendQuestion];
            } else if (smoke && self->_repeatSmoke && !status && [question isEqualToString:self.question]) {
                self->_repeatSmoke = NO;
                self->_measuringSmoke = YES;
                [self sendQuestion];
            }
#endif
        });
    });
}
@end

@interface ChatScene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@end
@implementation ChatScene
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [[UINavigationController alloc] initWithRootViewController:[ChatController new]];
    [self.window makeKeyAndVisible];
}
@end

@interface ChatApp : UIResponder <UIApplicationDelegate>
@end
@implementation ChatApp
@end

int main(int argc, char **argv) {
#ifdef ATOMIC_QWEN4_CHAT
    setenv("LLAMA_QWEN4_STREAM_TOKEN_ROWS", "1", 0);
#ifdef ATOMIC_QWEN4_IOS_LAB
    @autoreleasepool {
        NSUserDefaults *options = NSUserDefaults.standardUserDefaults;
        if ([options boolForKey:@"QwenNoCache"]) setenv("ATOMIC_QWEN4_NOCACHE", "1", 1);
        if ([options boolForKey:@"QwenSecondChance"]) setenv("ATOMIC_QWEN4_SECOND_CHANCE", "1", 1);
        NSString *prefetch = [options stringForKey:@"QwenPrefetch"];
        if ([prefetch isEqualToString:@"4"] || [prefetch isEqualToString:@"0"]) {
            setenv("ATOMIC_QWEN4_PREFETCH", prefetch.UTF8String, 1);
        }
    }
#endif
#endif
#if TARGET_OS_SIMULATOR
#ifdef ATOMIC_QWEN4_CHAT
    // MTLSimDevice can crash when async readback wraps a host pointer.
    setenv("GGML_METAL_SIM_SYNC_READBACK", "1", 0);
    setenv("LLAMA_QWEN4_IOS_SIMULATOR", "1", 0);
#endif
    setenv("GGML_METAL_SHARED_BUFFERS_ENABLE", "1", 0);
    setenv("GGML_METAL_NO_RESIDENCY", "1", 0);
    setenv("GGML_METAL_FUSION_DISABLE", "1", 0);
    setenv("GGML_METAL_CONCURRENCY_DISABLE", "1", 0);
#endif
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([ChatApp class]));
    }
}

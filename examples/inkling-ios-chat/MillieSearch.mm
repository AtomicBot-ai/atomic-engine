#import "MillieSearch.h"

namespace {
constexpr NSUInteger maxResponse = 2 * 1024 * 1024;
NSString *trim(NSString *value) {
    return [value stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

NSString *plain(NSString *html) {
    NSString *s = [html stringByReplacingOccurrencesOfString:@"<[^>]*>" withString:@""
        options:NSRegularExpressionSearch range:NSMakeRange(0, html.length)];
    for (NSArray *pair in @[@[@"&quot;", @"\""], @[@"&#x27;", @"'"], @[@"&#39;", @"'"],
                            @[@"&lt;", @"<"], @[@"&gt;", @">"], @[@"&nbsp;", @" "], @[@"&amp;", @"&"]]) {
        s = [s stringByReplacingOccurrencesOfString:pair[0] withString:pair[1]];
    }
    return trim(s);
}

NSArray *parseDuckDuckGo(NSData *data) {
    NSString *html = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    if (!html.length) return @[];
    NSRegularExpression *links = [NSRegularExpression regularExpressionWithPattern:
        @"<a\\b([^>]*\\bclass=\"[^\"]*\\bresult__(a|snippet)\\b[^\"]*\"[^>]*)>(.*?)</a>"
        options:NSRegularExpressionDotMatchesLineSeparators error:nullptr];
    NSRegularExpression *href = [NSRegularExpression regularExpressionWithPattern:@"\\bhref=\"([^\"]+)\""
        options:0 error:nullptr];
    NSMutableArray *rows = [NSMutableArray array];
    NSMutableDictionary *current = nil;
    for (NSTextCheckingResult *hit in [links matchesInString:html options:0 range:NSMakeRange(0, html.length)]) {
        NSString *text = plain([html substringWithRange:[hit rangeAtIndex:3]]);
        if ([[html substringWithRange:[hit rangeAtIndex:2]] isEqual:@"snippet"]) {
            if (current) current[@"snippet"] = text;
            continue;
        }
        if (rows.count >= 3) break;
        current = nil;
        NSTextCheckingResult *link = [href firstMatchInString:html options:0 range:[hit rangeAtIndex:1]];
        if (!link || !text.length) continue;
        NSString *url = plain([html substringWithRange:[link rangeAtIndex:1]]);
        NSURLComponents *parts = [NSURLComponents componentsWithString:url];
        if ([parts.host.lowercaseString isEqual:@"duckduckgo.com"] ||
            [parts.host.lowercaseString hasSuffix:@".duckduckgo.com"]) {
            url = nil;
            for (NSURLQueryItem *item in parts.queryItems) if ([item.name isEqual:@"uddg"]) url = item.value;
        }
        NSURL *source = url.length ? [NSURL URLWithString:url] : nil;
        if (!source.host.length || ![@[@"https",@"http"] containsObject:source.scheme.lowercaseString]) continue;
        current = [@{@"title":text, @"url":url, @"snippet":@""} mutableCopy];
        [rows addObject:current];
    }
    return rows;
}

NSArray *parseExa(NSData *data) {
    NSString *body = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    body = [body stringByReplacingOccurrencesOfString:@"\r\n" withString:@"\n"];
    if (!body.length) return @[];
    NSMutableArray *events = [NSMutableArray array];
    for (NSString *block in [body componentsSeparatedByString:@"\n\n"]) {
        NSMutableArray *lines = [NSMutableArray array];
        for (NSString *line in [block componentsSeparatedByString:@"\n"]) {
            if ([line hasPrefix:@"data:"]) [lines addObject:trim([line substringFromIndex:5])];
        }
        if (lines.count) [events addObject:[lines componentsJoinedByString:@"\n"]];
    }
    if (!events.count) [events addObject:body];
    for (NSString *event in events.reverseObjectEnumerator) {
        NSData *bytes = [event dataUsingEncoding:NSUTF8StringEncoding];
        id envelope = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:nullptr];
        if (![envelope isKindOfClass:NSDictionary.class]) continue;
        NSDictionary *result = envelope[@"result"];
        if (![result isKindOfClass:NSDictionary.class]) continue;
        if (envelope[@"error"] || (result[@"isError"] && ![result[@"isError"] isEqual:@NO])) return @[];
        if (![result[@"content"] isKindOfClass:NSArray.class]) continue;
        NSMutableString *text = [NSMutableString string];
        for (id part in result[@"content"]) {
            if ([part isKindOfClass:NSDictionary.class] && [part[@"type"] isEqual:@"text"] &&
                [part[@"text"] isKindOfClass:NSString.class]) [text appendFormat:@"\n%@", part[@"text"]];
        }
        NSMutableArray *rows = [NSMutableArray array];
        for (NSString *block in [text componentsSeparatedByString:@"\nTitle:"]) {
            NSArray *lines = [block componentsSeparatedByString:@"\n"];
            NSString *title = trim(lines.firstObject), *url = nil, *snippet = @"";
            if (!title.length) continue;
            for (NSString *line in lines) {
                if ([line hasPrefix:@"URL:"]) url = trim([line substringFromIndex:4]);
                if ([line hasPrefix:@"Highlights:"] || [line hasPrefix:@"Text:"]) {
                    NSRange match = [block rangeOfString:line];
                    snippet = trim([block substringFromIndex:match.location + [line rangeOfString:@":"].location + 1]);
                    break;
                }
            }
            NSURL *parsed = url.length ? [NSURL URLWithString:url] : nil;
            if (!parsed.host.length || ![@[@"https", @"http"] containsObject:parsed.scheme.lowercaseString]) continue;
            if (snippet.length > 1600) snippet = [snippet substringWithRange:
                [snippet rangeOfComposedCharacterSequencesForRange:NSMakeRange(0, 1600)]];
            [rows addObject:@{@"title":title, @"url":url, @"snippet":snippet}];
            if (rows.count == 3) break;
        }
        return rows;
    }
    return @[];
}
}

@interface MillieSearch () <NSURLSessionDataDelegate>
@end

@implementation MillieSearch {
    NSMutableData *_body;
    dispatch_semaphore_t _done;
    NSTimeInterval _start;
    NSArray *_sources;
    NSString *_query;
    BOOL _primary;
}

- (instancetype)initWithQuery:(NSString *)query {
    if (!(self = [super init])) return nil;
    _done = dispatch_semaphore_create(0);
    _start = NSProcessInfo.processInfo.systemUptime;
    _query = [query copy];
    [self startProvider:YES];
    return self;
}

- (void)startProvider:(BOOL)primary {
    _primary = primary;
    _body = [NSMutableData data];
    NSString *url = primary ? @"https://html.duckduckgo.com/html/" : @"https://mcp.exa.ai/mcp";
    NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:url]];
    request.HTTPMethod = @"POST";
    if (primary) {
        [request setValue:@"application/x-www-form-urlencoded" forHTTPHeaderField:@"Content-Type"];
        [request setValue:@"text/html" forHTTPHeaderField:@"Accept"];
        NSString *value = [_query stringByAddingPercentEncodingWithAllowedCharacters:NSCharacterSet.alphanumericCharacterSet];
        request.HTTPBody = [[@"q=" stringByAppendingString:value] dataUsingEncoding:NSUTF8StringEncoding];
    } else {
        [request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
        [request setValue:@"application/json, text/event-stream" forHTTPHeaderField:@"Accept"];
        request.HTTPBody = [NSJSONSerialization dataWithJSONObject:@{
            @"jsonrpc":@"2.0", @"id":@1, @"method":@"tools/call",
            @"params":@{@"name":@"web_search_exa", @"arguments":@{@"query":_query, @"numResults":@3}}
        } options:0 error:nullptr];
    }
    NSURLSessionConfiguration *configuration = NSURLSessionConfiguration.ephemeralSessionConfiguration;
    configuration.timeoutIntervalForResource = primary ? 4 : MAX(0.1, 10 - (NSProcessInfo.processInfo.systemUptime - _start));
    configuration.HTTPCookieStorage = nil;
    configuration.URLCredentialStorage = nil;
    NSURLSession *session = [NSURLSession sessionWithConfiguration:configuration delegate:self delegateQueue:nil];
    [[session dataTaskWithRequest:request] resume];
    [session finishTasksAndInvalidate];
}

- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task
    willPerformHTTPRedirection:(NSHTTPURLResponse *)response newRequest:(NSURLRequest *)request
    completionHandler:(void (^)(NSURLRequest *))completionHandler {
    completionHandler(nil);
}

- (void)URLSession:(NSURLSession *)session dataTask:(NSURLSessionDataTask *)task didReceiveData:(NSData *)data {
    if (data.length > maxResponse - _body.length) [task cancel];
    else [_body appendData:data];
}

- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task didCompleteWithError:(NSError *)error {
    NSHTTPURLResponse *http = (NSHTTPURLResponse *)task.response;
    _sources = !error && http.statusCode == 200 ? (_primary ? parseDuckDuckGo(_body) : parseExa(_body)) : @[];
    if ([NSUserDefaults.standardUserDefaults stringForKey:@"SmokePrompt"].length) {
        fprintf(stderr, "Qwen4 provider http=%ld networkError=%ld bytes=%lu rows=%lu\n",
                (long)http.statusCode, (long)error.code, (unsigned long)_body.length, (unsigned long)_sources.count);
    }
    _body = nil;
    _elapsed = NSProcessInfo.processInfo.systemUptime - _start;
    if (_primary && !_sources.count && _elapsed < 10) {
        [self startProvider:NO];
        return;
    }
    dispatch_semaphore_signal(_done);
}

- (NSArray *)finish {
    dispatch_semaphore_wait(_done, DISPATCH_TIME_FOREVER);
    return _sources;
}
@end

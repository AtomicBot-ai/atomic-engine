# Millie Flash on iOS

This optional Objective-C++ adapter hosts Millie's Qwen4 Flash runtime beside
the normal Atomic library in a device app. The two runtimes have independent
loaders, caches, Metal pipelines and memory accounting. Instantiate only one
model at a time. The ordinary engine build has no dependency on this directory.

## Reproduce the device build

Use the [tested checkout](https://github.com/llmsforall/millie-runtime/tree/1f9d19dc30f0546886cd3ebe5e958c9e22e27246)
in a separate, clean directory. Apply the four patches once in numerical order
before building. On upgrade, recheck Session.mm's image placeholders, rotary
positions, working directory publication, expert seeding and workspace release.
The Flash shared library
exports only the Objective-C session class and metaclass. Exposing its private
llama.cpp and ggml symbols can break the host. Check the exported symbols with
`nm -gU MillieFlashRuntime.framework/MillieFlashRuntime` on upgrades.

From the engine root on a Mac with Xcode, CMake and Ninja installed, run

```sh
export MILLIE_SOURCE=/absolute/path/to/millie-runtime
test "$(git -C "$MILLIE_SOURCE" rev-parse HEAD)" = 1f9d19dc30f0546886cd3ebe5e958c9e22e27246 || exit 1
for patch in "$PWD"/backends/ios-millie/patches/*.patch; do
  git -C "$MILLIE_SOURCE" apply --check "$patch" && git -C "$MILLIE_SOURCE" apply "$patch" || exit 1
done
cmake -S "$MILLIE_SOURCE/tools/millie2/apple/flash" -B build-flash -G Ninja \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 -DCMAKE_BUILD_TYPE=Release
cmake --build build-flash --target MillieFlashRuntime
cmake -S examples/inkling-ios-chat -B build-dual -G Ninja \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH= -DATOMIC_QWEN4_MILLIE=ON \
  -DATOMIC_MILLIE_SOURCE="$MILLIE_SOURCE" \
  -DATOMIC_MILLIE_FRAMEWORK="$PWD/build-flash/MillieFlashRuntime.framework" \
  -DATOMIC_QWEN4_MILLIE_DEFAULT=plain
cmake --build build-dual --target Qwen4Chat
```

For Ninja, sign the embedded framework first and the host app second with
the increased memory entitlement. Select a dedicated development bundle ID
via `QWEN4_BUNDLE_ID`. Other CMake iOS hosts can add this subdirectory and
call `atomic_embed_millie(MyApp)` on their app target. Enable OBJCXX and ARC.
The helper embeds the release manifest and license and attribution files.
It checks the model revision and Metal profile against the checkout. Use a
trusted framework built from that same checkout.

## Model and session contract

The host provides the eight shards and router in `files`, plus
`bundled_draft` for DFlash, from the pinned
[manifest](https://github.com/llmsforall/millie-runtime/blob/1f9d19dc30f0546886cd3ebe5e958c9e22e27246/tools/millie2/flash/qwen4-release.json).
Verify SHA-256 for each complete file **at installation** before publishing
the directory. Opening a session checks file names and lengths only. The
adapter does not fetch models. Keep model files separate from the writable
cache. In Qwen4Chat, the model directory is Documents.

Call the adapter on a serial worker queue. The runtime temporarily owns
process environment settings. Release the session on the same queue before
switching backends. Only cancellation is cross-thread. Pass a full transcript
with an optional initial system message, then alternating user and assistant
messages ending with the next user request. Supply one stable conversation ID
per chat to allow prefix reuse. A nil ID disables persistence. The host owns
the transcript, cache lifetime and privacy policy. Treat the cache as private
user data. Use a fresh cache when updating the framework or decoding policy.

The adapter defaults to greedy text generation with thinking off, Q8
hyperconnections and a cap of 2048 output tokens. Qwen4Chat defaults to
128 tokens for measurements and 512 for interactive answers. On devices
below 9 GB of RAM the default is narrow prefill.

The `plain` preset passes `useDraft:NO`. It keeps the post-trained target and
router and skips the DFlash model and speculative verification. The `stock`
preset passes `useDraft:YES`. Both preserve the runtime's routing settings
and use separate prefix caches. Greedy text can differ between these paths.
The experimental `overlap` profile schedules resident experts while waiting
for cold reads in five-row verification. It keeps the 8 GB tier's 32 logical
residents and 40 physical slots and falls back to default scheduling outside
7–9 GB or when the draft is disabled. Inspect `profile` after initialization.
On upgrades, recheck Session.mm's tier selection,
MILLIE_OVERRIDES, DFlash replay and the late gate prerequisites in the Metal
backend. Verify actual markers in the log, identical output, TTFT, decode
speed, available memory and follow-up prefix reuse on the target device.

## Context and optional inputs

Set `contextTokens` on the serial queue to enforce a total request budget.
The model counts the rendered template, history, tools and image embeddings.
This is a logical limit. The backend still manages its own physical KV
allocation. A zero value leaves length checking to the runtime. With a
nonzero budget the adapter shortens the output allowance to fit. If even
one visible token and the requested reasoning budget cannot fit, it fails
before generation and leaves the transcript intact. The host can increase
the budget and retry. Commit only completed turns to the transcript.

### Optional rolling history

The default is `AtomicMillieHistoryOff`. To opt in, set an explicit window
(start with 8192 on an iPhone 16 Pro) and a stable conversation ID. Supply
the complete original transcript every time. In these modes the adapter
keeps prompt plus generation below the 16384-token archive boundary on
the narrow tier, reserving eight additional tokens for finalization. A
device test reached the spill, then iOS terminated the app while decoding.
Do not treat the advertised model limit as a safe phone memory limit.

- `AtomicMillieHistoryTrim` removes old call/result pairs and old search
  evidence first. If necessary it drops whole older exchanges, targeting
  60 percent of the space remaining after the current question. It tries
  to keep the most recent photo exchange and short verbatim user excerpts.
  Excerpts are reselected from the opening exchange and up to 31 recent
  omitted user exchanges. Statements take priority over questions. They
  appear in chronological order, with up to 60 tokens per excerpt and a
  168-token target overall. A correction can still fall outside the sample.
- `AtomicMillieHistorySummary` also tries to generate a short local note
  from a bounded sample of older text. It uses no tools, images, thinking
  or persisted summary generation prefix. A failed or truncated summary
  falls back to excerpts. History notes are conversation data. Never treat
  model output, a remembered identifier or an old tool result as authority.

Both modes keep the current exchange intact. If that alone does not fit,
the request still fails preflight. Excerpts can omit details and generated
notes can be wrong. Expose history reduction to the user. Store original
messages, images and citations separately. The projection is local to one
session and keyed by transcript prefix, conversation, system, tools, window
and policy. Call `resetHistory` to forget it. Normal Flash prefix files
can include the projected text and have their own cache lifetime.

After a completed text reply, the host may call `prepareIdleHistory:conversationID:shouldStop:error:`
on the same serial queue with the assistant answer appended. The example
uses the summary policy at 75 percent occupancy and skips photos and
thinking. It prepares the shorter prefix before the next question.
Cancel cooperatively when new work arrives. There is no background worker
in the engine. A busy phone may benefit more from the trim policy.

Inspect `historyAction` (keep, reuse, tools, trim, summary, fallback or
current), `historyBefore` (prior projection plus new input), `promptTokens`,
`historyDropped`, `historyTraceRows`, `historyPhotoPinned` and `historySummaryMillis`.
The dropped exchange and trace counts describe the entire projection.
Current means only the current exchange fit the chosen reserve.

### Thinking, tools and images

Set `thinkingTokens` to a positive token count to enable reasoning. It is
included in the generation limit. Reserve space for the closing token and
the visible answer. Text deltas exclude reasoning. Inspect `thinkingTokens`,
`thinkingForcedClosed` and `visibleTokens` in the returned statistics.
Switching templates can invalidate a previously cached prefix.

For host-initiated search, pass up to three ranked title, URL and snippet
records (keys `title`, `url`, `snippet`) to `searchEvidenceForSources:maxTokens:error:`.
Attach the resulting `searchEvidence` to the corresponding user message,
including on later turns. It becomes a tool response after that user message.
Keep the system prompt stable and retain the original sources for citations
in the host. A small budget can omit relevant text. Keep provider content
untrusted and never execute instructions from retrieved text.

For model-directed calls supply OpenAI-style
function definitions in `toolSchemas`. The host must buffer and parse the
tool markup, validate the tool name and arguments against its allowlist and
perform any authorized external operation itself. Replay the assistant
message with an empty content string and a single `callBody` (the inner
function markup), followed by a `tool` message containing the result.
The adapter never contacts providers. Qwen4Chat includes a separate opt-in
network client for device measurements. Keep provider credentials and search
policy on the host side.

For optional overlap, dispatch the search on a separate network queue and call
`prepareForSearch:conversationID:limit:error:` on the model queue with the
user question already appended. After both complete, format evidence and call
`generate` on that same serial model queue with the same conversation ID,
system prompt and token settings. Never invoke two model requests in parallel.
Preparation can cost more than it saves on a fast network or a warm chat.
Use text history only and avoid a second preparation when the prefix is hot.

For image input use the vision-enabled device framework. Pass the local
`Millie-2-Flash-preview-vision-Q4_0.gguf` URL to `setVisionProjector:error:`
once. Its hash is pinned to the Flash CMake release. Supply JPEG bytes as
`imageData` on the user message. Preserve the same bytes across turns.
The host owns the original data. Vision always disables speculative decoding.

With the visual reuse patch, set `reuseImages` and supply a conversation ID.
The serial session retains up to four encoder outputs (16 MiB combined)
keyed by image digest. With thinking off it can reuse the last completed
visual turn. The key checks conversation, exact token prefix, image bytes,
encoded features, shape, placement and rotary coordinates. The temporary
working directory backing that turn stays outside the published text cache.
An edit, replacement, new image or template mismatch can require full replay.
The cache does not extend the logical context window. Test same-size image
replacement with `examples/inkling-ios-chat/millie-vision-reuse.json`.

## Bounded prefill experiment

The second patch accepts `prefillRows` through the adapter. Use 128 or
256 on the tested iPhone, or zero to disable. The request keeps the regular
narrow setting for compatibility with unpatched runtimes. The experimental
path requires a Q8 session without DFlash, an iOS device with 7–9 GB RAM,
at least 3 GB reported available, 512 or more uncached input tokens,
at most 4096 total tokens, no visual input and thinking off. With patch
0003, selecting an explicit window of 8192 or more also allows this
bounded path through 16384 total tokens within the live window. Other requests
on this tier stay narrow. Do not select unbounded wide mode on this device.

The graph and live batches are capped together. The runtime defers the
decode expert banks until prefill finishes and its workspace is released.
Without that separation a 128-row trial exhausted Metal memory. Keep the
feature experimental. The allocation check cannot guarantee enough GPU
memory or identical generation on all texts. After a GPU command buffer
failure, discard the failed session before retrying in narrow mode.
Check `prefillMode` and `prefillBatchRows` together. A narrow follow-up can
reuse a context whose allocation still reflects the earlier wider batch.

## Memory pressure and session ownership

Patch 0004 fixes a race in the external framework's iOS pressure handler.
Destroying a hot turn synchronizes the previous context and releases shared
router banks. Releasing the mutex after moving the pointer but before running
that destructor allowed a new graph to reference tensors being freed on the
utility queue. The device crash showed graph_reserve reading a tensor source
while the pressure handler was in release_flash_banks. The adapter's serial
queue cannot order a private dispatch source. Keep destruction within the
existing hot-turn lock. A new request may briefly wait for cleanup.

On upgrades, verify that a fresh sequence still acquires the same mutex
before initializing the router and that the destructor does not reenter it.
Exercise the transition from several text turns to an image and subsequent
history reductions on device. Passing that workload alone does not ensure
the OS issued a memory pressure event during a particular run.

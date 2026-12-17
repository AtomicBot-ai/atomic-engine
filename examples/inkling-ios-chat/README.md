# Atomic Engine on iPhone

The three reference apps build the engine and ggml from this checkout.
Each has its own bundle ID and Documents directory.

- [Qwen4Chat](#qwen4-35b-a3b-on-iphone-and-simulator) runs Qwen4 35B-A3B IQ2_XS.
- `InklingIQ1S` uses the sources in [`iq1/`](iq1) and loads
  `Inkling-2-Mini-AD-IQ1_S.gguf` (6.88 GB). Its bundle ID is
  `com.atomicengine.inklingiq1`.
- `InklingIQ2M` uses the sources in this directory and loads
  `Inkling-2-Mini-AD-IQ2_M.gguf` (8.67 GB). Its bundle ID is
  `com.atomicengine.inklingchat`.

## Build and run Inkling 2 Mini

Use Xcode, CMake 3.21 or later, and an arm64 iPhone running iOS 18 or later.
From the repository root, generate the device project and build both targets:

```sh
cmake -S examples/inkling-ios-chat -B build-inkling-ios -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0
cmake --build build-inkling-ios --config Release --target InklingIQ1S InklingIQ2M \
  -- CODE_SIGNING_ALLOWED=NO
```

The unsigned device apps are in `build-inkling-ios/Release-iphoneos/`.
To install one, open
`build-inkling-ios/InklingChat.xcodeproj`, select the `InklingIQ1S` or
`InklingIQ2M` scheme, choose your signing team and connected iPhone, and run.
If your team requires a different bundle ID, pass
`-DINKLING_IQ1S_BUNDLE_ID=your.iq1.bundle` or
`-DINKLING_IQ2M_BUNDLE_ID=your.iq2.bundle` at configure time and use that same
ID when copying the model.

Download the matching file from the
[pinned AtomicChat GGUF revision](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF/tree/309509848b3151419aa26d069eb03db57fd29a00).
This example transfers IQ1_S into the installed app's data container:

```sh
hf download AtomicChat/Inkling-2-Mini-GGUF Inkling-2-Mini-AD-IQ1_S.gguf \
  --revision 309509848b3151419aa26d069eb03db57fd29a00 --local-dir models
xcrun devicectl list devices
xcrun devicectl device copy to --device '<device-id>' \
  --source models/Inkling-2-Mini-AD-IQ1_S.gguf \
  --domain-type appDataContainer --domain-identifier com.atomicengine.inklingiq1 \
  --destination Documents/Inkling-2-Mini-AD-IQ1_S.gguf
```

For IQ2_M, use `Inkling-2-Mini-AD-IQ2_M.gguf` and
`com.atomicengine.inklingchat`. Relaunch once the entire file has copied. Wait
for the ready status, then send a short question and check for a streamed
response, time to first token, and generation speed.

## Embed Inkling in a separate iOS app

1. Pin Atomic Engine to a commit from this branch. For a CMake-based app, use
   [`CMakeLists.txt`](CMakeLists.txt) as the template for linking the `llama`
   target and enabling the static Metal backend with embedded shaders. For an
   existing Xcode-only app, build the `llama` target with the same CMake
   configuration above and collect the static archives under
   `build-inkling-ios/engine/`. Link them in this order:
   `libllama.a`, `libggml.a`, `libggml-metal.a`, `libggml-cpu.a`, and
   `libggml-base.a`. Link Foundation, Metal, MetalKit, and Accelerate. The
   reference targets also link UIKit for their UI.
2. Add one copy of [`Inkling.h`](iq1/Inkling.h) and
   [`Inkling.mm`](iq1/Inkling.mm) to the host target with Objective-C++17 and ARC.
   Add the engine's `include`, `ggml/include`, and `src` to the header search
   paths. A Swift target can expose `Inkling.h` through its bridging header.
   [`main.mm`](iq1/main.mm) shows the reference UI, model lookup, and queue usage.
   The host app supplies its own entry point, UI, signing, and model location.
3. Keep a complete GGUF on disk at a stable, readable path for the lifetime of
   its model instance. Pass the path to `loadFromPath:` once on a serial worker
   queue. A `nil` return means it is ready. On a load failure or model switch,
   release the old `Inkling` instance on that queue and create a new one. Both
   quants use the same wrapper. The selected GGUF path determines the quant.
4. Call `replyTo:since:update:` on the same queue after loading succeeds. Pass a
   start time from `NSProcessInfo.processInfo.systemUptime`. The callback runs
   on the worker queue and receives the full answer so far plus a metrics
   string. Dispatch UI updates to the main queue. The return value is a final
   status string or `nil` on normal completion. Release the wrapper on its
   worker queue after outstanding generation finishes.

Start with the reference profile. It uses Metal `MTL0`, a 4 GiB engine budget,
a 1,024-token context, a 256-token microbatch, Q4_0 KV cache, and greedy decoding.
The budget covers engine allocations tracked by Atomic Engine. Measure total
iOS process memory separately. The wrapper prepares a text-only, single-turn
prompt, clears the KV cache for each question, and emits up to 128 tokens per
answer. The examples run with one context and one active request.

Both models previously generated on a physical iPhone 15 with a 4 GiB engine
budget. Those experimental builds used a local engine worktree, and the IQ1_S
profiling build also enabled experimental Metal settings. The reference targets
use the engine defaults for those settings. Validate loading, streamed
generation, total process memory, and throughput on the target devices with
the host app's own build. The simulator scripts require a separate simulator
engine setup.

## Qwen4 35B-A3B on iPhone and Simulator

Use this mobile branch, Xcode, CMake 3.21 or later and an arm64 iPhone
running iOS 18 or later. The app expects the original filename in Documents.
The [AtomicChat collection](https://huggingface.co/collections/AtomicChat/qwen-4-35b-a3b)
contains several quants. Download **IQ2_XS** for this target.

```sh
git clone --branch codex/inkling-ios-handoff https://github.com/AtomicBot-ai/atomic-engine.git
cd atomic-engine
file=Qwen4-35B-A3B-AD-IQ2_XS.gguf
hf download AtomicChat/Qwen4-35B-A3B-GGUF "$file" \
  --revision 408521f14680309bbf5a4dc69dfecbdb156daa29 --local-dir .work/models
MODEL="$PWD/.work/models/$file"
echo "25aeccd8ed49780348d9f926efc6c87090d09f29e73f61d256cbf6a2be580f52  $MODEL" | shasum -a 256 -c -
cmake -S examples/inkling-ios-chat -B build-qwen4-ios -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0
open build-qwen4-ios/InklingChat.xcodeproj
```

Select the Qwen4Chat scheme, your signing team and the connected iPhone.
Run once to install the app, then stop it before copying the 24.23 GB file.
If you configured a different `QWEN4_BUNDLE_ID`, substitute it below.

```sh
xcrun devicectl list devices
DEVICE='<device-id>'
xcrun devicectl device copy to --device "$DEVICE" --source "$MODEL" \
  --domain-type appDataContainer --domain-identifier com.atomicengine.qwen4 \
  --destination "Documents/$file"
xcrun devicectl device process launch --device "$DEVICE" com.atomicengine.qwen4
```

### Automatic execution profile

The app uses a 4 GiB engine budget, 1024 context tokens, microbatches of 32,
Q4_0 KV, and greedy single-turn text generation with reasoning off. The budget
includes the existing 2 GiB runtime reservation. It does not bound process RSS.
The engine reads routed experts and Q4_0 PLE rows from the original GGUF.
The app opts into `LLAMA_QWEN4_STREAM_TOKEN_ROWS=1` to read Q4_0 input rows
on demand when the output matrix is separate. This saves about 273 MiB of
resident weights at the cost of a file read per input token. During initial
loading, this profile also uses the existing Metal shared-buffer capability
to read directly into exclusively owned weight storage. The A16 otherwise
requests a second 417,177,600-byte copy of the output matrix and exceeds the
budget. Private storage and direct I/O retain the standard loading path.

The tokenizer, 40-layer model label and reference template come from
llama.cpp 74e7f44650e264c311e777cd894e24f9847dc050. When updating, compare
the single-user, no-tools prompt against the template with reasoning effort
off. This port targets existing MoE GGUF files. It does not include the
upstream dense model, converter or server changes.

### Simulator build

Run from the repository root with one booted arm64 iPhone simulator and
`MODEL` set to the downloaded file path.

```sh
cmake -S examples/inkling-ios-chat -B build-qwen4-sim \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphonesimulator \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-qwen4-sim --target Qwen4Chat
codesign --force --sign - build-qwen4-sim/Qwen4Chat.app
xcrun simctl install booted build-qwen4-sim/Qwen4Chat.app
data=$(xcrun simctl get_app_container booted com.atomicengine.qwen4 data)
cp "$MODEL" "$data/Documents/Qwen4-35B-A3B-AD-IQ2_XS.gguf"
xcrun simctl launch --console booted com.atomicengine.qwen4 \
  -SmokePrompt 'What is 2 + 2? Reply with the number only.'
```

Look for a completed `Qwen4 result` with answer `4`. Omit `-SmokePrompt`
for interactive use. On either platform this option submits one question,
keeps the screen awake during generation, and logs the test answer, timing and
available process memory. Use a non-sensitive test question. On a signed device
build, pass the same launch arguments after the bundle ID with
`xcrun devicectl device process launch --console --device DEVICE com.atomicengine.qwen4 --`.
Available process memory is an instantaneous iOS estimate.
Only the simulator app requests synchronous Metal readback and CPU expert
projections because the virtual GPU lacks the required indexed matmul support.
The device build uses the existing Metal executor. Measure memory, correctness
and speed separately on hardware before relying on that profile.

### What runs automatically

Both builds group up to 32 prompt tokens so tokens routed to the same expert
can share a read. If context creation fails, the app retries with a microbatch
of 8. Generation errors do not trigger a retry. Each question clears sequence
memory. Replies are limited to 128 tokens.

- **iPhone** uses Metal expert batches, budgeted prefetch and in-graph greedy
  selection. The sampler can fall back to host selection. If context creation
  with the sampler fails, the app first retries without it. The sampler API
  may still copy logits. No extra draft model is required.
- **Simulator** uses synchronous Metal readback, host greedy selection and
  CPU expert projections. Four dispatch lanes share each weight row across
  routed inputs. For eight-way decode the reader batches positioned reads
  when the ledger can admit all slices. Leases stay pinned until the lanes
  join. Tighter budgets or unsupported layouts use the existing fallback.

The grouped work, positioned reads and graph selection adapt ideas from
PolyStrata 2a4cdcced (`engine/metal/kernels/moe_mm.metal`,
`engine/src/core/expert_source.cpp`, `engine/metal/src/engine/window.cpp`).
They use Atomic's existing reader, ggml dot products and llama.cpp sampler.

### Measurements and reproduction

Use a Release build. For a device check, launch with the following arguments.
Omit the test arguments for normal interactive use.

```sh
xcrun devicectl device process launch --terminate-existing --console \
  --device "$DEVICE" com.atomicengine.qwen4 -- -QwenMeasurePrompt YES \
  -SmokePrompt 'Count from 1 to 30 in order, separated by commas. Output only the numbers.'
```

The app counts prompt formatting in the 43 input tokens. TTFT starts after
model load and includes prompt processing. Decode speed excludes the first
token. The expected answer lists 1 through 30 (109 tokens). The measurements
below are individual runs. Simulator uses the Mac CPU, storage and file cache.

- On iPhone 14 Pro (A16, iOS 27.2.1), **IQ2_XS**, Metal reported address
  batches, priority readers and eight prefetch candidates. Graph selection
  returned the expected answer at 2.30 tok/s with 13.99 s TTFT. Earlier host
  selection runs ranged from 2.06 to 2.30 tok/s. These runs do not establish
  a speedup from graph selection alone.
- In iPhone 18 Pro Simulator, **IQ2_XS** returned the same text at 2.57 tok/s
  before batched reads and 3.07 tok/s with them. A device file transfer was
  active during that comparison. A separate launch with the combined defaults
  produced the same 109 tokens at 2.92 tok/s with 12.79 s TTFT. Simulator
  timings vary with host load and cache state.
- An earlier simulator build ran **Qwen4-35B-A3B-AD-Q4_K_M-Compact.gguf**
  at 2.65 tok/s with 8.08 s TTFT and a 6 GiB budget. That build used a
  different CPU path. The 4 GiB device profile targets IQ2_XS only. IQ3_S
  has not been tested here.

`-QwenMeasurePrompt YES` reports the engine ledger peak, expert misses,
logical expert bytes and whether the graph returned the first token.
`-QwenRepeatPrompt YES` repeats the unchanged smoke question once in the
same process. In an A16 host-selection run, TTFT was 14.31 s then 14.21 s,
with 84 then zero new Metal pipelines. Each prompt requested 4.26 GB of
expert data and missed 13,092 times. Logical bytes include OS cache hits.

In a separate 99-token Simulator prompt experiment, raising the microbatch
from 8 to 32 reduced logical expert reads from 16.05 to 9.16 GB. Grouping
the CPU dot products reduced observed TTFT further, from 8.90 to 5.51 s.
The original 8-token run took 23.21 s immediately after boot. All three
returned the same five tokens. Cache warmth can affect these timings.

### Measuring the mobile Qwen4 profile on an iPhone

Use the Qwen4Chat device build above with a dedicated test bundle ID. To
compile the optional expert experiments, add `-DATOMIC_QWEN4_IOS_LAB=ON`
when configuring the example. This option defaults to OFF. The experiment
switches apply to that build on a physical iPhone only. Install the app and
put the verified IQ2_XS file in its Documents directory before measuring.
Use the same signing entitlements throughout the comparison.

From the engine checkout, with Xcode selected and Python 3.9 or later:

```sh
runner=examples/inkling-ios-chat/measure-qwen4.py
prompt='Explain how a lighthouse helps ships navigate at night.'
python3 "$runner" --device "$DEVICE" --prompt "$prompt" --output base.log
python3 "$runner" --device "$DEVICE" --prompt "$prompt" --output profile.log --profile
python3 "$runner" --device "$DEVICE" --prompt "$prompt" --output cache.log --second-chance
python3 "$runner" --device "$DEVICE" --prompt 'Remember order WREN-804-Z. Reply only OK.' \
  --follow-up 'What is the order number?' --reuse --output follow.log
```

Supply `--bundle` if you changed the example bundle ID. Each invocation
requires USB by default, terminates the previous test process, and
launches a fresh one. Use `--allow-wireless` to launch an already installed
app over a paired local network. The runner never transfers weights.
A follow-up runs in the same process as its first
turn. Logs contain the prompts and replies. Use synthetic text and a new
output path for each run. Run tests one at a time without competing builds,
GPU work, or file transfers.

The runner requests 2,048 context tokens, microbatches of 64 (fallback 8),
Metal including the output layer, Q4_0 KV, greedy sampling, reasoning off,
and up to 128 reply tokens. This profile is opt-in. The default example
launch remains single-turn. Options:

- `--tokens N` limits the reply to 1–128 tokens.
- `--cooldown` waits up to four minutes before model load for iOS to report a
  nominal or fair thermal state. If the device is still too warm it skips
  the run. Check the starting and ending thermal states in the log.
- `--microbatch N` requests 64, 128 or 256 prompt tokens per microbatch.
  Check `ubatch` in the prompt statistics for the actual setting.
- `--budget N` sets the engine budget in MiB (4,096–6,144, default 4,096).
  Check footprint and available process memory on the device. Larger budgets
  can cause termination under memory pressure.
- `--split` selects the two-file PLE variant in Documents.
- `--nocache` tries a separate F_NOCACHE descriptor for routed weights,
  preserving buffered reads of token and PLE rows.
- `--second-chance` lets an unpinned expert with a cache hit survive one
  eviction pass under plain LRU, with at most eight rotations per eviction.
- `--prefetch 4` or `--prefetch 0` reduces or disables speculative expert
  reads. Omit for the engine's automatic selection.
- `--follow-up TEXT` includes the first turn and its answer in a second
  prompt. Add `--reuse` to skip the exact evaluated prefix if token IDs and
  the live sequence position match. Otherwise the prompt is recomputed.
  Check `Qwen4 input` for the actual number reused. This experiment handles
  two turns and does not implement a conversation truncation policy.

Compare answer text and token counts before comparing rates. `Qwen4 result`
reports the first and last text updates on the main queue, maximum gap
between updates, elapsed seconds, thermal state, and generation metrics.
The timer starts when sending a question after model loading. The displayed
decode rate excludes the first token. `Qwen4 stats` separates prompt and
decode, including logical expert bytes, cache counters, and the memory
ledger. OS caching can change actual storage traffic. With `--profile`,
host intervals can overlap GPU execution and other host intervals. Do not
sum them or use instrumented timings alone for a speed claim. Compare
unprofiled runs at similar thermal states.

### Optional Millie backend in Qwen4Chat

See the [iOS backend build instructions](../../backends/ios-millie/README.md).
The default build has Millie disabled. In a dual build use
`--millie-profile atomic` for the regular Atomic loader, `plain` for
Millie without a draft, `stock` for Millie with DFlash, or `overlap` for
overlapping Metal work with expert reads during verification. The runner
checks the effective Millie profile. A follow-up uses
the same transcript and conversation ID. Normal interactive launches start
a fresh chat and retain earlier turns in that session. The standalone
comparison below remains an independent control.

In the interactive dual build the settings button selects a logical context
budget and thinking mode. Automatic keeps the underlying runtime limit
with the default **Keep all** policy.
Input and reused counts include special tokens. The reasoning count excludes
the closing delimiter. Thinking text is never shown or logged by this adapter.
The photo button requires the matching projector in Documents. Select a
single picture in the system picker, type a question and send. Tap the
checkmark to remove the pending photo. Qwen4Chat keeps the downsampled
JPEG in that conversation's in-memory transcript. The patched framework
can reuse matching images and completed visual history with thinking off.
Relaunch the QA app to start a new chat.

Web search is off by default. Choose **Web search next question** for one
submission. Only the next question is sent to DuckDuckGo, then to Exa if
needed. Photos, system instructions and prior turns stay local. The host
shows the original source list and stores a short tool response with the
user turn. A failed search leaves the transcript unchanged. Re-enable search
explicitly to retry. The **Experimental** submenu has two independent switches
for preparing text during search and fast long input. Both start off.

**Experimental → History** offers **Trim older turns** and **Local summary**.
Both preserve all original messages in memory and use 8192 tokens when
Automatic is selected. On an 8 GB device both stay below the archive
boundary. Local summary may prepare the next text prefix after 1.5 seconds
of foreground idle time once the chat reaches 75 percent of its window.
A new send or leaving the foreground requests cancellation. A short pause
can still leave summary work on the request path. Check the history status
under the reply. Notes and short excerpts can lose information.

For a reproducible chat, pass a UTF-8 JSON file instead of a single prompt.
Use synthetic input only. The runner sends the script as launch arguments,
checks the per-turn budget, and logs all user messages and visible replies.

```sh
python3 examples/inkling-ios-chat/measure-qwen4.py --device "$DEVICE" \
  --bundle "$TEST_BUNDLE" --millie-profile plain --output context.log \
  --script examples/inkling-ios-chat/millie-dialogue.json
```

Each step specifies `prompt` and `context` (1024, 2048, 4096, 8192 or 16384).
The script-only 32768 value is for archive diagnosis. Crossing 16384 in
Keep all mode caused an iOS termination on the test device. Optional
fields include `tokens`, `thinking`, `system`, `tools`, a paired `callBody`
and `toolResult`, or `expectFull` for an intentional overflow. Keep the system
prompt and tools stable across steps when measuring prefix reuse. For a vision
test use `image` set to `red-circle` or `blue-square` in separate runs after
installing the matching projector in Documents. Both images are drawn locally.

Use `millie-vision-reuse.json` for a prefix hit and same-size replacement.
`visionCache: false` gives a cold control. A `search` array of title, url and
snippet objects replays recorded results offline. `evidenceTokens` defaults to
68. `delayMs` simulates search time. Set `liveSearch: true` only for a public
test question that can be sent over the network. `overlap: true` enables text
preparation during the wait. `prefillRows` selects the optional bounded path.
Assertions include `expectImageHits`, `expectReuse`, `expectText` (an array
of substrings) and `expectPrefill` (wide or narrow).

Use `history` (off, trim, summary), `expectHistory`, `expectPinned` and
`historyProbe` for rolling history tests. A prompt containing `{padding}`
can use `repeatText` and `repeatCount` to avoid oversized launch arguments.
`restore` on the first offline step loads previously completed text pairs
with `prompt`, `answer` and optional `searchEvidence`. It does not seed the
model's prefix cache. `expectBefore` checks the initial rendered length.
With summary enabled, `idle: true` runs the idle operation after the
reply and before timing the next turn. `idleAbortMs` requests cancellation.
Report the idle time separately from the next foreground TTFT.

Run the isolated working history test on macOS from the engine root.

```sh
xcrun clang++ -isysroot "$(xcrun --show-sdk-path)" -fobjc-arc -std=c++17 \
  -framework Foundation -Ibackends/ios-millie backends/ios-millie/AtomicHistory.mm \
  examples/inkling-ios-chat/tests/history.mm -o /tmp/atomic-history-test
/tmp/atomic-history-test
```

### Optional external framework comparison

The [comparison project](compare/) builds only the UI and one dynamic
framework adapter. It does not link this checkout's engine, fetch weights,
or change the normal build. Supply an arm64 iOS framework and matching
headers. For example:

```sh
cmake -G Xcode -S examples/inkling-ios-chat/compare -B build-qwen-compare \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
  -DQWEN4_FRAMEWORK=/path/to/AtomicInkling.framework \
  -DQWEN4_HEADERS=/path/to/AtomicInkling
open build-qwen-compare/Qwen4Comparison.xcodeproj
```

Select the development team and the same memory entitlement as the other
test builds. Use a separate build directory per framework. The mobile
framework needs `AtomicInkling.h` with `loadQwen4FromPath:` and the
streaming `generate:limit:thinking:cancelled:update:` method. The app
looks for the same IQ2_XS weights as Qwen4Chat.

For Millie, point `QWEN4_FRAMEWORK` to `MillieFlashRuntime.framework`
with its matching `metal-profile.json` and `Headers/Session.h`. The
adapter targets the [Flash session API](https://github.com/llmsforall/millie-runtime/tree/1f9d19dc30f0546886cd3ebe5e958c9e22e27246/tools/millie2/apple/flash).
Place all eight Q4 shards, `flash-router.bin` and `radix-q8.gguf` from
the [release manifest](https://github.com/llmsforall/millie-runtime/blob/1f9d19dc30f0546886cd3ebe5e958c9e22e27246/tools/millie2/flash/qwen4-release.json)
in Documents after verifying each hash. The adapter requests q8
hyperconnections and the draft by default. Use `--no-draft` for the
control. Check `speculative`, `accepted` and `proposed` in `Millie stats`.

Use the same runner, prompt, output cap and follow-up for all three builds.
The framework adapters use their own memory and history policies. The
engine budget, prefetch, profiling, read and eviction experiments and
`--reuse` apply only to the engine build. `model_s` in `Qwen4 load`
measures load to ready, excluding app launch. Lazy initialization on the
first question is included in TTFT. Differences with Millie include
the weights, routing, prompt handling, and decoding strategy. Treat this
as an end-to-end comparison and inspect answer quality separately.

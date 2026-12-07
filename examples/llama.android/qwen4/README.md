# Qwen4Chat for Android

Experimental, offline, single-turn chat on ARM64 Android 13 or later.
The debug APK contains the engine. Copy one or both GGUF files over USB.
The app has its own package, `com.atomicengine.qwen4`, and needs no network
or shared-storage permission.

## Download weights

- [IQ2_XS, 24.23 GB](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/408521f14680309bbf5a4dc69dfecbdb156daa29/Qwen4-35B-A3B-AD-IQ2_XS.gguf) starts at 4096 MiB.
- [Q4_K_M Compact, 36.02 GB](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/408521f14680309bbf5a4dc69dfecbdb156daa29/Qwen4-35B-A3B-AD-Q4_K_M-Compact.gguf) starts at 6144 MiB.

Keep the original names. Skip the download if the file is already local.
With the Hugging Face CLI, run either command from the repository root.

```sh
rev=408521f14680309bbf5a4dc69dfecbdb156daa29
hf download AtomicChat/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-AD-IQ2_XS.gguf --revision "$rev" --local-dir models
hf download AtomicChat/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-AD-Q4_K_M-Compact.gguf --revision "$rev" --local-dir models
```

## Build on macOS

Use JDK 17, Python 3, CMake and Android SDK command-line tools. Set
`ANDROID_HOME` and add the SDK platform tools to PATH. Install the following
SDK components and the two header packages. The host shader compiler ships
with the NDK.

```sh
sdkmanager platform-tools 'platforms;android-36' 'build-tools;36.0.0' 'ndk;28.2.13676358' 'cmake;3.31.6'
deps="$HOME/.cache/atomic-qwen4"
mkdir -p "$deps"
git clone https://github.com/KhronosGroup/Vulkan-Headers.git "$deps/vk"
git -C "$deps/vk" checkout ca4ece43971296ea761ab4d80425b2bdc142db71
git clone https://github.com/KhronosGroup/SPIRV-Headers.git "$deps/spirv"
git -C "$deps/spirv" checkout fb7d5ab23313c09950e95d55d88366a2ce6f40c6
cmake -S "$deps/spirv" -B "$deps/build" -DCMAKE_INSTALL_PREFIX="$deps/install"
cmake --install "$deps/build"
export VULKAN_HEADERS="$deps/vk/include"
export SPIRV_HEADERS_DIR="$deps/install/share/cmake/SPIRV-Headers"
export GLSLC="$ANDROID_HOME/ndk/28.2.13676358/shader-tools/darwin-x86_64/glslc"
(cd examples/llama.android && ./gradlew -Pqwen4 :qwen4:assembleDebug)
```

For a phone with ARM dot-product instructions, add `-PqwenDotProd=ON`
to the Gradle command. That APK checks ASIMDDP at load time. Keep the
baseline build for older ARM64 phones.

The `-Pqwen4` switch selects the standalone app and its NDK. The original
sample remains the default. The debug package uses optimized native code and
allows `adb run-as` for file transfer. Keep the signing key to update in place.
Uninstalling deletes app-private weights.

## Install and chat

Enable USB debugging, unlock the phone, and authorize the computer. Select
the serial marked `device`. The copy command stops this app, streams into a
temporary file in its private directory, verifies SHA-256 against the local
file and renames it in place. An interrupted transfer can be restarted.
An existing matching file is reused.

```sh
adb devices -l
serial=YOUR_DEVICE_SERIAL
app=examples/llama.android/qwen4
python3 "$app/phone.py" "$serial" install "$app/build/outputs/apk/debug/qwen4-debug.apk"
python3 "$app/phone.py" "$serial" copy models/Qwen4-35B-A3B-AD-IQ2_XS.gguf
# Optional second model
python3 "$app/phone.py" "$serial" copy models/Qwen4-35B-A3B-AD-Q4_K_M-Compact.gguf
```

Select the matching model and budget, tap **Load model**, then **Send**.
Each question clears the conversation state. Stop takes effect between
prompt microbatches or generated tokens. Switching profiles releases the
previous model on the same worker. Check `adb logcat -s QwenEngine Qwen4`
if initialization fails.

## Execution

- **Auto** selects CPU until device measurements justify a different default.
- **CPU** uses ggml quantized dot products, groups inputs by expert and can
  read eight routed slices in parallel with four workers. The shared budget
  limits the retained expert cache. During single-token decode the four
  workers divide eight routes in one parallel region. Each route keeps its
  original output slot and uses a separate slice of the existing workspace.
  OpenMP workers sleep immediately between regions so they compete less
  with the main graph. Use `--block-ms -1` to restore the runtime wait and
  `--threads N` to change the graph thread count in a measurement.
- **Vulkan** keeps the main graph and greedy sampling on CPU. It groups the
  prompt rows for each selected expert, submits up to eight projections per
  graph and holds the weights until synchronization. One aligned read
  returns the group through the normal Vulkan host visibility barrier.
  If the range exceeds the reserved host space, each tensor is read
  separately. When the budget fits both groups, the app reads the next
  known routes while the GPU runs the current group. Read time then overlaps
  the reported GPU phase. A private backend hook exposes coherent mapped
  memory for direct reads when available. Other
  allocations use staged uploads. File hints request upcoming routed data.
  For each quant and routed batch width, the app compares a sample of up to
  32 outputs against a CPU dot product on the same input. Gross disagreement
  (over 10% relative L2 with an absolute noise floor) aborts the request.
  This catches the observed Honor failure but cannot certify every output.
  Select CPU to retry. See `adb logcat -s QwenEngine` for the native error.

- **Hybrid** is an explicit experiment. During single-token decode a worker
  reads the selected experts and submits them to Vulkan while CPU threads
  compute the shared expert. The join keeps input, route IDs and output
  alive until completion. It preserves the CPU weighting and reduction order.
  For IQ prompt processing, Hybrid rounds each expert input to 1, 2, 4 or 8
  rows. It fills the spare rows with zeros in the existing workspace and
  discards their outputs. This reduces the number of shader variants that
  the driver compiles on the first request. K projections keep their exact row counts.
  Four readers can issue file-cache hints in parallel. Actual reads still
  validate the source and use the same budget and lease rules.
- On the tested Adreno path, Hybrid groups eight IQ routes by projection. One
  workgroup computes up and gate in parallel, shares the IQ lookup table,
  then writes SwiGLU. A second dispatch computes down. This gives 80 expert
  dispatches per token across 40 layers. The first use of each down type
  also exposes one route's intermediate products for the CPU spot check.
  The grouped kernels require Vulkan buffer device addresses that fit the
  packed address table, compatible shapes, and the shared-memory reduction
  path. Q4_K_M Compact keeps separate K projections and groups the eight
  activations into one dispatch. Its paired K shader was slower on Honor.
  Other configurations can use separate projections. Driver errors
  invalidate the session. Reload with CPU if a driver rejects the workload.
- **Vulkan graph** additionally requests GPU placement for all model layers,
  the output projection, KV cache and recurrent state. The scheduler can
  still run unsupported operations on CPU. Streamed embedding reads, expert
  selection bookkeeping, lease management and greedy sampling remain on
  the host. Both Vulkan device buffers and pinned host buffers use the same
  engine budget. Both expert-only GPU modes decoded faster on Honor.

The Android graph uses groups of at most eight columns for eligible wide
K-quant and Q8_0 products. This retains the 32-token prompt microbatch while
using the mobile matrix-vector kernels. The Q8_0 shader reads signed bytes
directly. The original wide IQ2-model path and packed Q8_0 conversion gave
incorrect counting answers on Adreno.

For one-token Vulkan decode, the app keeps gate, up and SwiGLU results
on the GPU. All eight selected experts share one input and one graph per
layer. The CPU reads the down projections in route order and retains
the original weighting and reduction. All 24 weight leases stay pinned
until synchronization. Unsupported shapes and insufficient working
budgets use separate projections. The first joined graph for each down
quant also checks a sample of the projections and the SwiGLU activation.

Only the Qwen4Chat build enables these extensions. All modes stream token
and per-layer embedding rows. The prompt follows the iPhone template with
reasoning off, a 1024-token context, Q4_0 KV and up to 128 output tokens.
Context creation retries with 8 prompt tokens per microbatch if 32 fails.

The engine budget covers tracked weights, expert buffers, staging and
workspace reservations. Driver allocations, Android overhead and file cache
can raise total memory use. A larger budget can retain more experts and can
also cause Android to kill the process.

## Measure on each phone

Use one command at a time on an idle, unlocked phone. Keep the app in the
foreground. Use a fresh results directory for each repeat. Pass `--mib N`
to vary the budget. Compare CPU and Vulkan at the same budget.

```sh
python3 "$app/phone.py" "$serial" measure iq2 cpu results
python3 "$app/phone.py" "$serial" measure iq2 vulkan results
python3 "$app/phone.py" "$serial" measure iq2 hybrid results
python3 "$app/phone.py" "$serial" measure q4 cpu results
python3 "$app/phone.py" "$serial" measure q4 vulkan results
python3 "$app/phone.py" "$serial" measure q4 hybrid results
```

Each command starts a fresh process and asks twice for the numbers 1 through
30, matching the iPhone counting prompt. The OS file cache may already be
warm. Load time is separate. TTFT starts at native request entry. Decode
speed excludes the first token. Expert bytes count logical reads, including
OS cache hits. Engine and process peaks are cumulative within the process.

Inspect both answers, TTFT, prompt throughput, decode throughput, cache hits,
misses, submissions, RSS and thermal snapshots under the device serial.
Each complete 32-token interval has its own decode rate to help spot slowdowns.
The script compares first-prompt logits against CPU for Vulkan and against
expert-only Vulkan for graph and hybrid modes when those results are available.
Run Vulkan first in the same results directory to compare the first decode
logit fingerprint and answer as well. A matching fingerprint covers one
decode position. The hardware timestamp interval covers expert GPU work
between the first projection and down. It is nested in host timings. Zero
timed graphs means no GPU timing was available. Dispatch counts cover the
private Hybrid graph only. Normal chat does not collect these timings.

For a sustained run, use the same command for each backend on a cooled
phone. The longer prompt counts to 100. The app still stops on EOS.
`--prompt-threads` overrides the prompt thread count independently.

```sh
python3 "$app/phone.py" "$serial" measure iq2 hybrid sustained --mib 8192 --once --long --tokens 129
```

Check top tokens and numerical drift before treating speed as useful.
A stopped, failed or unsupported run does not qualify as a GPU measurement.

## Hybrid measurements on Honor Magic7 Pro

The ARM dot-product APK used four CPU threads, 44 prompt tokens and
`--long --tokens 129 --once --mib 8192`. TTFT excludes model loading.
Rates average 128 decode steps. The final rate covers the last 32 steps.

- Q4_K_M Compact averaged 4.80 tokens/s in Vulkan and 5.00 in Hybrid.
  Final rates were 5.04 and 5.32. TTFT was 11.17 and 11.83 seconds.
  Hybrid ran first at Android thermal status 0. Vulkan ran at status 1.
  Including TTFT, Hybrid saved about 0.4 seconds on the whole reply.
- IQ2_XS averaged 4.24 tokens/s in Vulkan and 3.88 in Hybrid. Final rates
  were 4.44 and 4.05. TTFT was 13.74 and 13.47 seconds. Hybrid ran hotter
  (status 2 versus 1). These single runs cannot isolate the effect of
  the backend from temperature and file cache state.

For each quant, counting text, prompt logits and the first decode fingerprint
matched across modes. This checks one prompt on one driver.

In a separate 43-token IQ2 prompt test at thermal status 1, restricting
Hybrid shader widths reduced TTFT from 14.14 to 11.97 seconds. Host submission
time fell from 4.83 to 2.58 seconds. The 32-step decode rate fell from 4.08
to 3.84 tokens/s. The change targets first-request latency. Q4 kept exact
widths because the measured TTFT difference was small and temperatures varied.

The earlier short test used the ARM dot-product build, four graph threads, 8192 MiB,
43 prompt tokens and 32 timed decode steps. Android reported thermal status
2 during these runs. Each number comes from one run. File cache state and
clock limits varied. Load time is excluded from TTFT.

- IQ2_XS went from 3.27 tokens/s in Vulkan to 3.55 in Hybrid. TTFT went
  from 15.31 to 15.44 seconds. Hybrid recorded 80 expert dispatches and
  78 ms of GPU time per decoded token.
- Q4_K_M Compact went from 3.49 tokens/s in Vulkan to 3.74 in Hybrid.
  TTFT went from 13.52 to 15.13 seconds. Hybrid recorded 1000 expert
  dispatches and 74 ms of GPU time per decoded token.
- Both pairs matched on counting text, prompt logits and the first decode
  logit fingerprint. Peak process RSS was about 6.2 GiB. These checks
  do not establish numerical equivalence on other prompts or drivers.

The paired K shader reduced dispatches to 80 per token but took 175 ms
of GPU time per token. Decoding four weights together brought that down
to 110 ms. The current K path uses the faster separate matrix products.
Predicting two missing experts from the next router on the current input
matched 195 of 1141 hints on IQ2 and reduced throughput. Hybrid only hints
reads for routes that the model has already selected.

Moving the final vocabulary projection to Vulkan changed the first-token
logits on both quants. Relative L2 error against Hybrid was 1.39% on IQ2
and 0.74% on Q4. Both profiles retain CPU output projection.

## Validation status

The ARM64 debug APK built and passed signature verification. A native M4 Max
smoke check using the same session code answered 4 for 2 + 2 on both quants
with CPU and with Vulkan via MoltenVK. Both backends selected token 19.
First-token logit cosine similarity was 0.908 for IQ2 and 0.958 for Q4.
A separate diagnostic compared one single-row and one multi-row projection
per observed expert type against scalar products on identical inputs. The
largest relative L2 error across these 12 samples was below 2e-7. The full
backends use different arithmetic and routed experts can differ.
These checks do not establish Android driver compatibility or throughput.

On Honor Magic7 Pro (PTP-N49, Android 16), the baseline ARM64 CPU build
completed the 109-token IQ2_XS counting task twice per budget. At 4096 MiB
it decoded at 1.36 tokens/s on both runs. At 6144 MiB it reached 1.57 and
1.51. At 8192 MiB it reached 1.60 and 1.56 with TTFT of 25.28 and 22.29 s
and peak RSS around 6.18 GiB. The larger cache cut repeated expert reads,
with diminishing returns above 6144 MiB.

On the same phone, short IQ2_XS runs used 8192 MiB, a 43-token prompt
and 32 timed decode steps. With ARM dot products and four graph threads,
the original 200 ms OpenMP wait yielded 1.49 tokens/s and 24.17 s TTFT.
Setting the wait to zero gave 3.01 tokens/s and 16.98 s. Grouping the
eight routes in one parallel region gave 3.42 tokens/s and 16.88 s.
All three runs produced byte-identical first-token logits and counted
through 11. These are individual foreground measurements. Temperature,
storage cache and Android scheduling can change the results.

The original Adreno path generated incoherent text. The first IQ2_S
projection had relative L2 error 0.86 despite matching weight and input
bytes. The mobile shaders now extract IQ grid bytes with 32-bit shifts.
Groups are capped at eight rows to stay on the checked matrix-vector
path. Larger groups selected a separate inaccurate kernel. The ordinary
shader build retains its original unpacking.

On IQ2_XS, grouping eight projections halved decode graph submissions
from 240 to 120 per token. Reading each group together cut host readback
time from 3.40 to 0.45 s across 32 decode steps. The separate projections reached
3.63 tokens/s with 14.12 s TTFT, versus 2.59 and 16.03 s in the
four-projection profile. First-token Vulkan logits were byte-identical
across these changes. CPU and Vulkan chose token 16, with cosine 0.9112.
The profile reports host wall time. Waiting includes GPU execution.

On Q4_K_M Compact the driver could not link the original K shaders.
The Android build uses a smaller loop over the original packed blocks.
At 8192 MiB on the same short task, CPU reached **2.85 tokens/s with
21.55 s TTFT** and separate Vulkan projections reached 3.47 tokens/s with
13.70 s TTFT.
Both counted through 11 and chose token 16 first, with cosine 0.9480.
All six affected shaders generated byte-identical code to the previous
ordinary build with the Android extension disabled.

With the joined decode graph and overlapping prompt reads, the Honor ran
40 expert graphs per generated token. IQ2_XS reached **4.08 tokens/s with
12.55 s TTFT**. Q4_K_M Compact reached **4.20 tokens/s with 13.67 s TTFT**.
Peak process RSS was about 6.2 GiB in both runs. Both returned the same
counting text as before. The first-token logits matched the previous
Vulkan build byte for byte. That comparison covers prompt processing
only. Moving SwiGLU to the GPU can change rounding during decode.

With **Vulkan graph**, the Honor loader reported 42/42 layers offloaded.
The scheduler reserved 162 prompt splits and 82 single-token splits.
The streamed expert callback still crosses the CPU/GPU boundary at each
layer. On the same short task with the same 8192 MiB budget, IQ2_XS reached
**2.67 tokens/s with 20.81 s TTFT** and Q4_K_M Compact reached **2.57
tokens/s with 16.71 s TTFT**. Process CPU time across 32 decode steps fell
from 28.31 to 6.39 s for IQ2_XS and from 27.33 to 7.55 s for Q4. These
measurements do not establish energy savings. Both answers matched the
expert-only Vulkan mode. First-token logit cosine similarity to that mode
was 0.9246 and 0.9642 respectively. The projection spot checks cover the
streamed experts only.

Select a GPU mode explicitly. Auto stays on CPU.
The phone was cooler during the final Vulkan runs. File cache state also
varied. These short runs do not establish sustained speed or general
answer quality. Pixel and MediaTek phones remain unverified. The Android app targets ARM64 and does not require a Qualcomm NPU.

To reproduce the short runs with the ARM dot-product APK, use a new output
directory and run the following commands sequentially.

```sh
for quant in iq2 q4; do
  for backend in cpu vulkan graph; do
    python3 "$app/phone.py" "$serial" measure "$quant" "$backend" short-results --mib 8192 --tokens 33 --once
  done
done
```

The same M4 Max Vulkan path completed the 43-token counting prompt on IQ2_XS
at 4096 MiB. It generated 109 tokens at 2.70 tokens/s with 8.18 s TTFT.
The engine recorded 36,516 MiB of logical expert reads and zero expert cache
hits. Check cache hits when increasing the phone budget. This host run is
not a phone speed estimate.

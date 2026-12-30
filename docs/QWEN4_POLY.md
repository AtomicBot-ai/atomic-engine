# Qwen4-35B-A3B on strata-poly

This fork has two text engines for the AtomicChat GGUFs. Keep `--family qwen4` for Strata.
Choose `--family qwen4-poly` for Poly's expert cache, CPU experts, growing KV cache and parked
conversations. They can read the same weights. Setup gives Poly its own tokenizer directory,
expert profile and launch configuration.

For the local OpenAI API with MTP, use the [optional setup scripts](../README.md#quick-start).
Setup accepts `--qwen4-metal-fast` on Apple Silicon and `--qwen4-cuda-fast` on
NVIDIA. Either option selects `qwen4-poly` and enables embedded MTP unless
you explicitly turn it off. Ordinary CUDA setup lets the worker detect the draft block.
Ordinary Metal setup keeps MTP off.

```sh
python3 terminal/setup.py --family qwen4-poly --model AD-Q4_K_M-Compact --context 33792
```

On Windows use `python` in place of `python3`. Add `--gguf-dir DIR` to reuse downloaded files.
The catalog includes AD-IQ2_XS, AD-IQ3_S, AD-IQ4_XS, AD-Q4_K_M-Compact, AD-Q4_K_M,
AD-Q5_K_M, AD-Q6_K and Q8_0. Keep both numbered Q8 files together. Directory checks cover all
eight. See the benchmark results for the files actually run.

The local server accepts OpenAI chat requests at `/v1/chat/completions` and Anthropic requests at
`/v1/messages`. The current `strata-poly` binary contains the integrated scheduler, Qwen4 kernels,
grammar support, and conversation cache. Build it normally with `STRATA_BUILD_POLY=ON`
or `STRATA_METAL_POLY=ON` on macOS. Run the server from the same checkout.

## KV cache and prefix checkpoints

For a single CUDA or HIP Qwen4 sequence, add these flags to the existing engine command.

```sh
--max-context 132096 --kv q8_0 --kv-block-cache 1024 --kv-block-stage-above 16384
```

The cache holds 1024 four-token blocks per layer alongside a 4096-row ring. History stays in pinned
host memory. The engine can use full GPU attention storage while reading a long prompt, then release
pages before decoding. This can lower decode memory while leaving the peak during prefill unchanged.
The supported KV types are `fp16`, `q8_0`, `q4_0` and `nvfp4`. Avoid `--kv-resident`, `--kv-whole`,
`--batch` and `--basinkv` with this cache. To use the blocks from the beginning set the threshold to 0.
For sparse selection with the model's learned index use `--basinkv --basinkv-qsa` instead.
`--horizon` requests selective prefill and `--no-horizon` requests exact prefill.

On Windows CUDA, `--host-budget-mib` caps managed host allocations, including expert storage,
pinned scratch and conversation blobs. System headroom may reduce the requested expert budget.
The engine reports the resulting budget on stderr. Other allocations can increase total process memory.

With `--serve`, `--radix-prefix` and `--radix-fork-min` enable reuse across prompt branches.
Disk-backed conversation and shared prefix directories use a fixed control-vector identity.
Switching a control vector per request requires an in-memory cache and idle batch slots.

### Memory and cache safeguards

With `--serve`, the [RAM conversation cache](GLM.md#several-conversations-at-once) defaults to
`--conversation-cache-mib auto`. Set a limit in MiB or use `0` to keep only the current chat.
Disk storage stays off by default. Set any safeguard below to `0` to disable it independently.

| Variable | When it applies |
| --- | --- |
| `STRATA_POLY_VMM_PREPARE` | Before mapping memory outside the pool, reserve space for the list of mapped pages. |
| `STRATA_POLY_KV_TRANSACTION` | On a single device, grow the staged QSA index and attention cache together. A failed allocation rolls both back. |
| `STRATA_POLY_KV_TIGHT` | If a CUDA allocation is denied, retry once without spare rows. Only the single-sequence linear cache without pooling, staging or automatic KV sizing qualifies. |
| `STRATA_POLY_PLE_PARK_RESERVE` | When warming the Qwen4 PLE table, leave room for an explicitly sized conversation cache. |
| `STRATA_POLY_PREFIX_PRESSURE` | Skip optional prefix copies while host memory is under pressure. |
| `STRATA_POLY_DISK_PREFIX_MARKS` | When opening an existing shared prefix directory, index checkpoint positions and recheck them on restore. |
| `STRATA_POLY_PROTECT_RECENT_TURNS` | When cache space runs out, keep a longer recent completed turn over a shorter request without turn markers. |

## Earlier Atomic measurements

The following settings and results describe the earlier implementations. Use the current binary's
`--help` for current options. Use `--draft-model` for inference and [the external probe](QWEN4_DFLASH2_TAPS.md) for short fixtures. Adaptive window aliases now select caps for the common scheduler.

<a id="automatic-windows-cuda-settings-for-iq2"></a>

## Automatic CUDA settings

Compatible Qwen4 text runs now use [BasinKV QSA and Horizon](BASINKV_QSA.md)
automatically. Device MTP adapts up to four positions. The optional
[one-shot DFlash2 worker](QWEN4_NATIVE.md#dflash2) adapts up to eight.
For older native KV measurements below, pass `--no-basinkv` and the
documented window, lookup and vocabulary settings.

The default CUDA build of `strata-poly` includes a Qwen4 35B stream mixer and
sparse attention reader. Other models keep their existing kernels. A build
configured with `STRATA_GEOMETRY=q4_lite` already has both kernels and reuses them.

The worker reads `general.architecture` from the GGUF. For `qwen4exp` it
checks the layer count, widths, attention heads and other dimensions before
serving. Qwen3.8 Flash-Next shares that architecture name but has different
dimensions and still uses `strata`. Renaming the file does not change dispatch.
On Qwen4 the CUDA startup log reports the model and main build geometries.
The faster kernels can change rounding and the generated text.

### Checking a CUDA package on a GPU

Compare the executable from the unpacked archive with a known Qwen4 35B
`q4_lite` build. Use the same AD-IQ2_XS file and a text file of prompt token IDs.
Use a fresh output directory for each comparison.

```sh
python tools/bench/poly_cuda_compare.py REFERENCE UNPACKED_WORKER MODEL.gguf IDS.txt results --qwen4-iq2
```

This checks the CUDA switches, draft activity and output IDs. It reports median
decode speed after one warmup. Inspect the timings on the same idle GPU.
Include a prompt longer than 2,052 tokens to exercise sparse attention.
For another model, omit `--qwen4-iq2` and use the previous general build as
the reference. The output directory contains both logs and per-request IDs.

### CUDA placement and drafting

For any supported Qwen4-35B-A3B GGUF on one CUDA device, start the native worker with

```powershell
.\strata-poly.exe --serve --model $model --max-context 33792
```

The single-model CUDA worker chooses placement without a VRAM size or
quantization filter. It prefers keeping all experts on the GPU. For a hybrid
layout it can spend up to a sixth of the remaining budget on prompt buffers
after reserving space for KV growth, staging and the VRAM reserve. Mapped
PLE reads can run in parallel. Kernel defaults still depend on GPU support.

With an embedded draft block the worker can enable MTP and replay with a
bounded expert pool. Ranked trimming is Windows-only. Use `--no-draft` or
`--window 1` for ordinary decode while keeping automatic placement.
Set `STRATA_POLY_QWEN4_AUTO=0` to return to manual selection. Fixed expert
counts, frozen placement, locked experts and deferred routing are excluded.

The initial ranking uses IQ2 counts across quantizations of this architecture.
It affects where experts start. Routing still selects experts for each token.
The counts come from the four synthetic requests in
`tools/bench/qwen4_seed_profile.py`. With no profile path it learns in
memory for this run. With `--expert-profile FILE` it prefers an existing
file and saves updates, starting from the built-in counts if FILE is new.
To regenerate the include, run the seed helper, then
`python tools/bench/qwen4_embed_profile.py counts.txt engine/src/poly/qwen4_iq2.inc`.

Fresh CUDA setup lets the worker choose MTP. Existing
configs with drafting disabled stay disabled. Run setup with `--mtp on`
to change that choice. Metal defaults are unchanged.

The individual switches also work for manual testing. Set one to 0 to disable it.

* `STRATA_POLY_QWEN4_PARALLEL_PLE=1` lets the CPU workers fetch the 16 independent
  parts of a mapped embedding row together. It does not lock the table in RAM.
* `STRATA_POLY_QWEN4_POOL_REPLAY=1` lets Qwen4 CUDA MTP replay work with a bounded
  expert pool on one GPU. When the GPU needs a CPU expert, workers can compute
  ready experts while the pool reads missing weights. The workers wait before
  using each missing slot. The normal RAM budget and VRAM resizing still apply.
  Look for `bounded expert pool replay enabled` at startup. With all experts
  mapped or resident, the bounded path is unnecessary.
* `STRATA_POLY_QWEN4_TRIM=1` requires bounded replay on Windows CUDA.
  Windows can run low on commit (space to back private allocations) while
  physical RAM is still available. Discarding clean GGUF pages cannot
  free private commit. This option keeps those pages eligible while there
  is enough physical RAM. Private buffers and parked conversations still
  respond to both limits. An explicit process memory cap keeps full eviction.
  The expert RAM budget and GPU pressure checks stay in effect.

  Under physical pressure the worker stops warming the mapping and asks
  Windows to release the least used pages first. It checks available RAM
  about every 64 MiB until it reaches the existing recovery threshold or
  runs out of eligible pages. Windows controls actual residency. After
  pressure clears, if the entire mapped allowance fits above that threshold,
  the worker can readmit experts on demand. A long prompt can also rebuild
  placement. The emergency release inside that rebuild still drops all
  eligible pages when physical memory is below the hard floor.

Use a separate writable profile per model. The engine updates the counts after
requests. If you already have a learned profile, keep it. For a fresh install,
the optional helper runs four synthetic requests once and saves expert counts.
It uses the AtomicChat Qwen4 tokenizer IDs. Keep an untouched copy if you want
to compare builds from the same starting point.

Manual example in PowerShell, with the CUDA runtime on PATH and the model path in
`$model`. The last command starts the native stdin/stdout worker.

```powershell
$exe = ".\build\strata-poly.exe"
python tools/bench/qwen4_seed_profile.py $exe $model iq2-seed.txt
Copy-Item iq2-seed.txt iq2-live.txt
$env:STRATA_Q80_ROWS1 = "1"
$env:STRATA_EXP_MODE = "8"
$env:STRATA_POLY_QWEN4_PARALLEL_PLE = "1"
$env:STRATA_POLY_QWEN4_POOL_REPLAY = "1"
& $exe --serve --model $model --expert-profile iq2-live.txt --ple-io mmap `
  --qwen4-mtp --window 2 --lookup 0 --max-context 33792 --kv fp16 `
  --vram-reserve-mib 512 --conversation-cache-mib 0
```

On native Windows with one CUDA GPU, `--host-budget-mib N` optionally shares
N MiB across CPU expert slots, retained file pages, pinned scratch buffers and
saved conversations. Other allocations can take the process above N MiB.
The worker also checks available RAM and Windows commit space before admitting
work. It can reduce the expert target or refuse a request. If a request reports
`reason=managed_budget`, release unused saved states or reduce the request.
Omit this option to keep the usual memory policy.

With a bounded RAM pool, `STRATA_POLY_POOL_SPIN_1MS=1` lets the background
expert read threads check for the next job for up to 1 ms before sleeping.
The default is 250 microseconds. Longer waits can use more CPU between layers.
This switch has no effect when all CPU experts are mapped.

Omitting `--ram-experts-mib` keeps automatic budgeting. Adding
`--ram-experts-mib -1` maps all CPU experts and can increase the working set.
The OS can reclaim file pages. This mode still responds to memory pressure,
but has no explicit expert RAM budget. A change in placement can change
floating-point rounding, the generated continuation and MTP acceptance.

For a targeted check, run `python tools/bench/qwen4_pool.py EXE GGUF IDS` with
at least 127 space-separated token IDs. It checks live cache shrink and growth
separately from token equality with fixed placement and GPU-only prompt experts.

Add `--pressure-floor-mib 14000` to that check to exercise eviction on
the 16 GiB Legion. This enables ranked trimming in its bounded process.
Check stderr for `trim mapped experts` and actual pressure events. Choose
the floor for the machine. A machine with ample free RAM may never trim.

### Long prompts on one CUDA card

For a prompt split into several calls, Qwen4 can read routing tables
from pinned RAM with a kernel. This keeps the upload engine available
for experts. It is on by default when staging experts ahead of routing.
Set `STRATA_QWEN4_KERNEL_TABLES=0` to turn it off.

With `--stage-ring 1 --stage-next 1`, one half of the staging buffer
can receive the next layer's experts while the GPU uses the other half.
This works when the intermediate rows stay on the card and both groups
fit. The engine checks the layer and expert IDs before reusing an upload.
With `--stage-ring 0 --stage-next 1`, the upload waits for the last
reader of the whole buffer and can overlap the next layer's attention.

For repeated long prompts, try `STRATA_POLY_QWEN4_KEEP_PREFILL=1` with
`--stage-ring 1 --stage-next 1`. Choose a `--prompt-batch` large enough
to fit the input in one call. For example, use 3136 for a 3135-token
prompt. At or above `--stage-ahead` (default 1024), a single call without
checkpoints can then upload the next layer's experts during computation.

This mode reserves prompt scratch and the staging buffer before sizing
the expert cache. It avoids refilling the cache after each long prompt.
The smaller cache can slow generation, and a large batch can run out
of VRAM. Leave the variable unset for the usual memory sharing.
Use one sequence, CUDA virtual memory and kernel tables. Leave the
VRAM pool off and `--stage-mib` at its default. By default the ring
is sized for two layers. To leave more permanent slots for experts,
try `--stage-read-mib 512`. Use a limit above 128 MiB. The two halves
are sized from the largest gate/up and down weights in the main
model, even if they occur in different layers. Each half must fit
at least one expert. A layer can be larger than the entire buffer.
In that case the engine loads it in several rounds, which can slow
prompt processing. Set `STRATA_POLY_GRAPH_STATS=1` and look for
`Qwen4 fixed ring` to see how many experts fit in each half.

For more room to generate an answer, add `STRATA_POLY_QWEN4_SHARE_MOE=1`
to the setup above. Use embedded MTP and FP16 KV. Attention and routed
experts use the same temporary memory at different times. The cache
can also admit an expert after a single hit, before its score decays.

With `--lock-experts` and expert swaps enabled, the engine can also
use prompt memory for experts during generation. It needs a pinned
copy of every expert in system RAM. Look for `Qwen4 decode cache can
borrow` in the log. Before the next prompt, the engine moves frequently
used experts to permanent slots on the card and releases the temporary
slots. This adds work between requests. Changing which experts run on
the CPU can change the generated tokens.

### Select a decode profile at startup

Pass `--auto` to the worker. No environment settings are required.

```bash
"$EXE" --model "$MODEL" --auto --serve
```

If you already use `--spec-auto`, keep that command. It also uses
measured pricing when it selects embedded MTP. It still chooses between
native decoding, MTP and any available DFlash2 drafter. Auto 3 keeps
control of KV, window sizing and PLE placement.

For a single greedy stream with a sequential MTP drafter, Auto uses the
allocated window and learns from verification and draft times during
normal generation. This works with a two-row window on Metal. It does
not turn on a disabled drafter. Models without a compatible drafter
keep their usual decode path. Batching, external drafting and split
models keep their own policies. Look for `measured MTP request costs`
the first time the worker uses this path.

Qwen4 can also choose how to read its PLE embedding table and whether
to use a CUDA expert cache. These decisions are separate. A skipped
direct cache still allows serial MTP pricing.

#### CUDA direct expert cache

For one Qwen4-35B-A3B stream with embedded MTP and `--lock-experts`,
the worker measures transfers from pinned RAM
to the current GPU once at startup. It uses two warm-up copies and the
median of five timed groups of four 4 MiB copies. It releases both
4 MiB buffers before loading the weights. This example uses a dedicated
GPU and the same prompt settings as the manual example below.

```bash
"$EXE" --model "$MODEL" --auto --lock-experts \
  --prompt-batch 3136 --vram-reserve-mib 256 --max-context 8192 \
  --draft-vocab-file terminal/data/draft_vocab.bin --draft-screen --serve
```

The worker needs `--lock-experts` because the pinned copy can take many
GiB of RAM. Keep the memory settings appropriate for your model. The
profile leaves the prompt batch, VRAM reserve and KV format alone.
It requires FP16 KV, CUDA graphs, mapped host memory, unified addressing,
32-thread warps and support for 256-thread blocks. It skips external drafts, adaptive KV, split models
across devices and multiple sequences.

Auto checks free VRAM **after** CUDA creates its context. This can be
lower than the idle reading in `nvidia-smi`. Its initial estimate leaves
6144 MiB for the model, prompt buffers and expert cache, plus the larger
of 512 MiB and the requested VRAM reserve. An explicit staging limit
above 512 MiB adds the excess to that estimate. With a 512 MiB reserve
and 512 MiB staging, the minimum is 6656 MiB. This check does not change
the requested reserve. The engine sizes the cache after loading weights.

The profile starts with direct loading, a four-token window, 64 expert
swaps, both staging switches, shared MoE scratch, fused Qwen4 weights,
overlapped uploads, pipelined drafting and GPU greedy verification.
It enables the normalization kernel for width 2048 and at least 32
rows and caps linear drafts by the remaining answer length. It sets the warm swap
half-life to 16 and the cumulative MTP scale to 0.80.

| Measured transfer rate | Free VRAM | CPU jobs per layer | Draft cache |
| --- | --- | --- | --- |
| Below 18 GB/s | Budget met, below 9216 MiB | Up to one | Extra slots |
| At least 18 GB/s | Budget met, below 9216 MiB | None | Usual |
| Any measured rate | Budget met, at least 9216 MiB | None | Extra slots |

When the PLE reader is unspecified, the worker compares the total size
of the Qwen4 shards with the host memory budget. This includes cgroup
limits on Linux, job and hard working-set limits on Windows, and an
address space limit on macOS when available. If the files exceed the
budget, it requests direct reads. An unknown budget keeps the existing
reader. SYCL already defaults to direct reads.
The reader batches random reads and keeps a cache of rows. A separate
`--ple-gguf` or explicit PLE I/O setting keeps its own policy. A direct
read request selects extra draft slots even on a small card with a fast
link. If the reader cannot open the table, it falls back to mapping it.
Use `--ple-mmap` to keep mapped reads on a slow disk.
Use `--cpu-share 0` to disable automatic CPU sharing.

Extra slots use `--draft-cache-boost 2`, `--stage-read-mib 512` and
`STRATA_POLY_Q4_DRAFT_SPARE=1`. They turn off wide SAM proposals
(`STRATA_POLY_OMNI_TREE=0`) to keep the borrowed slots. The 512 MiB
limit can require extra rounds during prefill with larger experts.
The thresholds are estimates. The probe measures transfer speed only.
The worker still checks the actual expert types and memory layout.
Changing CPU routing or draft width can change the output tokens.

Explicit settings take priority. For example, pass `--stage-read-mib -1`
to keep the normal staging size or set `STRATA_POLY_QWEN4_HYBRID=0`
to keep verification on the GPU. An incompatible window or a disabled
direct cache skips the profile. Check `Qwen4 auto GPU=` at startup and
`Qwen4 direct cache active` during generation.

### Direct expert loading on one CUDA card

This example uses Qwen4-35B-A3B GSQ-RCO IQ2_S and embedded MTP on an
8 GiB RTX 3070. Run it from the repository root. The prompt batch fits
a 3135-token request. The full expert copy pinned about 10 GiB of system
RAM on this machine. The 256 MiB VRAM reserve is for a dedicated card.
Leave more room if the GPU also drives a display.

```bash
STRATA_POLY_QWEN4_FUSED=1 STRATA_POLY_QWEN4_KEEP_PREFILL=1 \
STRATA_POLY_QWEN4_SHARE_MOE=1 STRATA_POLY_WARM_SWAP_HALF=16 \
STRATA_POLY_CARD_FAR=1 STRATA_POLY_QWEN4_DIRECT_CACHE=1 \
STRATA_POLY_MTP_CUM=1 \
"$EXE" --model "$MODEL" --window 4 --stage-ring 1 --stage-next 1 \
  --prompt-batch 3136 --expert-swaps 64 --lock-experts \
  --vram-reserve-mib 256 --draft-vocab-file terminal/data/draft_vocab.bin \
  --max-context 8192 --serve
```

Look for `Qwen4 direct cache active` during generation. This requires
the full pinned copy above. Leave routing biases off. For each layer,
the GPU loads a missing expert once per window, even when several
tokens chose it. The GPU writes directly to a free slot or replaces a
less frequently used expert. If no slot qualifies, it uses temporary
space. The next prompt takes the borrowed memory back. Unset
`STRATA_POLY_QWEN4_DIRECT_CACHE` and `STRATA_POLY_CARD_FAR` to restore
the previous routing policy. The draft vocabulary and
`STRATA_POLY_MTP_CUM=1` are optional. They restrict the tokens considered
by the draft model and stop a draft early when confidence drops.
For a smaller draft projection, try adding [`--draft-screen`](#two-bit-candidate-selection)
to this command. Compare total request time on your card. The extra
table takes VRAM that would otherwise hold experts.

### Sharing decode misses with the CPU on CUDA

With the direct cache above, set `STRATA_POLY_QWEN4_HYBRID=1` to let
the CPU handle at most one missing expert per layer per verification
window. The limit accepts 0 to 8. The default is 0. Keep the CPU
doorbell enabled and leave routing filters and deferred experts off.
The GPU fills empty slots first and keeps experts used by multiple
tokens in the same window. It can send the least frequently used
remaining singletons to the CPU while loading other weights from RAM.
Prompt processing and the separate MTP draft step keep their own paths.

`STRATA_POLY_QWEN4_MIN_FETCH` reserves up to this many missing experts
for the GPU before sharing work (default 1, range 0 to 120). Use 0 to
allow the CPU to take the only miss. Look for `Qwen4 hybrid enabled`
and `Qwen4 direct cache active`. With `STRATA_POLY_GRAPH_STATS=1`,
`Qwen4 hybrid decode` reports CPU jobs and CPU service time when the
GPU hands the cache back. Some CPU work overlaps GPU work.

Compare against the same settings with `STRATA_POLY_QWEN4_HYBRID=0`.
CPU arithmetic can change generated tokens. The GPU waits for each
layer's CPU results, so sharing can cost more than loading the weights,
especially with few misses or a fast PCIe link.

### Testing CUDA prompt normalization

With `STRATA_POLY_Q4_NORM_2048=1`, Qwen4 uses a fixed loop size for
residual stream normalization at width 2048 and 32 or more rows.
Each CUDA thread handles eight values in the same order. This lets
the compiler keep them in registers. Other widths and small decode
windows use the usual kernel. This switch is independent of the
expert quantization format and is off by default.

### Testing CUDA decode with embedded MTP

Start with the direct loading example above and add `--draft-screen`.
These experimental environment variables are off by default. Set them
before launching the process.

* `STRATA_POLY_Q4_VERIFY_PICK=1` finds the first maximum in each row
  of target scores in parallel. It skips the probability calculation
  for greedy verification when only token IDs are needed. The draft
  still uses its original confidence scores.
* `STRATA_POLY_Q4_OVERLAP_PULL=1` lets the CUDA graph load missing
  weights while computing the shared expert. Routed experts wait for
  the loads to finish. This works with GPU-only and hybrid routing.
  Look for `Qwen4 direct cache pull overlap enabled` and check graph
  hits with `STRATA_POLY_GRAPH_STATS=1`.
* `STRATA_POLY_Q4_PIPE_DRAFT=1` gives the embedded draft a private
  row in pinned RAM (8 KiB at width 2048) when direct loading is
  active. The CPU can prepare the next guess while the GPU commits
  accepted tokens on the same stream. The engine still waits for a
  cache resize, pending CPU expert work and each completed guess.
  It copies the draft router scores to the CPU only on host fallback.
  Look for `Qwen4 pipelined draft enabled` and `Qwen4 direct cache active`.
* `STRATA_POLY_Q4_PLE_JOIN=1` reuses direct SSD reads during decode.
  With the direct expert cache and PLE read-ahead active, the engine
  starts reading the next known token before flushing the previous
  window. It checks the sequence, position and actual n-gram row IDs
  before reusing data. It can request the missing tail while earlier
  reads are still in flight. Check `PLE joined windows` on shutdown.
  Memory-mapped PLE and prompt reads keep their usual path.
* `STRATA_POLY_Q4_MTP_LIMIT=1` caps linear greedy MTP guesses at the
  number of remaining tokens minus one. The target supplies the last
  prediction. This requires cumulative MTP confidence (`STRATA_POLY_MTP_CUM=1`).
  Rounds with lookup or suffix proposals keep their existing limits.
  Use `STRATA_POLY_MODE_AUDIT=1` to check for `MTP answer limit active`.
* `STRATA_POLY_MTP_FIXED_COST=auto` selects measured serial MTP pricing
  independently of the startup profile. The requested output length
  does not select a cost table. Confidence controls drafting until
  adjacent verification widths have repeat timings. Auto compares the
  expected extra tokens with the cost of the next row and the draft
  call. Graph recording time is excluded. Stale timings allow a new
  probe. Prompt lookup shares the session's measured prices, with
  interpolation between observed widths. The target checks every guess.

  Set this option to `0` for the previous policy or `1` to force the
  built-in cost estimates for a four-row window with cumulative MTP.
  Explicit `STRATA_POLY_MTP_CUM=0`, `STRATA_SPEC_FIXED` and
  `STRATA_SPEC_FIXED_TABLE` take precedence. Active fast MTP, calibration,
  grammar, DMTP and block drafting keep their own paths. The selected
  width can affect output tokens.
* `STRATA_POLY_Q4_GRAPH_WARM=4096` also records CUDA graphs for a
  4096-token attention bucket when a short request first uses a window
  shape. Choose a length above 1024 that already fits in the mapped
  KV cache. This requires single-sequence GPU routing with the direct
  cache. It costs extra warmup time and VRAM. It can save a recording
  on the first longer request with the same shape. The engine records
  without running the extra graph and still uses a separate key for
  the shorter context. Check for `Qwen4 warm graph` in the log.
* `STRATA_POLY_Q4_MOE_FAST=1` tries alternate kernels for grouped
  IQ2_XXS, IQ2_XS, IQ2_S and IQ3_S projections on CUDA devices with
  32-thread warps and sufficient shared memory per block. Selection
  is by shape (2048 by 512, eight choices, one to four rows, 256
  threads), so other models with these dimensions can use them too.
* `STRATA_POLY_Q4_MTP_FAST=1` limits later guesses using the remaining
  answer length and how often earlier attempts at each position paid
  off. Use an effective window of four, draft screening, `--draft-vocab-file`
  and `STRATA_POLY_MTP_CUM=1` for a single greedy request. Rounds with
  lookup or suffix proposals keep their usual policy. Set
  `STRATA_POLY_MODE_AUDIT=1` to see how many guesses were skipped.

Measure prompt time and generation separately. Changing the measured
cost of a round can change the adaptive window and the generated IDs.
For a controlled comparison of GPU kernels, use `STRATA_SPEC_FIXED=1`
and `--cpu-share 0` on both runs. The first disables adaptive window
pricing and the MTP experiment. The second keeps the prompt's expert
split from adapting to CPU timings. Remove both for normal timing runs.

### Measuring expert transfers on CUDA

With the direct cache active, set `STRATA_POLY_Q4_PULL_STATS=1` to
log transfers when the cache returns its temporary slots. The target
and MTP draft have separate counters. Each `calls` entry represents
one layer plan. `empty` counts plans with no GPU fetches, including
those served entirely by the CPU and cached experts. `experts` counts
the weights fetched after deduplication and CPU routing. `bytes` is
the copy payload including alignment padding. It excludes PCIe protocol
overhead, CPU jobs and prompt processing. Turn counters off for timing.

The following experiments are off by default.

* `STRATA_POLY_Q4_COMPACT_PULL=1` uses 16 CUDA blocks per plan across
  all missing experts. This reduces the number of idle blocks on hits.
* `STRATA_POLY_Q4_SPLIT_PULL=1` requires `STRATA_POLY_Q4_OVERLAP_PULL=1`
  and fused MoE on CUDA. In the captured target graph it uses compact
  transfers for the gate and up weights first. The GPU can compute these
  projections while loading the down weights. The down projection waits
  for that second transfer. Both parts count as one plan. Look for
  `Qwen4 split far_pull enabled`.
* `STRATA_POLY_Q4_PULL_PROFILE=1` uses expert frequencies to divide
  temporary slots between layers. It takes `--draft-cache-boost` into
  account. Unranked slots still follow the round-robin policy. Changing
  slot placement can change which experts run on the CPU in hybrid mode.
* `STRATA_POLY_Q4_DRAFT_SPARE=1` lets the MTP layer borrow unused
  transfer space when verification starts with at most four rows
  and eight experts per row. It keeps the first 32 transfers available
  and leaves the target layers' slot budgets unchanged. A wider window
  returns the temporary slots and rebuilds the full transfer buffer.
  Prompt processing always gets the buffer back. Set
  `STRATA_POLY_GRAPH_STATS=1` to see how many slots were borrowed.
  To measure four-row windows without longer suffix proposals, use
  `--window 4` and `STRATA_POLY_OMNI_TREE=0` in both runs.

Here `Q4` in the variable names stands for Qwen4. The transfer code
uses the actual weight sizes in each layer. The direct cache still
needs supported CUDA kernels for all three expert projections, an
embedded MTP layer and a pinned copy of all experts in system RAM.
During generation, the buffer must fit the widest verification
window using the largest aligned expert slot, including MTP. Check
for `Qwen4 direct cache active` separately. If the buffer is too
small, increase `--stage-read-mib` or omit the limit. A model
without MTP cannot use the draft slots.

Fewer copies may still mean slower generation. Compare prompt and
generation times with counters off before choosing a setting.

### Keeping prompt packs in VRAM

For one Qwen4 sequence on one CUDA card, set `STRATA_POLY_QWEN4_READ4=1`
to keep three or four packs in VRAM between layers. This avoids copying
their intermediate rows over PCIe. It works with `--prompt-batch` up to
1024. With the default batch of 1024 and room for four packs, Qwen4-35B-A3B
uses 64 MiB more prompt scratch. That can leave room for fewer experts
and slow down a request. Longer reads still use RAM. Look for
`Qwen4 kept 4 prompt packs` or `Qwen4 kept 3 prompt packs` in the log.
Leave the variable unset to keep the default.

### Auto 3 for single-sequence Qwen4

Use `--spec-auto` on the native worker. Give it an external DFlash2
folder to include that drafter in its choices. Embedded MTP requires
the corresponding tensors in the model.

```powershell
.\strata-poly.exe --spec-auto --model $model --qwen4-dflash2 $draft --tokens "@prompt.ids" --max-context 8448 --max-new 129 --temperature 0
```

For the worker protocol, use `--serve` in place of the one-shot input.
Leave the window unset or use `--window auto`. The older `--window auto3`
sets a three-row cap. On CUDA with virtual memory and growable KV,
`--spec-auto` selects adaptive KV by default. A fixed window or explicit
cache layout preserves manual sizing. Other backends keep their existing
KV path. This mode requires a single device, drafting enabled and lookup
disabled. It cannot be combined with batch mode, DMTP or `--dflash2-auto`.

The `auto-start version=3` line shows the chosen worker count, prompt
batch, VRAM reserve and maximum window. Explicit settings for those
resources take precedence. Free VRAM and the specified GGUF file's size
give an initial ceiling of 4, 6 or 8 rows including the anchor. With a
sharded model this estimate uses only the supplied file. The allocation
does not guarantee that the model will fit.

On Windows with an RTX 4070 Laptop GPU and external DFlash2, Auto 3
uses a 1024-token prompt batch when the normal batch is 256 and the
context and VRAM budget allow it. The draft window and VRAM reserve
keep their original sizing. Frozen placement and an explicit host budget
keep the previous default. Set `--prompt-batch` to override the size or
`STRATA_POLY_AUTO_PREFILL=legacy` to restore the previous sizing.

On eligible Qwen4 MoE models, Auto sizes the expert upload queue from
measured host-to-device bandwidth and expert size, then reduces traffic
after warm-up. With under 75% of experts resident and a window over four,
greedy DFlash2 can propose a wider block and check a four-row prefix
first. The verifier can extend it when confidence and measured cost
justify the extra work. On compatible INT8 BasinKV runs up to six rows,
QSA defers selection until the number of committed tokens is known.

Auto measures real requests. It compares available drafters and learns
the cost of each window by context range and KV layout. With many experts
on the CPU and a fresh prompt over 4096 tokens it can try BasinKV and
FP16 on successive requests. It compares estimated prompt plus generation
time for the requested length. Memory pressure can trigger a switch from
FP16 to BasinKV during prefill or disable speculation. Pinned or reused
prefixes keep their layout. Calibration and periodic probes can be slower.
Changes in cache precision, expert placement or window can change tokens
even at temperature zero.

Auto 3 measures generation from the first emitted token to the last.
It learns from completed answers of at least 32 tokens. For greedy text
requests with adaptive windows and at least 514 input tokens, it estimates
how many passes of each width the drafter will need per output token.
FP16, BasinKV and hybrid each use their own pass counts and measured
times. Prompt processing time is charged separately.

The estimate groups prompts into four bands by the fraction of repeated
three-token sequences in the last 512 tokens, looking back within the
last 4096 tokens. This is a rough predictor. Until a layout has a sample
for this band, Auto 3 can use another layout's pass counts for the same
band and drafter. Otherwise it falls back to the current layout's mean
across bands. The first local observation replaces the hint. The optional
`work-v1` section in spec-v4 profiles stores only aggregate pass counts
per output interval. Older profiles use measured speed until the engine
has enough data. The `auto-work` line reports the band and estimated
generation speeds. Zero means no estimate yet.

When two KV layouts have similar predicted total times, Auto 3 keeps
the last layout picked by timing for that band and context range. On
the first comparison it prefers faster generation within the margin.
The margin is the larger of the two recent prediction errors, bounded
to 1–5% of the faster predicted total. A new error compares predicted
and actual prompt plus generation time for the tokens actually emitted.
It is the absolute difference divided by the larger time. After the
first measurement each new error gets 40% weight. Required memory
fallbacks, forced layouts and initial KV probes take precedence.

The optional `kv-v1` section stores these errors and the order of
successful timing decisions. Existing profiles load without it. Use a
separate profile directory when comparing against older builds that
do not understand the new section. The `auto-kv-margin` line shows the
fastest prediction, previous choice and margin. In `auto-kv`, `hold`
keeps the previous choice and `decode` breaks an initial near tie.

For serial MTP, Auto 3 remembers how many tokens each window width
committed in the same repetition band, context range and KV layout.
It combines this history with measured times for that layout. Before
excluding several widths, it looks for a slowdown at two different
widths with at least four samples each. It can drop the widest setting
alone on its own evidence. The confidence check on each draft stays
active. Occasional rounds lift the learned cap. A large change in expert
residency resets the history. Short prompts without a band learn within
one answer.

The optional `mtp-v1` section holds averages and sample counts by width.
Old profiles still load. If a profile has MTP timings but no labelled
MTP work, its estimates can keep a wider window open until the first
band is measured. Only observations from the current band enter its
history. In the `auto-mtp` log, `prior` counts restored samples,
`capped` counts rounds limited by the width policy and `widened` counts
rounds where the older profile relaxed that limit.

For prompts over 4096 tokens, Auto 3 considers a probe after every four
samples in the same context range and KV layout. It tries unmeasured
modes first. If DFlash2 is the only mode measured so far and the current
band is predicted to cost over 3% less per token than the pooled estimate,
Auto 3 can postpone the first probe by up to three eligible samples.

On long greedy text requests, Auto 3 also checks which repetition bands
have measurements for both drafters on the same KV layout. After the
first paired band, it can use the second probe early to try the missing
drafter on another band. This counts toward the regular probe budget.
With two paired bands, the initial native probe moves from the slot
after eight samples to the one after twelve. Later probes can fill other
gaps on the regular schedule. Look for `reason=band` in the prefill log.

Auto 3 allows this extra comparison when the estimated time penalty
is at most 25% for generation and 8% for the whole request. For reused
prefixes or missing prompt times, it applies the 8% limit to generation
alone. These are estimates. Actual probe times can exceed them.

Once all eligible modes have samples, the estimated extra time for the whole
request determines how long a slower mode waits before another probe.
The minimum age ranges from 4 to 32 samples. With a reused prefix or
missing prompt timings, Auto 3 uses generation speed alone. It skips
these probes when the output limit is below 32 tokens.

Auto 3 chooses how to read the Qwen4 n-gram embedding table (PLE) once
per load, after placing the experts. The usual `--spec-auto` command
is sufficient. The decision uses the smaller of available physical RAM
and decoder headroom. On Linux this accounts for `memory.high` as well
as `memory.max`. Explicit PLE settings still take precedence.

| Startup log | What the worker does |
| --- | --- |
| `auto-ple io=mmap reason=fits` | Warm file-backed pages in the background when the table fits alongside pending CPU experts and a 4 GiB reserve. |
| `auto-ple io=direct reason=budget` | Read requested rows from storage through a bounded cache when the full table would crowd out other allocations. |
| `auto-ple io=mmap reason=lazy` | Let the OS fetch rows on demand when the headroom is unknown or too small for the reader. |
| `auto-ple io=mmap reason=fallback` | Keep the mapping if the direct reader cannot start. |

The worker checks the reserve every 128 MiB while warming. A log entry
of `auto-ple stopped=budget` means that later reads will fetch the
remaining pages on demand. The worker keeps separate timing profiles
for direct and mapped reads, including when a direct open falls back
to the mapping. The table precision stays as supplied in the model.
See [54 CUDA requests at 16 and 32 GiB worker budgets](bench-results/2026-12-17-qwen4-auto3-ple/README.md)
for reader choices, memory peaks and the limits of the measurements.

For adaptive greedy DFlash2 with some experts off the GPU, Auto adjusts
proposal confidence during each answer. The first three guesses and the
rest of the block learn separately. Only the matching prefix and the
first miss are useful for calibration. When the prefix matches completely,
the target's next pick can also check one unused guess. This needs no
extra model pass and does not add a token to the accepted draft count.
The `auto-text` log includes these extra checks. Its `wider` and `shorter`
counts compare corrected choices with the raw confidence at the same
window costs and extension threshold. They do not measure speedup.

Confidence resets for each answer. Saved spec-v4 profiles remain usable.
Window prices use measured time, including single-row timings once four
samples are available. The acceptance rate on an earlier answer no longer
changes an individual window's price. Keep the bundled
`qwen4exp-40x256.prof` next to the executable or in `terminal/data/profiles`
for consistent initial expert placement.

Profiles store timings, memory usage and counters without prompt or
response text. On Windows the default directory is
`%LOCALAPPDATA%\Atomic\spec`. On Linux it is `$XDG_CACHE_HOME/atomic/spec`
or `~/.cache/atomic/spec`. Use `--spec-auto-dir DIR` to isolate profiles or
`--spec-auto-dir -` to keep them in memory. Keep the same directory across
launches and look for `loaded=1` on reuse. As each mode runs, new samples
gradually replace the older spec-v4 speed estimates.

### Comparing CPU and CUDA IQ expert results

On AVX2 hosts with CUDA, set `STRATA_POLY_CPU_IQ_Q81=1` before launch to
quantize CPU expert inputs in groups of 32 using Q8_1 scales. For IQ2_XS,
IQ2_S and IQ3_XXS, the CPU then follows the CUDA integer operations and
warp reduction order. Leave the variable unset or use `0` for the default.

Use `STRATA_POLY_CPU_IQ_Q81=ordered` to also send each CPU expert's output
to its original slot on the GPU. CUDA then applies router weights and sums
all experts in router order. This adds host traffic and can slow decoding.
It requires the regular single-GPU doorbell with at most 128 jobs, all three
expert projections in the supported IQ formats, and no deferred, skipped,
or T-MAC experts. Other paths retain their usual accumulation.

This diagnostic can isolate changes due to expert placement. Different
verification widths and floating-point rounding can still change greedy
tokens. The optional `poly_cpu_iq_q81_test` build target compares CPU and
CUDA dot products on controlled inputs without loading a model.

### Optional fused Qwen4 weights on CUDA

Set `STRATA_POLY_QWEN4_FUSED=1` before starting the worker to use the combined
Gated DeltaNet (GDN) and hyper-connection matrices already stored in the GGUF.
Use `gdn` or `hc` to enable just one group. With the variable unset, Auto 3
and eligible external batch DFlash2 configurations use both groups when
available. Other manual configurations keep split views.
Use `0` to force split views. The model file stays unchanged. Tensors
stored separately continue to use separate projections.

When all recurrent layers are eligible, the log reports
`GDN read-only verify active`. This lets the verifier keep the recurrent state
unchanged until it knows how many tokens to keep. Different matrix kernels
can change rounding and the generated tokens even at temperature zero.
Compare both input processing and generation on your own prompts.

### Automatic MTP width with a Q8_0 hot cache

For one CUDA Qwen4 request with device QSA, add these worker options.

```text
--basinkv --basinkv-index qsa --basinkv-hot-quant q8_0 --qwen4-mtp --window auto --lookup 0
```

The existing MTP controller times each width and can use one row for
the current token plus at most one proposal. A numeric window of 4 stays
disabled with Q8_0 because rejected proposals must leave the previous
keys intact. To check the active limit, look for
`BasinKV MTP window=auto max=2`. Set `STRATA_POLY_QWEN4_TRACE=1` to see
how often each width ran. Leave `STRATA_POLY_QWEN4_FORCE_WINDOW` unset
for automatic selection.

A fixed window of 3 remains experimental. On a Legion RTX 4070 Laptop
with Qwen4 35B AD-IQ2_XS and 2,500 fixed experts, forcing that width
changed the second token of a continuation after 2,063 saved tokens.
The automatic limit of 2 matched single-token decoding for all 16
tokens both before and after restoring that session.

### Automatic DFlash2 for concurrent CUDA requests

For two concurrent Qwen4 requests on one NVIDIA GPU, supply a matching
DFlash2 directory containing `config.json` and `model.safetensors`. The
worker shares the weights and keeps a separate history for each slot.
It does not download the drafter or turn on batching for the server.

For example, with a local target and RadixArk drafter in PowerShell

```powershell
.\strata-poly.exe --serve --model $model --dflash2 $draftDir --batch 4 --window 8 --lookup 0 --no-basinkv
```

Look for `native batch DFlash2 active (mode=auto` at startup. The worker
needs two to four configured slots, a prompt batch of at least 12, fused
GDN weights, linear KV and batch MTP off. Layer splits, BasinKV, ring KV
and looped layers are excluded. Explicit hybrid mode takes precedence.

Send concurrent `BGEN` requests through the worker protocol. The worker
selects a path on each step, using the number of requests ready to decode.

| Active requests | Automatic mode |
| --- | --- |
| 1 | Single-request DFlash2 when the worker can run it |
| 2 | Batch DFlash2 with up to three proposals per request |
| 3 or 4 | Regular batch decoding |

Set `STRATA_POLY_BATCH_DF2` before starting the worker. Leaving it unset
or setting it to `auto` selects the table above. Use `0` to disable native
batch DFlash2, or `1` to allow it at three and four requests too, with
up to two proposals per request. The verifier checks up to 12 rows in
total. Loading the drafter and its buffers costs GPU memory even when
the current step uses regular batching. Batched and separate greedy
requests can produce different tokens. Use separate generation when
exact single-request token IDs are required.

Adapted from [PolyStrata's CUDA implementation](https://github.com/simplexai-labs/PolyStrata/commit/0a846fd3062f06c87296ce87e6569c591383a9dd)
under the repository's MIT license.

### Optional MTP proposal weights on CUDA

For a single request with embedded Qwen4 MTP, you can choose the tokens
that the draft block may propose. The main model still checks all 248,320
tokens. For example, from the repository root, add these worker options.

```text
--qwen4-mtp --window 3 --lookup 0 --draft-vocab-file terminal/data/draft_vocab.bin --draft-head-q4
```

* `--draft-vocab-file FILE` selects rows in file order. The file contains
  unique little-endian 32-bit token IDs from 0 to 248,319, with no header.
  Use it in place of `--draft-vocab N`, which selects the first N tokens.
* `--draft-head-q4` packs the proposal weights in Q4_0. You can use it
  with either selection method. It adds a separate matrix even when
  you use the first N tokens. Without either new option a prefix shares
  the main model’s weights.

On a Legion RTX 4070 Laptop with Qwen4 AD-IQ2_XS, the 106,299 selected
rows took 170.3 MiB in their original Q6_K format and 116.8 MiB packed.
Both runs produced the same 24 tokens and 12 continuation tokens with
graphs off. Fewer proposals may be accepted on other inputs. Look for
`MTP Q4_0 rows=` or `MTP curated draft vocab rows=` in the startup log.
Both options exclude batch mode.

The worker also reads `STRATA_QWEN4_DRAFT_VOCAB_FILE` on CUDA and
Metal. A file passed on the command line takes precedence. On CUDA,
`STRATA_QWEN4_DRAFT_HEAD_Q4=1` enables Q4_0 packing. Set it to `0` or
leave it unset to use the command line alone. Metal rejects Q4_0
packing. Neither setting can be combined with `STRATA_QWEN4_DRAFT_HEAD2=1`.

#### Two-bit candidate selection

On CUDA, a single Qwen4 sequence with embedded MTP can use
`--draft-screen --draft-vocab-file terminal/data/draft_vocab.bin`.
The worker ranks the selected vocabulary with two-bit weights and
rescores up to 64 candidates with the original output weights. It uses
the same index to map those candidates back to token IDs. The main
model still verifies proposals with its full vocabulary. The proposal,
its confidence and the resulting sequence can change.

Look for `MTP 2-bit shortlist draft head active`. With Qwen4-35B-A3B
GSQ-RCO IQ2_S and 106,299 selected rows the table took 64.9 MiB on
an RTX 3060 Ti. If the table does not fit with the 256 MiB safety
margin, the worker keeps the indexed draft projection. Omit
`--draft-head-q4` when testing this option. Q4 packing takes precedence.

With a Q6_K output matrix, CUDA Qwen4 MTP can use
`STRATA_QWEN4_DRAFT_HEAD2=1`. The worker scores the vocabulary prefix
using a two-bit copy, then checks up to 64 candidates against the Q6_K
rows. This can change the proposal and its estimated probability. The
main model still verifies each proposal. Choose either this mode or the
options above. It cannot be combined with a vocabulary file or Q4_0.

Use `--draft-vocab 131072` for an 80 MiB copy or `--draft-vocab 0` for
all 248,320 rows at about 152 MiB. Check the row count in the
`Qwen4 MTP 2-bit` log line. The setting is off by default.

### CUDA auto measurements

[Per-request results](qwen4-cuda-auto.csv) compare the previous worker
(`cea172d10` engine code with explicit `--qwen4-mtp`) with `3ecf0da55`
using the native command above. Both ran on Windows. Legion used an RTX 4070
Laptop (8 GiB VRAM, 15.73 GiB visible system RAM). MSI used an RTX 5090
Laptop (24 GiB VRAM, 31.42 GiB visible system RAM). Linux was not measured.

Each process read 2,048 tokens and then 32,768 tokens of repeated text.
Each request generated 128 greedy tokens without prefix reuse. Decode measures
127 intervals after the first token. TTFT starts when sending token IDs to a
ready worker. It excludes loading and tokenization. The CSV includes input
hashes and whether the two runs returned identical token IDs. Placement,
available memory, file cache state and MTP acceptance can vary. Each row is
one observation. Legion IQ2 already used the same policy before this change.

Each pair shows previous → automatic. Rates are tokens/s and TTFT is in seconds.

| Machine | File | Input | Prefill | Decode | TTFT |
|---|---|---:|---:|---:|---:|
| Legion | IQ2_XS | 2K | 751 → 807 | 59.1 → 62.8 | 2.73 → 2.54 |
| Legion | IQ2_XS | 32K | 1026 → 1029 | 52.2 → 58.5 | 31.96 → 31.85 |
| Legion | IQ3_S | 2K | 470 → 633 | 25.0 → 39.7 | 4.42 → 3.24 |
| Legion | IQ3_S | 32K | 1004 → 1179 | 25.9 → 37.6 | 32.78 → 27.80 |
| Legion | Q4_K_M-Compact | 2K | 398 → 475 | 21.5 → 31.4 | 5.25 → 4.32 |
| Legion | Q4_K_M-Compact | 32K | 963 → 1124 | 21.4 → 27.1 | 34.21 → 29.16 |
| MSI | IQ2_XS | 2K | 185 → 1195 | 81.3 → 158.6 | 11.05 → 1.72 |
| MSI | IQ2_XS | 32K | 2751 → 2843 | 102.1 → 154.6 | 11.91 → 11.53 |
| MSI | IQ3_S | 2K | 998 → 1499 | 107.4 → 151.6 | 2.05 → 1.37 |
| MSI | IQ3_S | 32K | 3378 → 3529 | 114.6 → 156.5 | 9.71 → 9.29 |
| MSI | Q4_K_M-Compact | 2K | 894 → 1259 | 76.5 → 142.8 | 2.30 → 1.64 |
| MSI | Q4_K_M-Compact | 32K | 2954 → 3118 | 84.3 → 121.5 | 11.14 → 10.54 |

For Legion Compact we used a fresh baseline after an unusual device-wide
VRAM spike during the first attempt. In a separate live IQ3 check, increasing
and then lowering the VRAM reserve changed GPU slots from 2,053 to 1,355
to 2,238 on Legion and from 10,496 to 3,345 to 10,496 on MSI. Each step
generated 32 tokens with MTP in the same process.

The working set and available physical RAM were sampled every 100 ms during
each request. GPU usage is device-wide, sampled every 500 ms, cumulative
through that request. Short peaks can be missed. The engine also checks
commit headroom. A blank pool size means no bounded pool was reported.

On Legion the new Compact run used more RAM. At 32K its sampled peak working
set rose from 5.14 to 7.20 GiB and minimum available physical RAM fell from
5.94 to 3.79 GiB. The worker released buffers under pressure. Separate IQ3
checks honored a 1,024 MiB expert budget with drafting disabled and with
automatic selection disabled. Five of twelve before/after pairs had identical
output IDs. These timings do not establish equivalent output quality.

On MSI, IQ2 and IQ3 held all 10,496 experts on the GPU. Compact used hybrid
placement. First requests varied considerably. In a separate warm IQ2 check
at 2K the previous and new workers reached 180.5 and 169.3 tokens/s with
TTFT of 607 and 590 ms. Do not infer a sustained speedup from the first run.
To isolate mapped PLE reads on the new worker, we ran serial, parallel,
parallel and serial in separate processes. After one warm-up per process,
six requests per setting gave medians of 178.5 and 179.4 tokens/s and
560 and 555 ms respectively. No prompt prefix was reused.

### Earlier Legion IQ2 measurements

With just the native command above, one earlier run on the Legion below selected
4649 MiB for experts. It reached 61.57 / 59.10 tokens/s at 2K / 32K,
with TTFT of 2.425 / 31.803 s. The largest sampled decode working sets
were 5.47 / 5.75 GiB. No external profile or environment settings were
used. Auto budgets vary with available memory.

Earlier manual runs follow.

One run per setting, RTX 4070 Laptop 8 GiB, i7-14700HX, 15.73 GiB visible
to Windows, IQ2_XS, MTP, 128 generated tokens. Each process read the same
2,048-token input followed by the same 32,768-token input with no prefix
reuse. TTFT excludes model loading and tokenization. The long input repeats
text. File cache state, generated tokens and MTP acceptance can vary.

| Expert setting | Decode 2K / 32K (tokens/s) | TTFT 2K / 32K (s) |
|---|---:|---:|
| Base e70e6cbe0, no profile, Auto selected 1024 MiB | 36.87 / 34.37 | 3.46 / 35.10 |
| Both switches, seed, fixed 1024 MiB | 51.07 / 48.42 | 3.10 / 34.10 |
| Both switches, seed, Auto selected 3691 MiB | 60.76 / 56.17 | 2.57 / 33.72 |
| Parallel PLE, seed, all CPU experts mapped | 65.60 / 62.38 | 2.99 / 34.24 |

Each seeded run started with a fresh copy of the same four-request profile.
The fixed-budget comparison includes both the profile and the code changes.
With the profile alone and 1024 MiB the 2K run reached 42.22 tokens/s.
At 32K the largest sampled process working set during decode was 5.25 GiB
with the experimental Auto run and 9.26 GiB with all CPU experts mapped.
These samples exclude the GPU and do not measure the system file cache.

### Windows memory pressure

On the same Legion, with both original switches, the seed, a fixed
3691 MiB expert budget and an intentionally high
`--conversation-cache-min-free-mib 6300`, one run per build gave the
following results. The second build enabled `STRATA_POLY_QWEN4_TRIM=1`.

| Policy | Decode 2K / 32K (tokens/s) | TTFT 2K / 32K (s) | Sampled decode working set 2K / 32K (GiB) |
|---|---:|---:|---:|
| Full release | 52.58 / 46.07 | 2.467 / 34.090 | 4.13 / 3.10 |
| Ranked release | 59.08 / 51.95 | 2.522 / 33.799 | 4.41 / 4.58 |

The worker retained more mapped weights within the same allowance.
Each working set is the largest of five samples. MTP acceptance differed.
This is a pressure test. It does not establish a speedup with ample memory.
With a 14000 MiB test floor the live GPU cache went from 3568 to 2814
to 3907 slots. A separate fixed-placement run matched all 96 output IDs
against unrestricted mapping. These checks did not isolate lazy readmission
after host pressure clears.

With the normal host floor and Auto, ranked release selected 4062 MiB
and reached 60.89 / 56.41 tokens/s with TTFT of 2.341 / 33.860 s.
Sampled working sets reached 4.90 / 5.14 GiB. The earlier Auto run used
a different budget, so use the fixed-budget pair above to compare policies.

## Memory and guesses

On Metal, pass `--kv q8_0` to `strata-poly` to compress the keys and values
of both the main model and the optional draft layer. Qwen4 defaults to FP16.
The weight file stays the same. Rounding can change the generated text and
which proposals MTP accepts. CUDA still uses FP16 for this model.

With MTP there are eleven attention layers. Per token and layer, K and V
together use 2048 bytes in FP16 or 1088 bytes with signed 8-bit codes and
one FP16 scale per 32 values. At 32768 populated positions that saves
330 MiB (704 down to 374 MiB). The separate 352 MiB attention index stays
in FP32. These are payload sizes. Actual allocations grow in chunks and
include scratch space, recurrent state and the expert cache.


* `--ple-gguf FILE` selects the tensor `per_layer_token_embd.weight` from another
  GGUF. Use a table made for this exact model. Shape and head ranges are checked,
  but they cannot prove that the weights match. A split model may omit the final
  shard if it contained only the PLE table. The other shards are still required.
  Saved sessions and disk prefixes include the external file and table edges
  in their identity. If you replace weights in place, start with a fresh cache
  and new sessions because the engine does not hash every row.
* `--ple-io mmap` lets the operating system page the n-gram embedding table in as needed.
* On Metal, `STRATA_METAL_PREFILL_EMBED=1` reads quantized token embeddings
  from the mapped GGUF for prompt chunks of at least 32 rows. Use
  `--metal-optimize` with one sequence, no DFlash and GPU PLE off.
  Decode and short continuations keep CPU lookup. The table must fit in
  a single Metal buffer with at least 1 GiB of host memory left.
  With Qwen4 AD-IQ2_XS on a 48 GiB M4 Max the GPU read 42 rows of a
  43-token prompt. The model produced the same 32 tokens as CPU lookup
  and the same 16-token continuation before and after restoring 74 tokens.
  The first run included warm-up, so it cannot establish a speedup.
* `STRATA_METAL_GPU_EMBED=1` lets Metal read mapped token embeddings for
  prompts and single tokens. Use `--metal-optimize` with native KV, one
  sequence, GPU PLE off and either `--no-draft --window 1` or
  `--qwen4-mtp --window 2`. With MTP the CPU still looks up speculative
  windows and prompt tails of 2 to 31 tokens. Moving a three-token tail to
  the GPU changed the third token of a continuation, even after RESTORE.
  On a 48 GiB M4 Max with Qwen4 AD-IQ2_XS, each mode matched CPU lookup
  on 70 generated tokens, including a continuation repeated after RESTORE.
  The MTP run reused all 74 saved tokens. The number of accepted draft
  tokens varied, so these runs do not establish a speedup.
* On Metal, `STRATA_METAL_GPU_PLE=1` lets the GPU read the mapped table directly
  during optimized single-sequence runs. Use `--ple-io mmap --metal-optimize`
  without DFlash. Leave it off on small Macs. The table must fit in one Metal
  buffer and the loader checks for room for the model plus 4 GiB.
  With Qwen4 AD-IQ2_XS on a 48 GiB M4 Max the engine reported 10,987 MiB less
  free at exit. The first two prompt tokens took 4,100 ms on the initial
  GPU run and 268 ms after isolating the file view, versus 138 ms with CPU
  lookup. Warm-up and file caching can affect these times. After warm-up,
  43 tokens took 221 ms on the revised path and 220 ms on CPU. Both generated the same
  32 tokens and reproduced a 16-token continuation after restoring 74 tokens.
* `--ple-io direct` reads requested PLE rows through a separate I/O thread.
  The cache defaults to 1,048,576 quantized rows. With a 128-element Q8_0 row,
  the payload takes 136 MiB plus keys and read buffers. `STRATA_PLE_CACHE_ROWS`
  accepts 0 to 67,108,864 rows, rounded down to groups of eight. Zero disables
  the cache. An open failure falls back to the mapped table. An I/O failure
  after the reader opens stops the request. The exit log reports row hits,
  disk reads and wait time. Use `STRATA_QWEN4_PLE_AHEAD` to control read-ahead.
  It defaults to off on Windows and on elsewhere. On Metal, GPU table access
  requires a mapped table.
* `--ple-io ram` requires the entire table to stay in physical RAM. Startup fails if the OS refuses
  the lock. Compact needs about 10.73 GiB for this table alone.
* `--ple-io auto` is the [Auto 3 default](#auto-3-for-single-sequence-qwen4).
  Outside Auto 3, explicitly selecting `auto` uses direct reads when total
  host RAM is below the table size plus 8 GiB. Without a setting, those
  runs use mapped reads except on SYCL, which defaults to direct reads.
* CUDA can select MTP automatically as described above. Metal keeps it off by default.
  With MTP enabled, the embedded layer proposes one token from the full
  vocabulary. The trunk verifies it. Rejected rows are discarded. No extra download is needed.
  Direct binary users select `--qwen4-mtp --window 2 --lookup 0` or `--no-draft --window 1 --lookup 0`.

For AtomicChat MTP-v2, keep the GGUF shards together and pass the first shard to
`--model`. With MTP active, `--mtp-hnorm auto` is the default. It checks the
embedded head's F32 `nextn.hnorm.weight` against the known Qwen MTP-v2 weights
and normalizes across all four streams (`pooled`) on a match. Older or
unrecognized heads use per-stream normalization (`stream`). Startup reports
the selected mode. Use `--mtp-hnorm pooled` or `--mtp-hnorm stream` to override it.

The native DFlash2 CLI also accepts the RadixArk Q4-K-Mixed GGUF with its
BF16 selector. Pass it to `--qwen4-dflash2` and use the same target GGUF.
See the [one-shot DFlash2 example](QWEN4_NATIVE.md#dflash2).

For a single greedy DFlash2 request, `--draft-vocab-file FILE` replaces
the numeric prefix with at least 16 unique little-endian int32 token IDs.
The GPU breaks ties in file order and translates the 16 shortlisted rows
back to model IDs before scoring them against the previous token. The
verifier keeps all 248,320 tokens. CUDA gathers a separate copy of the
selected rows. Metal indexes the original unscaled native weights directly.
Changing the set of candidates can change how many guesses are accepted.

For native DFlash2, a nonempty `STRATA_POLY_DF2_VOCAB` overrides the
numeric `--draft-vocab`. Set it to 0 for all tokens or to a decimal
integer of at least 16 for a prefix. Values at or above the vocabulary
size use every token. Unset it when supplying a vocabulary file, including
with embedded MTP. The worker rejects the combination before loading
the drafter.

On CUDA, add `--draft-head-q4` to pack the selected DFlash2 rows directly
into Q4_0. This works with a prefix or a file. Packing a prefix costs
extra memory because the ordinary prefix shares the original weights.
For a file of 32,769 IDs on a Legion RTX 4070 Laptop with AD-IQ2_XS and
Gufo Q4_K_M, the additional matrix took 36.0 MiB packed versus 52.5 MiB
in Q6_K. These sizes exclude scratch buffers and the token ID map.
The verifier always uses the original weights.

With that CUDA Q4_0 head, `STRATA_POLY_DF2_FUSED_TOPK=1` selects
16 candidates per block while computing scores. This reuses the attention
buffer and skips writing the full list of draft scores. File order still
breaks ties. Leave the variable unset or set it to `0` for separate steps.

Poly keeps four residual streams, the recurrent layers, the two previous token IDs and nine
convolution rows. The attention index groups four positions at a time. A query sees up to 512
earlier groups and its own causal tail. The first query that must drop a group is at zero-based
position 2052. The saved KV rows include raw index keys and completed summaries. This costs
30 KiB per context token for the trunk and another 3 KiB with MTP, before allocation rounding,
recurrent state and scratch space. The port uses FP16 attention KV. On Metal, Poly can replay the fixed recurrent
layers. It still computes the position-dependent PLE lookup and attention for each request.
Use `--no-graphs` to disable replay or `--no-metal-optimize` to disable the specialized path.

### Automatic prompt batches and long context

The Qwen4 CLI defaults to `--prompt-batch auto` on CUDA and Metal. A numeric
value keeps the fixed batch path. Remove any numeric override in a saved
launch configuration to use auto.

At load, Poly estimates the space for the actual expert tensors, KV growth
through the configured context, staging, reserve and candidate scratch layouts.
It prefers keeping all experts on the GPU. For a partial fit it budgets one
eighth of the remaining space for prompt scratch, with a 64-row fallback.
The ceiling is 2048 rows. The estimate cannot guarantee residency.

Before each text read, Poly limits the span by unread tokens and projected KV
growth in the current memory budget. If the next page already needs eviction,
the usual cache manager handles the read. The allocated scratch ceiling stays
fixed until reload. This differs from Strata's temporary expert-slot loans.
Set `STRATA_POLY_QWEN4_TRACE=1` to see the span and batch limit. Checkpoints,
the Metal attention boundary and the final logits token can split calls further.

On Metal the optimized sparse path shares KV reads across query heads. On CUDA
the compatible FP16 path feeds selected cells from Poly's KV cache into Strata's
attention kernel. Poly still owns the cache and its growth.

On CUDA, set `STRATA_POLY_QWEN4_PROMPT_MMA=1` to try Strata's tensor-core
attention for sparse prompt batches of more than two tokens. It uses the same
selected positions and buffers. Rounding can change generated tokens.
The default is off. Unsupported launches fall back to the usual kernel.
Decode and two-token MTP verification keep their usual kernel.

On CUDA, `STRATA_POLY_QWEN4_BATCH_PLE=1` splits mapped PLE reads across
CPU workers for linear batches of four or more tokens. This also works with
a fixed expert count. Setting `STRATA_POLY_QWEN4_PARALLEL_PLE=0` disables it.
Direct reads, speculative trees and multi-slot calls keep their own paths.
Each worker reads the two preceding token IDs for its row.

#### Experimental Qwen4 kernels

These switches are off by default. Set one to `1` to test it. Compare
the generated token IDs and a continuation with the switch off and on.
The prompt and verification kernels can round differently. In particular,
a matching first reply does not guarantee a matching continuation.

| CUDA switch | When it applies |
| --- | --- |
| `STRATA_POLY_QWEN4_PLE_PAIR` | Share one Q8_1 embedding between the key and value projections for up to eight rows with supported quantized weights. |
| `STRATA_POLY_GDN_PROMPT` | Process prompt rows in blocks of 16 on SM80 or later. This uses BF16 and skips calls that need intermediate snapshots. |
| `STRATA_BASINKV_QSA_FLASH` | Use flash attention for dense QSA prompts in resident Q8_0 or a single staged FP16 slice. Requires `STRATA_FATTN` support. |
| `STRATA_BASINKV_Q8_WARP` | Unpack a 256-element key or value head with one warp in device QSA decode. |
| `STRATA_QSA_SELECT_V2_RG` | Keep queries in registers while scoring QSA blocks during CUDA graph replay for one to eight rows. The block selector and prompt scorer stay unchanged. |
| `STRATA_QSA_SELECT_V2_TOPK` | Select up to 512 complete blocks per row during CUDA device QSA replay. Set 1 for register selection up to 33,792 allocated blocks and streaming above that. Set 2 to try eight cooperating thread blocks per query on SM90+ with CUDA 12 or later. If the GPU cannot run that cluster, mode 2 uses mode 1. Ties keep the oldest blocks. |
| `STRATA_QSA_SELECT_V2_PROMPT` | On SM80 or later, select up to 512 blocks for each selective QSA prompt row in partitions of 4,096. Requires more than 16 rows. The tiled path takes priority. |
| `STRATA_QSA_SELECT_V2_SCORE` | Experimental prompt scores on SM80+ with selective prefill, grouped scores enabled and more than 512 complete blocks. Set 1 for BF16 or 2 for three TF32 products. Off by default. Rounding can change block selection. |
| `STRATA_QSA_V3` | After the dense prefix, use tensor cores on SM80 or later to verify one staged FP16 row at a time. The next proposal can change which keys are quantized. |
| `STRATA_QSA_V3_VERIFY_Q8` | On SM80 or later, read Q8_0 and sealed INT8 rows directly during CUDA graph replay with device QSA. This takes priority over staged FP16 verification. Use 16-row blocks. Tensor-core rounding can change the reply. |
| `STRATA_QSA_V3_HOT_Q8` | Use tensor cores on SM80 or later to read Q8_0 codes and scales directly for dense QSA prompts of 32 or more rows. The entire prefix must fit in the hot cache. Takes priority over hot Q8 flash attention. Rounding can change the reply. |
| `STRATA_QSA_V3_PROMPT` | Use tensor cores on SM80 or later for a dense QSA prompt in one staged FP16 slice. Requires flash attention support. Takes priority over the staged flash switch. Rounding can change the reply. |
| `STRATA_POLY_QWEN4_SHARED_FUSE` | Pack quantized shared expert inputs during verification. Apply the FP32 gate directly when routing and residuals leave it independent. |
| `STRATA_POLY_QWEN4_GR_PACK` | Pack the 256 SiLU outputs directly for a quantized up projection in the Q5_K mixer during device QSA verification. |
| `STRATA_POLY_QWEN4_PLE_WARM` | On Windows with one GPU, `--ple-io mmap` and `--host-budget-mib`, read PLE pages in the background. The budget must cover the table, CPU experts and at least 4 GiB of free RAM. |

On Metal, `STRATA_METAL_GR_NORM_VEC4=1` reads four floats at a time in the
gated residual normalization of the optimized one- and two-token path.
Unaligned buffers use the original kernel.

For short Metal prompt chunks, `STRATA_METAL_GR_FUSED=1` extends the
optimized Qwen4 gated residual projections to 3 through 8 rows. Use
`--qwen4-metal-fast` with Q5_K or optimized Metal with Q8_0. It is
off by default and excludes batch and DFlash. On a 48 GiB M4 Max using
AD-IQ2_XS, a 7-token append after restoring 132 tokens took 55.1 ms
to process versus 61.7 ms with the switch off. The GPU handled six
rows together. Both runs generated the same 24 tokens. This was one pair.

#### MTP expert cache priority

`--draft-cache-boost 2` doubles the priority of experts in the draft layer
when choosing GPU cache entries. The default is 1. Values from 1 to 16
are accepted. The option overrides `STRATA_DRAFT_CACHE_BOOST`.
Without a profile, a boost above 1 gives unused draft experts priority
over other unused experts. With a fixed slot count, each extra draft
expert displaces a main model expert. Check both draft and verification
speed. Changing which experts run on the CPU can change the output.

#### Dense prompt projections on CUDA

`STRATA_POLY_DENSE_TC=1` tries BF16 Tensor Core products on SM80 or newer
for a single GPU and a single sequence. `STRATA_POLY_DENSE_TC_MIN_N` sets
the minimum number of rows (default 128, values below 16 use the default).
The engine also requires a prompt batch of at least 32 rows.
Native INT8 Tensor Core products stay on their original path.
The temporary buffers respect the GPU reserve and are released after the
prompt. A BF16 product can change the generated tokens. Look for
`DenseTc single active` or `DenseTc pair active` in the engine log.

#### Three-row MTP on CUDA

`STRATA_POLY_BELL_MULTI=1` lets one GPU send missing expert assignments
for three verification rows to the CPU together. This requires Qwen4 MTP
with `--window 3`, one sequence, eight experts per token and bounded
expert pool replay (`STRATA_POLY_QWEN4_POOL_REPLAY=1`).
Filtered routing keeps its ordinary path. Look for `MTP doorbell rows=3`
when a CPU worker receives a job.

Keep `STRATA_POLY_BELL_MULTI` off when comparing saved sessions across modes.
On a Legion RTX 4070 Laptop with AD-IQ2_XS and 2500 fixed experts, both
modes reproduced 16 tokens after restoring each of two prefixes (1119
and 2063 tokens). Switching modes changed the fourth generated token
after the shorter prefix and a 65-token append.

For explicit `--defer-rank N`, set `STRATA_POLY_QWEN4_DEFER_POOL=1`
as well as `STRATA_POLY_QWEN4_POOL_REPLAY=1` to let the GPU send immediate
and deferred jobs to a bounded RAM pool. This requires CUDA, one GPU,
one sequence and embedded MTP with a window of 2 or 3. Use
`STRATA_POLY_BELL_MULTI=1` for three-row verification. Each group waits
for missing weights before reading them. With `--trace-events`, look for
`Qwen4 deferred pool wait` on a miss and `Qwen4 deferred pool rows` on a
full window with deferred jobs. The switch is off by default. Delaying
experts to the next layer can change the answer. A rank of 8 keeps all
eight picks immediate.

#### Single requests with AD-IQ3_S and embedded MTP

Both machines chose 2048 and loaded all 10496 experts. Each read the same
token IDs, first 2048 then 32768, with no reused prefix or warm-up request.
Context limit 33792, FP16 KV, window 2, lookup off, 128 greedy output tokens.
TTFT includes the first token and excludes model load. Decode measures the
remaining 127 token intervals. Outputs differed between backends.

| Machine | Input | Prefill tok/s | TTFT s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 Laptop, 24 GiB | 2048 | 1943 | 1.056 | 172.16 |
| RTX 5090 Laptop, 24 GiB | 32768 | 2784 | 11.780 | 187.62 |
| M4 Max, 48 GiB | 2048 | 740 | 2.766 | 74.05 |
| M4 Max, 48 GiB | 32768 | 835 | 39.256 | 80.69 |

CUDA used RAM PLE, a 512 MiB reserve, Q80_ROWS1=1, EXP_MODE=8 and the
Qwen4 CUDA switches GRAPHS, ATTN, GROUP and MTP enabled with MIX=bf16.
Metal used mmap PLE and `--qwen4-metal-fast`. These runs do not isolate the
effect of batch size or check eviction. In the earlier MSI Strata comparison
with context limit 9216, the log reported an 8192-token auto chunk despite
the argument `--prefill auto:256`.

### Optional CPU expert hand-off on Metal

For a fixed partial expert cache, `STRATA_METAL_BELL=1` lets Metal signal
missing experts to the CPU and run cached experts while the CPU works.
Use `--metal-optimize --no-graphs --no-draft --window 1 --ram-experts-mib -1`
and a partial cache such as `STRATA_GPU_EXPERTS=8192`. Leave
`--qwen4-metal-fast`, batching, BasinKV and routing overrides off.
Only frozen, single-row passes use the hand-off. At shutdown the log
reports the number of layers and CPU picks that used it.

For embedded MTP, replace `--no-draft --window 1` with
`--qwen4-mtp --window 2`. A separate table tracks the draft experts.
The log reports draft steps and their CPU picks separately as a subset
of the totals. Verification of two rows still uses ordinary routing.

On an M4 Max with 48 GiB and AD-IQ2_XS, 8,192 of 10,240 experts cached,
mmap PLE and FP16 KV, one 24-token continuation matched ordinary routing
before and after restoring 28 tokens. Decode took 703 vs 611 ms before
restore and 626 vs 541 ms after. Leave the switch off for normal use.

### Optional MTP proposal vocabulary on Metal

For one conversation with embedded MTP, add
`--draft-vocab-file terminal/data/draft_vocab.bin` to
`--qwen4-metal-fast --qwen4-mtp --window 2 --lookup 0` from the repository
root. The file format is the same as on CUDA. Metal reads the selected
rows of the original output matrix directly. It needs a native quantized
matrix with a global scale of 1. Check for `MTP indexed draft vocab` in
the log. The 106,299 IDs take 425,196 bytes on the GPU. The full model
still checks the proposals. Use the file to restrict Metal MTP, since
Qwen4 resets a numeric `--draft-vocab` to the full vocabulary in this mode.

On an M4 Max with 48 GiB and Qwen4 AD-IQ2_XS, a 43-token prompt gave
the same 32 output tokens with and without the file. Both runs accepted
12 of 17 proposals. This single comparison does not establish a speedup.

### Metal prompt and decode changes after 0ff479204

Strata's Metal window prepares the token lookups before submitting the
layers. Poly now does this for verification pairs and prompt batches too.
The two previous IDs still come from the sequence. A small scratch array
(8 bytes per batch row) lets the GPU update them at each rollback boundary
without waiting for the host. Long convolution segments read their taps in
parallel and publish the last nine rows before the next snapshot.

The index scorer shares a summary across up to four queries. Sparse attention
stages eight query heads per KV tile and applies the gate during the merge.
This follows Strata's grouped attention while keeping Poly's FP16 KV layout,
FP32 index reductions and tie order.

For fully GPU-resident IQ3_S trunk layers, one dispatch reads the current
expert slots, computes gate and up, applies clamped SwiGLU and writes the
Q8_1 input for the down product. Partial placement uses the existing path.
The targeted Metal checks compared both gate formats byte for byte and
checked index scores, attention and convolution against separate operations.

On the same M4 Max and IQ3_S setup as above, one request per length gave

| Input | Prefill tok/s | TTFT s | Decode tok/s | MTP accepted |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1035 | 1.979 | 108.88 | 55/68 |
| 32768 | 984 | 33.330 | 106.27 | 56/70 |

Both 128-token outputs matched 0ff479204 exactly. Draft acceptance and
machine conditions varied between runs. These observations do not isolate
the contribution of any single kernel.

In a separate short check (43 input tokens, context 9216, batch 64, one
prior two-token request), decode reached 124.57 tok/s and TTFT was 222 ms.
The earlier 116.66 tok/s below is a five-run median for a short prompt.
With a 31000 MiB reserve the cache shrank from 10496 to 2018 slots and
generation used CPU experts too. Restoring the reserve brought back all
10496 slots and reproduced the original 16-token recovery sample.

### Qwen4 IQ3 context comparison on MSI

[Per-request results](qwen4-msi-iq3-context.csv) cover AtomicChat
`Qwen4-35B-A3B-AD-IQ3_S.gguf` on Windows, RTX 5090 Laptop with 24 GiB
VRAM and 32 GiB RAM. Both engines used resident experts, RAM PLE, FP16 KV,
a 512 MiB reserve, a 33,792-token limit, greedy sampling and one MTP guess.
Strata used its native pack and separate draft from the same model. Atomic
used the embedded draft. Automatic prompt batches were capped at 2,048
in Atomic and 8,192 in Strata on this machine.

The table gives medians of three requests except where marked. The range
shows the slowest and fastest decode in those three requests.

| Input | Engine | Prefill (tok/s) | Decode (tok/s) | Decode range | TTFT (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2048 | Atomic before | 4872 | 183.04 | 179.8–186.0 | 0.431 |
| 2048 | Atomic after | 4962 | 191.31 | 185.7–191.5 | 0.423 |
| 2048 | Strata | 2615 | 200.59 | 200.4–200.7 | 0.789 |
| 2048 | llama.cpp (one run) | 1658 | 123.28 | — | 1.271 |
| 32768 | Atomic before | 2811 | 187.82 | 186.7–192.0 | 11.670 |
| 32768 | Atomic after | 3646 | 204.66 | 179.9–205.7 | 8.999 |
| 32768 | Strata | 3850 | 201.57 | 201.6–201.6 | 8.518 |
| 32768 | llama.cpp (one run) | 3270 | 121.17 | — | 10.055 |

Each comparison row is one 128-token response after a 16-token warmup at
the same input length. An unrelated request between them clears prefix
reuse. The hashes cover decimal token IDs joined by single spaces. Prefill
uses engine timings. TTFT runs from sending the native request to receiving
the first token. Decode divides 127 by the seconds between the first and
last streamed tokens. These timings exclude loading, HTTP and tokenization.

The baseline enabled graph, attention and MTP replay, grouped experts,
BF16 mixer mode, Q80_ROWS1 and expert mode 8 manually. Later builds used
defaults. The packed variant adds direct Q8_1 output. The resident-pairs
variant also changes timing probes, PLE transfers and dependent launches.
The final code is `96b0aac5b`. The intermediate `packed` rows are a local
experiment. The comparison rows are single observations. Use the three
repeat rows per Atomic or Strata build and input length for medians. Every repeat read
the full prompt. Each length had its own warmup. Strata and Atomic can
generate different replies, so the CSV includes draft counts and output hashes.

The llama.cpp rows come from an earlier single run with the same prompt
hashes, model, context limit, FP16 KV and one MTP draft. Its streamed HTTP
measurement includes local transport overhead.

To reconstruct the inputs, take the 8,192-token case from
`tools/bench/qwen4_metal.py` with the Qwen4 tokenizer as `ids`.

```python
short = ids[:2020] + ids[-28:]
long = [198] + ids[:16] + (ids[16:-28] * 5)[:32723] + ids[-28:]
```

### MSI CUDA measurements and defaults

See [the MSI results](qwen4-msi.csv) for the RTX 5090 Laptop (24 GiB VRAM,
32 GiB system RAM, Windows). These switches apply only to Qwen4 in strata-poly.
The CUDA engine checks the first layer's stream mixer. Compatible Q8_0
and Q5_K layouts use graph replay, attention replay, fused projections and
grouped verification by default. Q8 stays packed. Q5_K expands to BF16 and
Poly charges the extra memory before sizing the expert cache. Set
`STRATA_POLY_QWEN4_CUDA_MIX=1` to keep Q5_K packed on smaller cards.
To request MTP explicitly, use `--qwen4-mtp --window 2 --lookup 0`.

For the native executable, add `--qwen4-cuda-fast` to use the same kernel
defaults on other compatible CUDA cards. The RTX 4070 Laptop already gets
these defaults in automatic mode.
It ignores `STRATA_FREEZE_EXPERTS` and `STRATA_GPU_EXPERTS` so the expert
cache can resize. Explicit kernel environment overrides still take precedence.
The native fast flag allows automatic draft selection. Use `--no-draft`
for ordinary decode. Native `--serve` reads token IDs
on stdin. The setup commands above start the HTTP server.

Set overrides before launch. The Qwen4 CUDA switches accept 0 to disable them.
On sm_120 and in automatic mode on sm_89 the single-model executable defaults `STRATA_Q80_ROWS1=1`
and `STRATA_EXP_MODE=8` for these layouts. Library callers control those
two process-wide settings themselves.

CUDA reads the two PLE history IDs during the existing input wait. The
saved recurrent state remains authoritative after rollback. Prompt segments
of nine or more rows compute the convolution in parallel before saving the
next history. Sparse attention shares index keys across four queries and keeps
the original stable selection rule, live KV pages and scratch budget.
Replay copies the PLE rows and token IDs together from a small pinned host
buffer. Fully resident passes can overlap dependent launches on the same
cards as Strata. Set `STRATA_DF_PDL=0` to disable that overlap.

For one or two rows the Qwen4 GDN path combines convolution, normalization
and gate preparation in one launch. Smaller thread blocks distribute the
state update across more GPU cores. Verification still saves the first row
in Poly's rollback buffers. Longer batches and other snapshot masks use the
general recurrence. For compatible Q8 projections, GDN, sparse attention
and the shared expert write Q8_1 activations directly into Poly's existing
scratch space. Disable this with `STRATA_POLY_QWEN4_CUDA_QFUSE=0`.

When a whole CUDA pass runs without CPU expert misses, the layer combines
the shared gate, weighted expert sum and residual update in one launch.
The hybrid path adds the CPU contribution before updating the residual.
Both paths read the current expert slots.

For resident greedy CUDA verification with a two-token window and no lookup
candidate, the CLI checks a computed draft even when its confidence is low.
The main model still decides whether to accept it. This avoids paying for a
draft and then recording a separate single-token pass. It starts with a pair
and skips single-token timing probes while more than 35% of the last 32
resident proposals in this request were accepted. This uses the existing
estimate for the extra cost of a second row. The usual confidence and timing
policy applies when some experts leave VRAM.

In a CUDA `q4_lite` build, the optional `poly_qwen4_cells_test` target checks
parallel PLE against serial CUDA and compares sparse selection with a stable
CPU sort, including tied scores and live positions. The optional
`poly_qwen4_gdn_test` compares one and two rows with the general CUDA path
and checks that rejecting the second token restores the single-row state.
It also compares all three packed activation buffers with the native quantizer.

* `STRATA_POLY_QWEN4_CUDA_GRAPHS=1` enables the original replay experiment below.
* Use `STRATA_POLY_QWEN4_CUDA_ATTN=1` to replay attention while the query sees
  every completed group. The index kernels read the live position on the GPU
  and keep building summaries. Compatible CUDA builds continue replay beyond
  position 2052. Set `STRATA_POLY_QWEN4_CUDA_SPARSE=0` for the old fallback. Host PLE and ring KV attention stay outside replay.
  `--no-graphs` disables both replay switches.
* `STRATA_POLY_QWEN4_CUDA_MIX=1` uses Strata's fused stream mixer for compatible
  Q8 projections on one or two rows. It reads the GGUF blocks
  directly. This changes arithmetic. On IQ3 the first 67 output IDs matched
  the original replay run, then the replies differed. On IQ2 the Q5_K projections
  instead share one quantization of their input. All 128 IQ2 IDs matched on this prompt.
* `STRATA_POLY_QWEN4_CUDA_MIX=bf16` additionally expands Q5_K mixers at load
  for Strata's BF16 kernels. Poly budgets this before placing experts. For IQ2
  this adds about 423 MiB of dense weights, calculated from the GGUF shapes.
  With MTP, decode rose from 150.90 to 163.47 tokens/s, but TTFT rose from
  78.49 to 103.84 ms. The ninth output token changed. Use `--compare bf16`
  to measure this option against the original replay.

For single-token CUDA decode, PASS and QFUSE correspond to the historical
`pass+fusion` rows. Use `--no-draft --window 1 --lookup 0` with the native engine. PASS prepares
the layer 1 embedding from the saved token history before launching the layers.
This lets one CUDA graph run the layers with GPU routing and a paired router
and shared gate projection. It reads Poly's live expert slots. When some experts
are on the CPU, Poly can signal the host from the GPU for missing experts.
Set `STRATA_POLY_BELL=0` to disable this option. When sparse replay is unavailable or a snapshot is needed, Poly uses its layer path. QFUSE lets
the stream mixer write the quantized input for the following products directly.
Set `STRATA_POLY_QWEN4_CUDA_PASS=0` to disable single-token pass replay or
`STRATA_POLY_QWEN4_CUDA_QFUSE=0` to disable fused quantization.

With embedded drafting, `STRATA_POLY_QWEN4_CUDA_MTP` controls the path
marked `paired`. It enables replay of a verification pair with a
checkpoint after its first token, including the embedding history needed on
rejection. Greedy verification can return the selected IDs from the GPU.
Sampling, penalties and requests for logits keep the host path. Prompt and
accepted rows only update the draft attention caches. The draft graph reads
a separate slot table while all experts fit. A partial cache uses the usual
draft router and can send verification misses to the CPU. Poly tracks draft
timings separately for full and partial placement so a slow hybrid request
does not suppress proposals once the cache grows back.

Set `STRATA_POLY_QWEN4_CUDA_GROUP=0` to disable the path marked `grouped`.
Poly resolves the current slot addresses for each group of one or two rows.
Compatible layers use Strata's native grouped products, including the draft
layer when resident. Other layouts keep the existing products. Placement,
CPU misses and eviction still go through Poly. Set `STRATA_POLY_QWEN4_TRACE=1`
to log the first grouped calls and draft graph sizes.

After accepting a pair in greedy decoding, the first draft cell already
exists. When the next cell fits and all experts are resident, one graph writes
the outstanding cell and the next anchor, then runs the experts and output
projection only for the anchor. Poly computes attention for both rows.
Rejection, cache growth, partial placement and the sparse cutoff retain the
separate commit and draft steps. Grouped products can change rounding and
the resulting tokens.

The CSV uses the first 43-token example in `tools/bench/qwen4_metal.py`, greedy
sampling and three 128-token replies after warmup. Each request read all 43 tokens.
TTFT measures native request to first streamed token. Decode counts the remaining
127 tokens between the first and last. Both columns are medians. Load time, HTTP
and tokenization are excluded. Accepted and offered guesses are totals.
Distinct replies count different token sequences among those three runs.
The IQ2 default rows are a separate check with all three environment variables
unset. All six replies matched the explicit BF16 runs. With the optimized IQ3
settings the MTP replies matched the replies without MTP on this prompt.
This does not measure general answer quality.

Both engines used 2048 context positions, the same AtomicChat AD files and
PLE held in RAM. Strata used its native packs, resident experts and a two-token
window. Its `native` rows have no draft model. For `native+mtp` we used
`--mtp DIR --mtp-hnorm stream --spec 2 --suffix-draft 0 --lookup-max-t 1`.
Each directory came from block 40 of that same GGUF. The expert blocks kept
their original quantization. Strata takes separate embedding and hidden
projections, Q8 projections and BF16 mixer and router weights. The GGUF
norms already include their offset. We used the full vocabulary in both
engines. Differences in arithmetic and acceptance can change the continuation.

Poly used FP16 KV, prompt batches of 64, a 512 MiB
VRAM reserve and automatic expert placement. All IQ2 and IQ3 expert calls ran on
the GPU. Compact needed CPU experts too. We requested `--lock-experts` for the
optimized Compact runs. The OS can limit locking. The baseline allowed mapped
CPU experts. Compact replies varied even within a single configuration.

With paired verification, all three IQ2 and all three IQ3 replies matched
the previous Poly MTP runs. Compact had three distinct replies in each set.
Median time from request to token 128, computed per request, was 772, 656
and 781 ms for paired Poly in IQ2, IQ3 and Compact order. Strata with MTP
took 767, 740 and 830 ms. Strata decoded faster on all three.

With grouped products, median time to token 128 was 735, 618 and 772 ms
respectively. Logs confirmed two-row draft graphs on IQ2 and IQ3. Their
first differences from Strata were at token 93 and 98. Compact used CPU
experts and separate draft steps. Its three replies differed and its decode
range was 139–203 tokens/s. Its median TTFT increased from 107 to 125 ms
relative to paired Poly. The Strata and paired rows are earlier runs on the
same MSI with the same prompt and limits.

For the same 43 input tokens, the engines reported these median prompt
rates in tokens/s. They exclude token generation. Fixed request costs matter
on such short prompts.

| Quantization | Paired Poly | Grouped Poly | Strata with MTP |
| --- | ---: | ---: | ---: |
| IQ2_XS | 456.0 | 455.5 | 227.0 |
| IQ3_S | 634.1 | 652.8 | 239.4 |
| Q4_K_M-Compact | 507.5 | 485.8 | 217.3 |

One grouped IQ3 request with 2036 fresh tokens reached 1195.9 tokens/s
(1702 ms, context 4096). We have no matching long Strata run here.

To compare the original replay with both changes, save the first example's IDs
as space-separated numbers. Use a new output directory each time.

```sh
python tools/bench/qwen4_cuda.py EXE GGUF IDS OUT --compare both --resident --context 2048 --prompt-batch 64 --vram-reserve 512
```

Use `--compare attention` to leave the mixer unchanged. For the sparse transition
and live resize check on IQ3, use context 4096 and append
`--mtp-only --boundary LONG_IDS --reserve 10000`. LONG_IDS contains the 8192-token
example. The check starts generation at 2036 tokens and compares 48 output IDs.
Choose the reserve for the card. It must force some expert calls onto the CPU.

For the single-token check use `--compare decode` instead of `--compare attention --mtp-only`.
This holds the mixer format and attention replay constant. With a boundary file
and a reserve, it also checks 48 generated tokens after restoring the cache.

Use `--compare paired` for MTP with the same boundary and reserve arguments.
The script holds the mixer and attention settings constant. It checks short
outputs with all experts resident and compares the long continuation before
and after resizing. Different adaptive windows can change the output.

Use `--compare grouped` with the same arguments to compare token IDs with
the same grouped arithmetic on both sides. The reference selects the best
token on the host (top-k of one), which keeps commit and draft separate.
The candidate uses greedy device picks. Host logit transfer adds latency,
so this check cannot isolate the speed of joining the steps.

On MSI the grouped IQ3 candidate differed from the earlier ungrouped
reference on both prompts, so that comparison failed its exact ID check.
With grouped products on both sides, the separate host top-1 reference
matched all 128 short and 48 boundary IDs from the candidate. The logs
showed a two-row draft graph only for the candidate. This checks those
continuations, not all prompts or model quality.

Raising the reserve reduced 10496 slots to 6948 and the pressure guard
trimmed them to 6926. The CPU handled 858 of 15720 calls. After restoring
all slots, the engine reused 2035 prompt tokens and reproduced all 48
boundary IDs. All 17520 expert calls then ran on the GPU.

In the paired IQ3 check, the reserve reduced the cache from 10496 to 6949
slots. The CPU handled 1101 of 16032 expert calls during the hybrid request.
Restoring the reserve to 512 MiB restored all slots. The next request reused
2035 prompt tokens and all 48 output IDs matched the original continuation
across position 2052. This checks restoration. The hybrid reply itself differed.

In the IQ3 single-token check, both paths produced the same short reply and
the same 48 IDs across the sparse cutoff. Raising the reserve to 10000 MiB
reduced the cache from 10240 to 7064 slots. The hybrid request used the CPU
for 751 of 15360 expert calls and its output changed. Restoring the reserve
brought back all slots and reproduced all 48 original IDs. Both requests
reused 2035 tokens. On Compact in the short benchmark, the Windows pressure
guard trimmed the cache to 10104 slots. Two of three replies matched the
earlier attention+mix runs. These comparisons are against Poly.

On this separate IQ3 MTP check, attention replay alone raised median decode
from 144.42 to 165.94 tokens/s. TTFT was 79.36 and 78.28 ms. All three short
replies and the 48 tokens across the sparse cutoff matched. With the reserve,
the cache shrank from 10496 to 6899 slots. The hybrid reply changed. After
restoring all slots, Poly reused 2035 tokens and reproduced the first 16 IDs
of the original long-prompt reply. This checks those inputs only.

### Earlier CUDA replay measurements on Compact

These earlier runs predate the CUDA defaults above. Poly still places
experts, grows KV and resizes the cache during use.

On Windows with AD-Q4_K_M-Compact, FP16 KV, mmap PLE and automatic expert placement,
we timed three greedy replies to the 43-token prompt from `qwen4_metal.py`.
Each reply generated 128 tokens. Median streamed decode rates in tokens/s:

* RTX 5090 Laptop, 24 GiB. Replay changed 51.8 to 78.1 without MTP and 60.4 to
  106.2 with MTP. Individual runs varied widely.
* RTX 4070 Laptop, 8 GiB. Replay changed 42.1 to 43.8 without MTP and 55.4 to
  52.3 with MTP.

These are throughput observations. Greedy outputs differed. Even with replay off
and the same 8500 experts fixed on the 5090, repeated replies diverged. Exact
replay parity on Compact remains unverified.

In separate runs with replay on, median time to the first token without and with
MTP was 261 and 298 ms on the 5090 (8500 fixed slots), and 260 and 265 ms on the
4070 (automatic placement, 64-token prompt batch). These settings differ from
the throughput runs above.

With replay and MTP, raising and releasing the reserve exercised CPU fallback.
The cache grew back from 7502 to 9790 slots on the 5090 and from 836 to 1558 on
the 4070. Both reused 257 tokens of a parked 258-token prompt. The 4070 continuation
changed after resizing.

To reproduce, save the first prompt from `cases()` as space-separated token IDs.
Run `python tools/bench/qwen4_cuda.py EXE GGUF IDS NEW_OUTPUT_DIR --reserve MIB`.
We used 5500 MiB on the 5090 and 2400 on the 4070. Omit the reserve to skip resizing.
For a separate repeatability check set `STRATA_GPU_EXPERTS` to a count that fits,
omit the reserve and compare the cache hashes in the logs. Unset it afterwards.

### Short requests on Metal

On the M4 Max with 48 GiB, we timed the same 43-token prompt three times after
warmup, with polling on, mmap PLE, automatic placement and no reused prompt tokens.
Median time from the native request to the first token, followed by median streamed
decode speed, with MTP off and then on:

* AD-IQ2_XS. 228 ms and 54.6 tokens/s, then 237 ms and 72.4 tokens/s.
* AD-IQ3_S. 225 ms and 77.4 tokens/s, then 230 ms and 108.0 tokens/s.
* AD-Q4_K_M-Compact. 235 ms and 85.9 tokens/s, then 304 ms and 60.8 tokens/s.
  One MTP request took 27.4 seconds to return its first token. With a 64-token
  prompt batch we also observed a long pause during decode. A process sample
  caught the main thread refilling the expert cache during a resize.

The files use different formats even outside the routed experts. IQ2 uses Q5_K
for stream mixing and Q6_K for many dense projections. IQ3 uses the fast Q8
path there. Only Compact matches the fused expert path. With one input token
and 12 output tokens, Metal profiling level 2 counted 24041, 15317 and 10517
dispatches respectively. This profiling mode changes scheduling. Use ordinary
runs for throughput. MTP acceptance also depends on the prompt.

### Metal decode and memory

The Qwen4 kernels read the current Poly expert slots. They keep no second copy of the experts.
When all slots are present, supported Compact layers can read the selected weights directly.
The trunk can run the router and shared projections together for one token or a verification pair.
When the cache shrinks, Poly discards recordings that reference the old buffers and resumes
hybrid routing. Split attention uses the existing score buffer only when the partial results fit.
Metal recordings themselves can hold resources while active.

On an M4 Max with 48 GiB, Compact, mmap PLE and MTP off, increasing the requested reserve
to 22000 MiB reduced the expert cache from 10240 slots to 906 with polling enabled. The split depends on
free memory. The hybrid request reused 8191 prompt tokens and ran 2555 of 10560 expert calls on the CPU. After releasing the reserve,
Poly returned to 10240 slots during generation. Reopening the original 8192-token prompt
reused 8191 tokens and reproduced all 16 greedy output IDs. This checks recovery in one
process. It does not establish identical output across different CPU/GPU splits.

To exercise that transition, pass the 8192 space-separated input IDs from the benchmark.
The check needs room for full residency at startup and after releasing the reserve.

```sh
STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_resize.py "$POLY" "$GGUF" ids.txt
cmake --build "$BUILD" --target poly_qwen4_parity
"$BUILD/poly_qwen4_parity" shared
```

Other individual kernel cases are `hc`, `attention`, `experts` and `gdn`. Several short-row
products now accumulate directly from float activations. Rounding can change generated tokens.
Strata's Metal attention window uses scaled int8 keys and values and selects positions differently.
Treat its speed as a separate implementation comparison. The two engines have no established
logit equivalence.

The embedded-draft probe restored a checkpoint and rejected a token at a pool boundary.
Its next logits matched the restored replay exactly. On the nine forced-history samples,
the most likely token matched the original Poly port at seven positions and llama.cpp at
eight. Some distributions differed substantially. These samples do not measure answer quality.

Set `STRATA_POLY_QWEN4_SPIN=1` to poll the Metal completion signal for up to 20 ms
while waiting for single-token logits, a draft or a verification window. This can occupy a CPU core.
It defaults to off and applies only with Metal optimization enabled and all experts resident.
Hybrid requests use the regular wait even when the variable is set. The reserve,
eviction policy and conversation cache settings stay the same.

### Compact measurements

On the same M4 Max with 48 GiB, the original Poly port decoded 48.43 tokens/s after
43 input tokens and 29.39 after 8192. With four SIMD groups per Q8 dispatch group and
`STRATA_POLY_QWEN4_SPIN=1`, the medians were **89.57** and **83.40**. These runs used
one-token windows, no lookup and no MTP. The earlier Strata run reached 91.51 and 89.22.
These were separate runs on the same machine. See the [optimized medians](qwen4-metal-optimized.csv)
and the original results below. Set the polling variable explicitly to reproduce the optimized run.

### Two-token verification on Metal

With embedded MTP, the trunk checks the current token and one proposed token together.
The two rows share Q8 weight reads in dense projections and hyper-connections. The recurrent
kernel keeps both steps in one dispatch. It saves the state after the first row in Poly's
existing rollback buffer. A rejected proposal can then be replaced without replaying the prefix.
At attention tile boundaries each row uses the reduction order of its single-token position.

The [paired measurements](qwen4-metal-mtp.csv) use AtomicChat AD-Q4_K_M-Compact on an M4 Max
with 48 GiB. The comparison build was `ab03575dd`. The new MTP medians were 98.47, 93.29,
93.96 and 101.74 confirmed tokens/s after 43, 256, 2048 and 8192 input tokens. All three
runs per input reproduced the greedy IDs of the corresponding no-MTP control. A checkpoint
probe also reproduced the next logits exactly after rejecting a token and restoring state.
These checks cover the measured prompts only. The runs were sequential and throughput
varied, especially on short inputs. The comparison includes extending optional polling to MTP.

For this benchmark only, the expert split was held fixed and all expert calls ran on the GPU.
With MTP the expert cache was 19.9 GiB, versus 19.1 GiB without it. The 8192-token case
allocated KV up front because a frozen cache could not release memory for KV growth.
Keep the freeze variable unset for normal use. Under memory pressure a live resize can
refill the entire expert cache and pause generation. In one separate pressure test,
two resizes coincided with a 56-second decode of 16 tokens.

With MTP, growing KV and a 64-token prompt batch, the live resize test evicted all
10496 experts. Poly automatically refilled 6365 slots. A hybrid request reused 8191
tokens and ran 2726 of 11272 expert calls on the CPU. After releasing the reserve,
the cache grew from 4005 slots to 10496. The original 16-token continuation matched.
The adaptive drafter offered no guesses on that last short replay. The separate
checkpoint probe explicitly exercises rejection. Recovery depends on available RAM.
With a 256-token prompt batch one run recovered only 10359 slots within eight requests.

Run each mode separately with fresh output files. The benchmark checks GPU expert counts.

```sh
for mode in poly mtp; do
  STRATA_FREEZE_EXPERTS=1 STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_metal.py "$mode" \
    --exe "$POLY" --model "$GGUF" --pack "$PACK" --poly-prompt-batch 256 --poly-require-gpu \
    --sizes 43 256 2048 --out "$mode-short.jsonl"
  STRATA_FREEZE_EXPERTS=1 STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_metal.py "$mode" \
    --exe "$POLY" --model "$GGUF" --pack "$PACK" --poly-prompt-batch 256 --poly-require-gpu \
    --poly-kv-whole --sizes 8192 --out "$mode-long.jsonl"
done
```

For the checkpoint probe, append `--kv-whole` to allocate KV at startup and use 256-token
prompt chunks. For the live resize check, append `--mtp` to `qwen4_resize.py`'s arguments.

### Incremental Metal expert cache (opt-in)

For Qwen4 in balanced mode, run the rebuilt Poly binary with

```sh
"$POLY" --model "$GGUF" --serve --qwen4-metal-fast --qwen4-mtp --window 2 --ple-io mmap --prompt-batch 64
```

`--qwen4-metal-fast` enables incremental buffers and spin polling for this
engine. It ignores `STRATA_FREEZE_EXPERTS` and `STRATA_GPU_EXPERTS` so Poly
can resize the cache. It requires the default balanced memory policy and
Metal optimizations. MTP, KV format and prompt batch size remain separate.

Polling uses CPU time. To choose the two options independently, omit the
flag and set `STRATA_POLY_QWEN4_METAL_PIECES=1` for incremental buffers or
`STRATA_POLY_QWEN4_SPIN=1` for polling. Without the flag, leave both expert
overrides unset for live resizing. For older benchmark scripts that launch
the binary without the flag, set both options in their environment.

Poly keeps experts in separate buffers of roughly 256 MiB. On shrink it moves still
wanted slots out of retiring buffers and releases those buffers. Growth reads missing
weights and can still pause a request. When the draft layer has a distinct slot size,
Poly can keep all 40 main layers on the fast GPU path while some draft experts run on CPU.
For host pressure alone, shrinking starts below 3.5 GiB available and targets 4 GiB.
This spends up to 512 MiB of the usual margin to avoid repeated small resizes. GPU
reserves and peak checks for growing KV still apply.

Development measurements on M4 Max, 48 GiB, warm greedy decode, 43 input and 128
output tokens, live resizing enabled. Rates are median streamed tokens/s. TTFT is
the median time to first token with MTP. The runs include the kernel changes and
polling. Memory pressure and the fraction of guesses accepted affect the result.

| AtomicChat weights | Previous MTP | New without MTP | New MTP | TTFT (ms) | Runs per new mode |
| --- | ---: | ---: | ---: | ---: | ---: |
| AD-Q4_K_M-Compact | 60.8 | — | 113.5 | 246 | 5 |
| IQ3_S | 108.0 | 80.7 | 111.2 | 239 | 3 |
| IQ2_XS | 72.4 | 70.1 | 88.8 | 235 | 3 |

All five Compact runs (112.45 to 114.53) matched the previous greedy control.
Separate single runs with 256 and 2048 input tokens reported 99.8 and 79.6 tokens/s
inside the engine. The short result does not predict sustained long-context speed.

IQ3 reuses indexed expert products with fused routing and residual addition. IQ2
uses direct Q5_K projections and shares Q6_K unpacking across the two verification
rows. IQ timings precede the final cache budget changes. Within each IQ format the
new greedy IDs matched with and without MTP on this prompt. Both differed from the
old arithmetic path. These checks do not measure model quality.

In a Compact pressure probe a small shrink took 31 ms. A larger shrink from 10336
to 5530 slots took 517 ms with no weight reload. Hybrid decode fell to 14.3 tokens/s.
Restoring 10496 slots from 6017 took 5.04 seconds.

On the final build the growing-KV check shrank the cache from 10496 to 5928 slots
in 499 ms. It exercised CPU and GPU experts, recovered all slots, reused 8191 prompt
tokens and reproduced all 16 continuation IDs. Run it with the same environment
and 8192 input IDs.

```sh
python3 tools/bench/qwen4_resize.py "$POLY" "$GGUF" "$IDS" --mtp
```

### IQ2_XS fused experts on Metal

The same pieces switch now enables direct IQ2 expert products when the trunk fits.
The router runs alongside the Q6_K shared gate and up projections. Routed gate and
up read the same activation and use Poly's current slot pointers. Down reads the
result directly. Partial trunk placement still uses the ordinary hybrid path.

On the 48 GiB M4 Max, three runs of the same 43-token prompt generated 128 greedy
tokens each, with no prefix reuse. Median streamed rates and time to first token were

* Poly without MTP, 90.16 tokens/s and 227 ms (previous rate 70.10).
* Poly with MTP, 108.21 tokens/s and 234 ms (previous rate 88.76).
* Strata without MTP, 104.38 tokens/s and 257 ms, using its mapped GGUF window.

These are short requests. The engines use different attention and weight access
paths. All six new Poly replies matched each other. The first difference from the
previous Poly reply was token 40. The fused path skips intermediate quantization.
The two expert format pairs matched the ggml reference within 0.000001 in the
Metal parity test. This does not establish equivalent model quality.

With MTP, increasing the reserve to 31000 MiB cut the cache from 10496 to 3935
slots in 217 ms. Hybrid decode ran at 15.2 tokens/s in that request. Releasing the
reserve restored full placement in about 3.85 seconds. Both requests reused 257
tokens and reproduced the original 16-token continuation.

### Single-token IQ2_XS decode on Metal

For the IQ2_XS GGUF, run

```sh
"$POLY" --model "$GGUF" --serve --qwen4-metal-fast --no-draft --window 1 --lookup 0 --ple-io mmap --kv fp16 --max-context 9216
```

The single-row Q6_K kernel reads adjacent packed bytes together. Sixteen lanes
share a block. The IQ products apply signs four bytes at a time. The 256-expert
router selects eight IDs with SIMD reductions, breaking ties by lower ID.
The Q5_K down projection uses 128 threads per row. No weight conversion or
additional resident copy is needed.

For a fully resident IQ2 trunk without a draft, Poly submits work after layers
0, 3, 11 and 23 (zero based). The GPU can start while the CPU encodes later
layers. Submitting does not wait for completion. Partial trunk placement still
uses the ordinary hybrid schedule. Strata's Metal window maps the GGUF directly
and converts hyper-connection matrices to Q8_0 on this model. Poly keeps the
original Q5_K layer matrices, FP16 KV and movable expert slots.

On M4 Max with 48 GiB, the same 43 input and 128 greedy output tokens, no prompt
reuse, the previous Poly median was 90.16 tokens/s. During development, submitting
every four layers reached 104.31. Four early submissions reached 106.46 across
five runs. Strata reached 104.38 across three runs with its mapped window and zero
draft proposals. The ranges overlap. These short runs do not establish a lead.

The final five runs gave 105.38 tokens/s (98.99 to 105.89) and median TTFT
227.6 ms. Strata TTFT was 257.4 ms. In a separate three-run MTP check with a
64-token prompt batch Poly reached 105.49 tokens/s. All eight Poly continuations
matched the previous Poly control. Strata first differed at token 47. Numerical
tests covered the IQ products, Q5_K mixing, Q6_K projections and tied router
scores. Matching this prompt does not guarantee identical outputs elsewhere.

With a 31000 MiB reserve, Poly shrank from 10240 to 3120 slots in 211 ms. The
hybrid request ran at 12.2 tokens/s. Releasing the reserve restored full placement
in 4.06 seconds. Both requests reused 257 prompt tokens and reproduced the same
16-token continuation. The pressure check used the four-submission development
build before the final router bounds guard and launch-size cleanup.

### Paired IQ2_XS verification on Metal

For one proposal per check with the IQ2_XS file, run

```sh
"$POLY" --model "$GGUF" --serve --qwen4-metal-fast --qwen4-mtp --window 2 --lookup 0 --ple-io mmap --kv fp16 --max-context 9216 --prompt-batch 64
```

Strata's Metal window reuses weights across verification rows. Poly now shares
Q6_K unpacking with the single-row layout, reads each Q5_K hyper-connection
block once per pair, and evaluates the router and shared Q6_K expert for both
rows together. The four early submissions also run during verification when
the trunk fits. Poly still selects which experts to keep and handles rejected
proposals with its existing snapshots. No second weight copy is required.

On M4 Max with 48 GiB, the 43-token prompt and 128 greedy output tokens gave
131.38 streamed tokens/s with MTP (median of five, range 129.89 to 132.51).
Median time to first token was 227 ms. The earlier MTP median was 105.49.
Q6_K and early submission together reached 122.55 during development. Adding
paired Q5_K reached 128.96. Moving the draft router to a GPU slot table gave
128.25, so the final build keeps the usual draft routing and eviction path.

Without MTP the same build gave 104.77 tokens/s and 223 ms (three runs).
All eight short replies matched. The Metal parity cases compare both Q5_K and
Q6_K verification rows with separate single-token launches at zero tolerance.
The shared router, shared expert and Q8_0 path were also
checked against numerical references.

For the 2048-token prompt in cases(), engine decode over 256 output tokens
was 99.6 tokens/s without MTP. With MTP it was 120.6 in a fresh process and
91.1 in one run after a resize. In a separate same-process control with no
prefix reuse or parked conversations, MTP gave 120.9 before eviction, 121.3
after full recovery and 121.0 on the next request. All continuations matched.
Prompt processing took 8.0 seconds before eviction and 12.6 seconds on both
later requests. This run predates the slot regrouping below.

With MTP, raising the reserve to 31000 MiB released 6495 of 10496 slots in
250 ms. The hybrid request ran at 13.3 tokens/s. Releasing the reserve restored
all slots in 3.86 seconds. Both requests reused 257 prompt tokens and produced
the same 16 tokens as the full-cache control.

### Joining accepted MTP steps on Metal

Use the same `--qwen4-metal-fast --qwen4-mtp --window 2 --lookup 0` options.
For greedy generation the GPU can pick the verified tokens. When both tokens
are accepted, the draft already has the first KV row. Poly can write the
remaining row and start the next prediction together. Only the last row needs
the draft experts and vocabulary projection. A committed row with no prediction
only updates the index and KV. Two verification rows also share router weights
and Q8 shared expert reads where the weight layout permits.

CUDA replays a graph for short contexts. Metal submits the current positions
directly, including sparse attention. A pair crossing the sparse cutoff, a KV
allocation boundary or a partial expert cache uses separate steps. Rejection
keeps the ordinary recurrent snapshot rollback. The draft's indirect table
is rebuilt from the current 256 slots after a resize. No extra expert weights
are pinned. Set `STRATA_POLY_QWEN4_TRACE=1` to log table refreshes and the first
joined position in each attention regime.

On M4 Max with 48 GiB, these are development medians against the published
`77b5068f3` build. Each mode used five greedy 43-to-128 requests, an intervening
two-token input, FP16 KV, mmap PLE, context 9216, prompt batch 64, polling and
incremental placement. Decode uses the streamed interval after the first token.
The short runs preceded the extension to sparse positions. All 128 output IDs
matched the reference in every run for the same quant.

| AtomicChat GGUF | Previous tokens/s | Joined tokens/s | Previous TTFT (ms) | Joined TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| IQ2_XS | 121.94 | 128.21 | 234.6 | 229.9 |
| IQ3_S | 109.86 | 116.66 | 237.1 | 233.7 |
| Q4_K_M-Compact | 114.97 | 119.13 | 241.6 | 246.8 |

Timing varies between runs. An earlier IQ2 build reached 131.38 on the same
machine. A separate trial grouping matching IQ2 expert IDs across both rows
gave 128.62 versus 128.21, too close to justify the additional kernels.

To compare rollback and the transition to sparse attention, use a reference
binary that accepts the same flags. The check requires full GPU placement.

```sh
python3 tools/bench/qwen4_joined.py "$REFERENCE" "$POLY" "$GGUF" "$PACK/tokenizer"
```

On Compact the 2048-token check joined at positions 2049 and 2054,
accepted 106 of 143 proposals and matched all 256 reference output IDs.
Streamed decode was 76.0 on the reference and 98.8 tokens/s on the new
build. This was one run per build and includes warmup effects. The earlier
warm Compact run below already reached 99.5, so this check establishes
correctness across the cutoff rather than a sustained speedup.

The separate 8192-token Compact resize check fell back to mixed CPU/GPU
placement, recovered all 10496 slots, joined at position 8194 and reused
8191 prompt tokens. All 16 continuation IDs matched after restoration.

### Metal prefill after the expert cache grows

With the pieces switch above, growth now puts experts of the same layer and
slot size back together. Scattered slots split the prompt matrix products
into many small runs even after every expert fits again. Poly moves resident
weights inside the allocated buffers and reads only missing weights. This
adds copy work during growth and temporarily needs one expert of host scratch
plus slot metadata. The reserve, eviction policy and decode kernels are unchanged.

On M4 Max with 48 GiB, use both switches above, balanced placement, MTP window
2, lookup off, mmap PLE, FP16 KV, context 9216, prompt batch 64 and conversation
cache off. In one process per quant, request a reserve of 31000, 28000 or
26000 MiB respectively, generate eight tokens with mixed CPU/GPU placement,
then release the reserve and wait for all 10496 slots. The final resize took
4.27, 6.26 and 8.11 seconds respectively, outside the rates below.

Engine tokens/s, greedy, no prompt reuse. Each triple is before eviction,
after recovery and on repeat. Long requests use 2048 input and 256 output
tokens once per phase. Short decode uses the median of three 43-to-128
requests before and after. Short requests also warm the restored cache.

| AtomicChat quant | Previous recovered prefill | Prefill | Long decode | Short decode |
| --- | ---: | --- | --- | --- |
| IQ2_XS | 162.0 | 242.3 / 258.7 / 259.3 | 92.0 / 119.3 / 121.3 | 134.1 / 131.7 |
| IQ3_S | 161.7 | 238.6 / 254.1 / 254.4 | 78.3 / 100.3 / 100.9 | 114.6 / 113.5 |
| Q4_K_M-Compact | 153.2 | 234.0 / 248.8 / 248.4 | 77.2 / 97.7 / 99.5 | 115.9 / 113.5 |

All 256 IDs matched the earlier build in each quant and phase. Warmup and
draft acceptance can affect decode. These runs cover full recovery with MTP.
They do not predict throughput while weights still spill to CPU.

The separate Compact resize check above also passed with MTP. It shrank to
5928 slots, used both CPU and GPU, regrouped weights over three growth steps,
recovered all slots and reused 8191 prompt tokens with all 16 output IDs intact.

### Comparing KV formats on Metal

The sparse prompt and MTP kernels read the codes and scales directly.
Poly still grows the buffers on demand and can evict and reload experts.
In the Compact Q8_0 resize check on the 48 GiB M4 Max, Poly shrank from
10496 to 6119 slots, served a hybrid request, recovered all slots, reused
8191 prompt tokens and reproduced all 16 output IDs. To exercise this path,
add `--kv q8_0` to the `qwen4_resize.py --mtp` invocation above.

For the speed comparison, run each format sequentially on each GGUF.

```sh
python3 tools/bench/qwen4_kv.py "$POLY" "$GGUF" "$PACK/tokenizer" fp16
python3 tools/bench/qwen4_kv.py "$POLY" "$GGUF" "$PACK/tokenizer" q8_0
```

The script enables the pieces and polling options, MTP window 2, mmap PLE,
prompt batch 64 and context 33792. Each process warms up and reads 2048,
8192 and 32768 tokens without prefix reuse, once each. It requests 256
greedy output tokens and checks that all expert calls run on GPU. Prefill
uses engine time. Time to first token and decode use streamed token times.
The latter excludes the first token. The JSON lines include generated IDs,
input hashes and draft counts. Single runs can vary with GPU load and text.

## Checking a Looped Qwen4 adapter on the CPU

Build the `poly_qwen4_loop_test` target with tests enabled. Run the binary
to check synthetic MLX and Sushi adapters. To check a local adapter too,
set `STRATA_TEST_LOOP_ADAPTER_DIR` to a directory containing
`loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors`. The loader
reads the weights into host memory, prepares the projections and gates,
and reports the pass count and ranks. It rejects layer LoRA tensors.

For a CUDA build with `STRATA_GEOMETRY=q4_lite`, build and run
`poly_qwen4_loop_cuda_test` to check the computations between passes.
It compares the entry projections’ inputs, the gated updates and the
final hidden state correction with CPU calculations. It uses synthetic
inputs with four streams, widths 256 and 2048, and one or five rows.

Both checks run outside the server. Recurrent generation, snapshots and
MTP with these adapters are still unsupported.

## Reproducing the measurements

Run `tools/bench/qwen4_metal.py` once per engine and quantization, sequentially. Give it the
executable, GGUF, Strata pack containing the tokenizer and an output JSONL path. The Strata run
also needs a neutral 40 by 256 expert profile. Example from the repository root

```sh
python3 tools/bench/qwen4_metal.py poly --exe "$POLY" --model "$GGUF" --pack "$PACK" --out poly.jsonl
python3 tools/bench/qwen4_metal.py mtp --exe "$POLY" --model "$GGUF" --pack "$PACK" --out mtp.jsonl
python3 tools/bench/qwen4_metal.py strata --exe "$STRATA" --model "$GGUF" --pack "$PACK" --profile "$PROFILE" --out strata.jsonl
python3 tools/bench/qwen4_metal.py llama --exe "$LLAMA_SERVER" --model "$GGUF" --pack "$PACK" --out llama.jsonl
python3 tools/bench/qwen4_summary.py poly.jsonl mtp.jsonl strata.jsonl llama.jsonl
```

All four runs use the same input token IDs, greedy decoding, thinking off, 9216 context positions
and no prompt reuse. The script warms each process, then takes three samples per input. Decode
counts confirmed output tokens after the first, divided by elapsed time between first and last
streamed tokens. llama.cpp can group UTF-8 pieces, so its final prediction count supplies the
numerator. Prefill uses each engine's reported time. TTFT includes request handling. Load time
includes startup and depends on the OS file cache. RSS is sampled process memory and can miss
Metal allocations. Swap and free memory are machine-wide. Tokens per step are inferred from
the number of accepted single-token guesses. See [the measured medians](qwen4-metal.csv).

For a forced-history comparison, build the Poly target with CMake Unix Makefiles and build
llama.cpp with shared libraries. Run `tools/bench/build_qwen4_probe.py POLY_BUILD LLAMA_SRC LLAMA_BUILD`.
Both probes take a GGUF, a file of 8192 space-separated IDs and an output path. Use the last input
from `cases()` in the benchmark. Compare the outputs with Strata's `--dump-logits FILE --logits-stride
1026 --max-new 1` on those IDs using `tools/bench/qwen4_compare.py`. Each line gives the sample
index, both top IDs, top-ten overlap and KL divergence in nats. The Poly probe also restores a
checkpoint after rejecting a token that completed an attention group.

### Smaller prompt buffers for short follow-ups

On one CUDA GPU, `STRATA_POLY_QWEN4_PROMPT_VMM=1` lets Qwen4 with embedded
MTP and BasinKV QSA map fewer pages when a prompt takes its buffers back
from the expert cache. The first allocation still covers the full batch.
For later reads the worker allows four rows per input token, rounds up
to 256 rows and stops at the batch limit. Buffers already in use keep
their capacity for the rest of the read. Decode graphs keep their own
scratch addresses.

With `STRATA_POLY_QWEN4_PROMPT_VMM=2` the worker reserves addresses at
startup and maps pages on demand. A partial expert cache can use the space
until the first prompt. A fully resident model gets its buffers at load.
The worker keeps checking for memory pressure during the read. It waits
until the read ends to refill the cache and limits that refill to the pages
the prompt took from it, subject to the current VRAM budget.

With `STRATA_POLY_QWEN4_PROMPT_VMM=3` the worker also maps pages on demand.
It sizes the buffers for one row per input token because Atomic projects
the four streams in separate calls. The same 256-row rounding, batch limit
and minimum capacity during a read apply. This can leave more experts on
the GPU for short prompts. A full batch takes the same space as in mode 2.

With `STRATA_POLY_QWEN4_PROMPT_VMM=4` the worker follows mode 3 but
rounds up to 64 rows. A continuation with 64 rows to process before
the final token can map a smaller buffer. The worker keeps that capacity
until the read ends, even when it splits the input into smaller calls.

All four modes require CUDA virtual memory, a movable GPU expert cache and
a prompt batch above 256. Leave the VRAM pool, locked experts, tree drafting and
multi-sequence mode off. The worker checks device and desktop headroom
before returning pages to the expert cache. Changes in expert placement
can change the generated tokens. Set `STRATA_POLY_QWEN4_TRACE=1` and look
for `Qwen4 prompt VMM` records to check the row capacity and bytes mapped.

### Returning experts while generation starts

On CUDA, `STRATA_POLY_ASYNC_RETURN=1` uses the expert upload worker to refill
empty slots after a prompt. Enable one of the two prompt VMM modes above
and allow expert swaps. The setting has no effect with `--expert-swaps 0`,
a pinned expert mirror, a separate expert GPU or a cold lookup table.

The worker starts with experts used often in the prompt or recent output.
It reuses the two pinned upload buffers. The first decode call can start
without waiting for a group. Later calls publish one complete group each,
up to 64 experts or the configured swap limit if smaller. By default a prompt-only
request or a request for one token keeps the usual incremental refill.
Its first token uses the prompt logits and cannot use a returned group.
A new read or a cache resize waits for any bulk transfer to finish.
With `STRATA_POLY_QWEN4_TRACE=1`,
look for `Qwen4 async return published` to see how many slots became usable.
The option can change generated tokens through expert placement.

### Choosing an expert upload limit on CUDA

Set `STRATA_POLY_PCIE_SWAPS=1` and leave `--expert-swaps` at automatic
(`-1`). On a single GPU with a partial, movable expert cache, the engine
uses the existing staging buffers to time three 16 MiB uploads after one
warmup. Below 50 GB/s it scales the usual limit by the peak rate divided
by 50, rounded to the nearest integer with a minimum of eight. Look for
`PCIe H2D probe` in the startup log. If either buffer is too small or
unavailable, the usual limit stays in effect. An explicit limit, including
zero, skips the probe. A different limit can change the generated tokens.

### A fixed cuBLAS workspace

On CUDA, `STRATA_POLY_CUBLAS_WORKSPACE=1` gives the engine's cuBLAS
handle a 4 MiB buffer before sizing the expert cache. Prompt products
that select the stream again also restore the buffer. This option leaves
the GPU stack limit alone. Look for `cuBLAS workspace bound` at startup.

### Limiting saved CUDA passes

Set `STRATA_POLY_PASS_GRAPHS` to a positive count to keep at most that
many whole-model target graphs on one GPU with one sequence. The engine
drops the least recently used graph before recording another. Draft,
logit, split and batch graphs are separate. A low limit may slow down
generation by forcing repeated recordings. Zero or unset leaves only
the existing memory pressure checks. With `STRATA_POLY_QWEN4_TRACE=1`,
look for `CUDA pass evicted` to check that the limit was reached.

### Starting CPU experts earlier

For Qwen4 MTP on one CUDA GPU, set `STRATA_POLY_QWEN4_EARLY_BELL=1`
to send misses to the CPU before the GPU computes the shared expert.
Mode 1 requires a partial expert cache and layer graph replay with the
CPU doorbell. Mode 2 (`STRATA_POLY_QWEN4_EARLY_BELL=2`) also covers
whole passes with bounded expert pool replay. It moves the paired
router and shared gate calculation ahead of the CPU notification.
The shared expert can then run while the CPU handles missing experts.
With device QSA, whole passes require sparse attention. Mode 2 keeps
mode 1's layer order for short histories. Initial routing, batches,
trees and deferred experts keep their usual order. Both modes are off
by default. Set `STRATA_POLY_QWEN4_TRACE=1` to see `Qwen4 early bell`
and, on the first whole graph launch, `Qwen4 early pass launched`.

### Sending the first token before returning prompt memory

On CUDA, `STRATA_POLY_QWEN4_LATE_RETURN=1` lets Qwen4 MTP send the first
token before unmapping the prompt buffers and starting expert uploads.
It requires lazy prompt VMM (mode 2), asynchronous return, a partial
cache with swaps and a text prompt that borrowed expert memory. Requests
for one token keep the usual order by default. Prefix capture and batch
calls always keep the usual order.
Set `STRATA_POLY_QWEN4_LATE_RETURN=2` to also defer unmapping a short
prompt that fit without evicting any experts. This keeps the usual
expert swaps. The memory stays mapped until the first token is sent.
Look for `Qwen4 late unmap` in the trace for this case.
Check the pause before token two and total response time too. With
`STRATA_POLY_QWEN4_TRACE=1`, look for `Qwen4 post-token return`.

### Returning both prompt buffers together

For Qwen4 MTP on CUDA with lazy prompt VMM and asynchronous return,
`STRATA_POLY_QWEN4_JOIN_RETURN=1` lets a multi-batch read return the
extra staging space together with the prompt buffers. The worker checks
the current memory budget before filling the cache. With late return
enabled, the first token can be sent before either buffer shrinks.
This can change expert placement and generated tokens. Leave it off
for the usual separate returns. With `STRATA_POLY_QWEN4_TRACE=1`, look
for `Qwen4 joined return` and the two byte counts.

### Using completed uploads during generation

With asynchronous return enabled on CUDA Qwen4 MTP,
`STRATA_POLY_QWEN4_READY_RETURN=1` lets the next decode step use all
groups that have finished copying. If none are ready, generation
continues with the current placement. The first step still uses the
prompt placement. A new read or a cache resize waits for all uploads.

This can change which experts run on the CPU and which tokens are
generated, even on repeated requests. Leave it off for comparisons
that need a fixed publication order. With `STRATA_POLY_QWEN4_TRACE=1`,
`Qwen4 return ready_only=1` reports the first groups and the wait
for any remaining transfers at a read or resize.

### Refilling the cache between requests

With the late return path above, `STRATA_POLY_QWEN4_IDLE_RETURN=1`
also lets the upload worker fill the cache after sending a one-token
answer. A pause before the next request can hide this work. An immediate
follow-up may have to wait for the remaining copies. A different set of
cached experts can change the next answer.

The worker still uses the normal VRAM budget. Prefill-only requests,
cancellation before upload and end-of-sequence tokens keep incremental
refill. With `STRATA_POLY_QWEN4_TRACE=1`, check for
`Qwen4 idle return requested=1` and the number of experts published at
the next read. Compare both turns together when choosing a setting.

A session saves the conversation state. Expert placement belongs to
the running worker and can change between calls. Even a byte-identical
restored session can produce different tokens. The prompt bonus and
weight cutoff below both depend on which experts are in VRAM. For
repeatable comparisons use a fixed expert set, the same expert profile
and no adaptive VRAM. This also disables idle return.

### Prioritizing expert uploads after a short request

With CUDA Qwen4 MTP prompt VMM and asynchronous return enabled,
`STRATA_POLY_QWEN4_HOT_REFILL=1` uses prompt and recent expert counts
to fill returned slots after a one-token answer, a prefill-only call
or a cancelled read. The usual swap limit still applies. A different
CPU/GPU split can change the next answer. With
`STRATA_POLY_QWEN4_TRACE=1`, look for `Qwen4 hot refill`.

### Favoring cached experts on short follow-ups

On one CUDA GPU, `--prefill-cache-bias F` adds a bonus from 0 to 16 to
the scores of experts already in VRAM when selecting experts for a batch
of new text. The weights of the selected experts use their original scores.
This is an approximation. It can change the answer and is off by default.

`--prefill-cache-bias-max N` limits the bonus to requests with at most
N unread tokens. The default is 256. Set N to 32 through 1048576, or 0
for no limit. The count includes the last input token even though the
engine processes it separately. The bonus does not apply to that single
row, generated tokens or draft verification. It also turns off speculative
expert uploads for affected batches, so only selected experts are staged.

With Qwen4 MTP, set `STRATA_POLY_PREFILL_MASK=1` to send the cache
bonuses for all layers in one copy. Each layer still checks for changes
before routing. This uses one float per expert per layer in both pinned
RAM and VRAM. It has no effect without a positive prefill bonus.

This path supports single text requests on Qwen4 and Qwen3.5 MoE.
Batch serving, DFlash2, probe and tree modes are excluded. Session files
saved with the bonus require the same bonus and limit when restored.
With `STRATA_TRACE_EVENTS=1`, look for `Qwen prefill bias` and compare
`htod_bytes` on identical histories. Check the generated text as well.

### Skipping small expert weights during prompt reading

On the same CUDA text path, `--prefill-skip-weight F` skips an expert
outside VRAM if its share of a token's selected weight is below F.
The first two choices and all experts in VRAM stay. For example, 0.06
means less than 6%. Skipping work can change the answer.

An explicit value between 0 and 1 (exclusive) applies to prompt batches
even without a cache bonus or above its token limit. Use 0 to disable
skipping. The default, -1, uses `--skip-weight` only while the prompt
bonus applies. The default for `--skip-weight` is zero. Keep these
settings when restoring a session. With `STRATA_TRACE_EVENTS=1`,
`Qwen prefill skip` reports the number skipped in the first MoE layer.

### Releasing adjacent expert pages on Windows

With CUDA Qwen4 bounded pool replay and ranked trimming enabled,
`STRATA_POLY_QWEN4_TRIM_RUNS=1` groups adjacent experts when releasing
mapped file pages after a request. Each group stops at a CPU expert
kept in the mapping. Locked experts keep the regular path. The limit
on host memory and the pressure checks stay in effect. With
`--trace-events`, look for `trim runs` and `pages_ms` in standard error.

### Sharing temporary memory during prompt processing

On one CUDA GPU with Qwen4 MTP and BasinKV QSA, set
`STRATA_POLY_QWEN4_PROMPT_SHARE=1` to reuse the layer workspace for
the PLE convolution and the draft input projection. Set
`STRATA_POLY_QWEN4_PROMPT_SHARE=2` to also reuse space for normalization
and gating. With `STRATA_POLY_QWEN4_PROMPT_SHARE=3`, a worker with
separate prompt and decode workspaces can also reuse the attention
buffers for expert products once the layer finishes attention and mixing.
Look for `Qwen4 MoE scratch overlap` with `--trace-events` to see the
number of bytes reused. The embedding and recurrent state stay separate. This can
leave more experts on the GPU during prompt processing. A change in
placement can change the answer.
Batch serving, tree drafting, probes and DFlash2 keep separate buffers.
Use `--trace-events` and look for `Qwen4 shared scratch` in standard error.

### Picking the next token on CUDA

For greedy generation on a single NVIDIA GPU (SM80 or later), try
`STRATA_POLY_LM_HEAD_SM120=1`. It keeps an extra copy of part of the output
weights in VRAM. It checks the high bits first and scores the remaining
candidates with the original weights. This can save work when the engine
only needs the winning token. It is off by default.

The option supports Q8_0, Q4_K, Q5_K and Q6_K output weights and up to 16
rows at a time. If the copy would use the VRAM reserve, the engine skips
it. Look for `bit-plane greedy picks active` in the log. Sampling, requests
for scores and draft proposals still use their usual paths.

### Writing keys and values together on CUDA

Set `STRATA_POLY_BATCH_KV_F16=1` to write the keys and values for a group of
tokens in one CUDA launch. This works with the native FP16 cache and the
temporary FP16 buffer used while BasinKV reads an exact prompt. It preserves
the cache layout. Separate writes remain the default. The switch leaves
the per-sequence INT8 stores in batch serving unchanged.

### Including token selection in a CUDA graph

For greedy decoding with all experts in VRAM, try `STRATA_POLY_FULL_GRAPH=1`
with `--no-draft --no-basinkv --kv fp16` and CUDA graphs enabled. Once the
engine can replay the layers together, it can also compute and copy the
winning token in that graph. Input preparation still runs separately.
Look for `full greedy graph active` in the log.

Set `STRATA_POLY_FULL_GRAPH=2` to include transfers of the input embedding,
position and PLE data in the same graph. The CPU still prepares fresh data
for each token from the current session. Until the graph is ready, the
engine sends the inputs separately. Look for `graph input active`.

On an RTX 5090 Laptop GPU with Qwen4 AD-IQ2_XS and FP16 KV, modes 1 and 2
matched on 114 tokens and produced identical session files at 2,071 tokens.
Both reproduced the same 24-token continuation after replacing the cache
and restoring the session. In one pair the first continuation took 131
and 128 ms to start. After restore, generation ran at 162 and 132 tokens/s.
These results do not show a consistent speedup.

Mode 2 can also return all scores for sampling. It keeps a separate
graph for greedy token IDs. Look for `full logits graph active` when
the sampler needs the scores. On the same GPU, both modes agreed on
the eight highest probabilities printed by `--top-probs 8` at each
of eight forced steps. They also matched on 114 tokens when switching
between greedy and seeded sampling, including a restored continuation.

For a single greedy DFlash2 request with native FP16 KV, mode 2 can
include the final prompt token in the full graph. The draft model reads
the target features on the same stream after the graph finishes. Draft
verification and rollback stay outside this graph. With Gufo Q4_K_M,
window 4 and a 64-token prompt on the same GPU, both modes matched on
24 output tokens, 11 draft calls and 24 lists of draft candidates.
Each accepted 13 of 24 proposals.

The option is off by default. MTP, batch serving and runs with experts
in RAM keep the separate output step. Mode 1 also keeps that step for
DFlash2 and when the sampler needs all scores.

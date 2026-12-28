# Qwen4 learned selection with BasinKV

The integrated worker enables BasinKV with `--basinkv`. Use `--basinkv-index qsa` for
learned block selection or `--horizon` for QSA with selective prefill.

## Earlier Atomic implementation

The following defaults and measurements refer to the previous worker. This includes
`--tokens` and the single-sequence `--serve` worker. The archive requires mapped
host memory (UVA) and CUDA sparse attention. Changing KV format, attention
or prompt batch can change generated tokens.

* `--no-horizon` keeps BasinKV and restores the full prefix for attention.
* `--no-basinkv` uses native KV and also disables Horizon.
* `--horizon` requests BasinKV QSA with selective staging. The explicit
  Horizon switches override `STRATA_BASINKV_PREFILL_MODE`.
* On Qwen4, `--basinkv-index quest` and `--basinkv-index sphere` still require
  `--no-graphs --no-draft`. They do not use Horizon.

Other architectures, images, parallel batches, explicit native `--kv`,
and a KV ring keep their existing paths. New CUDA
`qwen4-poly` setup configurations let the worker choose KV. If an older
configuration passes `--kv fp16`, remove that pair or explicitly request
`--basinkv`. Check the startup log for `index=qsa quant=int8 UVA=1`.
Deferred compression is for single requests only.

### Opt-in CUDA archive for Inkling 2 and Qwen3.5 MoE

For one text sequence on one CUDA GPU, add these worker options to
`--serve` or `--tokens` with an `inkling2`, `inkling2_loop` or `qwen35moe` model.

```text
--basinkv-index quest --basinkv-kv-quant int8 --kv fp16 --no-draft
```

You can select `sphere` for the index or `wht_int4` for the host archive.
The default resident format is FP16. Only full-attention layers use the
archive. Long prompts read it in chunks. Inkling 2 keeps its sliding windows
and requires enough resident rows for the learned relative positions.
Increase `--basinkv-resident` if startup reports that the window is too small.

With mapped host memory (UVA), the engine can replay CUDA graphs for
one token at a time. Use `--no-graphs` for direct launches. Long prompt
batches still read the archive in chunks. Restoring a session discards
recorded graphs because the new pool has different device addresses.

Use packed `SAVE` and `RESTORE` for these sessions. The worker disables
prompt checkpoints and conversation parking in this mode. Prefix pins,
QSA, Horizon and adaptive VRAM lending are unavailable here.
The Qwen4 settings below apply to Qwen4 only.

For two simultaneous Qwen3.5 or Inkling 2 answers, add
`--serve --batch 2 --no-graphs` to the CUDA options above. Each slot and the prompt reader need separate
archives. Look for `static sequences=3` and the total `cold_bytes` in the
startup log. The host budget includes all three archives. Each also needs
device memory for the resident rows and the index. Inkling 2 keeps its
sliding windows and convolution state per sequence. This mode disables
session files and simultaneous prompt reads.

For a Qwen3.5 MoE model with an embedded draft block, you can replace
`--no-draft` with `--batch-mtp --window 2` in the direct CUDA batch mode.
Keep Quest, INT8, FP16 resident rows and `--no-graphs`. Each slot checks
one proposal at a time. Near a block boundary it takes single steps to
avoid replacing retained rows with a compressed copy on rejection.
Only batched requests use proposals. A plain `GEN` takes single steps.

For a deterministic rollback check use `--tokens` with `--check-batch 2`
and `--check-batch-accept` in place of `--serve`. The check supplies both
correct and incorrect proposals. Its acceptance count does not measure
draft accuracy.

To try CUDA graphs for these batches, replace `--no-graphs` with
`--basinkv-batch-graphs`. This requires mapped host memory for replay.
The worker uses direct execution if a slot lacks that mapping or a graph
cannot be recorded. Look for `CUDA batch graph launched` with the number
of slots in the log. A fallback is logged separately.

### Smaller resident cache on CUDA

For Qwen3.5 MoE, add `--basinkv-hot-quant q8_0` to the Quest or Sphere
options above. This also works with two decode slots. Keep `--kv fp16`.
The archive in host RAM still uses `--basinkv-kv-quant`. Inkling 2 needs
FP16 resident rows.

For a single Qwen4 conversation on CUDA, use these options together.

```text
--basinkv-index quest --basinkv-kv-quant int8 --basinkv-resident 512 --basinkv-hot-quant q8_0 --kv fp16 --no-graphs --no-draft
```

Sphere with `wht_int4` also supports Q8_0. For QSA, change `quest` to
`qsa` and keep INT8. This requires CUDA access to host memory (UVA).
With Q8_0 the GPU prefix mirror is off by default.

* For host-managed QSA keep `--no-graphs` and leave `STRATA_BASINKV_DEVICE`
  unset or set it to zero.
* For device-managed QSA set `STRATA_BASINKV_DEVICE=1`. You can then drop
  `--no-graphs`. The worker skips the FP16 group cache. To keep sealed
  INT8 rows on the GPU, set `STRATA_BASINKV_PREFILL_PREFIX_ROWS=2048`
  with Horizon enabled. This costs about 20.3 MiB for ten layers with two
  KV heads of width 256. Dense and selective prompts populate the mirror.
  Decode reads later sealed rows from host RAM and the open block from Q8_0.

With that mirror enabled, set `STRATA_BASINKV_Q8_PREFIX_READ=1` to read
sealed rows from the GPU when building a dense FP16 prompt from Q8_0.
Rows past the mirror still come from the archive and the open block
still comes from the hot cache. The switch allocates no extra memory.
It is off by default. With `STRATA_POLY_QWEN4_TRACE=1`, look for
`QSA dense Q8 mirror` and the number of rows read on the GPU.
To compare both keys and values with the archive on CUDA, leave the
switch on and run `poly_basinkv_test --qsa-q8-prefix-read`.

For two Qwen4 requests on CUDA with host-managed QSA, use
`--serve --batch 2 --basinkv --basinkv-index qsa --no-graphs`
with FP16 resident rows and the INT8 archive. Start with `--no-draft`.
To test the embedded draft, replace that flag with
`--qwen4-mtp --batch-mtp --window 2 --lookup 0`. Keep
`STRATA_BASINKV_DEVICE=0` and deferred compression off. Each slot can
accept one proposal. The last two positions of a block take single steps
to keep rejected rows from changing a sealed block.

Use `--batch-mtp auto` to limit drafting when only part of the expert
cache fits on the card. With this mode the worker checks the number of
active requests, the fraction of expert calls handled on the GPU, the
CPU time and the fraction of proposals accepted. The initial limits are
`--batch-mtp-max-seqs 2` and `--batch-mtp-min-hit 0.60`. On a partial
cache auto skips proposals with deferral off or with selective deferral.
To test it with CPU misses deferred together, set `--defer-rank 0`.
Deferral itself can change answers. Compare against the same rank.
If auto stops drafting, it waits eight steps before checking for recovery.
While conditions stay poor, it tries again every 64 eligible steps after
that wait. Each slot still skips guesses in the last two positions of a
16-token block, so a probe can run for just one of two active requests.

With `--batch-mtp`, set `--batch-mtp-cap 1` to propose a second token
for at most one request per step. Eligible requests take turns. The
worker skips requests that are about to finish and reserves one row
for every active request before assigning extra rows to proposals.
The automatic partial-cache check still counts all active requests.
Use 1 to 16, or 0 for the original uncapped scheduling (default).
The command line overrides `STRATA_POLY_BATCH_MTP_CAP`.

For one conversation with host-managed QSA, keep `--no-draft`.
On device-managed QSA, you can
use the embedded Qwen4 draft for one sequence. Replace `--no-draft`
with `--qwen4-mtp --window 2 --lookup 0`. For two proposals, try
`--window 3`. The worker limits the chain at QSA group boundaries
and finishes attention for each row before the next can seal a block.
Selective prefill can read the archive directly. Use `--window auto` with Q8_0
for up to one proposal. Keep FP16 for deferred compression and window 4.

For one greedy text request, device QSA also accepts a compatible native
DFlash2 draft with Q8_0. Use `--qwen4-dflash2 FILE --window 2 --lookup 0`
in place of the embedded MTP options. Use `--tokens` for this mode.
For up to two proposals use `--window 3`. For three to seven proposals
choose a fixed window from 4 to 8 and set `--lookup 0`. You can also use
`--window auto4` or `--window auto8` with `--lookup 0` to let the draft
budget choose how many proposals to check at each step. Leave
`STRATA_DF2_UNION` and `STRATA_DF2_FAST` off. With a maximum of four rows the verifier
shortens the window at a four-key boundary. Larger windows save the
unfinished group so rejected keys can be replaced. Each row finishes
attention before the next row can seal a block. Q8_0 MTP remains limited to three rows.

For experimental Q8_0 branching, use `--window tree8 --lookup 0` with
CUDA graphs and `STRATA_BASINKV_DEVICE=1`. Leave `STRATA_QSA_V3_VERIFY_Q8`
off. The controller can branch from position 2052 when all experts are
on the GPU and pass replay is active. Each node has a separate temporary
row with the same rounding as the Q8_0 cache. Only accepted rows go into
that cache. Linear windows handle block boundaries.

Check `hot=q8_0` and `hot_bytes` in the startup log.
On a Legion RTX 4070 Laptop with Qwen4 AD-IQ2_XS and 512 resident rows,
the keys and values took 5.3125 MiB in Q8_0 and 10 MiB in FP16. The
rest of the model, the index and temporary buffers still need memory.

Changing the format can change the answer. Use the same format to
reload a session. The worker rejects snapshots in the other format.

### Opt-in Metal archive for Qwen3.5 MoE and Inkling 2

For one text prompt, use `qwen35moe`, `inkling2` or `inkling2_loop` with
`--tokens` and add

```text
--basinkv-index quest --basinkv-kv-quant int8 --kv fp16 --no-graphs --no-draft
```

You can also use `sphere` or `wht_int4`. Look for `Qwen35 BasinKV` or
`Inkling 2 BasinKV` in the startup log. QSA and prefix pins are unavailable in this mode.
Batch decoding requires the paged mode below.

Both models read longer prompts in chunks and combine the attention
weights. Inkling 2 keeps the original positions for its relative bias.
The `stage` value in the startup log is the size of the temporary buffer
in rows. A prompt can span several buffers.

Use `--serve` for one conversation with packed `SAVE` and `RESTORE`.
Restore needs room for a second pool in unified memory. The worker checks
the archive before replacing the current conversation. Use the same
model, engine build and archive settings to reload it.

#### Smaller resident cache on Metal Qwen3.5

Add `--basinkv-hot-quant q8_0` to the Metal Qwen3.5 options above. Keep
`--kv fp16`. The new switch changes only the resident attention rows.
`--basinkv-kv-quant` still selects the host archive format. The default
resident format is `fp16`.

Q8_0 stores 32 one-byte codes and a two-byte scale for each group of 32
values. That takes 34 bytes instead of 64. The index, history and prompt
buffers still need their own memory. Check `hot=q8_0` and `hot_bytes`
in the startup log for the resident format and its calculated size.

Generation can change with quantization. Load each saved session with
the same resident format. Q8_0 snapshots keep the original codes and scales.
The worker rejects a format mismatch before replacing the current history.

#### Limit history storage on Metal Qwen3.5 and Inkling 2

Add `--basinkv-pool-mib N` to cap the space reserved for compressed
history in MiB. The engine rounds down to whole blocks and rejects a cap
too small for the model. The log shows `paged blocks` and `cold_bytes`.
This limit excludes the index, resident rows and temporary buffers.
A small pool can fill up before `--max-context`. If that happens, raise
the cap or shorten the input.

Use `--basinkv-paged` or `--basinkv-pool-mib auto` to size the pool from
the model and context. Leave the switch out or use `off` for the default
static allocation. Single-conversation snapshots keep the same logical
block order in both modes. Restore needs space for a second pool of
the configured size and rejects a history that cannot fit.

#### Batched generation on Metal Qwen3.5 and Inkling 2

Add `--basinkv-paged --batch 2` to the worker options above
for two simultaneous answers. The log shows `sequences=3`. One sequence
reads prompts and hands them to the two slots. Each sequence keeps its
own resident rows and index. Compressed blocks are shared until a slot
writes to them. A numeric pool limit applies to all three together.

When space runs low, the worker can discard cached histories of finished
slots. If the next step still cannot fit, active answers end with
`length`. Batch mode disables session files. Keep `--no-graphs` and
`--no-draft`. This mode does not support batch MTP or simultaneous
prompt reads.

#### Shared text prefixes on paged Metal

With `--serve --basinkv-paged`, add `--shared-prefix-mib N` to keep
system and tool prefixes in memory. The worker needs a `prefix_at`
boundary of at least 256 tokens with at least one token after it. It
splits the prompt there to save the model state and resident rows.
Compressed history stays in the pool and is shared until a write.
The prefix budget includes the state, token IDs, index and page maps.

Look for `captured` and `mounted` with `CoW` in the worker log. A later
request can reuse a matching prefix in either slot. When the pool needs
those blocks, the worker can discard a prefix and read the text again.
A successful single-conversation `RESTORE` replaces the pool and clears
its prefixes. A rejected file leaves them available. Manual pins are unavailable.

Add `--shared-prefix-dir PATH` to save
captured text prefixes across restarts. Choose a trusted private directory.
The files contain token IDs and model state. The worker takes a copy at
the prefix boundary if the prefix budget and free RAM allow it, then writes
the copy in the background under `atomic-paged-v1`. Existing plain cache
files stay separate. Reading a file requires the exact prefix and matching
model and cache settings. A damaged file causes the worker to read the
prompt again. A single conversation worker replaces its pool on a successful
load. With `--batch`, the worker reads into free blocks of the existing
pool and checks both checksums before switching the requesting sequence.
Other slots and cached prefixes keep their blocks. If there are too few
free blocks for a second copy, the worker reads the prompt again. Explicit
session files with `SAVE` and `RESTORE` remain unavailable in batch mode.

### Server memory guard

For a single discrete GPU, set `"memory_guard": true` in the Qwen4 Poly run
config or set `STRATA_QWEN4_MEMORY_GUARD=1` before starting the server.
On Windows the worker already reserves 1024 MiB by default. The guard raises
that target to 1280 MiB on cards with at least 15 GiB. It can also replace a
512 MiB value recorded as a setup default. Explicit reserves stay in effect.

On Windows and Linux the server asks the worker to leave a fifth of physical RAM
free when parking conversations, rounded up to between 5 and 8 GiB. This limit
only governs conversation parking. An explicit `--conversation-cache-min-free-mib`,
host budget or expert RAM setting takes precedence. Set `STRATA_RAM_KEEP_GIB`
to choose the margin or use 0 to skip this RAM rule. The guard is off by default.
Set `"memory_guard": false` or `STRATA_NO_QWEN4_MEMORY_GUARD=1` to disable both rules.

### Adaptive VRAM

The CUDA worker automatically lets routed experts use spare VRAM between
prompts on single-GPU Qwen4 BasinKV with virtual memory management (VMM)
and movable GPU experts. The startup line `Adaptive VRAM: floor=...` shows
the active limits. Initial placement respects the same growth target.

Use `--no-adaptive-vram` for the original reserve policy. The worker also
keeps that policy when borrowing is unavailable, including with native KV,
fixed placement, `--vram-pool`, layer splitting or parallel batches.
Explicit `--adaptive-vram` requires support and reports an error otherwise.

Set `STRATA_POLY_VRAM_BOUNDARY_GROW=1` before starting the CUDA worker to limit
ordinary expert cache growth to request boundaries with adaptive VRAM. During
generation the worker can still evict experts under pressure. The 120 ms polling
interval, checks before mapping memory and prompt buffer loans stay in effect.
The option is off by default.

On a single NVIDIA GPU under Windows, set `STRATA_POLY_WDDM_STAGE_PINS=1`
to allocate the two host upload buffers before automatic expert placement
when the experts alone exceed the entire card. The worker checks free VRAM
again with those buffers in place. It keeps the smaller reading and the
same reserve. This option is off by default. It skips fixed expert counts,
an already claimed pool and split models.

Use `STRATA_POLY_WDDM_STAGE_PINS=2` when the expert weights exceed the
space left after the VRAM reserve. This mode also prepares two swap buffers
when swaps are enabled and there is room for a slot. The swap worker
reuses both buffers regardless of how many swaps the PCIe probe selects.
With `--expert-swaps 0` it allocates neither swap buffer. Mode 2 skips
VRAM pools and separate expert GPUs.

With Qwen4 AD-IQ2_XS on an RTX 5090 Laptop GPU, a 14 GiB reserve and
`--expert-swaps 16`, mode 2 pinned 128 MiB for uploads and 2,185,792 bytes
for swaps before placement. The free VRAM reading stayed the same.
Both runs held 6,195 experts and produced the same 28 tokens.

With `--vram-reserve-mib 2048`, ordinary cache growth still targets
2048 MiB free. The engine can keep experts down to 1024 MiB free and
reuse released prompt buffers within that limit. The eviction threshold
is half the requested reserve, at least 1024 MiB on Windows or 256 MiB
elsewhere. CUDA graph recovery can raise both thresholds. These are
allocation targets. Other processes and temporary allocations can
change free memory between checks.

Before adding experts, the engine checks CUDA free memory and the local
Windows budget when available. It leaves space for additional KV mappings
through the next prompt batch. BasinKV buffers allocated at load already
count against free memory. When Horizon needs its buffers again, the engine
can evict experts and checks the budget again. A required buffer that still
does not fit can fail the request. Optional staging can stay smaller.
Set `STRATA_POLY_QWEN4_TRACE=1` to log requested bytes, projected KV
growth, the amount allowed for experts and bytes reclaimed on eviction.
Placement can change rounding and generated tokens.

`STRATA_BASINKV_SUMMARY_ELISION=1` is experimental. It skips the unused
trunk summaries in QSA, without changing Quest, Sphere or the draft's
index. The VRAM it frees can change expert placement and generated tokens.

### Pinned prompt weights on Windows

On a single NVIDIA GPU, `STRATA_POLY_PREFILL_FAST=1` lets the engine keep
a pinned copy of experts outside VRAM for prompt reads. Use it with mapped
experts and enough free RAM. With a bounded RAM cache, a host budget, a
VRAM pool or batch serving, the option leaves the existing policy in place.
`STRATA_POLY_MIRROR=0` disables the copy.

The engine keeps the 4 GiB host margin, accounts for standby pages and
checks the Windows commit limit. If the copy would leave too little VRAM,
the engine releases it before use. Decode lookahead stays off unless
you set `STRATA_POLY_AHEAD=1`. Prompt batch size and staging options
stay as configured.

With Qwen4 AD-IQ2_XS and 9,216 of 10,240 experts on an RTX 5090 Laptop GPU,
the copy took about 1 GiB with `STRATA_POLY_MIRROR_LENT=0`. Both runs
returned the same 28 tokens. With the expert RAM cache limited to 256 MiB
and a 12 GiB host budget, the engine skipped the copy and processed the
64-token prompt.

### Inspect CUDA stack frames

With `cuobjdump` in the CUDA toolkit or on PATH, run
`cmake --build <cuda-build-dir> --target poly_kernel_stack`. This optional
target scans the linked `strata-poly` executable, including CUDA kernels
compiled directly into it. It reports the largest stack frame and the
value that the upstream calculation would consider for each thread.
It leaves the CUDA context and its stack limit alone. Nested calls and
code compiled at runtime can require more space.

On an RTX 5090 Laptop GPU with CUDA 13.1.80 and the Release `q4_lite`
build for SM120, the largest frame was 1,664 bytes. A fresh context
reported a limit of 1,024 bytes per thread. The upstream calculation
would therefore skip lowering the limit for this build.

### Repeated text with MTP

For greedy CUDA Qwen4 with device MTP the worker defaults to
`--window auto --lookup 8 --draft-vocab 131072`. It prints the effective
settings at startup. Use `--lookup 0` to skip copies. A numeric window
of 2, 3 or 4 sets a limit without automatic timing. Use `--window 1`
or `--no-draft` to skip both MTP and copies.

New CUDA setup configurations inherit these defaults. In older configurations,
remove saved `--lookup 0`, `--window 2` or `--kv fp16` to inherit them.
Use `--no-basinkv` for native KV, including native lookup.

The value from 3 to 64 sets the minimum number of matching tokens.
The worker searches the prompt and accepted output. When it finds a
continuation, it sends as many proposed tokens as fit the current QSA
group, window and output limit directly to the full model. Verification
stops accepting at the first mismatch. The worker keeps only confirmed
state. Without a match, MTP runs as usual. Copy rounds do not train MTP
timings. Short matches can waste verification work on unrelated text.

This requires device MTP. Sampling, forced tokens, requests for logits
and the diagnostic forced-width mode skip BasinKV copies.
`STRATA_POLY_MTP_TIMING=1` reports copy rounds, accepted and proposed
tokens and total rounds. The width counts include copies.

### Draft windows

With FP16 resident rows the CUDA worker keeps QSA on the GPU even without drafting. For the
eager host control set `STRATA_BASINKV_DEVICE=0` and use
`--no-graphs --no-draft --no-horizon`. Deferred compression needs eager
host decode. On compatible device QSA layouts the worker selects two rows
per block for the B6 CUDA kernels. Set `STRATA_B6_MMVQ_ROWS=0` to disable B6.

With CUDA device QSA, `STRATA_POLY_QWEN4_LIN_MIXED=1` lets GDN
and dense attention share a kernel launch across compatible projections.
The log shows `mixed projections` and the input row count. Large two-row
products keep their dedicated B6 path.

With Qwen4 CUDA device QSA, `STRATA_POLY_QWEN4_DENSE_GATE=1`
packs the gated dense attention output as Q8_1 for a compatible
quantized projection. It requires the CUDA QFUSE path.
`STRATA_POLY_QWEN4_GDN128=1` uses four warps per block and streaming
stores for linear GDN rollback snapshots of two or three rows.
Trees keep their existing writes. Both switches are off by default.

For Qwen4 MTP on CUDA, `STRATA_POLY_QWEN4_EXPERT_Q8=1` packs
the SwiGLU result in the same launch for up to 32 routed expert rows
of width 512. This applies to the GPU work on cached experts. Look for
`expert SwiGLU Q8_1 active` in the log. Experts already using the
grouped kernel keep that path.

For dense CUDA attention with 256 values per head on Ampere or newer,
`STRATA_POLY_FDEC_XOR=1` selects the two-tile FP16 and Q8_0 decode kernel
when the scratch buffer and shared memory fit. Set `STRATA_FDEC=1` too
to use it below 4096 tokens. Look for `FDEC XOR NTL=2` in the log.
Set `STRATA_POLY_FDEC_XOR=2` to try programmatic dependent launch (PDL)
when recording a supported CUDA graph on SM90 or later with CUDA 12.3+.
The next kernel can start early and waits for its input before reading it.
This needs the engine's PDL support (`STRATA_DF_PDL=1`). Other launches
use the usual scheduling. Look for `FDEC XOR PDL dispatch` during capture.
The format in that line describes the input to attention. With a Q8_0
resident window the staged archive still feeds FP16 to this kernel.
Sparse QSA uses its own kernel. Changing the dense kernel can change
generated tokens through rounding.

With device-managed BasinKV, `--window 2` checks one MTP proposal per
round. For chained proposals use 3 with Q8_0 or 3 and 4 with FP16.
The worker can choose fewer rows based on confidence, timing and the current QSA
group boundary. Set `STRATA_POLY_QWEN4_TRACE=1` to see the actual counts.

For Q8_0, `--window auto3` can try two proposals per round on CUDA.
Use one sequence, device QSA, `--qwen4-mtp --lookup 0` and a fixed
partial expert cache (`STRATA_GPU_EXPERTS`). Enable bounded pool replay
with `STRATA_POLY_QWEN4_POOL_REPLAY=1` and `STRATA_POLY_BELL_MULTI=1`.
The engine rejects this mode if all three widths cannot send missed
experts to the same CPU queue. Leave expert deferral and filtering off.
A change of route on the third row can change the first row's scores.
The ordinary Q8_0 `--window auto` still stops at two rows.

On the Legion RTX 4070 Laptop with AD-IQ2_XS and 2500 fixed experts,
greedy auto3 matched scalar output on the short prompt, a continuation,
and a request crossing 2048 tokens. A forced-width check also matched
after restoring 2063 tokens. Other placements and sampling are untested.

With FP16 the default `--window auto` reserves the same maximum width as
`--window 4`. It times real greedy decode rounds on CUDA Qwen4 with
device-managed BasinKV and embedded MTP. Width 1 skips
drafting. Widths 2 through 4 propose up to three tokens. The full model
checks each proposal. The QSA boundary still limits every round.

The worker starts with a pair and times two usable rounds per legal
width. It retries a width once it is legal and at least 96 timed rounds
have passed since its last sample. Between probes it uses a ready
proposal, or skips drafting if solo decode is over 3% faster than pairs.
Before requesting another proposal it estimates how often
the whole chain will match. It combines the current proposals' confidence
with observed acceptance at the next depth and compares the expected
gain with the extra time measured for the wider round. Only proposals through
the first mismatch contribute to the acceptance estimate.

Older measurements lose weight. Graph recording and incomplete rounds
do not train the estimate. Probes and graph setup can slow short answers.
History stays in the worker, separately for resident and partly offloaded
experts.

Non-greedy requests, forced tokens and requests that read logits use the
ordinary policy with a maximum width of four. The diagnostic force switch
takes precedence. Prefill planning is unchanged.

Set `STRATA_POLY_MTP_TIMING=1` to print round counts and recent rate
estimates after each tuned answer. Zero means no usable timing yet.
Compare whole-answer decode times when deciding whether to enable this
mode. The estimates exclude graph setup and pool different QSA positions.

`--draft-vocab 65536` limits proposals to the first 65536 token IDs.
The verifier still scores the full vocabulary. This saves output projection
work but may reduce acceptance for text that uses many higher IDs.
`--draft-vocab 0` restores the full proposal vocabulary.
The startup log reports both vocabulary sizes.

For automatic expert placement add `--qwen4-cuda-fast` and leave CPU share
and swaps at their defaults. This flag ignores the expert freeze and count
environment variables. For a fixed comparison omit it, set
`STRATA_GPU_EXPERTS` to the same count in both runs, freeze placement with
`STRATA_FREEZE_EXPERTS=1` and use `--cpu-share 0 --expert-swaps 0`.
Check generated IDs when changing modes. Automatic placement can give
different answers even on the same input.

See [deferred compression](BASINKV_DEFERRED.md) for the experimental option
to preserve FP16 through the last prompt row. The description below covers
the original path with that option unset.

The reference is atomic-engine c297bf19c, especially Qwen4::attn, q4_qsa_topk_kernel
and the sigmoid GDN prefill path. Its ordinary BasinKV branch bypasses the
learned index. This experiment combines the learned index with the BasinKV
INT8 archive. It does not promise token parity with native FP16 QSA.

* Store one 128-float summary per completed group of four keys and carry
  unfinished keys across prompt batches. Include a newly completed group in
  the ranking immediately. Keep up to 512 groups and the remaining causal
  tail. Equal scores prefer earlier groups.
* Keep one shared FP16 layer buffer indexed by original position. Batched
  prompt attention reconstructs the prefix. Sparse single-token attention
  restores only the selected rows into this buffer. Unselected offsets can
  contain stale values and must never be read.
* Where the CUDA GDN MMA build and shape allow it, use the chunked recurrence
  with Qwen4's sigmoid gate. The ordinary recurrence remains the fallback.
  Changing reduction order or KV precision can change the generated answer.

For context capacity C, staging uses 2048 C bytes. Each attention layer's
index uses 512 (4 + floor(C / 4)) bytes. These figures exclude the existing
pool, score workspace, model, runtime and allocator overhead. The Quest
transfer cap does not bound QSA traffic. A sparse decode step can read up to
2051 rows per layer. The admitted-block counter measures Quest lookahead only.
Do not use it as QSA traffic telemetry.

Focused checks are `poly_qwen4_cells_test --qsa` for chunk boundaries and
stable selection, `poly_basinkv_test --selected` for archived and open rows,
and `poly_merge_attn_test --d256` for causal merge statistics. Quality and
hardware evidence live in the companion research repository under
`reports/link64`. The worker handles one active request at a time.

## Conversations and session files

Send the full text history with each request as usual. The worker reports
the number of tokens it can skip in `RESUME`. On an append it keeps the
accepted prefix, including sealed mirror rows. The last generated token
may still need evaluation. On an edit it can resume at a matching prompt
checkpoint. Without a matching checkpoint it rereads the prompt.

The standard prompt and conversation cache settings control checkpoints
and parking in RAM. A checkpoint keeps the recurrent state, the unfinished
four-key QSA group and the live window or tail. With the default
2048-row window, the latter reserves 40 MiB in FP16 or 21.25 MiB in Q8_0
per checkpoint across the ten attention layers. Saved rows carry the original INT8 codes,
scales, completed summaries and any embedded draft history. Restoring a
checkpoint invalidates the device mirror and selected-row tags.

The worker supports `SAVE` and `RESTORE` between requests. Files contain
conversation data. Keep them private. Native KV and BasinKV sessions use
different bindings. The file keeps the end state and at most two preceding
checkpoints. An older edit may require reading the prompt again after a
restart. A saved session can be much larger than its token list.

The focused `engine/tests/program/basinkv_serve.py` check takes the worker
path, model path and a varied comma-separated token fixture of at least
8200 tokens. It exercises continuation, parking, editing, a fresh process,
cancellation and rejection of a damaged file through the worker protocol.

## Device-managed decode and one draft token

For a single-proposal control use `--window 2 --lookup 0` with QSA and INT8.
Leave deferred compression unset.
For speed use `--qwen4-cuda-fast --qwen4-mtp` and omit `--no-graphs`
and `--no-draft`. The usual graph eligibility checks still apply.
The draft layer has its own FP16 K/V and native index, about 3 KiB per
configured position. The main model still reads the BasinKV archive.
For a fixed control use the placement settings above, `--no-draft`
and `STRATA_POLY_QWEN4_CUDA_PASS=0`. Changing routing or verification
batch size can change greedy outputs. Compare actual token IDs.

After prompt ingestion, the live position determines where each row goes.
At the next request boundary the worker sets the archive length to the
accepted position before appending more prompt rows. A verification pair reads
each row before the next row can change the open block. Only the last row
can be rejected. Its replacement overwrites that position, including the
four-key summary and the sealed INT8 block when it completes either one.
The source tail stays in FP16. The normal recurrent checkpoint handles GDN.

With FP16 resident rows, QSA retains selected groups across steps by default. Set
`STRATA_BASINKV_REUSE=0` to disable reuse. Once the
resident window fills, QSA reuses its earlier FP16 slots and reserves the
last slot for the live tail. At the standard size this fits 508 groups per
layer. Sorted tags cost 513 integers per layer. The block containing the
latest proposal stays ineligible even if provisionally sealed. Selection
is unchanged. Missing groups are reconstructed from mapped INT8 memory.

Run the individual `--qsa-retry` case in each of `poly_basinkv_test` and
`poly_qwen4_cells_test` to check K/V and index retries. Leave reuse enabled
for the K/V check. Optional `STRATA_BASINKV_TIMING=1` prints relative token
times to stderr for the MTP CLI. See the companion report for measured limits.

## One configuration across input lengths

Use `--basinkv-index qsa` for both short and long requests. Remove the
experimental `--basinkv-qsa-after` option from older launch commands.
There is no prompt-length switch between Quest and QSA. QSA still attends
densely while all keys fit its selection budget.

On CUDA, BasinKV QSA now keeps Q5_K stream mixer weights in their original
format. Expanding them to BF16 also changes the projection kernels. On the
Legion linked-record case this choice changed which first digit won at 32K.
The QSA index, INT8 archive and sigmoid GDN MMA path remain enabled.
An explicit STRATA_POLY_QWEN4_CUDA_MIX override still takes precedence.
Leave it unset to reproduce the new default. Other attention modes retain
their existing mixer settings. See the follow-up in reports/link64/uniform.md
in the companion research repository.

## INT8 reconstruction in the QSA experiment

For each key and value vector, keep the signed codes obtained with the
maximum absolute value. Fit the stored scale to those codes by least squares.
This changes reconstructed history and can change the first generated token.
The archive still stores one float scale per vector. The fit adds two sums
when sealing a block. It applies at every length. Quest and Sphere retain
their original scales.

Run `poly_basinkv_test --fit-scale` for the focused CUDA check of bulk and
split blocks, zero vectors and the original scale. The linked-record results
and remaining formatting failure are in the research report
`reports/link64/format.md`. This path does not enforce an output grammar.

## Experimental selective prompt staging on CUDA

Horizon is on for eligible INT8 UVA QSA requests. Use `--no-horizon` or
`STRATA_BASINKV_PREFILL_MODE=full` for the control. Compare both modes
with the same prompt and `--prompt-batch`. Changing batch size can change
generated tokens even with Horizon disabled.

Automatic prompt sizing caps Horizon at 1024 rows and can shrink further
under memory pressure. An explicit larger batch can bypass Horizon.

For an eligible chunk of 2 to 1024 queries the engine marks the union of
the causal row lists and restores those rows once per attention layer.
Each 64-query tile still uses its own per-query lists and logical offsets.
A singleton or an oversized chunk uses the original path. This optimization
does not apply to draft layers, graph recording, device decode, collection
or deferred staging. Existing restrictions on those paths still apply.

Full staging remains allocated. The extra device scratch in bytes is
`4 * (2056 * min(allocated_rows, 1024) + max_context)`. A larger batch
can also change other buffers and the number of resident experts. Check
the activation message and actual placement before interpreting timings.
This is experimental single-sequence prefill. Output equivalence across
batch sizes and performance on other devices are unproven.

### Experimental grouped attention for Horizon

Selective staging uses the CUDA prefill kernel adapted from atomic-engine
c297bf19c by default. It processes
eight query heads per KV head in one block. Each query keeps its own
causal list. The kernel reads only those FP16 rows from the staging buffer.

This path accepts 17 to 1024 queries. Smaller chunks and decode keep their
existing kernels. An explicit `STRATA_POLY_QWEN4_PROMPT_MMA=1` takes
precedence. Set `STRATA_BASINKV_PREFILL_G8=0` for the control. Keep selective staging
and the prompt batch identical in both runs.

G8 changes the order of floating-point sums. Generated tokens can change.
The focused `--qsa-g8` case in the Qwen4 cells test compares the result
with scalar FP64 attention and fills unused KV rows with NaNs.
Run `poly_qwen4_cells_test --qsa-g8-bits` to check the eight-head
kernel for deferred attention against its general CUDA batch kernel.
It compares all FP32 output bits for 40 queries with FP16 keys and values
and 256 dimensions per head.

Horizon keeps its original accumulation order by default. Set
`STRATA_QSA_G8_ORDER=1` to use the general batch kernel's order for the
eight products each lane sums before exchanging results. Run
`poly_qwen4_cells_test --horizon-g8-bits` to compare this mode against
the same general kernel. These tests cover FP16 staged rows on CUDA.
They do not cover decode or guarantee identical replies on other builds.

On CUDA SM80 and newer, set `STRATA_QSA_V3_SELECTIVE=1` to try Tensor
Cores for the same Horizon G8 batches. Each query gathers its selected
FP16 keys and values. The worker keeps G8 when the kernel cannot run
or when the reference order is requested. Look for
`QSA v3 selective FP16 active` with `--trace-events`. Rounding can change
replies. Run `poly_qwen4_cells_test --qsa-selective-tc` to check empty,
partial and full selections against scalar FP64 attention.

With Qwen4 on CUDA SM80 or newer, `STRATA_QSA_V3_SELECTIVE_Q8=1`
lets Horizon G8 read selected Q8_0 keys and values directly. This
requires `--basinkv-hot-quant q8_0` and enough resident rows for the
entire prefix and new batch. For example, 2304 resident rows cover
2175 past tokens and 64 new ones. Once the batch exceeds the window,
the worker stages selected rows again. The reference order takes
priority. The switch is off by default.

Direct reads use the hot codes and scales even for sealed blocks.
The staged path can read a different INT8 representation from the
archive. This can change replies. With `--trace-events`, look for
`QSA v3 selective Q8 active`. Run
`poly_qwen4_cells_test --qsa-selective-q8-tc` to compare against FP64.

### Reuse sealed INT8 blocks during selective prefill

With FP16 hot rows the worker sizes a mirror of the sealed prefix after placing experts.
If all experts fit, it uses free VRAM above the reserve and remaining KV
growth, up to the configured context. It rounds down to whole blocks and
halves the request on allocation failure. When experts already spill,
automatic sizing leaves the mirror off. The log reports rows and bytes.

Set `STRATA_BASINKV_PREFILL_PREFIX_ROWS=0` to disable the mirror. A positive
multiple of 16 requests a fixed size, capped at the context. This overrides
automatic budgeting and can leave less room for experts.

This option requires selective staging and works with or without G8.
Horizon still chooses the rows. Each closed block in the prefix is copied
from the pinned archive once, including its original scales. Later chunks
unpack selected rows from that GPU copy. Rows beyond the prefix still use
the host archive and the open block stays in the hot slab. A rewind drops
the affected blocks. A reset invalidates the whole copy.

The allocation lasts for the life of the pool. For Qwen4 with ten attention
layers, two KV heads and 256 dimensions it costs 10,400 bytes per token
across all layers. A 32K prefix adds 325 MiB even for short prompts. The
host archive and FP16 staging buffers remain allocated. Check expert placement
when comparing speeds. The focused `poly_basinkv_test --prefill-prefix`
case checks reconstruction, holes, reuse, rewind and reset.

### Grouped QSA scores on CUDA

Selective staging uses grouped index scores by default. Set
`STRATA_BASINKV_GROUPED_SCORES=0` for the control run.
It works independently of G8 and the INT8 prefix mirror.

For eligible prompt chunks larger than 16 queries, each warp reads eight
group summaries and uses them for up to four queries. The lanes exchange
partial dot products in the same FP32 addition order as the original
kernel. The last incomplete group stays outside the score calculation.
The selector still handles the causal tail and resolves ties.

The kernel uses registers and the existing score buffer. Decode and live
graph positions keep the original path. The Qwen4 cells test option
`--qsa-grouped-scores` compares scores, untouched slots, metadata and
selected IDs byte for byte, including tied scores and partial tiles.

### Tiled QSA scores on CUDA

Set `STRATA_QSA_TILED=1` to try the tiled scorer and selector from
atomic-engine #563 with Qwen4 BasinKV QSA. It takes precedence over
`STRATA_BASINKV_GROUPED_SCORES` during selective prefill of more than
16 queries. Leave it unset for the usual grouped scorer. Decode, graph
replay and deferred compression keep their usual paths.

A block scores up to 32 queries against 64 summaries in shared memory.
The selector reads consecutive groups together and keeps earlier groups
first on ties. The four unfinished key positions in the index stay separate
from the summaries. The option uses the existing score and ID buffers.

Run `poly_qwen4_cells_test --qsa-tiled` to compare the score buffers,
row metadata and selected IDs with the grouped path at the sparse cutoff
and on both sides of 32K.

### Smaller i8m tiles on Ada

The desktop RTX 4090 uses its measured tile sizes automatically. Set
`STRATA_I8M_ADA_TILES=0` for the original dispatch or `1` to try the same
sizes on another SM 8.9 card. This switch affects
the shared CUDA matrix multiply path, including runs without BasinKV. It
requires kernels compiled for SM 8.9.

At 512 and 1024 activation rows, four narrow Q5_K and Q6_K projection
shapes use smaller blocks so more SMs can work in parallel. For the two
matching IQ2_XS and IQ2_S expert shapes with 256 matrices and 65 to 1024
rows in the busiest expert, the tile covers 64 tokens. This limits wasted
work on less busy experts. The switch reuses existing kernels and buffers.
It does not change KV storage, routing or QSA selection rules.

### Automatic Horizon batches

With CUDA Horizon, the default `--prompt-batch auto` tries 1024 tokens,
capped by the context length. The planner sets aside the VRAM reserve,
staging and future KV growth, then prices the actual scratch buffers.
If they do not fit, it tries progressively smaller batches down to 64.
A shorter context can use fewer rows. If even the smallest layout exceeds
the budget, startup reports an error. The remaining memory goes to
experts. Other attention paths keep their existing placement policy.

Startup uses the current memory budget on every launch. The worker does
not benchmark batches or i8m tiles, reload the model to compare placements,
or read saved prefill tuning profiles. Old profile files can stay on disk.
Remove prefill tuning switches from older launch commands.

Use `--prompt-batch N` to fix the batch. Check `Horizon prompt batch` on
stderr for the automatic choice. The built-in i8m dispatch and its Ada
override still apply. Expert usage profiles remain independent.

For a focused CUDA check, run
`python engine/tests/program/horizon_batch.py EXE MODEL TOKENS` on a
machine with room for batch 1024. Supply a CSV of at least 4096 token IDs.
The check uses a context of 132096 and a reserve of 2048 MiB by default.

### Checking pool counters after graph replay

For the CUDA BasinKV pool test, set `STRATA_BASINKV_BATCH_SYNC=1` before
creating a pool to read the lengths and step counters of multiple changed
layers together. The first such read allocates a small pinned host buffer
for that pool. Idle pools and single-layer reads need no extra storage.
The switch is off by default. It leaves Qwen4's own QSA recovery path alone.

Run `poly_basinkv_test --replay-sync` with the switch off and on. Compare
the final snapshot hashes. The timing covers the counter read after GPU
work has finished. It excludes the first allocation and the final clone.

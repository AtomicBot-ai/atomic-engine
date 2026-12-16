# Qwen4 DFlash2 feature check

Set `STRATA_POLY_QWEN4_TAPS` to a new file for one short, synthetic
`strata-poly --no-draft --tokens 100,101,102,103 --max-new 2` run.
Leave it unset for normal use. This diagnostic synchronizes the device,
disables graphs and copies activations to the host. Exclude it from timings.
It does not propose tokens. Treat the output as private prompt data.

Use one fresh sequence, starting at zero, up to 256 **processed** positions.
The final sampled token may never enter the model. Rewinds, skipped positions
and MTP are unsupported. Discard output after any error. Check the expected
row count before comparison. Only complete batches are submitted for writing.

The raw file contains native FP32 (little endian on supported machines),
in order [position, layer slot, channel]. Each position is 81920 bytes.
There are 2048 channels and ten zero-based layer IDs in this order

    19 20 23 24 27 28 31 32 35 36

All values come from the mixed attention input before projection. Odd
**slots** (1, 3, 5, 7, 9) give the expected five inputs for RadixArk
revision 162f0a55. Strata v0.2.29 Q4Dflash2::capture_layers and Gufo
06aea4c2 convert_dflash2.py add one to the checkpoint IDs. Gufo GGUF
already stores the adjusted IDs. Even slots provide the unshifted control.
Compare with the same target, token IDs, positions and numerical settings.
A matching shape alone cannot establish feature parity.

To check the layout without a model, compile engine/src/poly/qwen4_taps_test.cpp
with a C++17 compiler and run it with a new temporary file path.

## External greedy verifier

Add `--qwen4-dflash2-probe --lookup 0 --window 4` to a single text run.
This research mode needs a separate proposer. It waits for stdin. No Python
dependency or draft weights are linked into the engine. Use a watchdog in
the controller. Never use this mode to measure production throughput.

On stderr, `DF2_REQUEST position anchor count` means the file has been
flushed through position minus one. Read only those rows. Reply on stdin
with exactly count comma-separated proposed token IDs and a newline.
The anchor is already known. Generate from the shifted slots, append the
anchor and masks to the draft block, then return the requested prefix.
Only the target's greedy choices can be emitted. The usual stdout line
contains the final IDs.

The external probe window includes the anchor and is limited to 2–4 rows, the remaining
output budget and the Qwen4 index boundary. After verification,
`DF2_KEEP accepted retained next` reports the number of matching guesses,
the number of input rows retained by the target and the next output ID.
If an accepted token ends generation, next is that terminal token and its
row is excluded. The diagnostic checks proposals with scalar greedy decoding and writes
only retained inputs. Rejected guesses never enter the recurrent state.
The next request is authoritative. On EOF, invalid input or engine error
discard the trace. There is no server, multi-turn or sampling support.

## Native greedy decoding

For one text request, add `--qwen4-dflash2 gufo.gguf` to
the usual Qwen4 target invocation. Use the Qwen4 Gufo Q4_K_M DFlash2
checkpoint. The engine disables automatic MTP and defaults to
`--lookup 8 --draft-vocab 131072` with adaptive verification. The default
limit is eight on CUDA device BasinKV QSA (equivalent to `--window auto8`
or `--auto8`) and four elsewhere. Smaller prompt batches cap the implicit
limit. Use `--window 4` to restore fixed four-row verification.
See the [launch examples](../README.md#qwen4-dflash2). Compatible CUDA BasinKV runs also use adaptive VRAM
unless you pass `--no-adaptive-vram`. Hardware memory budgets stay
under your control.
This experimental path uses the CUDA or Metal backend and
needs no controller or trace file. It does not support serving, sampling,
images, continuation or arbitrary draft architectures.

The target supplies the mixed inputs at layers 20, 24, 28, 32 and 36.
The verifier stages rows on device. After rollback, only retained rows
enter the draft model's 2048-position key/value ring. This protects the
oldest committed rows when a rejected suffix crosses the ring boundary.
The draft shares the target embedding and vocabulary head. It ranks
16 candidates per slot on device. Target greedy verification decides
what gets emitted. A window of four includes the known anchor and at
most three guesses. Index boundaries and the output budget can shorten it.

On the MSI RTX 5090 Laptop, two runs in opposite order averaged
180.77 generated tokens/s with the earlier fixed window of four and 171.02
with lookup off and the full proposal vocabulary. Both used adaptive
VRAM, prompt-based expert placement and the 4096-token code workload
described below. All 256 output IDs matched. Gains depend on repetition
and how many useful tokens fall within the vocabulary prefix.

* `--lookup 8` searches the prompt and emitted tokens for an earlier
  occurrence of the current suffix of at least eight tokens (range 3–64).
  DFlash2 indexes the whole minimum suffix so unrelated passages ending
  in the same three tokens do not compete for the four recent positions.
  It compares token IDs to find the longest match, up to 64 tokens.
  If its continuation fills the current window, the engine copies it and
  skips one Gufo call. Otherwise Gufo proposes the whole window. Both
  paths commit the verified prefix to the same ring. The log counts
  copied windows, accepted and proposed copies, and remaining Gufo calls.
  Use `--lookup 0` to disable copying.
* `--draft-vocab 131072` scores the first 131072 vocabulary rows for
  Gufo's top 16. The minimum positive size is 16. Explicit zero uses
  all 248320 rows. The target still scores every ID and can emit tokens
  outside the prefix. Lookup can also propose those IDs. This saves
  projection work but retains the shared weights and scratch space.
  A smaller prefix can increase rejections.
* Native CUDA with device BasinKV QSA also accepts fixed windows 5–8.
  The window includes the known anchor, so 8 permits seven guesses.
  Wider windows reserve more recurrent checkpoints and routed expert space.
  The verifier can group up to 64 routes, splitting each expert into runs
  of at most four activations. The ordinary four-row path keeps its own planner.
* Use `--window auto4` or `--window auto8` to choose a draft length and
  then trim verification separately. The controller estimates committed
  tokens per millisecond from recent prefix matches and measured draft
  and verification costs. It skips graph recordings for timing and
  periodically probes the widest legal draft. It calibrates shortlist
  confidence against emitted IDs, including predictions it trimmed.
  A full lookup still bypasses Gufo. Otherwise, when lookup is enabled,
  a match of at least four tokens spanning history and a proposed prefix
  can supply a continuation. The target checks every copied token.
  The extra suffix index is only needed for adaptive lookup.
  Inspect `graft_accepted`, `graft_offered` and the verification width
  counts alongside throughput. Acceptance alone rewards short guesses.
  These policies are experimental. Different widths can change output IDs.
* `--window tree8` adds experimental branching to auto8. It follows
  [Strata's UBTree](https://github.com/Niko1221/Strata/blob/3c18849d1ec6a9d737c05a691b0f339f502da6e5/engine/include/strata/spec/ubtree.hpp)
  best-first ordering. CUDA scores all top-16 parent transitions. The CPU
  ranks paths by their conditional probability product. The current
  experimental floors are 0.10 for an extension and 0.18 for another
  child. The controller compares every branched prefix up to eight rows
  (including the anchor) with the linear plan. It tracks the measured cost
  of tree verification relative to a chain and discounts side paths when
  their observed token yield falls short. The first candidate and every
  twelfth candidate can explore a close decision. Capture rounds do not
  train steady-state timing. An untried tree width pays one sixth of the
  estimated graph setup cost. When second-token survival is below 75%,
  the parallel draft budget discounts incremental verification work by
  the square root of prefix survival because uncertain tails can be trimmed.
  Lookup and suffix extensions take precedence. Joint selectors are incompatible.
  The default is unchanged.
* Tree verification requires resident CUDA experts, device BasinKV QSA,
  pass replay and greedy card picks. It runs in sparse decode from position
  2052 onwards. Each path must fit before the next 16-row block seal.
  Other rounds use linear verification. Parent links and depth positions
  travel with the live window. Trees of the same width share a CUDA graph
  within each context capacity. Linear and tree graphs remain separate.
* `DF2_TREE` reports actual branched rounds, proposed nodes excluding
  anchors, accepted nodes and transitions to a non-first child.
  `side_tokens` counts accepted tokens from the first such transition
  through the end of that path. `candidates` counts plans considered by
  the controller. Neither counter measures net time saved. The acceptance
  denominator includes mutually exclusive proposals. Compare
  tokens per second and committed tokens per round alongside this ratio.
* The experimental `--window auto` compares elapsed host time per
  committed token at each legal width. It discounts older observations
  by 0.875 per sample at that width. It needs two samples and an 8%
  advantage to prefer a narrower width. When wide blocks use less than
  65% of their rows after five samples it can try an unmeasured width.
  After 12 observations away from the widest legal width it retries it.
  Lookup gets first choice at full width. Copies, graph recordings and
  terminal rounds do not train the policy. Changing width can change
  rounding, generated IDs and subsequent acceptance.
* Greedy selection remains the default. For experiments, set
  `STRATA_DF2_JOINT=prefix` or `STRATA_DF2_JOINT=map`. Both score all
  transitions between adjacent 16-candidate lists on the GPU and
  normalize each parent's scores over that shortlist. A backward pass
  selects one chain. The prefix objective maximizes the sum of prefix
  probabilities. MAP maximizes the probability of the entire chain.
  These probabilities approximate target agreement. Verification,
  lookup and single-proposal selection stay unchanged. Set the variable
  to 0 or unset it to restore greedy selection.
* Set `STRATA_DF2_TOPK=1` to log the 16 candidates for each Gufo
  proposal. Each `DF2_TOP` line gives the absolute anchor position,
  zero-based proposal offset, selected ID, then 16 ID and score pairs.
  Pairs follow the head shortlist order. Rank by descending selector
  score, breaking ties by lower ID. With joint selection the chosen ID can have lower local rank.
  Later scores assume the preceding
  selected IDs, so discard rows after a rejected prefix when measuring
  rank. Lookup bypasses Gufo. The trace adds a host copy and stderr
  output and exposes token IDs. Leave it unset for speed measurements.
* Set `STRATA_DF2_TIMING=1` to print aggregate host milliseconds by width
  for Gufo rounds outside graph recording. Verification includes token
  selection and output callbacks. Asynchronous work can cross interval
  boundaries. These totals exclude lookup and are not GPU kernel timings.
* On eligible single-card runs with a pinned host mirror,
  `STRATA_DF2_PROMPT_EXPERTS=1` can promote experts using picks during the
  prompt. This adds synchronization per MoE layer and can hurt decode
  when the continuation uses different experts. It is off by default
  for pinned mirrors. The bounded pool retains its existing default.

Draft allocations compete with the resident expert cache. Compare against
`--qwen4-mtp --window 4` on identical token IDs and memory limits. Check
actual expert placement, generated IDs, prompt speed and decode separately.
The external probe above is independent of this mode.

On CUDA with the device QSA index, the verifier can reuse graphs while
CPU workers serve missing experts. Long prompts can run one layer across
several chunks. The staging buffer then holds at least the last 2048
mixed rows (80 MiB for five FP32 inputs, capped by the context length).
Earlier rows of that read cannot enter the first draft attention window.
Their target computation still runs. Verification always stages one full
window so a rejection cannot publish a suffix.

For a reproducibility check, save the comma-separated IDs from the same
prompt with ordinary greedy decoding, MTP and DFlash2. Compare the entire
output, including repeated runs when investigating a mismatch. A previous
experimental CUDA build with expert replay produced a different ninth ID
in one 4096-token code fixture. The cause remains open. Use this mode for
experiments only. Do not assume identical greedy outputs across runs.

### Experimental CUDA prompt and window options

These experiments leave the CLI defaults unchanged. Use native DFlash2
with device BasinKV QSA. Set each environment variable to 1 to try it.

* `STRATA_DF2_FAST` skips draft K/V rows that will have expired before
  the first proposal of a fresh one-shot request. It still processes
  the entire prompt through the target. For supported weights, Gufo
  projects up to 256 prompt rows together using MMQ. Its private scratch
  remains available when the target lends prompt buffers to the expert
  cache. Decode keeps the small products. MMQ can round differently.
  This option also enables open-group QSA rollback for windows up to four.
* `STRATA_DF2_SHORT` allows proposal graph replay before the draft ring
  fills. Two score grids cover up to 1024 and 2048 positions. The value
  reduction masks unfilled slots and never reads their keys or values.
  The CUDA cells test accepts `--draft-ring` for a poisoned-slot check.
* `STRATA_DF2_CUT` adds a ceiling to auto4 and auto8. Keep the first
  proposal and stop before the first later probability below 0.6.
  Full copies and grafts retain the existing lookup policy.
* Setting `STRATA_DF2_COMMIT_TIME` synchronizes the stream around commits
  larger than eight rows. Sum the logged milliseconds to measure those
  products separately from target prefill. Synchronization affects TTFT.

### CUDA verification and timing

By default, with a configured maximum of four, verification of three or more rows
stays inside one four-key group. Wider configurations save the open
group and incoming keys so a rejection can restore the retained raw
prefix across group boundaries. Completed summaries use absolute slots.
A wide window stops at the 16-row block boundary, except for a pair
whose anchor seals the block and is always retained. For three or more
rows only the last row can seal a block and change
earlier values to their quantized representation. The verifier batches
attention for the preceding rows and finishes them before that last write.

Tree rows share expert work and attention projections. GDN and PLE
resume the parent checkpoint at each fork. RoPE uses depth. A single
CUDA selector launch handles the entire tree. Each query reconstructs
at most two newly completed groups from its ancestors, ranks causal pools
and maps speculative IDs to private FP16 rows. The next launch gathers
the union of historical groups once. The existing batched attention
kernels then process all nodes together. Commit restores the selected recurrent checkpoint,
rebuilds the selected index and cache tail, and compacts just those target
taps into the draft ring. No sibling can seal a speculative block.

With FP16 hot rows in tree8, recorded linear windows of at least three rows also gather
shared history once. Earlier queries finish before the final query can
seal the block. Only the sealing query refreshes that block from INT8.
To isolate this optimization, run `STRATA_DF2_UNION=1` with
`--window auto8`. This leaves the original linear controller in use.
The BasinKV CUDA test accepts `--qsa-window` for a byte comparison
against serial staging before, at and after sealing.

For a short diagnostic run, `STRATA_DF2_TREE_CHECK=1` replays each leaf
as a padded linear window from the same starting state. It checks target
picks, tap bytes and the leaf recurrent state. It skips windows whose
padding could seal a block. Use `STRATA_DF2_TREE_CHECK=all` to also
check eligible candidates when the controller chooses a linear window.
The diagnostic allocates host snapshots and
invalidates timing. It checks paths before commit. The CUDA GDN test also
accepts `--tree` to compare each of eight nodes with its own linear path.

Once the 2048-position draft ring is full, CUDA combines 32 partial
attention sums per head. The partials borrow the idle draft logits buffer.
The changed summation order can affect proposal rounding. The target still
checks the entire proposed prefix. Proposal graphs are keyed by width.
Position and anchor are refreshed on the device for each replay.

On SM90 or later with CUDA 12.3 or later, set `STRATA_POLY_DF2_PDL=1`
and `STRATA_DF_PDL=1` to let the next draft kernel start early in a
proposal graph. It waits for the previous writes before reading inputs.
Only eligible kernel dependencies change. The target and cache commit
keep their own ordering. Leave the first variable unset for ordinary
proposal graphs. With the second variable set to 1, run
`poly_qwen4_cells_test --draft-ring-pdl` to check the dependency and
the attention result through ring wrap.

For one greedy CUDA request with all experts on the GPU and device
BasinKV QSA, `STRATA_POLY_DF2_EARLY_COMMIT=1` prepares draft keys and
values while the target computes its verification scores. This needs
linear verification windows, GPU picks and pass replay. The logits graph
waits for all five target taps, uses the eight temporary draft slots and
joins both streams before returning. Only the retained prefix goes into
the ring. If graph allocation fails, the worker projects that prefix
after verification as usual. Check the `DF2_EARLY` line at exit for
the window count and the numbers of retained and discarded rows.
Tree mode and profiling keep the ordinary commit path.

The proposal graph also supports early launches with `--draft-head-q4`.
Keep `STRATA_DF_PDL=1` for `poly_qwen4_cells_test --df-q4-pdl`.
It checks the graph dependencies and compares scores for one to seven
proposals, including tied scores with fused top-16 selection. Embedded
MTP keeps its original single-column launch.

Set STRATA_DF2_PROFILE=1 for diagnostic timings on CUDA. This disables
proposal graph replay and synchronizes commit timing. Leave it unset for
throughput comparisons. DF2_MS lines report the stage, row count and
milliseconds. Verify uses host elapsed time. Commit and draft use stream
events. Each of five draft layers reports input projections, scores,
value reduction and output/MLP, followed after all layers by two intervals
for the vocabulary head and selection. Host launch gaps may be included.

### Prompt-based expert placement on CUDA

Native DFlash2 uses prompt-based placement by default with bounded RAM
expert replay and a layer-by-layer prompt read. Frozen placement,
disabled swaps and co-reads bypass it. Set `STRATA_DF2_PROMPT_EXPERTS=0`
to disable it. Combine that setting with `--lookup 0 --draft-vocab 0`
to restore the previous proposal and placement defaults.

After a layer finishes reading the prompt, the engine ranks that layer's
experts by their observed routing frequency. It scales the counts to two
decode half-lives and uses the existing swap policy within that layer.
The last GPU reader finishes before a slot is reused. Uploads can overlap
the next layer. The RAM and VRAM budgets stay unchanged.

This can add prompt time and helps most when the answer uses similar
experts. Check both rates on your workload. Moving work between CPU and
GPU can change rounding and greedy output.

On an MSI RTX 5090 Laptop with Qwen4 AD Compact Q4_K_M and Gufo Q4_K_M,
three alternating pairs used a fixed 4096-token code input, 256 greedy
output tokens, window 4, prompt batches of 256, a 1024 MiB host expert
budget and a 6144 MiB VRAM reserve. Median generation rose from 145.24
to 169.48 tokens/s. Median prompt throughput fell from 1017.4 to 977.6.
All six outputs matched the saved greedy IDs. Estimated median time for
input and output together fell from 5.81 to 5.70 seconds, excluding load.
One pair was slower overall. The first run had slower prompt reads.

### CUDA verifier experiments

All three switches default to off. Set them before starting the process.
They keep the proposal policy and target vocabulary unchanged.

- `STRATA_VERIFY_Q8=1` distributes the final column reductions across
  four warps for eligible exact Q8_0 projections with 2–8 columns and
  input width divisible by 1024. This includes paired projections.
  The dispatch is process-wide and can also affect the drafter.
- `STRATA_VERIFY_ROUTES=1` groups Qwen4 routes for 3–8 rows using
  bit masks over the eight bits of the expert ID. Equal IDs retain slot
  order. Runs still split after four entries. Use this flag with
  `qwen4_cells_test --routes` to compare against stable CPU grouping.
- `STRATA_VERIFY_EXPERTS=1` specializes grouped gate/up (Q4_K, Q5_K)
  and down (Q5_K, Q6_K where built) for 2048 by 512 experts with at
  most 64 group slots. Other models matching the layout can use it too.

For paired measurements use the same binary and inputs with all switches
unset as control. Compare generated IDs, acceptance and decode throughput.
`STRATA_DF2_TIMING=1` reports host intervals by window width. These
intervals can include pending GPU work and cover only the logged rounds.

### Learned first-position selector (CUDA experiment)

Set `STRATA_DF2_RANK=/path/to/rank.df2` to rerank the four highest
Gufo selector scores for the first proposed token. The file is ASCII
`DF2R1` followed by 20 finite coefficients in the order used by
`rank_first` in `qwen4_ops.cu`. No weights are bundled. Leave the
variable unset for ordinary auto8. Joint selection and tree8 cannot
use this experiment.

The CUDA selector adds a linear correction to each score relative to
the original winner. Features use the head and selector scores, ranks,
token ID, anchor equality and presence in the next parallel shortlist.
Later positions condition on the new winner. Auto8 receives that
token's original selector probability. Target verification is unchanged.
The graph reads the coefficients from device memory. There is no new
kernel launch or host round trip. With ordinary top-K tracing off,
`DF2_RANK_STATS` reports calls and changed first choices on teardown.

For training, unset the model and set `STRATA_DF2_RANK_TRACE=1`.
Each stderr line starts with `DF2_RANK position anchor chosen`, then
four groups of token ID and 20 features in original selector rank order.
With a fresh greedy prompt of N IDs, check that output[position - N]
is the anchor. The next output ID labels the candidates. Drop terminal
anchors without a label. Traces expose tokens and add logging overhead.
Keep them private and disable tracing for speed measurements.

The companion research script `tools/dflash2/scripts/train_rank.py`
fits regularized conditional softmax weights on covered rows and reports
first-position accuracy on all labeled rows. Split by prompt and keep
speed benchmarks separate. First-position accuracy, aggregate accepted
draft tokens and wall throughput measure different things.

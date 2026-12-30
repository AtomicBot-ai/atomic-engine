# NemoChonk Nano

## Apple Silicon (experimental)

The Metal text worker uses the same AtomicChat IQ2_M GGUF as CUDA.
The weights take 32.33 GiB on disk. The worker maps the file into unified
memory and reads only the requested embedding rows. On machines with less
space for weights, it stages the selected experts of some layers for each
batch. This adds copying and can reduce speed.

Run the native worker from the Mac archive with its `metal/` directory
beside the executable. No Python process is required by the worker.

```sh
./strata-poly --serve --model NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf --auto
```

This starts a text worker on stdin and stdout. Wait for `READY` with the
allocated context size. Send the full token IDs on each `GEN` line as
described [below](#keeping-the-weights-in-memory). The client supplies
the chat template, including reasoning effort. Auto enables a single
conversation cache and chooses between ordinary decoding, prompt lookup
and a local TensorFold DFlash2 tree. The startup plan goes to stderr.

Auto uses the GGUF context, Metal working set, wired and compressed memory.
It budgets at most three fifths of unified memory for the Metal working
set to leave space for macOS and pageable weights. It also accounts for
the conversation checkpoint and draft cache. Use `--context-cap N` to
request a smaller maximum or `--max-context 32768` for a fixed 32K window.
The prompt and answer must fit together. Metal processes up to eight
tokens per tile. The first request includes shader compilation and file page
faults. Each attention layer selects 2,048 positions per query once the
prompt exceeds that length.

To build from source, set `METAL_CPP_DIR` to the directory containing
`Metal/Metal.hpp` and run these commands from the repository root.

```sh
cmake -S engine/metal -B build-nano-metal -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR="$METAL_CPP_DIR" -DSTRATA_METAL_POLY=ON -DSTRATA_POLY_NEMOCHONK=ON
cmake --build build-nano-metal --target strata-poly
```

### Interactive chat on Metal

For a terminal chat, the optional source helper requires Python with `regex`.

```sh
python3 terminal/tools/nemochonk.py --chat --auto --engine build-nano-metal/strata-poly --model NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf --effort low --max-new 2048
```

Enter one message per line. The helper sends the model's native
`reasoning_effort` setting and streams only the answer to stdout. Use
`/effort low`, `/effort high` or `/effort max` to change it for the next
request. The setting controls the model's behavior, with no fixed token
count per level. Auto [reserves space for the answer](#reserving-space-for-the-answer). Without
`--max-new`, interactive chat allows the remaining context per request.

* Press Ctrl-C during generation or prompt processing to stop. The helper
  reads through the final `DONE` before accepting another line. A few tokens
  from an in-flight draft block can still arrive. They count toward the
  continuation. Leave room in the context for the rest of the answer.
* Use `/continue` after a stop or a length cutoff. This resends the original
  prompt and all generated token IDs, including unfinished reasoning.
  If reasoning is still open, `/answer` explicitly closes it before decoding.
  Cutting reasoning short can affect the answer. When the context is full,
  the helper discards the incomplete turn.
* A new message or effort change discards the interrupted turn. Completed
  turns keep only user text and the visible answer. Use `/reset` to forget
  the conversation and invalidate the worker cache. Use `/quit` to exit.

Auto enables caching in serve mode. Pass `--no-chat-cache` to the native
worker to turn it off, or use `--chat-cache` in manual serve mode. The cache
belongs to one conversation in one process. It keeps the live generation
state and a checkpoint at the last complete prompt tile. Replaying a
partial tile keeps the same batch boundaries as a fresh prompt. Attention
and sparse index rows remain in place. The checkpoint copies recurrent
state, convolution history, the last readout and any active draft rings.
The memory planner reserves space for these copies. No files are saved.

The protocol still takes full prompts. The worker compares token IDs
before reuse. A miss starts a fresh prompt. `RESUME` reports the number
of reused tokens. In `DONE`, fields 8 and 14 (counting `DONE` as 0) give
reused and newly processed prompt tokens. Send `CLEAR` between requests
and wait for `CLEARED` to invalidate both saved positions. Use separate
workers for independent clients. Sampling starts a new random stream per
request. The chat helper uses greedy generation.

### Drafting on Metal

Auto looks for `dflash2/model.safetensors` beside the GGUF. For a split
model it also checks the parent of the shard directory. It only accepts
the pinned TensorFold file after checking its size and SHA-256. It never
downloads weights. With no valid file, Auto can still use prompt lookup.

Auto skips the local drafter if it would force extra expert layers out
of GPU memory or prevent the requested context from fitting. Otherwise
it packs the draft matrices as Q4_0 and verifies a tree with up to three
candidates by default. An explicit `--dflash2 PATH` overrides discovery
and the comparison with the lookup plan. Only pass trusted files.
Use `--no-draft` for ordinary decoding or `--lookup 3` for manual lookup.

For greedy requests, Auto measures time per emitted token including
rejected candidates and verification. After eight ordinary steps it
samples each available method for four rounds. A method needs a 3%
advantage over ordinary decoding to keep running. When DFlash2 loses,
the worker stops capturing draft rows. Continuations can still reuse
the target state. A new prompt can restore a complete draft checkpoint.

For a fixed DFlash2 comparison, omit `--auto`, set `--prefill-batch 8`
and choose the same `--max-context` as the control. Greedy decoding
checks a chain by default. Sampling uses ordinary decoding.

In manual mode, add `--draft-tree` to `--dflash2 PATH` to try alternatives.
`--draft-tokens 3` allows up to three candidates in total, including
siblings. The maximum is four. Following the
[TensorFold tree walk](https://github.com/ashhart/TensorFold/blob/13d3a9e43cb13ebed10aa822d488c381b79d1172/zig/kernels/metal/nemochonk/dflash2.metal#L491-L597),
the worker expands the most probable paths and skips continuations
below 1% cumulative probability. Each candidate sees the prompt and
its own ancestors. Only the chosen path enters the cache.

For a fixed tree run, divide `accepted` by `proposed` to count the share
of verified proposals that matched. `branches` counts extra children and
`side_hits` counts those accepted. Compare output tokens per second too.
An extra branch may save a round even if most candidates are rejected.

If memory is tight, set `STRATA_NANO_METAL_WORKING_SET_MIB` to a positive
integer to lower the worker's planning budget in MiB. This may stage more
expert layers. The operating system's memory limits still apply.
Metal does not support CUDA tuning options, Q4_K_M or MXFP4_MOE.
A window that fits memory does not guarantee accurate retrieval.

The Metal worker uses the Nano drafter's
[`block_readout` configuration](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/blob/58774b4a72a121a0ed1dfdb33de1504649b11a3f/config.json).
After blocks 0, 10, 19 and 29 it takes the normalized input of the next
block. After block 39 it takes the normalized input of the output head.
The draft attention windows follow
[TensorFold Metal](https://github.com/ashhart/TensorFold/blob/13d3a9e43cb13ebed10aa822d488c381b79d1172/zig/src/families/nemochonk/dflash2_config.zig).
The first four layers use 4,096 positions and the last uses 16,384.
These windows only affect proposals. The target still verifies them
using its own context.

In local M4 Max 48 GiB tests with IQ2_M, the worker returned the correct
cargo code from the start of 4K and 32K conversations but added unwanted
text. It repeated a return statement in a code edit and gave full records
when asked for IDs. Matching ordinary Metal tokens checks that verification
preserves the answer. It does not establish task accuracy or CUDA parity.
Keep DFlash2 opt-in and measure it on the intended workload.

## CUDA

Select this experimental text path with `--auto` for Nano or pass
`--nemochonk` first or immediately after `--serve` for manual settings. The Atomic CUDA 13 workflow builds it for Linux
and Windows. Other builds must enable it explicitly. It targets the
[AtomicChat IQ2_M GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/bba6846a4e3ac82f21905d03d70607fab2810fda/NemoChonk-Nano-95B-A7B-Preview-IQ2_M)
of Mistral 5 Nano Preview (95B-A7B). Read the model's
[license](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/blob/bba6846a4e3ac82f21905d03d70607fab2810fda/LICENSE.md)
before use. The single file is 34,709,497,440 bytes. Its SHA-256 is
`c2dd934ffc6a39a110ba631eacce42eba028d86d7238b731d33153f4380ebd02`.

Two larger AtomicChat files use two parts each. Keep both parts of the
same build together and pass the file ending in `-00001-of-00002.gguf` to
`--model`. The engine reads each matrix directly from its part.

* [MXFP4_MOE](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/bba6846a4e3ac82f21905d03d70607fab2810fda/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE)
  is 53.38 GB. It keeps the original MXFP4 experts and uses Q8_0 for the
  embedding and output.
* [Q4_K_M](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/bba6846a4e3ac82f21905d03d70607fab2810fda/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M)
  is 59.05 GB. It uses Q4_K for the embedding and Q6_K for the output.
  The expert matrices use a mix of Q4_K and Q6_K.

The IQ2_S Tensor Core prefill and IQ2_S CPU options do not accelerate these
two builds.

### One question on CUDA

In a CUDA development shell, build from the repository root. Replace the CUDA architecture
with the one for your GPU. The example uses an RTX 4070 Laptop. Use `120-real` for an RTX 5090 Laptop.

```sh
cmake -S engine -B build-nano -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-real -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_POLY=ON -DSTRATA_POLY_NEMOCHONK=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build-nano --target strata-poly
python terminal/tools/nemochonk.py --prefill-batch 256 --engine build-nano/strata-poly.exe --model NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf "What is 2 + 2? Answer with just the number."
```

On Linux omit `.exe`. Python needs `regex`. The helper uses the model's Tekken vocabulary,
sets reasoning effort to `low` and prints the final answer. It allows 256 generated tokens,
including reasoning. Increase `--max-new` if the answer is cut short. The default combined limit
is 2,048 tokens. Use `--max-context 131072` for a fixed 128K window including
the answer. The worker reads the window from the GGUF. The Nano Preview files
declare 1,048,576 tokens. Allocating that window requires enough free memory
and does not guarantee answer quality at that distance.
After the first 2,048 tokens, each attention layer selects 2,048 positions for
each query from its full history. The indexer keeps keys across prompt batches.
The helper sends long lists of token IDs over standard input.

The eight attention layers store 20 KiB per token for keys, values and
index keys in long windows. That works out to 2.5 GiB at 128K, 5 GiB at
256K and 20 GiB at 1M before weights, workspace and any draft cache.
The indexer scores a group of queries at a time and reuses the same
workspace for the next group. Scoring still scans the entire visible
history, so doubling the prompt can more than double prefill time.

## Automatic settings

For an Atomic CUDA build with Nano enabled, run

```bash
strata-poly --serve --model /path/to/first-shard.gguf --auto
```

This starts a text worker using the line protocol below. For a single question,
add `--auto` to the Python helper command above and omit `--prefill-batch`.
Auto expects a local NemoChonk GGUF. It reads the architecture and expert types
from the GGUF shards. Keep the two shards of split weights together.

The worker estimates memory for weights, recurrent state, attention caches,
prompt batches and optional draft state. It keeps the 1,536 MiB device reserve.
Auto starts at the context length in the GGUF. Use
`--auto --context-cap 262144` on the worker to lower that ceiling. Auto tries
smaller batches and optional draft settings, then halves the window. It
prefers plans that keep all experts on the GPU when possible and preserve
MXFP4 prefill within the 24 GiB host pin budget. Check
`READY <context> stop` for the combined input and output limit. Explicit
`--max-context` and `--prefill-batch` override those choices. A request that
cannot fit the chosen settings fails. The estimates cannot predict concurrent
allocations by other processes.

On SM80+ with enough host and device memory, Auto uses the MXFP4 prefill
path for MXFP4 experts, with up to 2,048 tokens per batch. The CUDA
[IQ2_M profile](#iq2_m-prefill-and-streaming) can also use 2,048.
Other automatic plans normally use up to 256. Auto enables the IQ2_S kernels when the corresponding expert type
and instructions are present. For supported partial offload, Auto selects
the expert cache and fused AVX2 workers from the available cores, capped at
16. Use `--cpu-experts N` to override the count. Linux considers process
affinity and CPU quotas. `--cpu-adaptive` remains a separate experiment.

For greedy decoding, Auto times ordinary decoding and tries prompt lookup
when at least three tokens match. It looks for the original 1,843,449,008-byte
TensorFold file at `dflash2/model.safetensors` beside the GGUF or one level
above split weights. It only loads that optional file automatically when
the estimated budget also fits all experts. Discovery uses location and size.
Use trusted files and check the digest below. No weights are downloaded.
Pass `--dflash2 PATH` to include a drafter in the trials even with partial
offload. Use `--lookup N` for a fixed lookup policy or `--no-draft` for
ordinary decoding.

After six standard decode tokens, each available method gets up to four
trial rounds before selection by milliseconds per emitted token. A method
must beat the standard average by at least 3% to continue. Only tokens
verified by the target are emitted. Rates reset per request. A loaded
drafter still updates its cache when proposals pause. Sampling uses ordinary
decoding. Inspect `Nano Auto` and `Nano Auto decode` on standard error for
the launch plan and measured costs.

## Faster prompt processing

Both the Python helper and the engine normally accept `--prefill-batch N` from 1 to 256.
The default is 1. Try 256 for longer prompts. If memory is tight, try 64.
This sets how many tokens from one prompt the GPU processes together. The
configured context limit and the number of generated tokens stay the same.

At each layer the engine batches matrix products, keeps the recurrent updates
in token order and groups the routed tokens by expert. Tokens in a group can
share one upload of that expert's weights. Two buffers let the next copy run
while the GPU works on the previous group. The result rows go back into the
original routing order before the weighted sum.

Bigger batches need more scratch space and can displace an expert matrix from
VRAM. One-shot mode caps the allocation at the actual prompt length. With
`--serve`, the engine reserves space for the configured batch at startup.
The first prompt may spend much of its time reading weights from disk.

### Experimental MXFP4_MOE prefill

On a CUDA build for SM80 or newer, `--mx-prefill` enables batches up to 2,048
for MXFP4_MOE. Set `--prefill-batch 2048` to process up to 2,048 tokens per batch.
Longer prompts use multiple batches.

Use this only on a host with spare RAM. At startup the engine reads cold
expert weights directly into page-locked RAM. The operating system cannot
reclaim that memory until the model is unloaded. The engine rejects this
mode if the cold banks exceed 24 GiB. Before each allocation it checks
for an 8 GiB reserve on Windows and Linux, including common Linux container
limits when visible. If the check reports too little space, the remaining
weights stay file-backed. This is a startup check, not a memory guarantee.
Watch the `Nano MX` log for pinned and mapped sizes.

During prompt processing, CUDA selects ten experts per token. The engine
groups rows by expert, starts cold transfers during attention and computes
up to 16 rows per INT8 Tensor Core tile. With `--expert-cache`, some GPU
cache space goes to these early transfers. This can affect decode speed.
For batches of 32 or more, dense Q8_0 products also use Tensor Cores when
available. `STRATA_POLY_Q8_TC=0` disables the dense optimization only.

The prompt kernels change floating-point addition order. Even greedy
answers can change. Omit `--mx-prefill` and use a batch of at most 256
to return to the original path with MX streaming disabled. This option is off by default.

### Experimental MXFP4_MOE streaming

On CUDA, set `POLY_NANO_MX_STREAM=1` in the worker environment and use
`--auto --no-draft`. Auto still prefers the MX prefill path above when it
fits. When all offloaded banks are pinned, the fused CPU path can send
some cache misses directly to the GPU during generation. The engine uses
recent timings to choose how many experts to send. It starts routing before
attention and keeps active experts in the cache across prompt batches.
Look for `Nano MX decode: direct uploads from pinned banks` on standard error.
This path requires a second upload buffer and early transfers. A manual
limit on CPU experts per token or `--cpu-adaptive` disables it.

If MX prefill does not fit, Auto can group up to 4,096 prompt tokens in one batch,
transfer each selected expert once per projection and start copying weights
during attention. Look for `Nano MX streaming` on standard error to confirm
that the worker selected it. Unset the variable to disable it.

With enough free host RAM, the GPU cache can cover parts of every layer.
The [24 GB RTX 4090 run](bench-results/2026-12-28-nemochonk-vast/README.md)
mapped 45,696 MiB of expert weights into the process. File-backed pages can
be evicted under memory pressure. A cold first request can be slower, and
larger batches increase the wait between cancellation checks. The split
between CPU and GPU changes, so check output quality on your workload.

### IQ2_M prefill and streaming

On Windows and Linux, CUDA Auto can stream partially resident IQ2_M experts
in batches of up to 2,048 tokens. It checks IQ bank formats, SM80+ kernels,
wide MMA, RAM and VRAM. Windows also checks local and shared GPU budgets on
WDDM and available commit for the upload slots. Missing WDDM readings keep
the smaller plan. Auto keeps automatic prompt lookup or respects
`--deterministic`. A fixed batch, explicit draft, manual expert placement
or an explicit IQ stream or prefill switch preserves manual planning.
With automatic memory balancing and an optional expert cache, Auto tries a
smaller batch if a wide batch would leave less than one token's routed
expert weights in the estimated budget. When automatic IQ streaming uses
CPU experts and memory balancing, the loader packs each layer's permanent
tensors into one allocation. If that block does not fit, it tries separate
allocations for the layer. This reduces the space lost to driver rounding
on the [tested Windows laptop](bench-results/2026-12-30-nano-windows-cache/).
The IQ loader checks live VRAM again before sizing the cache. With CPU experts the banks share one
allocation and stay fixed during inference. During lookup, the idle worker
can return the second upload buffer and restore it when enough memory
is available. See the
[CUDA memory checks](bench-results/2026-12-30-cuda-memory-auto/).
The kernel requires wide MMA and exact reductions. A larger batch can
delay cancellation. To return to the previous Auto plan, set
`POLY_NANO_IQ_STREAM=0` and leave `POLY_NANO_IQ_PREFILL` unset.

On [one RTX 4090](bench-results/2026-12-30-muse-nano-auto/) the median time
to first token on three fresh 1,024-token prompts fell from 1,241 to 502 ms
in ordinary Auto at 4,096 context. This includes changes to the placement of
experts. Look for `Nano IQ prefill: streamed, exact reductions` in the log.

#### Manual experiments

For the [second round of CUDA measurements](bench-results/2026-12-28-nemochonk-vast/iteration-2/README.md),
we set both `POLY_NANO_IQ_PREFILL=1` and `POLY_NANO_IQ_STREAM=1` in the worker
environment with `--auto --no-draft`. The first switch enables batched Q8_0
projections, grouped expert products and parallel recurrent updates.
It requires wide MMA and the default reduction order. With all experts in
VRAM, this path targets SM89 and Auto can raise the batch to 1,024.
Look for `Nano IQ prefill` on standard error.

For an IQ2_M model that needs partial CPU offload, try
`POLY_NANO_IQ_STREAM=1` with `--auto --no-draft` on CUDA SM80 or newer.
The up projections must use IQ2_S and the down projections must use IQ2_S
or IQ3_S. With enough RAM, Auto can batch up to 2,048 prompt tokens,
transfer each cold expert matrix once per batch and cache experts across
layers. If at least 80% of the weights fit in the remaining VRAM, the
engine keeps whole layers on the GPU and caches parts of the rest. This
lets the GPU choose experts for complete layers during generation.
Look for `Nano IQ streamed` on standard error.
For the tested Nano file, allow 27,888 MiB for the expert weights and
8 GiB of free RAM beyond that. Larger batches can delay cancellation.
Set both variables to zero to use the original batch planner.

### Optional IQ2_S Tensor Cores

Use `--iq2s-tc` with a CUDA build for SM80 or newer. For prompt batches
of at least 32 tokens, the engine groups selections of the same expert.
Groups of five to eight use INT8 Tensor Cores. Smaller groups and other
weight types use the usual CUDA kernels. The two 16-value dot products
retain the IQ2_S integer rounding steps and the order of the final sum.
This flag affects prompt processing only.

On an SM89 build, such as the RTX 4090 build, this also lets the dense
Q8_0 layers process a whole batch in one launch. Auto selects this path
for IQ2_M. It needs at least 32 tokens in a batch and a multiple of eight.
Other batch sizes keep the previous path. Set `STRATA_POLY_WIDE_MMA=0`
to turn off the wide kernels. MX prefill uses its own kernels.

`Nano TC` reports how many IQ2_S projections used Tensor Cores (`grouped`)
out of all IQ2_S projections in those batches (`eligible`). A token can
select several experts. Compare prompt times on the same inputs because
sorting and small groups can outweigh the savings.

### Optional Windows loading

`--async-load` changes how expert weights are read on Windows. When
available RAM is smaller than the file, the loader reads up to eight
4 MiB chunks concurrently into pinned RAM for GPU uploads. It waits for
each copy before reusing its buffer. This uses 32 MiB of pinned memory
in place of the usual 8 MiB host buffer.

When the file fits and available RAM covers the mapped expert banks plus
4 GiB, a background thread asks Windows to prefetch those banks in layer
order. It checks free memory between requests and stops before reaching
the reserve. The log shows bytes submitted to Windows. Pages can still
fault on first use. Measure both startup to `READY` and the time to the
first token. Starting a new process leaves the OS file cache intact.

## Keeping the weights in memory

Use `strata-poly --serve --nemochonk --model PATH --prefill-batch 256` for the text line protocol. Wait for
`READY 2048 stop` (or the configured context length), send `GEN 256 temperature=0 ID,ID,...` with the full prompt, and read
`T` token IDs up to `DONE`. The raw IDs include reasoning. Send `QUIT` to exit.
Only one request runs at a time. By default each new prompt resets the
recurrent state and overwrites the attention cache. To cancel, send `STOP`
on a line of its own. The worker checks between prompt batches and decode
rounds. Wait for `DONE` with finish
reason `cancel` before starting the next turn. Cancellation during prefill can
produce zero tokens. Prefix reuse requires the Metal chat cache described
above. There is no vision or automatic setup registration.

## Reserving space for the answer

On CUDA and Metal, start the Nano worker with `--auto` to leave space for
a final answer. The worker calculates the reserve from each request's output
limit, including on continuations. The allocated context size does not set
the reserve.

```sh
strata-poly --serve --model /path/to/first-shard.gguf --auto
```

If reasoning is still open when only a quarter of the output slots remain
(rounded down), the worker emits `[/THINK]`. That marker uses the first of
those slots. For example, with `GEN 512` the model can generate 384 tokens
normally, then the worker closes open reasoning in slot 385. The final 127
slots include any end-of-sequence token. Auto leaves requests under eight
tokens alone because a quarter cannot hold both the marker and an answer.

Keep the marker in the streamed token history when resuming the same answer.
It counts towards the limit and the token count in `DONE`. If the model
already closed the block, generation continues normally.

Both the native worker and the Python helper accept `--answer-reserve N` to
choose a fixed number of tokens after the marker. This overrides Auto.
It shrinks if necessary to leave one initial token and the marker. Requests
under three tokens cannot use a fixed reserve. Use `--answer-reserve 0` to
disable the reserve. It is also off by default without `--auto`. A forced
close can affect accuracy. The reserve cannot guarantee a complete or
correct answer.

## Continuing an answer

To resume, send the original prompt and every token already received,
including the complete reasoning block. Replacing it with a summary changes
what the model sees. Save the raw tokens separately from the visible answer.

When a greedy Auto request resumes text after `[/THINK]`, the worker checks
for short repeated sentences and echoes of the last instruction sentence.
It can hold up to 16 tokens at a sentence boundary. On a match, it stops
before the copy, logs the number of held tokens and reports `stop` without
adding an EOS token. `DONE` counts only streamed tokens. If part of the
lookahead is discarded, Metal clears its conversation cache for safety.

This heuristic can stop early, especially when quoting. Pass
`--no-echo-guard` to the native worker for exact repetitions. Schema
requests, non-greedy decoding and new turns bypass the check. It cannot
detect every paraphrase or guarantee a particular number of sentences.

## JSON output with the Nano worker

The native text worker accepts the same XGrammar frames as the other
strata-poly workers. The vocabulary and compiler load on the first
`GCOMP`. Each constrained request uses its own matcher. Ordinary requests
continue to use the configured decoder. To constrain just the answer,
use the Nano thinking markers with `gtrig=34:35`.

For example, after `READY`, a Python client with binary pipes can request
an array of three integers. Here `ids` contains the complete chat prompt
up to and including `[/INST]`.

```python
schema = b'{"type":"array","items":{"type":"integer"},"minItems":3,"maxItems":3}'
worker.stdin.write(f"GCOMP numbers json_schema 1 {len(schema)}\n".encode() + schema)
worker.stdin.flush()
status = worker.stdout.readline()
if not status.startswith(b"GCOMP_OK numbers "):
    raise RuntimeError(status)
prompt = ",".join(map(str, ids))
worker.stdin.write(f"GEN 512 temperature=0 grammar=numbers gtrig=34:35 {prompt}\n".encode())
worker.stdin.flush()
```

Read token frames through `DONE` as usual. If the prompt already ends in
the first token of the answer, for example an opening bracket, use
`grammar=numbers greplay=1` instead. Replay counts token IDs, not bytes.
Keep the full prompt and pass only the length of the existing answer suffix.
A replay that conflicts with the schema returns an error before generation.

Constrained requests use one target token at a time so that every token
is checked against the schema. They can be slower than Auto. A schema
controls the form of the answer. Check the values separately, and check
the finish reason before parsing a response cut short by a limit or STOP.
Set `STRATA_POLY_GRAMMAR=0` to disable schema compilation.

### Known fields in long arrays

A length and an item type still allow duplicates and skipped values.
If the application knows some positions, send standard JSON Schema
`prefixItems` with `const` for those positions. Leave every value that must
be extracted as an integer slot. No new worker flag is needed.

For example, to extract two integers and then list 40 through 69, the
client can specify just the start of the sequence. With `terminal/tools`
on the Python path, use this payload in the same `GCOMP` frame.

```python
import json
from nemochonk_schema import integer_array_schema

schema = json.dumps(integer_array_schema(32, {2: 40, 3: 41})).encode()
```

Indices start at zero. This constrains only two values. Validate the
remaining sequence after decoding. If every value in the range is mandatory,
use `{i + 2: value for i, value in enumerate(range(40, 70))}` instead.
The client supplies these constraints. The worker does not infer a range
from prose. Keep the serialized payload within the 512 KiB frame limit.

## Optional decoding modes

The helper and the engine accept either of the following options for greedy generation.

* `--lookup 3` looks for the longest repeated suffix of 3 to 16 tokens in the
  prompt and output. It proposes tokens that followed the previous occurrence.
  Try this when editing text that should stay mostly unchanged.
* `--dflash2 PATH` takes the
  [TensorFold model.safetensors](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f)
  file, also available in the
  [AtomicChat dflash2 folder](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/2c976a2ae843a4847bb681f62ece2e378c495f6e/dflash2),
  with SHA-256 `7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1`.
  The loader converts the draft matrices to Q4_0. The selector keeps its BF16
  tables in system RAM. The draft model shares the target embedding and output
  weights. Extra GPU memory for the draft model and rollback can displace experts.

Both use a single chain of up to three suggestions by default. Set
`--draft-tokens N` to choose 1 to 4. The main model checks the suggestions
together and restores recurrent state at the first mismatch. Sampling falls
back to the usual single-token path. The engine reports proposed and accepted
token counts on standard error and in the two fields after the finish reason
in `DONE` (accepted first, then proposed). Compare decode time as well as acceptance.

With DFlash2, two experimental options can be combined.

* `--draft-tree` spends the same token budget on a chain or on alternatives.
  It ranks candidates by cumulative probability within the top 32 at each
  step. The target checks each token with its own ancestors. Only the path
  matching greedy generation enters the next step. The log counts edges
  that skip a row in `branches` and accepted ones in `side_hits`.
* `--draft-adaptive` starts with the requested budget. A miss removes one
  slot and a hit restores one, within the range from 1 to the requested
  budget. After two consecutive misses the engine skips drafting for eight
  steps, then tries one suggestion. This resets for each request. The
  drafter stays loaded and still updates its context during the pause.

`--gpu-pick` selects the top 32 scores on CUDA for each position. The CPU
uses the best token for greedy generation and verification. For DFlash2
it applies the selector to the shortlist. Lower token IDs win ties in
the CUDA shortlist, so draft proposals at the cutoff can change. Sampling
still uses the full output on the CPU. This option also works with lookup
or without a drafter. All three options are off by default.

Two independent options change how weights reach the GPU. `--expert-cache`
uses part of the expert budget to keep frequently selected experts from
different layers in VRAM. `--stage-decode` groups uploads through pinned host
memory even for one token. The extra CPU copies can slow generation. All
four modes are off by default.

## Computing cold experts on the CPU

Add `--cpu-experts 16` to the helper or the engine to use 16 CPU threads
including the calling thread. This optional mode requires an x86 CUDA build
with AVX2, FMA and F16C. The range is 1 to 64. Omit the option for GPU-only
expert computation.

The option enables the expert cache. Prompt processing fills it on the GPU.
By default the cache keeps that set of weights until the next prompt.
For IQ2_S, IQ3_S, MXFP4, Q4_K and Q6_K matrices outside fully resident banks,
the GPU computes
cache hits while CPU workers read misses directly from the GGUF. The GPU
still quantizes the input to each projection, applies the activation and
combines the rows in their original routing order. Other formats keep the
existing GPU path. This mode also runs during speculative verification.

With `--cpu-limit 4`, at most four of the ten selected experts per projection
run on the CPU during single-token decode. Further misses upload to the GPU
while the CPU works. The range is 1 to 10. The default sends all misses to
the CPU. Multi-token verification keeps all misses on the CPU so that
several tokens can share a weight read.

The `Nano split` line reports the number of CPU and cached GPU projections in
partially resident banks. `uploaded` counts extra projections sent to the GPU
under the limit or adaptive mode. `mixed` counts projections with work on both devices.
These counts include proposals that were later rejected. They exclude prompt work
and fully resident banks. Compare with `--expert-cache` alone on the same
prompts. The CPU exchanges activations and results with the GPU twice per
routed layer with misses in both projections, which can outweigh the savings.

### Keeping intermediate activations on the CPU

Add `--cpu-fused` to `--cpu-experts 16` to try one exchange per routed layer.
The GPU sends the router scores and quantized input together. An expert
with both matrices on the GPU stays there. For a miss, the CPU computes
both projections, applies the squared positive part of `16 * tanh(x / 16)`
and quantizes the intermediate values to Q8_1 in groups of 32. Only the
final output rows return to the GPU for the weighted sum. This also applies
when just one matrix is missing. The optional CPU limit still applies.

This mode supports IQ2_S up weights with IQ2_S or IQ3_S down weights.
It also supports pairs of MXFP4 matrices and Q4_K up weights with Q4_K or
Q6_K down weights.
Other formats keep the previous path. Prompt processing stays on CUDA.
`fused_layers` counts calls to the new path during generation, including
speculative verification. CPU and CUDA math can round differently near a
quantization boundary, so compare generated tokens as well as speed.

Add `--profile-nano` to a fused CPU run for two per-request wall times.
`wait_ms` measures the existing wait for CUDA to finish the packed router
and activation copy, including outstanding work on that stream. `cold_ms`
measures CPU computation of the two cold projections and the operations
between them, including any page faults. It can overlap GPU computation.
These timings cover fused layers only.

### Adaptive expert placement

Add `--cpu-adaptive` to `--cpu-experts N --cpu-fused` to let the engine try
different splits during single-token decode. Leave out `--cpu-limit`.
The engine compares keeping eligible misses on the CPU, uploading all of them,
and up to two intermediate splits. It measures elapsed time through the
next CPU router sync, including other work in between. No extra sync is
needed. It learns separately for each eligible miss count and samples
alternatives. It keeps those timings across requests in the same process.

On Windows, when RAM is too low to hold the GGUF and the loader switches
to buffered uploads, a first use can stall on disk. In that case the CPU
handles misses until the expert has a recent use or enough prompt hits.
Each decode step multiplies previous counts by 15/16. A score of at least
0.5 before adding the current hit makes an expert eligible for upload.

The CPU works on its share while the GPU receives missing weights through
a pinned host buffer (about 26 MiB for this GGUF). Frequently selected
experts get first choice of the uploads. The cache keeps an uploaded
matrix if a slot is free or it can replace a less frequently selected
matrix outside the current selection. Prefill and multi-token verification
keep their previous scheduling. When both matrices of a layer are fully
resident, the GPU picks the top ten experts without a host round trip.

`Nano adaptive` counts layers with misses. `cpu_only`, `split` and
`gpu_only` describe where the misses ran. Cache hits still run on the GPU.
`retained` counts uploaded matrices admitted to the cache, including
replacements. `Nano GPU routes` counts fully resident selections.
The scheduler uses elapsed times, so two runs can make different placement
decisions. Check token parity and speed on the intended hardware.

### Optional IQ2_S CPU kernels

With `--cpu-experts N --cpu-fused`, try either or both of these flags.

* `--cpu-vnni` uses AVX-VNNI byte dot products for CPU IQ2_S up and down
  projections. It requires a build and processor with AVX-VNNI. The engine
  checks this before running the kernel. Omit the flag for AVX2.
* `--cpu-skip-zero` checks the quantized input to each CPU IQ2_S down
  projection. It skips a codebook lookup only when all eight codes are
  zero across every token sharing that expert in this step. It uses no
  magnitude threshold. Checking the mask can cost more than it saves.

Both preserve the existing integer scaling and floating-point reduction order.
The `Nano IQ2_S` line reports output rows processed with VNNI (`vnni_rows`)
and the number of skipped and inspected eight-code groups (`skipped8` and
`total8`). The mask is reused across output rows, so the fraction skipped
does not estimate the fraction of total generation time saved.

For the focused arithmetic check, run `poly_cpu_iq_q81_test --nano-iq2s`
on an AVX-VNNI host. It checks both Nano widths, one to five activation
rows and all 16 masks against the single-row AVX2 result.

The [llama.cpp model graph](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/src/models/nemochonk.cpp)
is the math reference. This implementation uses Strata's GGUF reader and CUDA matrix kernels.
The shared matrices stay on the GPU. The engine budgets 1,536 MiB of free VRAM and places
whole expert matrices in the remaining space. For matrices left in the mapped file it copies
only the ten selected experts per layer per token. This can cause disk reads on a cold start.
On Windows, when available RAM is smaller than the model file, the loader uses an 8 MiB
buffer to upload GPU-resident expert matrices. This limits RAM use during loading.

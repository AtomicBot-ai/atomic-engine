# Muse Glimmer 1.5 30B on eight devices, 28 December 2026

**For the selected Auto settings, start with the [500-token comparison](MATRIX.md) and [worker logs](WORKER.md).**
The medians below describe the earlier three-prompt study, before the last
CUDA and Metal tuning changes. The 3070 median below uses the original
two-layer streaming plan. The single-request table includes early transfers.

We used [Magnitude's benchmark format](https://magnitude.dev/benchmarks)
as a guide and chose three BigCodeBench prompts of our own. All engines ran
locally on the same devices. Each cell is the median of three requests in
tokens per second. Bold marks the highest observed rate on that device.
Small differences may be noise. See the [ten short prompts](SHORT.md)
for the earlier Mac workload and a breakdown of time per step. The
[larger windows](CONTEXT.md) use 8,192 and 32,000 input tokens.
The [subsequent CUDA experiments](CUDA.md) compare paired FFN outputs,
graph replay and 16-position verification on two individual prompts.
The [cross-engine table](MATRIX.md) shows both rates together for
individual requests, with the CUDA variants listed separately.

## Generating the answer

| Hardware | atomic-engine Auto | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 · 32 GB | 154.39 | 138.15 | 127.14 | 179.73 | **231.92** |
| RTX 4090 · 24 GB | **126.88** | 122.36 | 78.41 | 118.32 | — |
| RTX 3090 · 24 GB | 63.61 | 61.23 | 61.60 | **80.23** | — |
| RTX 5060 Ti · 16 GB | 51.81 | 41.30 | 34.03 | 64.01 | **88.67** |
| RTX 3070 · 8 GB | 25.21 | **33.74** | 1.26 | 28.16 | — |
| RTX 3060 · 12 GB | 26.07 | 20.10 | 19.44 | **32.59** | — |
| NVIDIA GB10 · 128 GB shared | 51.32 | 42.06 | 29.48 | 51.11 | **61.94** |
| M4 Max · 48 GiB shared | **38.04** | 9.06 | 11.55 | 31.36 | — |

## Reading the prompt

| Hardware | atomic-engine Auto | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 · 32 GB | 3,299.27 | 4,001.77 | **10,889.12** | 3,688.22 | 4,686.19 |
| RTX 4090 · 24 GB | 2,419.50 | 3,132.99 | **4,019.84** | 2,599.76 | — |
| RTX 3090 · 24 GB | 1,069.66 | 1,549.60 | **1,682.29** | 1,191.42 | — |
| RTX 5060 Ti · 16 GB | 844.45 | 1,105.08 | **2,538.60** | 874.96 | 1,326.62 |
| RTX 3070 · 8 GB | 278.35 | **909.91** | 8.04 | 724.45 | — |
| RTX 3060 · 12 GB | 361.15 | **541.45** | 320.69 | 421.99 | — |
| NVIDIA GB10 · 128 GB shared | 802.60 | 1,139.05 | **1,618.18** | 968.75 | 1,289.07 |
| M4 Max · 48 GiB shared | **201.24** | 174.76 | 162.43 | 188.29 | — |

[Summary CSV](results.csv) · [Individual requests](requests.csv) ·
[Auto experiments and memory](auto.csv) · [DFlash2 rounds](rounds.csv)

The atomic-engine column uses the selected Auto profiles. The 3060 and
3070 use MUSERP01. On the 8 GiB 3070 the target directory had no draft
model. The other devices use DFlash2. These are the measurements for each profile
from the tuning runs. We did not run the entire comparison again on
one final revision. The CSV files retain both CUDA profiles where tested.
Basalt only supports [Blackwell in this set](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/platforms.md).
Strata completed two RTX 3070 requests before a timeout. Task 885 ran in a second process with the same settings and a fresh 32-token warm-up.

## What changed in Auto

The Linux RC1 policy checked for an RTX 3070 by name. The source build adds
the six other tested GPUs for the 7.46 GB GSQ-RCO model. It still checks
tensor layout, context, requested placement and free memory. The results
come from candidate builds based on PR 27 at `af18b8017`. The combined
build restricts the candidates to the selected devices. We checked the
combined DFlash2 kernel dispatch on task 760 on the 4090, 5090 and GB10.
With both networks installed, the revised worker loaded MUSERP01 on
the 3060 and the DFlash2 tree on the 3090, 5060 Ti and 5090.

* On the 8 GiB 3070, 7,679 MiB was free after CUDA initialization. The
  full target with the required reserve needed about 7,730 MiB. The first
  Auto run dropped to 31 GPU FFNs and lost the selector. The revised plan
  kept 50 FFNs on the GPU, uploaded two from pinned RAM and kept the
  768 MiB reserve. Decode rose from 4.35 to 25.21 tokens/s. Median prompt
  plus generation time fell from 161.40 to 32.67 seconds. The old harness
  flagged 50/52 after all replies completed because it expected 52/52.
  We checked the new placement, learned selector and replies in those logs.
* A 512-token prompt batch raised 5090 prefill from 2,353.71 to 3,337.68.
  The 3090 and 4090 traded slightly slower generation for shorter total
  request times. The 3060 kept 128 because total time barely changed.
  Larger batches can change output IDs. Adaptive repetition scoring on
  the 3090 and 5090 changed decode by less than 3% and remains experimental.
* When the optional assistant and selector are present, the Linux source
  build can select the DFlash2 tree. We selected the default profile
  using [both short and long prompts](SHORT.md). With
  both networks installed only the 3060 of these six prefers repetition.
  To reproduce the repetition profile, keep the target without the
  assistant. For DFlash2, put the assistant beside the target and
  install `selector.bin` in the worker's `muse-assets` folder. Leave
  out `muse-rep.bin` to select DFlash2 on the 3060.
* All CUDA builds had native code for the installed GPU (SM 86, 89, 120
  or 121). Packing the eight-row DFlash2 verification and combining RMS
  normalization with Q8_1 quantization raised generation from 96.13 to
  110.05 tokens/s on the 4090 and from 108.51 to 126.57 on the 5090.
  Changing the IQ2_XXS block size from two warps to one on the 4090
  and eight on the 5090 measured 111.84 and 128.04. The last 1–2% is
  tentative. All three requests had the same proposal and acceptance counts.
  On the 5060 Ti, eight warps raised DFlash2 decode from 47.01 to
  48.47 tokens/s. Median total request time fell from 14.88 to
  14.56 seconds. Short-window kernels keep two warps. We also tested a sign lookup
  table on the 3090 and 5060 Ti. Both slowed down.
* Sharing prefix keys between four queries raised median generation
  from 111.84 to 126.88 tokens/s on the 4090 and 128.04 to 154.39 on the
  5090. The 4090 matched the old attention scores and values bit for bit
  on six cases covering global and sliding attention, ring wrap and
  branching. The timing comparisons use one pass per build. Clock rates
  were not fixed. A separate 3090 prompt kernel experiment improved
  prompt speed by only 0.90% and is not enabled.
* With the tuned CUDA DFlash2 path the 5090 produced 3.89 tokens per round
  against Magnitude's 2.70. A round took 22.82 versus 14.85 ms.
  We divided total decode time by the number of rounds. atomic-engine offered
  seven candidates per tree call. Magnitude logged its round counts.
  The round totals include all three requests and exclude warm-up.
  The 3060 row in the rounds CSV covers the optional DFlash2 experiment.
  The main table uses the faster overall repetition profile on that GPU.

## Why the Mac rate differs from the short test

The [earlier RC1 comparison](../../MUSE_GLIMMER.md) started at 101.65
tokens/s for ten short mixed prompts of 193–494 tokens with 128 reused.
It averaged 81.06 over 80 replies and reached 62.06 in the final ten.
The recorded GPU clock fell from 1,543 to 900 MHz across those rounds.

The new test read 3,584 tokens each time without reuse. The target accepted
1,047 of 2,807 proposals (37.3%, previously 66.4%). Output after the first
token fell from 5.60 to 3.60 tokens per tree round. A round took 90.99 ms
versus 55.09 ms in the earlier first ten. Dividing all 1,445 decode tokens
by 36.487 seconds gives 39.60 tokens/s. The table reports the median,
38.04. The new run did not record GPU frequency. These observations alone
cannot separate clock speed, prompt content and context length.

We checked the same RC1 binary and both neural assets with the current
Auto command, no prompt reuse and a 500-token limit. On the ten original
short inputs, the median was **109.45 tokens/s**. Counting only the first
128 tokens or up to EOS from the stream gave 103.08 aggregate, close to
the earlier 101.65. At 1,540 MHz the complete replies averaged 5.98
tokens per step and 54.27 ms per step.

Removing just the inserted examples from the three coding prompts left
1,369, 1,260 and 970 input tokens. The median rose to **56.83 tokens/s**.
At 1,376 MHz the mean round took 66.12 ms and yielded 3.64 tokens.
We found no evidence of a missing selector or a launch flag causing the
slowdown. See [group totals](metal.csv), [individual tasks](metal-requests.csv)
and [the 128-token stream comparison](metal-first128.csv).

## How to read the comparison

One sequence, temperature zero, 4,096-token context, no prompt reuse.
Each worker first answered a 161-token warm-up with a 32-token limit.
We excluded setup and warm-up. Then each request had 3,584 input tokens
and a 500-token output limit. The Mac Auto run was interrupted after the
first measured reply. The remaining two used a fresh warm-up. The last
reply stopped at 448 tokens. We used the actual lengths throughout.

Prefill divides input tokens by prompt seconds. Decode divides output
tokens minus one by generation seconds, since the first comes from prefill.
Basalt uses its prompt timer and the elapsed time from first to last
streamed token. The engines differ in timing boundaries, draft weights,
KV formats and output. We did not execute the code or evaluate accuracy.

* **atomic-engine Auto** ran `strata-poly --auto`. The repetition profile
  used the 1,601-parameter `muse-rep.bin` network on CUDA. Its logs on
  all seven GPUs confirm MUSERP01 and IQ2 decode. DFlash2 used `selector.bin` with 1,634 parameters on
  CUDA and Metal. Metal also used 70,659 draft IDs plus recent context.
  The target scores the full vocabulary.
* **[Strata](https://github.com/Niko1221/Strata/releases/tag/v0.2.42)**
  used Glimmer 0.1.94, DFlash2 Q4_0 and automatic placement. On the
  memory-constrained Mac we used `GLIMMER_IQ_REPACK=0` after the default
  run stopped after warm-up.
* **[Magnitude](https://github.com/magnitudedev/magnitude/releases/tag/%40magnitudedev/cli%400.3.56)**
  used Auto and DFlash2 INT4-Q4_K on CUDA. Auto skipped the draft on
  the 3070 for lack of memory. The Mac used DFlash2 Q4_0. The rendered
  templates matched exactly. The server did not expose the input IDs.
* **[Basalt](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/models/museglimmer.md#stq-packs)**
  used the florian862-art STQ-2.00bpw-Attn2.50 pack, INT8 KV, DFlash2
  with spec 16 and lookup 3. Other engines used the same GSQ-RCO
  IQ2_XXS_XS target on NVIDIA and IQ4_XS on the 40-core M4 Max.
* **[llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)**
  used b13368 on CUDA, DFlash2 Q4_0 with up to seven guesses, and
  ngram-mod on the 3070. The Mac ran Homebrew b10809 with DFlash2
  while macOS was using swap.

## Reproduce atomic-engine Auto

Follow the [build and model guide](../../MUSE_GLIMMER.md). Build
`strata-poly` in Release mode with `STRATA_GEOMETRY=q4_lite` for the CUDA
device. Use the original filenames. The Linux hosts used CUDA 13.0.
The Metal binary was RC1 with SHA-256
`7dfa431d81f9dd6ba8fa5dd72e3ca492a7afbaefb9242b3ad92cf49cfe87040b`.

Download the [BigCodeBench train split](https://huggingface.co/datasets/bigcode/bigcodebench/resolve/b74c0d0bf70d2c0bc459be537895cca163007f1a/data/train-00000-of-00001.parquet).
Use DuckDB, Jinja2 and regex. Set `BENCH` to this directory in the checkout,
`IQ4` to the IQ4_XS tokenizer GGUF and `SPLIT` to the Parquet file.
In a fresh folder, set `WORKER` and `MODEL` to the executable and target GGUF.

```sh
python3 "$BENCH/prepare.py" "$IQ4" "$SPLIT"
python3 "$BENCH/bench.py" "$WORKER" "$MODEL"
```

We used tasks 764, 760 and 885 in order. Each prompt includes a prefix
of examples from tasks 0–15. The last example can be cut. We froze the
chat template date and selected low reasoning effort. The SHA-256 of
`inputs.json` is `ec7eded4c880554994a3e74b27ac3eebd78f9fdaad62094b02268bd65c84995c`.
Copy it to each machine. The harness writes the token stream, stderr
and per-request JSON in the current folder.

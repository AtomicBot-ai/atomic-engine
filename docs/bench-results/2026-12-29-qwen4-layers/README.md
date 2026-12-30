# Qwen4-35B-A3B CUDA prefill stages on RTX 4070 Laptop

## Automatic expert placement

One timeline per length. Each row partitions the main stream in seconds. GDN is the recurrent attention
block. The attention column covers the dense and sparse attention blocks. Both include projections.

| Tokens | Main stream | MoE | GDN | Attention | Other | MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 4.002 | 1.765 | 0.663 | 0.369 | 1.146 | 0.059 |
| 32768 | 15.559 | 6.050 | 2.690 | 2.031 | 4.556 | 0.232 |

At 32K, the routed gate/up and down products took 4.44 s. The router took 0.107 s and exposed expert staging 0.360 s.
The input and output projections took 2.20 s of GDN. In attention, sparse reads and weighted sums took 1.20 s,
scoring and selection 0.12 s. Two preparation intervals before attention and before MoE accounted for 4.24 s
of Other. They include gated residual mixing, normalization and some input handling.

## Fixed set of 3000 experts

A is the baseline. T groups staged experts by row count (up to 32, 33–64, above 64),
equivalent to setting `STRATA_POLY_STAGED_TILES=32,64`. W disables QSA block union
(`STRATA_POLY_QSA_UNION=0`). Each change was tested on its own.

On the 32K event timeline T reduced staged gate/up and down products from 3.085 to 2.777 s.
W increased sparse attention from 1.238 to 1.391 s. The ordinary union policy already switches to
the warp path past 16K. These comparisons use a different cache than automatic placement above.

Median time to the first token with the event timeline disabled. Each cell has three observations at 8K
or two at 32K. Within each length we varied the order. The 8K ranges for A and T overlap.

| Input | A, baseline | T, staged groups | W, union off |
| ---: | ---: | ---: | ---: |
| 8192 | 4.109 s | 4.042 s | 4.210 s |
| 32768 | 15.432 s | 15.179 s | 15.612 s |

T saved about 1.6% at both lengths. The 248320 first-token logits matched A bit for bit at both lengths.
W changed the logits. All three produced the same eight greedy tokens for each prompt.
These are short comparisons on a single laptop with fixed placement. Other inputs, automatic placement
and sustained generation can change the trade-off.

## Preparing the inputs for attention and MoE

A second [benchmark patch](fusion.patch) splits the preparation intervals on the same fixed cache at 8K.
It reserves equal scratch space for A and F. F uses the existing BF16 fused up projection and stream mean.
A keeps separate operations. The two normalization intervals also include the down and injection projections
and activation on this path. Together they took 654 ms in A.

The up projection and mean took 339 ms in A and 221 ms in F. Across two observations each,
median first-token latency fell from 4.105 to 3.996 s. The first logits changed (maximum absolute
difference 2.18, total variation 0.00000392). The eight greedy tokens still matched.
We did not evaluate response quality or combine F with staged groups.

Forcing Ada tile selection in a separate process with the same cache gave a median of 4.0995 s
over two 8K observations. This was within 0.2% of A, with identical first logits.

## Measurement

Same [Legion, AD-IQ2_XS model, synthetic prompts and build](../2026-12-29-qwen4-pcie/) as the PCIe run.
Windows 11 Pro, RTX 4070 Laptop 8 GiB, i7-14700HX, 64 GB RAM, driver 621.47, CUDA 13.1.
Based on atomic-engine `b563bd21f` with the PCIe diagnostic plus [profile.patch](profile.patch).
Context 33792, FP16 KV, prompt batch 1024, MTP enabled, no prefix reuse.
Each process warmed up with 256 tokens. Consecutive requests of the same size had a short unrelated request between them.

Lowercase cases record adjacent CUDA events on the main compute stream from the first pack's input wait
through the last pack. The report reads the events after the existing end-of-read synchronization.
This measures elapsed intervals, including stalls. It excludes embedding preparation and the separate final input token.
Concurrent work on copy streams can overlap. A CPU wait for routing can include earlier GPU work.
Adding these times to the main stream would count some work twice.

* `moe` covers routing, shared experts, host delay visible after shared work, tables, quantization,
  cached and staged expert products, activation, exposed staging time and reduction.
* `gdn` includes the recurrent block's input and output projections. `attn` includes projections, KV stores,
  dense attention, QSA scoring, top-k and sparse attention. `draft` groups the MTP pass separately.
* `other` includes residual waits, per-layer embeddings, normalization, residual updates and pack boundaries.
  Buckets 0–3 group packs by their starting position in units of 8192 tokens.

Uppercase cases omit CUDA timing events. First-token latency runs from the GEN write to the first T line.
The harness saves the first logits after that line. Each comparison uses the first baseline of the same size
in the same process. Total variation is half the sum of absolute differences between softmax probabilities
at temperature 1. Generation itself is greedy. This check covers the first distribution and eight token IDs.

## Reproduction

Use a disposable checkout with the PCIe diagnostic. Apply the patch only for this single-GPU CUDA benchmark.
Build `strata-poly` in build/ with the [PCIe run settings](../2026-12-29-qwen4-pcie/), including the expert profile.
Use a clean Windows shell with the CUDA runtime on PATH, QWEN4_GGUF set and Python 3.10 or later.

```powershell
$bench = 'docs/bench-results/2026-12-29-qwen4-layers'
git apply "$bench/profile.patch"
cmake --build build --target strata-poly
python "$bench/bench.py" normal auto a8 a32
python "$bench/bench.py" fixed 3000 a32 t32 w32 A8 T8 W8 T8 W8 A8 W8 A8 T8 A32 T32 W32 W32 T32 A32
git apply "$bench/fusion.patch"
cmake --build build --target strata-poly
$env:STRATA_POLY_HC_UP_FUSED = '1'
python "$bench/bench.py" hc 3000 a8 f8 A8 F8 F8 A8
$env:STRATA_I8M_ADA_TILES = '1'
python "$bench/bench.py" ada 3000 a8 A8 A8
python "$bench/summarize.py" normal fixed hc ada
```

[Results](results.csv) include prompt hashes, output IDs, timing and first-logit comparisons.
[Events](events.csv) lists each stage per bucket. [Selected stderr lines](stderr.txt) include cache hashes.
The scripts also write local binary logits and per-request JSONL. Start with no outputs from earlier runs in the working directory.

# Muse Glimmer and NemoChonk Nano Auto prefill on RTX 4090 and 3070

On one Linux RTX 4090, atomic-engine read fresh 1K inputs 2.47× as fast
with Nano and 1.095× as fast with Muse in ordinary Auto. Both trials on
the RTX 3070 used Muse only. Neither improved prefill there.

## RTX 4090 24 GiB, AMD EPYC 7713

Each arrow compares the previous plan with the new Auto plan on the same
machine. The 1K results are medians of three different prompts after warm-up.
The 2K column is one prompt. First token and completion times are wall times
from sending GEN, with the model already loaded. Completion includes 16 output
tokens. Rates use the worker's prompt time.

| Model and mode | 1K prefill, tokens/s | First token, ms | Completion, ms | 2K prefill, tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Nano Auto | 825 → 2,042 | 1,241 → 502 | 1,345 → 613 | 845 → 2,520 |
| Nano deterministic | 558 → 1,665 | 1,836 → 616 | 2,120 → 898 | 562 → 2,089 |
| Muse Auto, repeat tree | 2,448 → 2,680 | 420 → 384 | 610 → 573 | 2,462 → 2,723 |
| Muse deterministic | 2,446 → 2,662 | 421 → 387 | 610 → 576 | 2,485 → 2,686 |
| Muse Auto, DFlash2 | 2,416 → 2,708 | 425 → 380 | 635 → 591 | 2,457 → 2,749 |

- Nano IQ2_M uses batches of up to 2,048 instead of 256. The GPU streams
  expert weights for prefill with exact reductions. Ordinary Auto kept lookup
  depth 3. It went from 15,096 MiB of resident experts plus 2,323 MiB of
  cache to 16,667 MiB of cache across the mapped banks. The gain includes
  this change in placement. Median generation time at 1K rose from 103.7 to
  111.6 ms. Larger batches can also delay cancellation. Deterministic runs
  kept the cache off and used 17,064 → 16,572 MiB of resident experts.
- Without a context override, Nano selected 524,288 capacity in both runs.
  Reading 257 tokens took 1,390 → 1,202 ms and reading 1,025 took
  2,593 → 1,320 ms. Each length was measured once. No full-context run.
- Muse used all 52 feed-forward layers on the GPU and 512-row batches at
  4,096 context. The new path uses 128 × 128 tiles for IQ2_XXS projections.
  Attention stayed unchanged. DFlash2 made the same number of proposals
  in each pair.

All 29 paired requests on the 4090, including warm-ups and repeats, matched
on the SHA-256 of the full FP32 first-token logits and all 16 output IDs.
The deterministic repeat matched within each process. This checks these
inputs only. We did not compare later logits, assess answer quality or test
long generation, cancellation, other operating systems or other GPUs for Nano.

## RTX 3070 8 GiB, Core i5-12400F

Muse Auto picked batches of 32. The experimental 128 × 32 kernel reduced
the 1,025-token median from 351 to 309 tokens/s in ordinary Auto and from
362 to 308 in deterministic mode. A second 64 × 32 experiment gave 2,842 ms
against the first deterministic control's 2,836 ms. Both experiments were
removed. The 3070 keeps its existing path. The first experiment is under
`runs/3070/initial`, the second under `runs/3070`.

## Method and files

Vast.ai, Ubuntu 22.04 CUDA 12.8.1 development image, atomic-engine working
tree based on `b563bd21f` with local changes. Inputs are synthetic token IDs.
[Worker settings](selection.json) are selected lines from stderr.
[Raw results](runs/) include prompt length, seed, output IDs, hash, draft
count and timings. Warm-up used 256 tokens, then 1,024 and 2,048. Muse
takes one extra token for its separate final evaluation. All requests
used temperature zero, 16 outputs and zero reused tokens.

Use a disposable source copy for [probe.py](probe.py). It edits the worker
to save the first logits. Timings include the probe overhead, including
a device-to-host copy for Nano. Production code has no probe.

```sh
d=docs/bench-results/2026-12-30-muse-nano-auto
python3 "$d/probe.py"
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-real \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_POLY_NEMOCHONK=ON
cmake --build build --target strata-poly
python3 "$d/bench.py" nano muse
python3 "$d/summary.py" "$d/runs/4090" "$d/runs/4090/draft" "$d/runs/3070/initial"
```

Place [Nano IQ2_M](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/bdfb367d5cc359c787bd7a92492c6751d737915c/NemoChonk-Nano-95B-A7B-Preview-IQ2_M)
as `nano.gguf` and [Muse Glimmer 1.5](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/tree/be525b363f07782fd30093f0cae6fe6dae9cee9d)
as `Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf` in the working
directory before running [bench.py](bench.py). Start without external drafts.
The script uses `--serve --auto --max-context 4096`, adding `--deterministic`
for fixed runs. Controls set `STRATA_MUSE_FAST_PREFILL=0` or both
`POLY_NANO_IQ_STREAM=0` and `POLY_NANO_IQ_PREFILL=0`. Auto leaves them unset.

For the DFlash2 pair put `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` beside Muse
and pass `--muse-assets build/muse-assets` with the
[selector](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/tree/2c196a1998a5cc4555840d64655386d1014014ea/muse-assets).
For the separate Nano pair in `native/`, remove `--max-context 4096` and
use cases `[(257,0),(1025,1)]`. The 3070 experiments used SM86 with Nano off.

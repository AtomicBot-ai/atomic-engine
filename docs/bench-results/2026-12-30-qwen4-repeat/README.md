# Qwen4 at temperature zero on RTX 4070 Laptop

The winning token already changed during prompt processing. On this laptop,
fixing the CPU share of expert work made all seven replies repeat without
drafts. With multi-token prediction (MTP) enabled, the same setting left four
different replies. The automatic memory controller was off throughout.

| Pair | MTP | CPU share in prefill | Expert slots | Matching first logit fingerprints | Matching 64-token replies |
| --- | --- | --- | ---: | ---: | ---: |
| plain-base | off | adaptive | 4699 | 0/7 | 1/7 |
| plain-quarter | off | 25% | 4699 | 7/7 | 7/7 |
| mtp-quarter | on | 25% | 4354 | 3/7 | 3/7 |
| mtp-fixed | on | 25% | 3500 frozen | 7/7 | 7/7 |

Each row compares two launches **within** that configuration. The counts include
the warmup. Matching across different configurations is a separate question.

## Where the runs split

In `plain-base`, case 0, the worker processed 1023 prompt tokens together
and the last one separately. The resident sets matched throughout the 40
batched layers. At layer 0 both runs sent 20 of 80 eligible experts to the CPU.
At layer 1 both selected the same experts, but the CPU received **26 of 96**
in one run and **51 of 96** in the other. By layer 2 the selected expert IDs
differed. The first output was 9988 (score 16.9271) versus 36189 (16.1557).
In the latter run 9988 came second at 16.0529. Each pick followed its scores.

The [split](../../../engine/src/poly/engine.cpp#L17663) applies to eligible
experts outside VRAM. The [controller](../../../engine/src/poly/engine.cpp#L18654)
uses elapsed CPU and GPU time to adjust the next share. The GPU sums its own
contributions before adding the CPU result. A different partition can change
floating-point rounding and subsequent routing. The trace locates a scheduling
difference, but does not isolate the first arithmetic operation that changed.

With only `--cpu-share 0.25` added, both runs sent 24 of 96 to the CPU there.
The full score fingerprints matched on **448 of 448** steps. Placement was
still dynamic. Each run changed its resident set in 416 of 441 consecutive
single-token comparisons within requests.

With MTP and the same fixed share, case 2 had the same reply and 50 accepted
drafts, but 63 versus 69 offered. In case 3, before the competing allocation,
resident and CPU sets first differed at layer 3 (21 of 84 versus 21 of 82).
Routing differed at layer 4 and the first output was 561 versus 615.
[Draft decisions](../../../engine/src/poly/guesses.hpp#L467) can depend on
timings. The trace does not prove which event changed the cache.

With [`STRATA_GPU_EXPERTS=3500`](../../../engine/src/poly/engine.cpp#L9473),
placement stayed fixed, updates to the initial 25% share stopped, and all
replies matched despite different draft counts. This control also changed
cache capacity. It cannot isolate the effect of placement alone. The value
3500 is specific to this experiment. A fixed capacity that does not fit fails
at startup. One pair per setting cannot establish general determinism.

## Method and limits

Windows 11 Pro, RTX 4070 Laptop 8 GiB, Intel Core i7-14700HX, 64 GB RAM.
CUDA 13.1.80 Release build for SM89. Qwen4-35B-A3B-AD-IQ2_XS.gguf, the bundled
`qwen4exp-40x256.prof`, 4096 context, mmap PLE. Same working source as the
[previous comparison](../2026-12-29-memory-speed/) at b563bd21f, with
[diagnostic logging](repeat.patch) applied to a separate build. The memory
controller was off. The sampler reported greedy mode and temperature zero.

Each pair starts two fresh workers with the same flags. Each receives the same
seven synthetic prompts in the same order, including the first warmup as case 0.
Each request reads 1024 IDs with no prefix reuse and produces 64 tokens. The stop
ID is outside the vocabulary. A separate process holds 320 MiB of CUDA allocations
during cases 4 through 6. These cases also differ in content and cache history,
so they cannot isolate the effect of competing memory use by themselves.

The probe records the layer's selected expert IDs in row order, the set sent
to the CPU, and the set resident on the card. It hashes these separately.
It records the two highest logits for the first pick and reads
back the scores after GPU picks during ordinary decode. The probe checks that
each observed winner agrees with the emitted ID. MTP records only the first
step's scores. Printing and reading back device data affect timing, including
the CPU share controller. These runs do not measure throughput.

[Paired results](pairs.csv) use zero-based case, layer and output token indices.
Empty difference fields mean no observed difference over the comparison, or
no data for that field. `pf_cache`, `pf_cpu` and `pf_route` are the first layers
with different resident sets, CPU sets and routing IDs. The spare and count
columns describe the first differing CPU assignment. `step_cache` reports
the first differing resident set in single-token evaluation. `score` is the
first mismatch in a fingerprint of all float logits and `token` the first
different output ID. Comparisons of decode state stop at the diverging token.
The two leaders and scores are for that token, where available. The short
fingerprints are for diagnostics only. The cache set field is populated only for the fixed capacity run. Full reply hashes use SHA-256 of the
Python token list.

## Reproduce

Use a scratch copy of the measured source with the memory changes and apply
`git apply docs/bench-results/2026-12-30-qwen4-repeat/repeat.patch` before
building the native CUDA worker. Follow the [speed study setup](../2026-12-29-memory-speed/#reproduce)
in an empty directory with the same binary location and profile. Set `QWEN_GGUF`
and put the CUDA 13 runtime on PATH. Use Python 3.12. The probe imports the
original prompt generator and competing allocation helper.

Copy [probe.py](probe.py), [compare.py](compare.py) and
[measure.py](../2026-12-29-memory-speed/measure.py) next to the build folder.

```powershell
python probe.py plain-base plain-quarter mtp-quarter mtp-fixed
python compare.py .
```

To inspect the [saved traces](traces/) without a GPU, run
`python compare.py traces` from this report folder. Each request stores
`pf` rows (layer, rows, stage ahead, eligible count, CPU count, route hash,
CPU set hash, resident set hash), `steps` (position, cached count, resident
set hash), and `top` (winner, score, runner-up, score, full score hash).
